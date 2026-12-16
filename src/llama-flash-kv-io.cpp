#include "llama-flash-kv-io.h"

#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#ifndef FS_NOCOW_FL
#define FS_NOCOW_FL 0x00800000
#endif
#endif

namespace llama_flash_kv {

namespace {

uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > (std::numeric_limits<uint64_t>::max)() - b) {
        return false;
    }
    out = a + b;
    return true;
}

uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1) return 1;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

void * alloc_aligned_4k(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(size_bytes, k_block_align);
#else
    void * ptr = nullptr;
    if (::posix_memalign(&ptr, k_block_align, size_bytes) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void free_aligned_4k(void * ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

const char * io_backend_name(io_backend backend) {
    switch (backend) {
        case io_backend::auto_select:  return "auto";
        case io_backend::io_uring:     return "io_uring";
        case io_backend::pread_pwrite: return "pread_pwrite";
    }
    return "unknown";
}

// ============================================================================
// pinned_buffer
// ============================================================================

struct pinned_buffer::impl {
    ggml_backend_buffer_t ggml_buf = nullptr;
    void * raw_host = nullptr;

    ~impl() {
        if (ggml_buf) {
            ggml_backend_buffer_free(ggml_buf);
            ggml_buf = nullptr;
        }
        if (raw_host) {
            free_aligned_4k(raw_host);
            raw_host = nullptr;
        }
    }
};

pinned_buffer::pinned_buffer() = default;

pinned_buffer::pinned_buffer(size_t size_bytes, bool prefer_cuda_pinned) {
    if (size_bytes == 0) {
        return;
    }
    const size_t aligned_size = size_t(align_up_4k(size_bytes));
    auto state = std::make_unique<impl>();

#ifdef GGML_USE_CUDA
    if (prefer_cuda_pinned && ggml_backend_cuda_get_device_count() > 0) {
        // Allocate up to +4 KiB headroom so we always guarantee exact 4 KiB
        // alignment even if the underlying allocator returns a sub-page offset.
        const size_t alloc_size = aligned_size + k_block_align;
        ggml_backend_buffer_t buf = ggml_backend_cuda_host_buffer_alloc(alloc_size);
        if (buf != nullptr) {
            const char * name = ggml_backend_buffer_name(buf);
            const bool is_pinned = name != nullptr && std::strstr(name, "CUDA_Host") != nullptr;
            if (is_pinned) {
                void * base = ggml_backend_buffer_get_base(buf);
                const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
                const uintptr_t aligned = (addr + (k_block_align - 1)) & ~uintptr_t(k_block_align - 1);
                if (aligned + aligned_size <= addr + alloc_size) {
                    state->ggml_buf = buf;
                    aligned_ptr_ = reinterpret_cast<uint8_t *>(aligned);
                    size_bytes_ = aligned_size;
                    cuda_pinned_ = true;
                    impl_ = std::move(state);
                    return;
                }
            }
            ggml_backend_buffer_free(buf);
        }
    }
#else
    (void) prefer_cuda_pinned;
#endif

    void * raw = alloc_aligned_4k(aligned_size);
    if (!raw) {
        throw std::bad_alloc();
    }
    state->raw_host = raw;
    aligned_ptr_ = static_cast<uint8_t *>(raw);
    size_bytes_ = aligned_size;
    cuda_pinned_ = false;
    impl_ = std::move(state);
}

pinned_buffer::~pinned_buffer() = default;

pinned_buffer::pinned_buffer(pinned_buffer && other) noexcept
    : impl_(std::move(other.impl_)),
      aligned_ptr_(other.aligned_ptr_),
      size_bytes_(other.size_bytes_),
      cuda_pinned_(other.cuda_pinned_) {
    other.aligned_ptr_ = nullptr;
    other.size_bytes_ = 0;
    other.cuda_pinned_ = false;
}

pinned_buffer & pinned_buffer::operator=(pinned_buffer && other) noexcept {
    if (this != &other) {
        impl_ = std::move(other.impl_);
        aligned_ptr_ = other.aligned_ptr_;
        size_bytes_ = other.size_bytes_;
        cuda_pinned_ = other.cuda_pinned_;
        other.aligned_ptr_ = nullptr;
        other.size_bytes_ = 0;
        other.cuda_pinned_ = false;
    }
    return *this;
}

void pinned_buffer::reset() {
    impl_.reset();
    aligned_ptr_ = nullptr;
    size_bytes_ = 0;
    cuda_pinned_ = false;
}

// ============================================================================
// io_link
// ============================================================================

struct io_link::impl {
    static constexpr uint32_t k_max_batches = 32;

    struct physical_op {
        uint64_t offset = 0;
        void *   buffer = nullptr;
        uint32_t length = 0;
        int32_t  fixed_buf_idx = -1;
    };

    struct batch_slot {
        bool     in_use = false;
        uint64_t handle_id = 0;
        bool     is_write = false;
        uint64_t submit_time_ns = 0;
        uint64_t total_bytes = 0;
        uint32_t logical_ops = 0;
        std::vector<physical_op> ops;
        size_t   next_to_submit = 0;
        size_t   completed = 0;
        int      error_code = 0;
        std::string error_msg;
    };

    struct fixed_region {
        uintptr_t base = 0;
        size_t    len  = 0;
        int32_t   idx  = -1;
    };

    io_link_config cfg;
    uint64_t capacity = 0;
    io_backend active_backend = io_backend::pread_pwrite;
    bool direct_io_active = false;
    bool nocow_enabled = false;
    bool fixed_file_reg = false;
    bool fixed_bufs_reg = false;
    bool sqpoll_active = false;

#if defined(_WIN32)
    HANDLE file_handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif

#if defined(__linux__)
    int ring_fd = -1;
    void * sq_ring = MAP_FAILED;
    void * cq_ring = MAP_FAILED;
    io_uring_sqe * sqes = nullptr;
    size_t sq_ring_size = 0;
    size_t cq_ring_size = 0;
    size_t sqes_size = 0;
    bool single_ring_mapping = false;
    bool coop_taskrun = false;
    unsigned ring_entries = 0;
    unsigned * sq_head = nullptr;
    unsigned * sq_tail = nullptr;
    unsigned * sq_mask = nullptr;
    unsigned * sq_flags = nullptr;
    unsigned * sq_array = nullptr;
    unsigned * cq_head = nullptr;
    unsigned * cq_tail = nullptr;
    unsigned * cq_mask = nullptr;
    io_uring_cqe * cqes = nullptr;
#endif

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::array<batch_slot, k_max_batches> slots;
    uint64_t next_gen = 1;
    uint32_t total_ring_inflight = 0;
    std::vector<fixed_region> fixed_regions;

    // Fallback thread pool (used when active_backend == pread_pwrite)
    struct pool_task {
        uint32_t slot_idx = 0;
        uint32_t op_idx   = 0;
    };
    std::vector<std::thread> workers;
    std::deque<pool_task> task_queue;
    bool stop_workers = false;

    // Telemetry counters (protected by mutex or atomic)
    std::atomic<uint64_t> stat_read_batches{0};
    std::atomic<uint64_t> stat_write_batches{0};
    std::atomic<uint64_t> stat_read_ops{0};
    std::atomic<uint64_t> stat_write_ops{0};
    std::atomic<uint64_t> stat_physical_reads{0};
    std::atomic<uint64_t> stat_physical_writes{0};
    std::atomic<uint64_t> stat_coalesced_ops{0};
    std::atomic<uint64_t> stat_read_bytes{0};
    std::atomic<uint64_t> stat_write_bytes{0};
    std::atomic<uint64_t> stat_read_ns{0};
    std::atomic<uint64_t> stat_write_ns{0};
    std::atomic<uint64_t> stat_errors{0};

    explicit impl(const io_link_config & config) : cfg(config) {
        if (cfg.path.empty()) {
            throw std::invalid_argument("flash_kv io_link path cannot be empty");
        }
        if (cfg.capacity_bytes == 0) {
            throw std::invalid_argument("flash_kv io_link capacity_bytes must be > 0");
        }
        capacity = align_up_4k(cfg.capacity_bytes);
        if (cfg.queue_depth == 0) cfg.queue_depth = 32;
        if (cfg.queue_depth > 256) cfg.queue_depth = 256;
        if (cfg.max_coalesce_bytes < k_block_align) cfg.max_coalesce_bytes = k_block_align;
        cfg.max_coalesce_bytes = uint32_t(align_up_4k(cfg.max_coalesce_bytes));
        if (cfg.fallback_threads == 0) cfg.fallback_threads = 1;
        if (cfg.fallback_threads > 16) cfg.fallback_threads = 16;

        try {
            open_pool_file();
            init_backend();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~impl() {
        cleanup();
    }

    void open_pool_file() {
#if defined(_WIN32)
        DWORD creation = cfg.create_or_truncate ? CREATE_ALWAYS : OPEN_ALWAYS;
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS;
        if (cfg.use_direct_io) {
            flags |= FILE_FLAG_NO_BUFFERING;
        }
        file_handle = ::CreateFileA(
                cfg.path.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                nullptr,
                creation,
                flags,
                nullptr);
        if (file_handle == INVALID_HANDLE_VALUE && cfg.use_direct_io) {
            flags &= ~DWORD(FILE_FLAG_NO_BUFFERING);
            file_handle = ::CreateFileA(
                    cfg.path.c_str(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr,
                    creation,
                    flags,
                    nullptr);
        } else if (file_handle != INVALID_HANDLE_VALUE && cfg.use_direct_io) {
            direct_io_active = true;
        }
        if (file_handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("flash_kv: failed to open pool file '" + cfg.path + "'");
        }
        LARGE_INTEGER size_li = {};
        size_li.QuadPart = LONGLONG(capacity);
        if (!::SetFilePointerEx(file_handle, size_li, nullptr, FILE_BEGIN) ||
            !::SetEndOfFile(file_handle)) {
            throw std::runtime_error("flash_kv: failed to size pool file '" + cfg.path + "'");
        }
#else
        int base_flags = O_RDWR | O_CREAT;
#ifdef O_CLOEXEC
        base_flags |= O_CLOEXEC;
#endif
        if (cfg.create_or_truncate) {
            base_flags |= O_TRUNC;
        }
        int init_fd = ::open(cfg.path.c_str(), base_flags, 0644);
        if (init_fd < 0) {
            throw std::runtime_error("flash_kv: cannot open pool file '" + cfg.path + "': " +
                    std::strerror(errno));
        }

        struct stat st = {};
        if (::fstat(init_fd, &st) != 0) {
            const int saved = errno;
            ::close(init_fd);
            throw std::runtime_error("flash_kv: cannot stat pool file '" + cfg.path + "': " +
                    std::strerror(saved));
        }

#if defined(__linux__)
        // On btrfs/ext4, FS_NOCOW_FL can only be set on a 0-byte file; setting it
        // eliminates CoW write amplification & extent fragmentation on 4 KiB NVMe I/O.
        if (st.st_size == 0) {
            int fs_flags = 0;
            if (::ioctl(init_fd, FS_IOC_GETFLAGS, &fs_flags) == 0) {
                if ((fs_flags & FS_NOCOW_FL) != 0) {
                    nocow_enabled = true;
                } else {
                    fs_flags |= FS_NOCOW_FL;
                    if (::ioctl(init_fd, FS_IOC_SETFLAGS, &fs_flags) == 0) {
                        nocow_enabled = true;
                    }
                }
            }
        } else {
            int fs_flags = 0;
            if (::ioctl(init_fd, FS_IOC_GETFLAGS, &fs_flags) == 0) {
                nocow_enabled = (fs_flags & FS_NOCOW_FL) != 0;
            }
        }
#endif

        // Ensure file is at least `capacity` bytes and backed by real extents.
        if (uint64_t(st.st_size) < capacity) {
            bool sized = false;
#if defined(__linux__)
            if (::fallocate(init_fd, 0, 0, off_t(capacity)) == 0) {
                sized = true;
            }
#endif
            if (!sized) {
                if (::ftruncate(init_fd, off_t(capacity)) != 0) {
                    const int saved = errno;
                    ::close(init_fd);
                    throw std::runtime_error("flash_kv: cannot resize pool file '" + cfg.path + "': " +
                            std::strerror(saved));
                }
            }
        } else if (cfg.create_or_truncate && uint64_t(st.st_size) > capacity) {
            if (::ftruncate(init_fd, off_t(capacity)) != 0) {
                const int saved = errno;
                ::close(init_fd);
                throw std::runtime_error("flash_kv: cannot truncate pool file '" + cfg.path + "': " +
                        std::strerror(saved));
            }
        }

        fd = init_fd;
        direct_io_active = false;

#if defined(__linux__) && defined(O_DIRECT)
        if (cfg.use_direct_io) {
            int direct_flags = O_RDWR | O_DIRECT;
#ifdef O_CLOEXEC
            direct_flags |= O_CLOEXEC;
#endif
            int dfd = ::open(cfg.path.c_str(), direct_flags);
            if (dfd >= 0) {
                // Probe a single 4 KiB read at offset 0 (read-only so persisted data
                // is untouched) to verify the filesystem genuinely permits O_DIRECT.
                void * probe = alloc_aligned_4k(k_block_align);
                if (probe != nullptr) {
                    ssize_t r = ::pread(dfd, probe, k_block_align, 0);
                    free_aligned_4k(probe);
                    if (r == ssize_t(k_block_align)) {
                        ::close(fd);
                        fd = dfd;
                        direct_io_active = true;
                    } else {
                        ::close(dfd);
                    }
                } else {
                    ::close(dfd);
                }
            }
        }
#endif
#endif
    }

    bool try_init_io_uring() {
#if defined(__linux__)
#if defined(__ANDROID__)
        // Android app Zygote seccomp-bpf kills the process with SIGSYS on io_uring_setup
        // (arm64 syscall 425) instead of returning EPERM/ENOSYS. Check /proc/self/status
        // before invoking the syscall so Android apps fall back cleanly to parallel pread.
        {
            if (FILE * f = std::fopen("/proc/self/status", "r")) {
                char line[128];
                bool seccomp_bpf = false;
                while (std::fgets(line, sizeof(line), f)) {
                    if (std::strncmp(line, "Seccomp:", 8) == 0) {
                        seccomp_bpf = (std::atoi(line + 8) == 2);
                        break;
                    }
                }
                std::fclose(f);
                if (seccomp_bpf) {
                    return false;
                }
            }
        }
#endif
        const uint32_t desired_entries = std::max<uint32_t>(128u, next_pow2_u32(cfg.queue_depth * 4u));
        io_uring_params params = {};
        coop_taskrun  = false;
        sqpoll_active = false;
#if defined(IORING_SETUP_SQPOLL)
        if (cfg.use_sqpoll) {
            params = {};
            params.flags = IORING_SETUP_SQPOLL;
            params.sq_thread_idle = cfg.sq_thread_idle_ms > 0 ? cfg.sq_thread_idle_ms : 500u;
            ring_fd = int(::syscall(__NR_io_uring_setup, desired_entries, &params));
            if (ring_fd >= 0) {
                sqpoll_active = true;
            }
        }
#endif
        if (ring_fd < 0) {
            params = {};
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
            params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
            ring_fd = int(::syscall(__NR_io_uring_setup, desired_entries, &params));
            if (ring_fd >= 0) {
                coop_taskrun = true;
            } else if (errno == EINVAL) {
                params = {};
                ring_fd = int(::syscall(__NR_io_uring_setup, desired_entries, &params));
            }
#else
            ring_fd = int(::syscall(__NR_io_uring_setup, desired_entries, &params));
#endif
        }
        if (ring_fd < 0) {
            return false;
        }
        sq_ring_size = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_ring_size = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            single_ring_mapping = true;
            sq_ring_size = cq_ring_size = std::max(sq_ring_size, cq_ring_size);
        }
        sq_ring = ::mmap(nullptr, sq_ring_size, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            cleanup_ring();
            return false;
        }
        if (single_ring_mapping) {
            cq_ring = sq_ring;
        } else {
            cq_ring = ::mmap(nullptr, cq_ring_size, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cleanup_ring();
                return false;
            }
        }
        sqes_size = params.sq_entries * sizeof(io_uring_sqe);
        void * sqe_map = ::mmap(nullptr, sqes_size, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            cleanup_ring();
            return false;
        }
        sqes = static_cast<io_uring_sqe *>(sqe_map);
        ring_entries = params.sq_entries;

        auto * sq = static_cast<uint8_t *>(sq_ring);
        auto * cq = static_cast<uint8_t *>(cq_ring);
        sq_head  = reinterpret_cast<unsigned *>(sq + params.sq_off.head);
        sq_tail  = reinterpret_cast<unsigned *>(sq + params.sq_off.tail);
        sq_mask  = reinterpret_cast<unsigned *>(sq + params.sq_off.ring_mask);
        sq_flags = reinterpret_cast<unsigned *>(sq + params.sq_off.flags);
        sq_array = reinterpret_cast<unsigned *>(sq + params.sq_off.array);
        cq_head  = reinterpret_cast<unsigned *>(cq + params.cq_off.head);
        cq_tail  = reinterpret_cast<unsigned *>(cq + params.cq_off.tail);
        cq_mask  = reinterpret_cast<unsigned *>(cq + params.cq_off.ring_mask);
        cqes     = reinterpret_cast<io_uring_cqe *>(cq + params.cq_off.cqes);

        // Best-effort fixed file registration to eliminate fget/fput atomic traffic.
        int fds[1] = { fd };
        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES, fds, 1u) == 0) {
            fixed_file_reg = true;
        }
        return true;
#else
        return false;
#endif
    }

    void init_backend() {
        if (cfg.backend == io_backend::io_uring) {
            if (!try_init_io_uring()) {
                throw std::runtime_error("flash_kv: io_uring requested but unavailable on this host");
            }
            active_backend = io_backend::io_uring;
            return;
        }
        if (cfg.backend == io_backend::auto_select) {
            if (try_init_io_uring()) {
                active_backend = io_backend::io_uring;
                return;
            }
        }
        active_backend = io_backend::pread_pwrite;
        start_fallback_workers();
    }

    void start_fallback_workers() {
        stop_workers = false;
        workers.reserve(cfg.fallback_threads);
        for (uint32_t i = 0; i < cfg.fallback_threads; ++i) {
            workers.emplace_back([this]() { fallback_worker_loop(); });
        }
    }

    void fallback_worker_loop() {
        while (true) {
            pool_task task;
            physical_op op;
            bool is_write = false;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this]() { return stop_workers || !task_queue.empty(); });
                if (stop_workers && task_queue.empty()) {
                    return;
                }
                task = task_queue.front();
                task_queue.pop_front();
                const auto & slot = slots[task.slot_idx];
                op = slot.ops[task.op_idx];
                is_write = slot.is_write;
            }

            int err = 0;
            std::string err_msg;
            if (!execute_sync_op(op, is_write, err, err_msg)) {
                stat_errors.fetch_add(1, std::memory_order_relaxed);
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                auto & slot = slots[task.slot_idx];
                if (err != 0 && slot.error_code == 0) {
                    slot.error_code = err;
                    slot.error_msg = std::move(err_msg);
                }
                ++slot.completed;
                if (slot.completed == slot.ops.size()) {
                    cv.notify_all();
                }
            }
        }
    }

    bool execute_sync_op(const physical_op & op, bool is_write, int & out_err, std::string & out_msg) const {
#if defined(_WIN32)
        size_t done = 0;
        while (done < op.length) {
            OVERLAPPED ov = {};
            const uint64_t off = op.offset + done;
            ov.Offset = DWORD(off & 0xffffffffu);
            ov.OffsetHigh = DWORD(off >> 32);
            DWORD bytes = 0;
            const DWORD chunk = DWORD(op.length - done);
            BOOL ok = is_write
                ? ::WriteFile(file_handle, static_cast<const uint8_t *>(op.buffer) + done, chunk, &bytes, &ov)
                : ::ReadFile(file_handle, static_cast<uint8_t *>(op.buffer) + done, chunk, &bytes, &ov);
            if (!ok || bytes == 0) {
                out_err = int(::GetLastError());
                out_msg = is_write ? "WriteFile failed" : "ReadFile failed";
                return false;
            }
            done += bytes;
        }
        return true;
#else
        size_t done = 0;
        while (done < op.length) {
            const size_t chunk = op.length - done;
            ssize_t r = is_write
                ? ::pwrite(fd, static_cast<const uint8_t *>(op.buffer) + done, chunk, off_t(op.offset + done))
                : ::pread(fd, static_cast<uint8_t *>(op.buffer) + done, chunk, off_t(op.offset + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                out_err = r < 0 ? errno : EIO;
                out_msg = std::string(is_write ? "pwrite" : "pread") + " failed: " +
                        (r < 0 ? std::strerror(errno) : "short transfer");
                return false;
            }
            done += size_t(r);
        }
        return true;
#endif
    }

    void cleanup_ring() noexcept {
#if defined(__linux__)
        if (ring_fd >= 0) {
            if (fixed_bufs_reg) {
                ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
                fixed_bufs_reg = false;
            }
            if (fixed_file_reg) {
                ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_FILES, nullptr, 0u);
                fixed_file_reg = false;
            }
        }
        if (sqes) { ::munmap(sqes, sqes_size); sqes = nullptr; }
        if (sq_ring != MAP_FAILED) { ::munmap(sq_ring, sq_ring_size); sq_ring = MAP_FAILED; }
        if (!single_ring_mapping && cq_ring != MAP_FAILED) {
            ::munmap(cq_ring, cq_ring_size);
        }
        cq_ring = MAP_FAILED;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
#endif
    }

    void cleanup() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop_workers = true;
        }
        cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();

        cleanup_ring();

#if defined(_WIN32)
        if (file_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file_handle);
            file_handle = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
    }

    int32_t find_fixed_buf_idx_locked(const void * ptr, uint32_t len) const {
        if (!fixed_bufs_reg || fixed_regions.empty()) return -1;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (const auto & r : fixed_regions) {
            if (addr >= r.base && (addr - r.base) + len <= r.len) {
                return r.idx;
            }
        }
        return -1;
    }

    std::vector<physical_op> validate_and_coalesce_locked(
            const io_request * requests, size_t count,
            uint64_t & out_total_bytes, uint64_t & out_coalesced) const {
        out_total_bytes = 0;
        out_coalesced = 0;
        std::vector<physical_op> ops;
        ops.reserve(count);

        for (size_t i = 0; i < count; ++i) {
            const auto & r = requests[i];
            if (r.length == 0) continue;
            if (r.buffer == nullptr) {
                throw std::invalid_argument("flash_kv io_request buffer cannot be null");
            }
            if (!is_aligned_4k(r.offset) || !is_aligned_4k(r.length) || !is_aligned_4k_ptr(r.buffer)) {
                throw std::invalid_argument("flash_kv io_request offset, length, and buffer must be 4 KiB aligned");
            }
            uint64_t end = 0;
            if (!checked_add_u64(r.offset, r.length, end) || end > capacity) {
                throw std::out_of_range("flash_kv io_request exceeds pool file capacity");
            }
            out_total_bytes += r.length;

            const int32_t fixed_idx = find_fixed_buf_idx_locked(r.buffer, r.length);
            if (!ops.empty()) {
                auto & prev = ops.back();
                const bool file_contig = (prev.offset + prev.length == r.offset);
                const bool mem_contig  = (static_cast<uint8_t *>(prev.buffer) + prev.length ==
                        static_cast<uint8_t *>(r.buffer));
                const bool same_fixed  = (prev.fixed_buf_idx == fixed_idx);
                if (file_contig && mem_contig && same_fixed &&
                        uint64_t(prev.length) + uint64_t(r.length) <= cfg.max_coalesce_bytes) {
                    prev.length += r.length;
                    ++out_coalesced;
                    continue;
                }
            }
            ops.push_back({ r.offset, r.buffer, r.length, fixed_idx });
        }
        return ops;
    }

#if defined(__linux__)
    void pump_io_uring_locked() {
        const uint32_t max_inflight = std::min<uint32_t>(cfg.queue_depth, ring_entries / 2u);
        unsigned to_submit = 0;
        const unsigned sq_h = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);

        for (uint32_t s = 0; s < k_max_batches && total_ring_inflight < max_inflight; ++s) {
            auto & slot = slots[s];
            if (!slot.in_use) continue;
            while (slot.next_to_submit < slot.ops.size() &&
                   total_ring_inflight < max_inflight &&
                   ((tail + to_submit) - sq_h) < ring_entries) {
                const uint32_t op_idx = uint32_t(slot.next_to_submit++);
                const auto & op = slot.ops[op_idx];
                const unsigned ring_idx = (tail + to_submit) & *sq_mask;
                io_uring_sqe & sqe = sqes[ring_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                if (op.fixed_buf_idx >= 0) {
                    sqe.opcode = slot.is_write ? IORING_OP_WRITE_FIXED : IORING_OP_READ_FIXED;
                    sqe.buf_index = uint16_t(op.fixed_buf_idx);
                } else {
                    sqe.opcode = slot.is_write ? IORING_OP_WRITE : IORING_OP_READ;
                }
                if (fixed_file_reg) {
                    sqe.flags = IOSQE_FIXED_FILE;
                    sqe.fd = 0;
                } else {
                    sqe.fd = fd;
                }
                sqe.off = op.offset;
                sqe.addr = reinterpret_cast<uint64_t>(op.buffer);
                sqe.len = op.length;
                sqe.user_data = (uint64_t(s) << 32) | uint64_t(op_idx);
                sq_array[ring_idx] = ring_idx;
                ++to_submit;
                ++total_ring_inflight;
            }
        }

        if (to_submit == 0) return;
        __atomic_store_n(sq_tail, tail + to_submit, __ATOMIC_RELEASE);

        if (sqpoll_active) {
            // Full barrier required by io_uring SQPOLL protocol before reading sq_flags.
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
#if defined(IORING_SQ_NEED_WAKEUP) && defined(IORING_ENTER_SQ_WAKEUP)
            if (sq_flags && (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                int entered;
                do {
                    entered = int(::syscall(__NR_io_uring_enter, ring_fd, 0u, 0u,
                            IORING_ENTER_SQ_WAKEUP, nullptr, 0));
                } while (entered < 0 && errno == EINTR);
                if (entered < 0) {
                    throw std::runtime_error("flash_kv: io_uring SQPOLL wakeup failed: " +
                            std::string(std::strerror(errno)));
                }
            }
#endif
            return;
        }

        unsigned remaining = to_submit;
        while (remaining > 0) {
            int entered;
            do {
                entered = int(::syscall(__NR_io_uring_enter, ring_fd, remaining, 0u, 0u, nullptr, 0));
            } while (entered < 0 && errno == EINTR);
            if (entered < 0) {
                throw std::runtime_error("flash_kv: io_uring submit failed: " +
                        std::string(std::strerror(errno)));
            }
            if (entered == 0) {
                throw std::runtime_error("flash_kv: io_uring submit made zero progress");
            }
            remaining -= unsigned(entered);
        }
    }

    uint32_t reap_io_uring_locked(bool wait_at_least_one) {
        auto drain = [&]() -> uint32_t {
            unsigned head = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
            unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            uint32_t reaped = 0;
            while (head != tail) {
                const io_uring_cqe cqe = cqes[head & *cq_mask];
                ++head;
                ++reaped;
                if (total_ring_inflight > 0) --total_ring_inflight;
                const uint32_t slot_idx = uint32_t(cqe.user_data >> 32);
                const uint32_t op_idx   = uint32_t(cqe.user_data & 0xffffffffu);
                if (slot_idx < k_max_batches && slots[slot_idx].in_use &&
                        op_idx < slots[slot_idx].ops.size()) {
                    auto & slot = slots[slot_idx];
                    const auto & op = slot.ops[op_idx];
                    if (cqe.res < 0) {
                        stat_errors.fetch_add(1, std::memory_order_relaxed);
                        if (slot.error_code == 0) {
                            slot.error_code = -cqe.res;
                            slot.error_msg = std::string(slot.is_write ? "io_uring write" : "io_uring read") +
                                    " failed: " + std::strerror(-cqe.res);
                        }
                    } else if (uint32_t(cqe.res) != op.length) {
                        stat_errors.fetch_add(1, std::memory_order_relaxed);
                        if (slot.error_code == 0) {
                            slot.error_code = EIO;
                            slot.error_msg = std::string(slot.is_write ? "io_uring write" : "io_uring read") +
                                    " short transfer (" + std::to_string(cqe.res) + "/" +
                                    std::to_string(op.length) + ")";
                        }
                    }
                    ++slot.completed;
                }
            }
            if (reaped > 0) {
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
            return reaped;
        };

#if defined(IORING_SQ_TASKRUN)
        if (coop_taskrun && sq_flags && (__atomic_load_n(sq_flags, __ATOMIC_RELAXED) & IORING_SQ_TASKRUN)) {
            int flushed;
            do {
                flushed = int(::syscall(__NR_io_uring_enter, ring_fd, 0u, 0u,
                        IORING_ENTER_GETEVENTS, nullptr, 0));
            } while (flushed < 0 && errno == EINTR);
        }
#endif
        uint32_t reaped = drain();
        if (reaped == 0 && wait_at_least_one && total_ring_inflight > 0) {
            unsigned enter_flags = IORING_ENTER_GETEVENTS;
#if defined(IORING_SQ_NEED_WAKEUP) && defined(IORING_ENTER_SQ_WAKEUP)
            if (sqpoll_active && sq_flags &&
                (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                enter_flags |= IORING_ENTER_SQ_WAKEUP;
            }
#endif
            int waited;
            do {
                waited = int(::syscall(__NR_io_uring_enter, ring_fd, 0u, 1u,
                        enter_flags, nullptr, 0));
            } while (waited < 0 && errno == EINTR);
            if (waited < 0) {
                throw std::runtime_error("flash_kv: io_uring wait failed: " +
                        std::string(std::strerror(errno)));
            }
            reaped += drain();
        }
        pump_io_uring_locked();
        return reaped;
    }
#endif

    int find_slot_by_handle_locked(const io_batch_handle & handle) const {
        if (!handle.valid()) return -1;
        for (uint32_t s = 0; s < k_max_batches; ++s) {
            if (slots[s].in_use && slots[s].handle_id == handle.id) {
                return int(s);
            }
        }
        return -1;
    }

    io_batch_handle submit(const io_request * requests, size_t count, bool is_write) {
        std::lock_guard<std::mutex> lock(mutex);
        uint64_t total_bytes = 0;
        uint64_t coalesced = 0;
        std::vector<physical_op> ops = validate_and_coalesce_locked(
                requests, count, total_bytes, coalesced);
        if (ops.empty()) {
            return {};
        }

        // Find a free batch slot (if all busy, briefly reap).
        int free_slot = -1;
        for (uint32_t s = 0; s < k_max_batches; ++s) {
            if (!slots[s].in_use) {
                free_slot = int(s);
                break;
            }
        }
        if (free_slot < 0) {
            throw std::runtime_error("flash_kv: too many concurrent in-flight IO batches");
        }

        auto & slot = slots[free_slot];
        slot = {};
        slot.in_use = true;
        slot.handle_id = next_gen++;
        slot.is_write = is_write;
        slot.submit_time_ns = now_ns();
        slot.total_bytes = total_bytes;
        slot.logical_ops = uint32_t(count);
        slot.ops = std::move(ops);

        if (is_write) {
            stat_write_batches.fetch_add(1, std::memory_order_relaxed);
            stat_write_ops.fetch_add(count, std::memory_order_relaxed);
            stat_physical_writes.fetch_add(slot.ops.size(), std::memory_order_relaxed);
            stat_write_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
        } else {
            stat_read_batches.fetch_add(1, std::memory_order_relaxed);
            stat_read_ops.fetch_add(count, std::memory_order_relaxed);
            stat_physical_reads.fetch_add(slot.ops.size(), std::memory_order_relaxed);
            stat_read_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
        }
        stat_coalesced_ops.fetch_add(coalesced, std::memory_order_relaxed);

        io_batch_handle handle;
        handle.id = slot.handle_id;
        handle.logical_ops = slot.logical_ops;
        handle.physical_ops = uint32_t(slot.ops.size());
        handle.total_bytes = total_bytes;

#if defined(__linux__)
        if (active_backend == io_backend::io_uring) {
            pump_io_uring_locked();
            return handle;
        }
#endif
        for (uint32_t i = 0; i < slot.ops.size(); ++i) {
            task_queue.push_back({ uint32_t(free_slot), i });
        }
        cv.notify_all();
        return handle;
    }

    bool poll(const io_batch_handle & handle) {
        if (!handle.valid()) return true;
        std::lock_guard<std::mutex> lock(mutex);
        const int s = find_slot_by_handle_locked(handle);
        if (s < 0) return true;
#if defined(__linux__)
        if (active_backend == io_backend::io_uring) {
            (void) reap_io_uring_locked(false);
        }
#endif
        return slots[s].completed >= slots[s].ops.size();
    }

    bool wait_any_completion() {
        std::unique_lock<std::mutex> lock(mutex);
        if (active_backend == io_backend::io_uring) {
#if defined(__linux__)
            bool any_pending = total_ring_inflight > 0;
            if (!any_pending) {
                for (const auto & s : slots) {
                    if (s.in_use && s.next_to_submit < s.ops.size()) {
                        any_pending = true;
                        break;
                    }
                }
            }
            if (!any_pending) {
                return false;
            }
            pump_io_uring_locked();
            const uint32_t reaped = reap_io_uring_locked(/*wait_at_least_one=*/true);
            return reaped > 0;
#endif
        }
        auto count_ops = [&]() -> std::pair<size_t, size_t> {
            size_t total_ops = 0;
            size_t done_ops  = 0;
            for (const auto & s : slots) {
                if (s.in_use) {
                    total_ops += s.ops.size();
                    done_ops  += s.completed;
                }
            }
            return { total_ops, done_ops };
        };
        const auto [total0, done0] = count_ops();
        if (total0 == 0) {
            return false;
        }
        if (done0 >= total0) {
            return true;
        }
        cv.wait(lock, [&]() {
            if (stop_workers) return true;
            const auto [t, d] = count_ops();
            return d > done0 || d >= t;
        });
        return true;
    }

    void finish(io_batch_handle & handle) {
        if (!handle.valid()) return;
        std::unique_lock<std::mutex> lock(mutex);
        const int s = find_slot_by_handle_locked(handle);
        if (s < 0) {
            handle = {};
            return;
        }
        auto & slot = slots[s];
        if (active_backend == io_backend::io_uring) {
#if defined(__linux__)
            while (slot.completed < slot.ops.size()) {
                reap_io_uring_locked(true);
            }
#endif
        } else {
            cv.wait(lock, [&]() { return slot.completed >= slot.ops.size(); });
        }

        const uint64_t elapsed = now_ns() - slot.submit_time_ns;
        if (slot.is_write) {
            stat_write_ns.fetch_add(elapsed, std::memory_order_relaxed);
        } else {
            stat_read_ns.fetch_add(elapsed, std::memory_order_relaxed);
        }

        const int err = slot.error_code;
        std::string err_msg = std::move(slot.error_msg);
        slot = {};
        handle = {};

        if (err != 0) {
            throw std::runtime_error("flash_kv: " + err_msg);
        }
    }

    bool register_fixed_buffers(const std::vector<std::pair<void *, size_t>> & buffers) {
#if defined(__linux__)
        std::lock_guard<std::mutex> lock(mutex);
        if (active_backend != io_backend::io_uring || ring_fd < 0 || buffers.empty()) {
            return false;
        }
        if (total_ring_inflight > 0) {
            return false;
        }
        if (fixed_bufs_reg) {
            ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs_reg = false;
            fixed_regions.clear();
        }
        std::vector<iovec> iovs;
        iovs.reserve(buffers.size());
        std::vector<fixed_region> regs;
        regs.reserve(buffers.size());
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (!buffers[i].first || buffers[i].second == 0) return false;
            iovs.push_back({ buffers[i].first, buffers[i].second });
            regs.push_back({ reinterpret_cast<uintptr_t>(buffers[i].first), buffers[i].second, int32_t(i) });
        }
        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS,
                iovs.data(), unsigned(iovs.size())) == 0) {
            fixed_bufs_reg = true;
            fixed_regions = std::move(regs);
            return true;
        }
        return false;
#else
        (void) buffers;
        return false;
#endif
    }

    void unregister_fixed_buffers() {
#if defined(__linux__)
        std::lock_guard<std::mutex> lock(mutex);
        if (fixed_bufs_reg && ring_fd >= 0) {
            ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs_reg = false;
            fixed_regions.clear();
        }
#endif
    }

    void sync_data() {
#if defined(_WIN32)
        if (file_handle != INVALID_HANDLE_VALUE) {
            ::FlushFileBuffers(file_handle);
        }
#elif defined(__linux__)
        if (fd >= 0) {
            ::fdatasync(fd);
        }
#else
        if (fd >= 0) {
            ::fsync(fd);
        }
#endif
    }
};

io_link::io_link(const io_link_config & config)
    : impl_(std::make_unique<impl>(config)) {}

io_link::~io_link() = default;

bool io_link::register_fixed_buffers(const std::vector<std::pair<void *, size_t>> & buffers) {
    return impl_->register_fixed_buffers(buffers);
}

void io_link::unregister_fixed_buffers() {
    impl_->unregister_fixed_buffers();
}

io_batch_handle io_link::submit_read(const io_request * requests, size_t count) {
    return impl_->submit(requests, count, false);
}

io_batch_handle io_link::submit_write(const io_request * requests, size_t count) {
    return impl_->submit(requests, count, true);
}

bool io_link::poll(const io_batch_handle & handle) {
    return impl_->poll(handle);
}

bool io_link::wait_any_completion() {
    return impl_->wait_any_completion();
}

void io_link::finish(io_batch_handle & handle) {
    impl_->finish(handle);
}

void io_link::sync_data() {
    impl_->sync_data();
}

io_link_stats io_link::stats() const {
    io_link_stats s;
    s.active_backend   = impl_->active_backend;
    s.direct_io_active = impl_->direct_io_active;
    s.nocow_enabled    = impl_->nocow_enabled;
    s.fixed_file_reg   = impl_->fixed_file_reg;
    s.fixed_bufs_reg   = impl_->fixed_bufs_reg;
    s.sqpoll_active    = impl_->sqpoll_active;
    s.capacity_bytes   = impl_->capacity;
    s.queue_depth      = impl_->cfg.queue_depth;
    s.read_batches     = impl_->stat_read_batches.load(std::memory_order_relaxed);
    s.write_batches    = impl_->stat_write_batches.load(std::memory_order_relaxed);
    s.read_ops         = impl_->stat_read_ops.load(std::memory_order_relaxed);
    s.write_ops        = impl_->stat_write_ops.load(std::memory_order_relaxed);
    s.physical_reads   = impl_->stat_physical_reads.load(std::memory_order_relaxed);
    s.physical_writes  = impl_->stat_physical_writes.load(std::memory_order_relaxed);
    s.coalesced_ops    = impl_->stat_coalesced_ops.load(std::memory_order_relaxed);
    s.read_bytes       = impl_->stat_read_bytes.load(std::memory_order_relaxed);
    s.write_bytes      = impl_->stat_write_bytes.load(std::memory_order_relaxed);
    s.read_ns          = impl_->stat_read_ns.load(std::memory_order_relaxed);
    s.write_ns         = impl_->stat_write_ns.load(std::memory_order_relaxed);
    s.errors           = impl_->stat_errors.load(std::memory_order_relaxed);
    return s;
}

uint64_t io_link::capacity_bytes() const {
    return impl_->capacity;
}

const std::string & io_link::path() const {
    return impl_->cfg.path;
}

} // namespace llama_flash_kv
