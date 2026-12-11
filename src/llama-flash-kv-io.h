#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace llama_flash_kv {

constexpr size_t k_block_align = 4096;

inline constexpr uint64_t align_up_4k(uint64_t value) {
    return (value + (k_block_align - 1)) & ~uint64_t(k_block_align - 1);
}

inline constexpr bool is_aligned_4k(uint64_t value) {
    return (value & uint64_t(k_block_align - 1)) == 0;
}

inline bool is_aligned_4k_ptr(const void * ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t(k_block_align - 1)) == 0;
}

enum class io_backend : uint8_t {
    auto_select = 0,
    io_uring    = 1,
    pread_pwrite = 2,
};

const char * io_backend_name(io_backend backend);

// 4 KiB-aligned host buffer backed by CUDA pinned host memory when available
// (allowing zero-copy NVMe O_DIRECT <-> CUDA async PCIe DMA on the same buffer),
// falling back cleanly to 4 KiB-aligned OS host memory on CPU-only builds.
class pinned_buffer {
public:
    pinned_buffer();
    explicit pinned_buffer(size_t size_bytes, bool prefer_cuda_pinned = true);
    ~pinned_buffer();

    pinned_buffer(const pinned_buffer &) = delete;
    pinned_buffer & operator=(const pinned_buffer &) = delete;
    pinned_buffer(pinned_buffer && other) noexcept;
    pinned_buffer & operator=(pinned_buffer && other) noexcept;

    uint8_t * data() { return aligned_ptr_; }
    const uint8_t * data() const { return aligned_ptr_; }
    size_t size() const { return size_bytes_; }
    bool is_cuda_pinned() const { return cuda_pinned_; }
    explicit operator bool() const { return aligned_ptr_ != nullptr && size_bytes_ > 0; }

    void reset();

private:
    struct impl;
    std::unique_ptr<impl> impl_;
    uint8_t * aligned_ptr_ = nullptr;
    size_t size_bytes_ = 0;
    bool cuda_pinned_ = false;
};

struct io_request {
    uint64_t offset = 0;
    void *   buffer = nullptr;
    uint32_t length = 0;
};

struct io_batch_handle {
    uint64_t id = 0;
    uint32_t logical_ops = 0;
    uint32_t physical_ops = 0;
    uint64_t total_bytes = 0;

    bool valid() const { return id != 0; }
};

struct io_link_config {
    std::string path;
    uint64_t    capacity_bytes     = 0;
    uint32_t    queue_depth        = 64;
    uint32_t    max_coalesce_bytes = 1048576; // 1 MiB NVMe coalesce ceiling
    bool        use_direct_io      = true;
    bool        use_sqpoll         = false;   // Optional Linux IORING_SETUP_SQPOLL (graceful fallback)
    uint32_t    sq_thread_idle_ms  = 500;
    bool        create_or_truncate = false;
    io_backend  backend            = io_backend::auto_select;
    uint32_t    fallback_threads   = 4;
};

struct io_link_stats {
    io_backend active_backend   = io_backend::pread_pwrite;
    bool       direct_io_active = false;
    bool       nocow_enabled    = false;
    bool       fixed_file_reg   = false;
    bool       fixed_bufs_reg   = false;
    bool       sqpoll_active    = false;
    uint64_t   capacity_bytes   = 0;
    uint32_t   queue_depth      = 0;

    uint64_t read_batches    = 0;
    uint64_t write_batches   = 0;
    uint64_t read_ops        = 0;
    uint64_t write_ops       = 0;
    uint64_t physical_reads  = 0;
    uint64_t physical_writes = 0;
    uint64_t coalesced_ops   = 0;
    uint64_t read_bytes      = 0;
    uint64_t write_bytes     = 0;
    uint64_t read_ns         = 0;
    uint64_t write_ns        = 0;
    uint64_t errors          = 0;
};

// MFlashKV-inspired 4 KiB-aligned asynchronous NVMe block link.
// Supports true 2-phase non-blocking submit() / poll() / finish() batches over
// raw Linux io_uring (with O_DIRECT + btrfs NOCOW + fixed file/buffer fast path)
// and a portable multi-threaded pread/pwrite fallback.
class io_link {
public:
    explicit io_link(const io_link_config & config);
    ~io_link();

    io_link(const io_link &) = delete;
    io_link & operator=(const io_link &) = delete;

    // Best-effort io_uring fixed buffer registration for zero-get_user_pages I/O.
    // Returns true if kernel accepted registration; false cleanly falls back to
    // standard IORING_OP_READ/WRITE with no error.
    bool register_fixed_buffers(const std::vector<std::pair<void *, size_t>> & buffers);
    void unregister_fixed_buffers();

    // Non-blocking 2-phase submission. All offsets, lengths, and buffer pointers
    // must be 4 KiB aligned and within [0, capacity_bytes].
    io_batch_handle submit_read(const io_request * requests, size_t count);
    io_batch_handle submit_read(const std::vector<io_request> & requests) {
        return submit_read(requests.data(), requests.size());
    }

    io_batch_handle submit_write(const io_request * requests, size_t count);
    io_batch_handle submit_write(const std::vector<io_request> & requests) {
        return submit_write(requests.data(), requests.size());
    }

    // Non-blocking completion check.
    bool poll(const io_batch_handle & handle);

    // Block until at least one physical completion arrives across any in-flight batch
    // (or return immediately if none are in flight). Returns true if completions were observed.
    bool wait_any_completion();

    // Wait for completion, validate exact byte counts, and release batch slot.
    // Throws std::runtime_error on any I/O error.
    void finish(io_batch_handle & handle);

    // Synchronous convenience wrappers.
    void read_sync(const io_request * requests, size_t count) {
        auto h = submit_read(requests, count);
        finish(h);
    }
    void write_sync(const io_request * requests, size_t count) {
        auto h = submit_write(requests, count);
        finish(h);
    }

    // Flush pool file data to persistent storage (used on manifest commit / shutdown).
    void sync_data();

    io_link_stats stats() const;
    uint64_t capacity_bytes() const;
    const std::string & path() const;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace llama_flash_kv
