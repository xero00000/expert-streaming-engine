#include "llama-flash-kv-nvme-stream.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#include <process.h>
static unsigned long flash_kv_get_pid() { return (unsigned long) _getpid(); }
#else
#include <unistd.h>
static unsigned long flash_kv_get_pid() { return (unsigned long) getpid(); }
#endif

namespace llama_flash_kv {

namespace {

constexpr uint64_t k_max_chunk_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB per io_request (32-bit length safe)

inline uint64_t align_down_4k(uint64_t value) {
    return value & ~uint64_t(k_block_align - 1);
}

void push_chunked_requests(
        std::vector<io_request> & reqs,
        uint64_t file_off,
        uint8_t * buf_ptr,
        uint64_t total_len) {
    uint64_t done = 0;
    while (done < total_len) {
        const uint32_t chunk = (uint32_t) std::min<uint64_t>(k_max_chunk_bytes, total_len - done);
        reqs.push_back(io_request{ file_off + done, buf_ptr + done, chunk });
        done += chunk;
    }
}

// Build minimal merged 4 KiB-aligned NVMe read requests for one plane (K or V),
// covering both the H2D read window [h2d_off .. h2d_off + h2d_bytes) and any
// unaligned 4 KiB head/tail sectors overlapping [wr_off .. wr_off + wr_bytes)
// so that subsequent D2H writeback produces a 100% intact 4 KiB-aligned write.
void append_plane_reads(
        uint64_t plane_nvme_off,
        uint64_t plane_aligned_limit,
        uint64_t valid_bytes,
        uint8_t * dst_base,
        size_t h2d_off,
        size_t h2d_bytes,
        size_t wr_off,
        size_t wr_bytes,
        std::vector<io_request> & reqs) {
    if (!dst_base || plane_aligned_limit == 0) {
        return;
    }

    struct span {
        uint64_t a;
        uint64_t b;
    };
    span raw[3];
    int n_raw = 0;

    if (h2d_bytes > 0) {
        const uint64_t a = align_down_4k((uint64_t) h2d_off);
        const uint64_t b = std::min(plane_aligned_limit, align_up_4k((uint64_t) h2d_off + (uint64_t) h2d_bytes));
        if (b > a) {
            raw[n_raw++] = { a, b };
        }
    }

    if (wr_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) wr_off);
        const uint64_t w_end   = std::min(plane_aligned_limit, align_up_4k((uint64_t) wr_off + (uint64_t) wr_bytes));
        if ((uint64_t) wr_off > w_start && w_start + k_block_align <= plane_aligned_limit) {
            raw[n_raw++] = { w_start, w_start + k_block_align };
        }
        if ((uint64_t) wr_off + (uint64_t) wr_bytes < w_end && w_end >= k_block_align) {
            const uint64_t tail_a = w_end - k_block_align;
            raw[n_raw++] = { tail_a, w_end };
        }
    }

    if (n_raw == 0) {
        return;
    }

    std::sort(raw, raw + n_raw, [](const span & x, const span & y) {
        return x.a < y.a || (x.a == y.a && x.b < y.b);
    });

    span merged[3];
    int n_merged = 0;
    for (int i = 0; i < n_raw; ++i) {
        if (n_merged > 0 && raw[i].a <= merged[n_merged - 1].b) {
            merged[n_merged - 1].b = std::max(merged[n_merged - 1].b, raw[i].b);
        } else {
            merged[n_merged++] = raw[i];
        }
    }

    for (int i = 0; i < n_merged; ++i) {
        const uint64_t a = merged[i].a;
        const uint64_t b = merged[i].b;
        const uint64_t read_end = std::min(b, valid_bytes);
        if (a < read_end) {
            push_chunked_requests(reqs, plane_nvme_off + a, dst_base + a, read_end - a);
        }
        const uint64_t zero_start = std::max(a, read_end);
        if (zero_start < b) {
            std::memset(dst_base + zero_start, 0, (size_t) (b - zero_start));
        }
    }
}

std::atomic<uint64_t> g_swap_seq{0};

} // namespace

nvme_live_streamer::nvme_live_streamer(const nvme_live_stream_config & config) {
    if (config.swap_dir.empty()) {
        throw std::invalid_argument("nvme_live_streamer: swap_dir must not be empty");
    }
    if (config.layers.empty()) {
        throw std::invalid_argument("nvme_live_streamer: layers must not be empty");
    }

    const uint32_t n_slots = std::max<uint32_t>(1u, config.n_host_slots);

    int32_t max_layer_idx = -1;
    uint64_t cur_off = 0;
    size_t max_k_aligned = 0;
    size_t max_v_aligned = 0;

    layers_.reserve(config.layers.size());
    for (const auto & lay : config.layers) {
        if (lay.layer_idx < 0) {
            throw std::invalid_argument("nvme_live_streamer: negative layer_idx");
        }
        layer_slot ls;
        ls.layer_idx = lay.layer_idx;
        ls.k_bytes   = lay.k_bytes;
        ls.k_aligned = align_up_4k(lay.k_bytes);
        ls.k_nvme_off = cur_off;
        cur_off += ls.k_aligned;

        ls.v_bytes   = lay.v_bytes;
        ls.v_aligned = align_up_4k(lay.v_bytes);
        ls.v_nvme_off = cur_off;
        cur_off += ls.v_aligned;

        max_k_aligned = std::max<size_t>(max_k_aligned, (size_t) ls.k_aligned);
        max_v_aligned = std::max<size_t>(max_v_aligned, (size_t) ls.v_aligned);
        max_layer_idx = std::max(max_layer_idx, lay.layer_idx);
        layers_.push_back(ls);
    }

    if (cur_off == 0) {
        throw std::invalid_argument("nvme_live_streamer: total NVMe layer bytes is 0");
    }

    layer_to_entry_.assign((size_t) max_layer_idx + 1u, -1);
    for (size_t i = 0; i < layers_.size(); ++i) {
        layer_to_entry_[(size_t) layers_[i].layer_idx] = (int32_t) i;
    }

    slot_k_stride_ = max_k_aligned;
    slot_v_stride_ = max_v_aligned;
    swap_bytes_    = cur_off;

    const size_t slot_bytes = slot_k_stride_ + slot_v_stride_;
    slots_.resize(n_slots);
    bool all_pinned = true;
    std::vector<std::pair<void *, size_t>> reg_bufs;
    reg_bufs.reserve(n_slots);
    for (uint32_t s = 0; s < n_slots; ++s) {
        slots_[s].buf = pinned_buffer(slot_bytes, /*prefer_cuda_pinned=*/true);
        if (!slots_[s].buf) {
            throw std::runtime_error("nvme_live_streamer: failed to allocate pinned host staging slot");
        }
        std::memset(slots_[s].buf.data(), 0, slot_bytes);
        all_pinned = all_pinned && slots_[s].buf.is_cuda_pinned();
        reg_bufs.emplace_back(slots_[s].buf.data(), slot_bytes);
        host_ring_bytes_ += slot_bytes;
    }
    cuda_pinned_ = all_pinned;

    std::error_code ec;
    std::filesystem::create_directories(config.swap_dir, ec);
    const uint64_t seq = g_swap_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    std::filesystem::path dir_path(config.swap_dir);
    swap_path_ = (dir_path / ("ese_flash_kv_swap_" + std::to_string(flash_kv_get_pid()) + "_" + std::to_string(seq) + ".bin")).string();

    io_link_config io_cfg;
    io_cfg.path               = swap_path_;
    io_cfg.capacity_bytes     = swap_bytes_;
    io_cfg.queue_depth        = std::max<uint32_t>(4u, config.queue_depth);
    io_cfg.max_coalesce_bytes = config.max_coalesce_bytes;
    io_cfg.use_direct_io      = config.use_direct_io;
    io_cfg.create_or_truncate = true;
    io_cfg.backend            = config.backend;

    io_ = std::make_unique<io_link>(io_cfg);
    // Best-effort fixed buffer registration for zero-GUP Linux io_uring DMA.
    (void) io_->register_fixed_buffers(reg_bufs);

    worker_ = std::thread(&nvme_live_streamer::worker_loop, this);
}

nvme_live_streamer::~nvme_live_streamer() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        shutdown_ = true;
        pass_aborted_ = true;
    }
    cv_worker_.notify_all();
    cv_ready_.notify_all();
    cv_done_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (io_) {
        io_->unregister_fixed_buffers();
        io_.reset();
    }
    if (!swap_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(swap_path_, ec);
    }
}

int32_t nvme_live_streamer::find_layer_entry(int32_t layer_idx) const {
    if (layer_idx < 0 || (size_t) layer_idx >= layer_to_entry_.size()) {
        return -1;
    }
    return layer_to_entry_[(size_t) layer_idx];
}

bool nvme_live_streamer::has_layer(int32_t layer_idx) const {
    return find_layer_entry(layer_idx) >= 0;
}

void nvme_live_streamer::begin_pass(std::vector<nvme_stream_step_plan> steps) {
    wait_pending_io();

    std::lock_guard<std::mutex> lock(mtx_);
    io_error_.clear();
    pass_aborted_ = false;
    pass_steps_.clear();
    pass_steps_.reserve(steps.size());

    const uint32_t n_slots = (uint32_t) slots_.size();
    for (auto & slot : slots_) {
        slot.state      = ring_state::free_slot;
        slot.owner_step = -1;
    }

    for (size_t i = 0; i < steps.size(); ++i) {
        active_step st;
        st.plan            = steps[i];
        st.layer_entry_idx = find_layer_entry(steps[i].layer_idx);
        if (st.layer_entry_idx < 0) {
            throw std::invalid_argument("nvme_live_streamer::begin_pass: layer_idx not registered");
        }
        st.host_slot = (int32_t) (i % n_slots);
        pass_steps_.push_back(st);
    }

    next_prefetch_   = 0;
    remaining_steps_ = pass_steps_.size();
    cv_worker_.notify_one();
}

void nvme_live_streamer::wait_pending_io() {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_done_.wait(lock, [this]() {
        bool any_busy = false;
        for (const auto & s : slots_) {
            if (s.state == ring_state::reading || s.state == ring_state::writing) {
                any_busy = true;
                break;
            }
        }
        return (remaining_steps_ == 0 || pass_aborted_ || !io_error_.empty()) && !any_busy;
    });
    if (!io_error_.empty()) {
        const std::string err = io_error_;
        io_error_.clear();
        throw std::runtime_error("nvme_live_streamer I/O error: " + err);
    }
}

void nvme_live_streamer::abort_pass() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        pass_aborted_ = true;
    }
    cv_worker_.notify_all();
    cv_ready_.notify_all();
    std::unique_lock<std::mutex> lock(mtx_);
    cv_done_.wait(lock, [this]() {
        for (const auto & s : slots_) {
            if (s.state == ring_state::reading || s.state == ring_state::writing) {
                return false;
            }
        }
        return true;
    });
    for (auto & s : slots_) {
        s.state      = ring_state::free_slot;
        s.owner_step = -1;
    }
    pass_steps_.clear();
    next_prefetch_   = 0;
    remaining_steps_ = 0;
    pass_aborted_    = false;
}

bool nvme_live_streamer::prepare_h2d(int32_t step_idx, bool nonblocking, void ** out_host_k, void ** out_host_v) {
    std::unique_lock<std::mutex> lock(mtx_);
    if (step_idx < 0 || (size_t) step_idx >= pass_steps_.size()) {
        throw std::out_of_range("nvme_live_streamer::prepare_h2d: invalid step_idx");
    }
    if (nonblocking) {
        if (!io_error_.empty()) {
            throw std::runtime_error("nvme_live_streamer I/O error: " + io_error_);
        }
        if (!pass_steps_[(size_t) step_idx].ready) {
            return false;
        }
    } else {
        cv_ready_.wait(lock, [this, step_idx]() {
            return pass_steps_[(size_t) step_idx].ready || pass_aborted_ || !io_error_.empty() || shutdown_;
        });
        if (!io_error_.empty()) {
            throw std::runtime_error("nvme_live_streamer I/O error: " + io_error_);
        }
        if (pass_aborted_ || shutdown_) {
            return false;
        }
    }

    const int32_t r = pass_steps_[(size_t) step_idx].host_slot;
    const layer_slot & lay = layers_[(size_t) pass_steps_[(size_t) step_idx].layer_entry_idx];
    uint8_t * base = slots_[(size_t) r].buf.data();
    if (out_host_k) {
        *out_host_k = lay.k_bytes > 0 ? base : nullptr;
    }
    if (out_host_v) {
        *out_host_v = lay.v_bytes > 0 ? (base + slot_k_stride_) : nullptr;
    }
    return true;
}

void nvme_live_streamer::on_d2h_done(int32_t step_idx) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (step_idx >= 0 && (size_t) step_idx < pass_steps_.size()) {
            pass_steps_[(size_t) step_idx].d2h_done = true;
        }
    }
    cv_worker_.notify_one();
}

int nvme_live_streamer::c_prepare_h2d(
        void * user_data,
        int32_t step_idx,
        int nonblocking,
        void ** out_host_k,
        void ** out_host_v) {
    auto * self = static_cast<nvme_live_streamer *>(user_data);
    return self->prepare_h2d(step_idx, nonblocking != 0, out_host_k, out_host_v) ? 1 : 0;
}

void nvme_live_streamer::c_on_d2h_done(void * user_data, int32_t step_idx) {
    auto * self = static_cast<nvme_live_streamer *>(user_data);
    self->on_d2h_done(step_idx);
}

void nvme_live_streamer::execute_read_step(int32_t step_idx, host_ring_slot & slot) {
    const active_step & st = pass_steps_[(size_t) step_idx];
    const layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    uint8_t * k_base = slot.buf.data();
    uint8_t * v_base = slot.buf.data() + slot_k_stride_;

    std::vector<io_request> reqs;
    reqs.reserve(8);

    if (lay.k_bytes > 0) {
        append_plane_reads(
                lay.k_nvme_off, lay.k_aligned, lay.k_valid_bytes, k_base,
                st.plan.h2d_k_off, st.plan.h2d_k_bytes,
                st.plan.write_k_off, st.plan.write_k_bytes,
                reqs);
    }
    if (lay.v_bytes > 0) {
        append_plane_reads(
                lay.v_nvme_off, lay.v_aligned, lay.v_valid_bytes, v_base,
                st.plan.h2d_v_off, st.plan.h2d_v_bytes,
                st.plan.write_v_off, st.plan.write_v_bytes,
                reqs);
    }

    if (!reqs.empty()) {
        io_->read_sync(reqs.data(), reqs.size());
    }
}

void nvme_live_streamer::execute_write_step(int32_t step_idx, host_ring_slot & slot) {
    const active_step & st = pass_steps_[(size_t) step_idx];
    layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    uint8_t * k_base = slot.buf.data();
    uint8_t * v_base = slot.buf.data() + slot_k_stride_;

    std::vector<io_request> reqs;
    reqs.reserve(4);

    uint64_t new_k_valid = lay.k_valid_bytes;
    uint64_t new_v_valid = lay.v_valid_bytes;

    if (lay.k_bytes > 0 && st.plan.write_k_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) st.plan.write_k_off);
        const uint64_t w_end   = std::min(lay.k_aligned, align_up_4k((uint64_t) st.plan.write_k_off + (uint64_t) st.plan.write_k_bytes));
        if (w_end > w_start) {
            push_chunked_requests(reqs, lay.k_nvme_off + w_start, k_base + w_start, w_end - w_start);
            new_k_valid = std::max(new_k_valid, w_end);
        }
    }
    if (lay.v_bytes > 0 && st.plan.write_v_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) st.plan.write_v_off);
        const uint64_t w_end   = std::min(lay.v_aligned, align_up_4k((uint64_t) st.plan.write_v_off + (uint64_t) st.plan.write_v_bytes));
        if (w_end > w_start) {
            push_chunked_requests(reqs, lay.v_nvme_off + w_start, v_base + w_start, w_end - w_start);
            new_v_valid = std::max(new_v_valid, w_end);
        }
    }

    if (!reqs.empty()) {
        io_->write_sync(reqs.data(), reqs.size());
    }
    lay.k_valid_bytes = new_k_valid;
    lay.v_valid_bytes = new_v_valid;
}

void nvme_live_streamer::worker_loop() {
    while (true) {
        int32_t write_step = -1;
        int32_t write_slot = -1;
        int32_t read_step  = -1;
        int32_t read_slot  = -1;

        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_worker_.wait(lock, [this]() {
                if (shutdown_) {
                    return true;
                }
                if (pass_aborted_ || !io_error_.empty()) {
                    return false;
                }
                // Priority 1: completed D2H waiting for NVMe writeback + slot release.
                for (const auto & slot : slots_) {
                    if (slot.state == ring_state::ready_for_gpu && slot.owner_step >= 0 &&
                        pass_steps_[(size_t) slot.owner_step].d2h_done &&
                        !pass_steps_[(size_t) slot.owner_step].written) {
                        return true;
                    }
                }
                // Priority 2: next step's assigned ring slot is free and same layer is not in flight.
                if (next_prefetch_ < pass_steps_.size()) {
                    const int32_t r = pass_steps_[next_prefetch_].host_slot;
                    const int32_t lay_entry = pass_steps_[next_prefetch_].layer_entry_idx;
                    bool same_layer_busy = false;
                    for (const auto & slot : slots_) {
                        if (slot.state != ring_state::free_slot && slot.owner_step >= 0 &&
                            pass_steps_[(size_t) slot.owner_step].layer_entry_idx == lay_entry) {
                            same_layer_busy = true;
                            break;
                        }
                    }
                    if (!same_layer_busy && slots_[(size_t) r].state == ring_state::free_slot) {
                        return true;
                    }
                }
                return false;
            });

            if (shutdown_) {
                return;
            }

            // Pick Priority 1 (writeback) first to free ring slots as early as possible.
            for (size_t r = 0; r < slots_.size(); ++r) {
                auto & slot = slots_[r];
                if (slot.state == ring_state::ready_for_gpu && slot.owner_step >= 0 &&
                    pass_steps_[(size_t) slot.owner_step].d2h_done &&
                    !pass_steps_[(size_t) slot.owner_step].written) {
                    write_step = slot.owner_step;
                    write_slot = (int32_t) r;
                    slot.state = ring_state::writing;
                    break;
                }
            }

            if (write_step < 0 && next_prefetch_ < pass_steps_.size()) {
                const int32_t r = pass_steps_[next_prefetch_].host_slot;
                const int32_t lay_entry = pass_steps_[next_prefetch_].layer_entry_idx;
                bool same_layer_busy = false;
                for (const auto & slot : slots_) {
                    if (slot.state != ring_state::free_slot && slot.owner_step >= 0 &&
                        pass_steps_[(size_t) slot.owner_step].layer_entry_idx == lay_entry) {
                        same_layer_busy = true;
                        break;
                    }
                }
                if (!same_layer_busy && slots_[(size_t) r].state == ring_state::free_slot) {
                    read_step = (int32_t) next_prefetch_++;
                    read_slot = r;
                    slots_[(size_t) r].state      = ring_state::reading;
                    slots_[(size_t) r].owner_step = read_step;
                }
            }
        }

        if (write_step >= 0) {
            std::string err;
            try {
                execute_write_step(write_step, slots_[(size_t) write_slot]);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (!err.empty() && io_error_.empty()) {
                    io_error_ = err;
                }
                pass_steps_[(size_t) write_step].written = true;
                if (remaining_steps_ > 0) {
                    --remaining_steps_;
                }
                slots_[(size_t) write_slot].state      = ring_state::free_slot;
                slots_[(size_t) write_slot].owner_step = -1;
            }
            cv_done_.notify_all();
            cv_ready_.notify_all();
            continue;
        }

        if (read_step >= 0) {
            std::string err;
            try {
                execute_read_step(read_step, slots_[(size_t) read_slot]);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (!err.empty() && io_error_.empty()) {
                    io_error_ = err;
                    slots_[(size_t) read_slot].state      = ring_state::free_slot;
                    slots_[(size_t) read_slot].owner_step = -1;
                } else {
                    slots_[(size_t) read_slot].state = ring_state::ready_for_gpu;
                    pass_steps_[(size_t) read_step].ready = true;
                }
            }
            cv_ready_.notify_all();
            cv_done_.notify_all();
        }
    }
}

void nvme_live_streamer::clear_all() {
    wait_pending_io();
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto & lay : layers_) {
        lay.k_valid_bytes = 0;
        lay.v_valid_bytes = 0;
    }
}

void nvme_live_streamer::read_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, void * dst, size_t nbytes) {
    if (nbytes == 0 || !dst) {
        return;
    }
    wait_pending_io();
    const int32_t entry = find_layer_entry(layer_idx);
    if (entry < 0) {
        throw std::invalid_argument("nvme_live_streamer::read_layer_bytes: invalid layer_idx");
    }
    const layer_slot & lay = layers_[(size_t) entry];
    const uint64_t plane_off   = is_v ? lay.v_nvme_off    : lay.k_nvme_off;
    const uint64_t plane_bytes = is_v ? lay.v_bytes       : lay.k_bytes;
    const uint64_t plane_align = is_v ? lay.v_aligned     : lay.k_aligned;
    const uint64_t valid_bytes = is_v ? lay.v_valid_bytes : lay.k_valid_bytes;
    if ((uint64_t) byte_off + (uint64_t) nbytes > plane_bytes) {
        throw std::out_of_range("nvme_live_streamer::read_layer_bytes: range exceeds layer size");
    }

    uint8_t * scratch = slots_[0].buf.data();
    const size_t scratch_cap = align_down_4k(slots_[0].buf.size());
    uint8_t * out_ptr = static_cast<uint8_t *>(dst);

    size_t done = 0;
    while (done < nbytes) {
        const uint64_t cur_off  = (uint64_t) byte_off + (uint64_t) done;
        const uint64_t a        = align_down_4k(cur_off);
        const size_t   lead     = (size_t) (cur_off - a);
        const size_t   max_take = scratch_cap - lead;
        const size_t   take     = std::min(nbytes - done, max_take);
        const uint64_t b        = std::min(plane_align, align_up_4k(cur_off + take));

        const uint64_t read_end = std::min(b, valid_bytes);
        if (a < read_end) {
            std::vector<io_request> reqs;
            push_chunked_requests(reqs, plane_off + a, scratch, read_end - a);
            io_->read_sync(reqs.data(), reqs.size());
        }
        const uint64_t zero_start = std::max(a, read_end);
        if (zero_start < b) {
            std::memset(scratch + (size_t) (zero_start - a), 0, (size_t) (b - zero_start));
        }

        std::memcpy(out_ptr + done, scratch + lead, take);
        done += take;
    }
}

void nvme_live_streamer::write_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, const void * src, size_t nbytes) {
    if (nbytes == 0 || !src) {
        return;
    }
    wait_pending_io();
    const int32_t entry = find_layer_entry(layer_idx);
    if (entry < 0) {
        throw std::invalid_argument("nvme_live_streamer::write_layer_bytes: invalid layer_idx");
    }
    layer_slot & lay = layers_[(size_t) entry];
    const uint64_t plane_off   = is_v ? lay.v_nvme_off    : lay.k_nvme_off;
    const uint64_t plane_bytes = is_v ? lay.v_bytes       : lay.k_bytes;
    const uint64_t plane_align = is_v ? lay.v_aligned     : lay.k_aligned;
    uint64_t & valid_bytes     = is_v ? lay.v_valid_bytes : lay.k_valid_bytes;
    if ((uint64_t) byte_off + (uint64_t) nbytes > plane_bytes) {
        throw std::out_of_range("nvme_live_streamer::write_layer_bytes: range exceeds layer size");
    }

    uint8_t * scratch = slots_[0].buf.data();
    const size_t scratch_cap = align_down_4k(slots_[0].buf.size());
    const uint8_t * in_ptr = static_cast<const uint8_t *>(src);

    size_t done = 0;
    while (done < nbytes) {
        const uint64_t cur_off  = (uint64_t) byte_off + (uint64_t) done;
        const uint64_t a        = align_down_4k(cur_off);
        const size_t   lead     = (size_t) (cur_off - a);
        const size_t   max_take = scratch_cap - lead;
        const size_t   take     = std::min(nbytes - done, max_take);
        const uint64_t b        = std::min(plane_align, align_up_4k(cur_off + take));

        // Preserve unaligned head / tail bytes inside [a, b).
        std::vector<io_request> rreqs;
        if (lead > 0) {
            if (a < valid_bytes) {
                rreqs.push_back(io_request{ plane_off + a, scratch, (uint32_t) k_block_align });
            } else {
                std::memset(scratch, 0, k_block_align);
            }
        }
        const uint64_t end_off = cur_off + take;
        if (end_off < b) {
            const uint64_t tail_a = b - k_block_align;
            if (tail_a != a || lead == 0) {
                if (tail_a < valid_bytes) {
                    rreqs.push_back(io_request{ plane_off + tail_a, scratch + (size_t) (tail_a - a), (uint32_t) k_block_align });
                } else {
                    std::memset(scratch + (size_t) (tail_a - a), 0, k_block_align);
                }
            }
        }
        if (!rreqs.empty()) {
            io_->read_sync(rreqs.data(), rreqs.size());
        }

        std::memcpy(scratch + lead, in_ptr + done, take);

        std::vector<io_request> wreqs;
        push_chunked_requests(wreqs, plane_off + a, scratch, b - a);
        io_->write_sync(wreqs.data(), wreqs.size());
        valid_bytes = std::max(valid_bytes, b);

        done += take;
    }
}

void nvme_live_streamer::copy_layer_bytes(int32_t layer_idx, bool is_v, size_t src_off, size_t dst_off, size_t nbytes) {
    if (nbytes == 0 || src_off == dst_off) {
        return;
    }
    std::vector<uint8_t> tmp(nbytes);
    read_layer_bytes(layer_idx, is_v, src_off, tmp.data(), nbytes);
    write_layer_bytes(layer_idx, is_v, dst_off, tmp.data(), nbytes);
}

nvme_live_stream_stats nvme_live_streamer::stats() const {
    nvme_live_stream_stats out;
    out.n_nvme_layers   = (uint32_t) layers_.size();
    out.n_host_slots    = (uint32_t) slots_.size();
    out.swap_bytes      = swap_bytes_;
    out.host_ring_bytes = host_ring_bytes_;
    out.cuda_pinned     = cuda_pinned_;
    if (io_) {
        out.io = io_->stats();
    }
    return out;
}

} // namespace llama_flash_kv
