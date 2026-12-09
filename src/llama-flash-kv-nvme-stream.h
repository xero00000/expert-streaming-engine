#pragma once

#include "llama-flash-kv-io.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace llama_flash_kv {

struct nvme_layer_layout {
    int32_t  layer_idx = -1;
    uint64_t k_bytes   = 0;
    uint64_t v_bytes   = 0;
};

struct nvme_live_stream_config {
    std::string swap_dir;
    uint32_t    n_host_slots       = 3; // 2 or 3 CUDA-pinned 4 KiB-aligned host staging slots
    uint32_t    queue_depth        = 32;
    uint32_t    max_coalesce_bytes = 262144;
    bool        use_direct_io      = true;
    io_backend  backend            = io_backend::auto_select;
    std::vector<nvme_layer_layout> layers;
};

struct nvme_stream_step_plan {
    int32_t layer_idx     = -1;
    size_t  h2d_k_off     = 0;
    size_t  h2d_k_bytes   = 0;
    size_t  h2d_v_off     = 0;
    size_t  h2d_v_bytes   = 0;
    size_t  write_k_off   = 0;
    size_t  write_k_bytes = 0;
    size_t  write_v_off   = 0;
    size_t  write_v_bytes = 0;
};

struct nvme_live_stream_stats {
    uint32_t      n_nvme_layers   = 0;
    uint32_t      n_host_slots    = 0;
    uint64_t      swap_bytes      = 0;
    uint64_t      host_ring_bytes = 0;
    bool          cuda_pinned     = false;
    io_link_stats io;
};

// Phase 5A: 3-stage NVMe <-> CUDA-pinned Host Ring <-> VRAM Staging live KV streamer.
// Uses a single dedicated NVMe worker owning io_link (Linux io_uring O_DIRECT NOCOW or
// portable pread/pwrite fallback) so NVMe prefetch/writeback overlaps CUDA PCIe DMA
// and GPU compute without deadlocks or sub-4 KiB alignment hazards.
class nvme_live_streamer {
public:
    explicit nvme_live_streamer(const nvme_live_stream_config & config);
    ~nvme_live_streamer();

    nvme_live_streamer(const nvme_live_streamer &) = delete;
    nvme_live_streamer & operator=(const nvme_live_streamer &) = delete;

    // Begin a graph compute pass over the ordered NVMe-backed layer steps.
    // Waits for any trailing writebacks from the previous pass before starting prefetch.
    void begin_pass(std::vector<nvme_stream_step_plan> steps);

    // Wait for all pending D2H writebacks of the current pass to flush to NVMe.
    // Throws std::runtime_error if any background NVMe I/O error occurred.
    void wait_pending_io();

    // Abort an interrupted pass (after CUDA streams have been drained on error).
    void abort_pass();

    // Wait for (or poll if nonblocking) step `step_idx`'s host ring slot to finish NVMe prefetch.
    // Returns true when ready (filling *out_host_k / *out_host_v), false if nonblocking and still reading.
    bool prepare_h2d(int32_t step_idx, bool nonblocking, void ** out_host_k, void ** out_host_v);

    // Called from CUDA copy_stream host callback (`cudaLaunchHostFunc`) right after
    // D2H writeback for `step_idx` finishes in host memory. Must never call CUDA APIs.
    void on_d2h_done(int32_t step_idx);

    // C-ABI trampolines compatible with ggml_flash_kv_layer_step callbacks.
    static int  c_prepare_h2d(void * user_data, int32_t step_idx, int nonblocking, void ** out_host_k, void ** out_host_v);
    static void c_on_d2h_done(void * user_data, int32_t step_idx);

    // Synchronous maintenance helpers (wait_pending_io() is called automatically).
    void clear_all();
    bool has_layer(int32_t layer_idx) const;
    void read_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, void * dst, size_t nbytes);
    void write_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, const void * src, size_t nbytes);
    void copy_layer_bytes(int32_t layer_idx, bool is_v, size_t src_off, size_t dst_off, size_t nbytes);

    nvme_live_stream_stats stats() const;
    const std::string & swap_path() const { return swap_path_; }

private:
    struct layer_slot {
        int32_t  layer_idx     = -1;
        uint64_t k_nvme_off    = 0;
        uint64_t k_bytes       = 0;
        uint64_t k_aligned     = 0;
        uint64_t v_nvme_off    = 0;
        uint64_t v_bytes       = 0;
        uint64_t v_aligned     = 0;
        uint64_t k_valid_bytes = 0;
        uint64_t v_valid_bytes = 0;
    };

    enum class ring_state : uint8_t {
        free_slot     = 0,
        reading       = 1,
        ready_for_gpu = 2,
        writing       = 3,
    };

    struct host_ring_slot {
        pinned_buffer buf;
        ring_state    state      = ring_state::free_slot;
        int32_t       owner_step = -1;
    };

    struct active_step {
        nvme_stream_step_plan plan;
        int32_t               layer_entry_idx = -1;
        int32_t               host_slot       = 0;
        bool                  ready           = false;
        bool                  d2h_done        = false;
        bool                  written         = false;
    };

    void worker_loop();
    void execute_read_step(int32_t step_idx, host_ring_slot & slot);
    void execute_write_step(int32_t step_idx, host_ring_slot & slot);
    int32_t find_layer_entry(int32_t layer_idx) const;

    std::string                 swap_path_;
    std::unique_ptr<io_link>    io_;
    std::vector<layer_slot>     layers_;
    std::vector<int32_t>        layer_to_entry_;
    std::vector<host_ring_slot> slots_;
    size_t                      slot_k_stride_ = 0;
    size_t                      slot_v_stride_ = 0;
    uint64_t                    swap_bytes_    = 0;
    uint64_t                    host_ring_bytes_ = 0;
    bool                        cuda_pinned_   = false;

    mutable std::mutex      mtx_;
    std::condition_variable cv_worker_;
    std::condition_variable cv_ready_;
    std::condition_variable cv_done_;

    std::vector<active_step> pass_steps_;
    size_t                   next_prefetch_   = 0;
    size_t                   remaining_steps_ = 0;
    bool                     pass_aborted_    = false;
    bool                     shutdown_        = false;
    std::string              io_error_;

    std::thread worker_;
};

} // namespace llama_flash_kv
