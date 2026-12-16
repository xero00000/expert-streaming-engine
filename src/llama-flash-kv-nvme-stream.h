#pragma once

#include "ggml-flash-kv-stream.h"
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

class sparse_page_index;

struct nvme_layer_layout {
    int32_t  layer_idx = -1;
    uint64_t k_bytes   = 0;
    uint64_t v_bytes   = 0;
};

struct nvme_sparse_layer_config {
    int32_t  layer_idx   = -1;
    size_t   k_row_bytes = 0;
    size_t   v_row_bytes = 0;
    uint32_t n_rows      = 0;
};

struct nvme_live_stream_config {
    std::string swap_dir;
    uint32_t    n_host_slots       = 3; // 2 or 3 CUDA-pinned 4 KiB-aligned host staging slots
    uint32_t    queue_depth        = 64;
    uint32_t    max_coalesce_bytes = 262144;
    bool        use_direct_io      = true;
    bool        use_sqpoll         = false; // Opt-in Linux IORING_SETUP_SQPOLL (also ESE_FLASH_KV_SQPOLL=1)
    bool        split_tier_k_ram   = false; // Keep full K plane pinned in RAM; stream only Top-K V pages from NVMe
    io_backend  backend            = io_backend::auto_select;
    std::vector<nvme_layer_layout> layers;
};

struct nvme_stream_step_plan {
    int32_t  layer_idx           = -1;
    size_t   h2d_k_off           = 0;
    size_t   h2d_k_bytes         = 0;
    size_t   h2d_v_off           = 0;
    size_t   h2d_v_bytes         = 0;
    size_t   write_k_off         = 0;
    size_t   write_k_bytes       = 0;
    size_t   write_v_off         = 0;
    size_t   write_v_bytes       = 0;
    // Optional NVMe Sparse Top-K metadata (used when sparse_page_index is attached).
    bool     use_sparse_decode   = false;
    uint32_t write_row           = 0;
    uint32_t write_n_rows        = 0;
    uint32_t sparse_total_pages  = 0;
    uint32_t sparse_top_k_pages  = 0;
    uint32_t sparse_sink_pages   = 0;
    uint32_t sparse_recent_pages = 0;
};

struct nvme_live_stream_stats {
    uint32_t      n_nvme_layers      = 0;
    uint32_t      n_host_slots       = 0;
    uint64_t      swap_bytes         = 0;
    uint64_t      host_ring_bytes    = 0;
    uint64_t      sparse_cache_bytes = 0;
    uint64_t      sparse_steps          = 0;
    uint64_t      sparse_hits           = 0;
    uint64_t      sparse_misses         = 0;
    uint64_t      split_tier_k_ram_hits = 0;
    bool          cuda_pinned           = false;
    io_link_stats io;
};

// Phase 5A + 5B NVMe: 3-stage NVMe <-> CUDA-pinned Host Ring / Sparse LRU Page Cache <-> VRAM Staging
// live KV streamer.
// Uses a single dedicated NVMe worker owning io_link (true multi-layer concurrent async Linux io_uring
// with O_DIRECT + NOCOW + optional SQPOLL, or portable pread/pwrite fallback) overlapping multi-layer
// prefetches, writebacks, and sparse Top-K page-miss fetches concurrently with CUDA PCIe DMA & compute.
class nvme_live_streamer {
public:
    explicit nvme_live_streamer(const nvme_live_stream_config & config);
    ~nvme_live_streamer();

    nvme_live_streamer(const nvme_live_streamer &) = delete;
    nvme_live_streamer & operator=(const nvme_live_streamer &) = delete;

    // Attach a sparse_page_index to enable NVMe Sparse Top-K page-level decode caching and
    // zero-extra-I/O descriptor indexing during dense prefill writebacks.
    void attach_sparse_index(
            sparse_page_index * sparse,
            uint32_t page_tokens,
            uint32_t top_k_pages,
            const std::vector<nvme_sparse_layer_config> & sparse_layers);

    // Rebuild sparse descriptors for [row_start .. row_start + n_rows) by reading from NVMe.
    void rebuild_sparse_rows(int32_t layer_idx, uint32_t row_start, uint32_t n_rows);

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

    // Phase 5B NVMe Sparse Top-K selector: scores Q against attached sparse_page_index, fetches only
    // LRU-missed pages from NVMe in one coalesced io_uring read, and emits compact H2D spans +
    // SIZE_MAX D2H landing offset sentinel directly into the layer's CUDA-pinned sparse page cache.
    void select_sparse(
            int32_t step_idx,
            const void * q_host,
            size_t q_nbytes,
            void ** out_host_k,
            void ** out_host_v,
            struct ggml_flash_kv_copy_span * out_k_spans,
            int32_t * out_n_k_spans,
            struct ggml_flash_kv_copy_span * out_v_spans,
            int32_t * out_n_v_spans,
            int32_t max_spans);

    // Called from CUDA copy_stream host callback (`cudaLaunchHostFunc`) right after
    // D2H writeback for `step_idx` finishes in host memory. Must never call CUDA APIs.
    void on_d2h_done(int32_t step_idx);

    // C-ABI trampolines compatible with ggml_flash_kv_layer_step callbacks.
    static int  c_prepare_h2d(void * user_data, int32_t step_idx, int nonblocking, void ** out_host_k, void ** out_host_v);
    static void c_on_d2h_done(void * user_data, int32_t step_idx);
    static void c_select_sparse(
            void * user_data,
            int32_t step_idx,
            const void * q_host,
            size_t q_nbytes,
            void ** out_host_k,
            void ** out_host_v,
            struct ggml_flash_kv_copy_span * out_k_spans,
            int32_t * out_n_k_spans,
            struct ggml_flash_kv_copy_span * out_v_spans,
            int32_t * out_n_v_spans,
            int32_t max_spans);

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

    struct sparse_layer_cache {
        int32_t  layer_idx    = -1;
        int32_t  layer_entry  = -1;
        size_t   k_row_bytes  = 0;
        size_t   v_row_bytes  = 0;
        size_t   page_k_bytes = 0;
        size_t   page_v_bytes = 0;
        uint32_t n_rows       = 0;
        uint32_t n_pages      = 0;
        uint32_t cache_pages  = 0;
        bool     split_tier_k_ram = false;

        pinned_buffer k_buf;
        pinned_buffer v_buf;
        std::vector<uint8_t> k_page_valid; // Used when split_tier_k_ram == true (direct-mapped K pages in RAM)

        std::vector<int32_t>  slot_to_page;
        std::vector<int32_t>  page_to_slot;
        std::vector<uint64_t> slot_last_used;
        uint64_t              lru_clock = 0;

        // Per-layer 4 KiB-aligned tail write sector cache for zero-RMW sequential sparse decode writes.
        pinned_buffer tail_k_sec;
        uint64_t      tail_k_off   = 0;
        size_t        tail_k_len   = 0;
        bool          tail_k_valid = false;

        pinned_buffer tail_v_sec;
        uint64_t      tail_v_off   = 0;
        size_t        tail_v_len   = 0;
        bool          tail_v_valid = false;
    };

    enum class ring_state : uint8_t {
        free_slot     = 0,
        reading       = 1,
        ready_for_gpu = 2,
        writing       = 3,
    };

    struct host_ring_slot {
        pinned_buffer   buf;
        ring_state      state           = ring_state::free_slot;
        int32_t         owner_step      = -1;
        io_batch_handle inflight_io;
        uint64_t        pending_k_valid = 0;
        uint64_t        pending_v_valid = 0;
    };

    struct active_step {
        nvme_stream_step_plan plan;
        int32_t               layer_entry_idx    = -1;
        int32_t               sparse_cache_idx   = -1;
        int32_t               host_slot          = 0;
        bool                  ready              = false;
        bool                  d2h_done           = false;
        bool                  written            = false;
        // Sparse NVMe decode writeback state.
        int32_t               sparse_open_slot   = -1;
        bool                  sparse_writing     = false;
        io_batch_handle       sparse_write_io;
        uint64_t              sparse_new_k_valid = 0;
        uint64_t              sparse_new_v_valid = 0;
        std::vector<uint8_t>  sparse_write_k;
        std::vector<uint8_t>  sparse_write_v;
    };

    struct sparse_fetch_state {
        bool                    pending = false;
        bool                    done    = false;
        std::vector<io_request> reqs;
        io_batch_handle         inflight_io;
        std::string             err;
    };

    void worker_loop();
    void submit_read_step(int32_t step_idx, host_ring_slot & slot);
    void submit_write_step(int32_t step_idx, host_ring_slot & slot);
    void submit_sparse_write_step(int32_t step_idx);
    void execute_sparse_fetch_blocking(std::vector<io_request> reqs);
    void invalidate_sparse_layer_cache(int32_t layer_idx);
    void invalidate_sparse_layer_range(int32_t layer_idx, uint32_t row_start, uint32_t n_rows);
    int32_t find_layer_entry(int32_t layer_idx) const;
    int32_t find_sparse_cache_entry(int32_t layer_idx) const;

    std::string                 swap_path_;
    std::unique_ptr<io_link>    io_;
    std::vector<layer_slot>     layers_;
    std::vector<int32_t>        layer_to_entry_;
    std::vector<host_ring_slot> slots_;
    size_t                      slot_k_stride_   = 0;
    size_t                      slot_v_stride_   = 0;
    uint64_t                    swap_bytes_      = 0;
    uint64_t                    host_ring_bytes_ = 0;
    bool                        cuda_pinned_     = false;

    // Optional NVMe Sparse Top-K state.
    sparse_page_index *             sparse_              = nullptr;
    uint32_t                        sparse_page_tokens_  = 16;
    uint32_t                        sparse_top_k_pages_  = 0;
    std::vector<sparse_layer_cache> sparse_caches_;
    std::vector<int32_t>            layer_to_sparse_cache_;
    pinned_buffer                   sparse_miss_bounce_;
    std::vector<uint32_t>           sparse_sel_scratch_;
    std::vector<int32_t>            sparse_slot_scratch_;
    uint64_t                        sparse_cache_bytes_  = 0;
    bool                            split_tier_k_ram_    = false;

    std::atomic<uint64_t> stat_sparse_steps_{0};
    std::atomic<uint64_t> stat_sparse_hits_{0};
    std::atomic<uint64_t> stat_sparse_misses_{0};
    std::atomic<uint64_t> stat_split_tier_k_hits_{0};

    mutable std::mutex      mtx_;
    std::condition_variable cv_worker_;
    std::condition_variable cv_ready_;
    std::condition_variable cv_done_;
    std::condition_variable cv_sparse_fetch_;

    std::vector<active_step> pass_steps_;
    size_t                   next_prefetch_   = 0;
    size_t                   remaining_steps_ = 0;
    bool                     pass_aborted_    = false;
    bool                     shutdown_        = false;
    std::string              io_error_;
    sparse_fetch_state       sparse_fetch_;

    std::thread worker_;
};

} // namespace llama_flash_kv
