#pragma once

#include "ggml.h"
#include "ggml-flash-kv-stream.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace llama_flash_kv {

struct sparse_layer_config {
    int32_t   layer_idx      = -1;
    ggml_type k_type         = GGML_TYPE_F16;
    uint32_t  n_head_q       = 0;
    uint32_t  n_head_kv      = 0;
    uint32_t  head_dim_k     = 0; // logical Q/K head dim
    uint32_t  head_dim_k_alloc = 0; // stored K cache head dim (>= head_dim_k)
    size_t    k_row_bytes    = 0; // bytes per token across all KV heads
    size_t    v_row_bytes    = 0; // bytes per token across all KV heads
    uint32_t  n_rows         = 0; // total KV cache rows for this layer
};

struct sparse_step_plan {
    int32_t  layer_idx      = -1;
    void *   host_k         = nullptr;
    void *   host_v         = nullptr;
    uint32_t write_row      = 0; // authoritative row index where new tokens were written
    uint32_t write_n_rows   = 0; // number of newly written tokens (prefill or 1 for decode)
    bool     use_sparse     = false;
    uint32_t total_pages    = 0; // (write_row / page_tokens) + 1
    uint32_t top_k_pages    = 0; // total pages selected (sink + top-K middle + recent)
    uint32_t sink_pages     = 0;
    uint32_t recent_pages   = 0;
};

struct sparse_stats {
    uint64_t sparse_steps         = 0;
    uint64_t total_pages_possible = 0;
    uint64_t total_pages_selected = 0;
    uint64_t total_spans_emitted  = 0;
    uint64_t score_us             = 0;
    uint64_t update_us            = 0;
    uint64_t descriptor_bytes     = 0;
};

// Phase 5B: Opt-in Quest-style per-page K min/max descriptor index and Top-K page
// selector for live streamed full-attention layers.
// - During prefill & decode: updates per-page FP16 channel-wise K min/max bounds
//   incrementally in host RAM strictly after CUDA D2H writeback completes.
// - During decode (n_tokens == 1, total_pages > top_k_pages): scores post-RoPE Q
//   against page min/max bounds (exact upper bound on max_{t in page} <q, k_t>),
//   keeps sink + top-K middle + recent pages, and emits coalesced H2D copy spans.
class sparse_page_index {
public:
    sparse_page_index(
            uint32_t page_tokens,
            uint32_t default_top_k_pages,
            const std::vector<sparse_layer_config> & layers);
    ~sparse_page_index();

    sparse_page_index(const sparse_page_index &) = delete;
    sparse_page_index & operator=(const sparse_page_index &) = delete;

    uint32_t page_tokens() const { return page_tokens_; }
    uint32_t default_top_k_pages() const { return default_top_k_pages_; }
    bool     has_layer(int32_t layer_idx) const;

    // Begin a graph pass. Waits for any trailing D2H descriptor updates from the previous pass.
    void begin_pass(std::vector<sparse_step_plan> steps);

    // Wait for all pending D2H descriptor updates of the current pass to complete.
    void wait_pending_updates();

    // Abort/reset pending update count after an aborted graph compute (after CUDA sync).
    void abort_pass();

    // Clear all page descriptors (called on llama_kv_cache_clear).
    void clear_all();

    // Synchronously rebuild descriptors for [row_start .. row_start + n_rows) (e.g. after Phase 3 restore or defrag).
    void rebuild_rows(int32_t layer_idx, const void * host_k, uint32_t row_start, uint32_t n_rows);

    // Mark page descriptors [first_page .. last_page] invalid before an incremental external rebuild.
    void invalidate_pages(int32_t layer_idx, uint32_t first_page, uint32_t last_page);

    // Update descriptors incrementally from an external buffer whose byte 0 corresponds to `base_row_offset`
    // (used by NVMe live streaming during dense prefill writeback with base_row_offset=0, and during
    // sparse NVMe decode writeback with base_row_offset=write_row).
    void update_rows_external(
            int32_t layer_idx,
            const void * k_ptr,
            uint32_t row_start,
            uint32_t n_rows,
            uint32_t base_row_offset = 0);

    // Run Quest + Round-Robin Per-Head Top-R page selection for a single layer and return
    // the sorted list of selected logical page indices [0 .. total_pages).
    void select_pages_for_query(
            int32_t layer_idx,
            const void * q_host,
            size_t q_nbytes,
            uint32_t total_pages,
            uint32_t top_k_pages,
            uint32_t sink_pages,
            uint32_t recent_pages,
            std::vector<uint32_t> & out_selected_pages);

    void record_spans_emitted(uint64_t n_spans) {
        stat_spans_emitted_.fetch_add(n_spans, std::memory_order_relaxed);
    }

    // Read-only view of CPU-side descriptors for uploading to Phase 6 GPU-resident cache after rebuild.
    bool get_layer_descriptors(
            int32_t layer_idx,
            const ggml_fp16_t ** out_k_min,
            const ggml_fp16_t ** out_k_max,
            const uint8_t ** out_page_valid,
            uint32_t * out_n_pages) const;

    // C-ABI callbacks for ggml_flash_kv_layer_step.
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

    // Helper computing sink/recent/budget split deterministically (shared by graph builder & selector).
    static void compute_page_partition(
            uint32_t top_k_pages,
            uint32_t & out_sink_pages,
            uint32_t & out_recent_pages);

    sparse_stats stats() const;

private:
    struct layer_index {
        sparse_layer_config        cfg;
        uint32_t                   n_pages = 0;
        size_t                     page_elems = 0; // n_head_kv * head_dim_k
        size_t                     k_head_bytes = 0;
        std::vector<ggml_fp16_t>   k_min; // [n_pages * page_elems]
        std::vector<ggml_fp16_t>   k_max; // [n_pages * page_elems]
        std::vector<uint8_t>       page_valid; // [n_pages]
    };

    int32_t find_entry(int32_t layer_idx) const;
    void    update_layer_rows(
            layer_index & li,
            const void * host_k,
            uint32_t row_start,
            uint32_t n_rows,
            uint32_t base_row_offset = 0);
    void    on_d2h_done(int32_t step_idx);
    void    select_sparse(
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

    uint32_t                 page_tokens_         = 32;
    uint32_t                 default_top_k_pages_ = 64;
    std::vector<layer_index> layers_;
    std::vector<int32_t>     layer_to_entry_;
    uint64_t                 descriptor_bytes_    = 0;

    mutable std::mutex      mtx_;
    std::condition_variable cv_done_;
    std::vector<sparse_step_plan> pass_steps_;
    int32_t                 pending_updates_ = 0;

    // Reusable scratch buffers (accessed only on single main host thread inside select_sparse).
    std::vector<float>    scratch_q_pos_;
    std::vector<float>    scratch_q_neg_;
    std::vector<float>    scratch_kmin_;
    std::vector<float>    scratch_kmax_;
    std::vector<std::pair<float, uint32_t>> scratch_scores_;
    std::vector<uint32_t> scratch_head_top_;
    std::vector<uint32_t> scratch_head_order_;
    std::vector<uint8_t>  scratch_chosen_;
    std::vector<uint32_t> scratch_selected_;

    // Reusable scratch for on_d2h_done (runs serially on CUDA host callback thread).
    std::vector<float>    scratch_dequant_;

    // Lightweight persistent worker pool for parallel AVX2 Quest scoring & per-head top-R selection
    // (spun up lazily only when select_pages_for_query runs on large contexts n_mid >= 256).
    struct score_pool;
    score_pool * pool_ = nullptr;
    void ensure_score_pool();
    void parallel_for(uint32_t n_items, const std::function<void(uint32_t, uint32_t)> & fn);

    std::atomic<uint64_t> stat_sparse_steps_{0};
    std::atomic<uint64_t> stat_pages_possible_{0};
    std::atomic<uint64_t> stat_pages_selected_{0};
    std::atomic<uint64_t> stat_spans_emitted_{0};
    std::atomic<uint64_t> stat_score_us_{0};
    std::atomic<uint64_t> stat_update_us_{0};
};

} // namespace llama_flash_kv
