#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cuda_flash_kv_sparse_cache;

// Phase 6: Per-layer descriptor for GPU-resident sparse KV page cache.
struct ggml_cuda_flash_kv_sparse_layer_desc {
    int32_t  layer_idx;
    int32_t  device;
    uint32_t page_tokens;
    uint32_t top_k_pages;      // physical resident VRAM page slot count C (pool capacity)
    uint32_t select_k_pages;   // per-token must-have working set (<= top_k_pages; 0 => top_k_pages)
    uint32_t n_pages;          // total logical pages ceil(n_rows / page_tokens)
    uint32_t n_rows;
    uint32_t n_head_q;
    uint32_t n_head_kv;
    uint32_t head_dim_k;       // logical head dim for Q/K scoring
    uint32_t head_dim_k_alloc; // allocated K head dim in cache
    size_t   k_row_bytes;      // bytes per token row in host_k & vram_k
    size_t   v_row_bytes;      // bytes per token row in host_v & vram_v
    void *   host_k;           // authoritative pinned host K base
    void *   host_v;           // authoritative pinned host V base
    void *   vram_k;           // compact per-layer VRAM sparse K cache [C * page_tokens rows]
    void *   vram_v;           // compact per-layer VRAM sparse V cache [C * page_tokens rows]
    uint8_t  mgf_mode;         // Phase 6D: 0 = Quest min/max, 1 = Gaussian MGF variance-aware scoring
};

struct ggml_cuda_flash_kv_sparse_stats {
    uint64_t steps;
    uint64_t pages_possible;
    uint64_t pages_selected;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t descriptor_vram_bytes;
    uint64_t cache_vram_bytes;
    uint64_t p2p_hits;
    uint64_t p2p_bytes;
    uint64_t p2p_vram_bytes;
};

// One byte span to copy from host KV -> VRAM staging during sparse Top-K streaming (Phase 5B).
struct ggml_flash_kv_copy_span {
    size_t dst_off;
    size_t src_off;
    size_t nbytes;
};

// Optional Phase 5A host callback invoked before H2D for a streamed layer step.
// - If nonblocking != 0: returns 1 if host buffers are ready, 0 if NVMe prefetch is still pending.
// - If nonblocking == 0: waits until host buffers are ready, writes *out_host_k / *out_host_v, returns 1.
typedef int (*ggml_flash_kv_prepare_h2d_fn)(
        void * user_data,
        int32_t step_idx,
        int nonblocking,
        void ** out_host_k,
        void ** out_host_v);

// Optional Phase 5A/5B host callback invoked from CUDA copy_stream (via cudaLaunchHostFunc)
// strictly after D2H writeback for a step has completed in host memory.
// Implementations MUST NOT call any CUDA APIs.
typedef void (*ggml_flash_kv_on_d2h_done_fn)(
        void * user_data,
        int32_t step_idx);

// Optional Phase 5B sparse Top-K selection callback invoked on the host thread right after
// `sparse_q_node` completes on compute_stream and its output is copied to `q_host`.
// Populates coalesced K and V copy spans (up to `max_spans` each) and optionally updates
// `*out_host_k` / `*out_host_v` (for combined NVMe + sparse streaming).
typedef void (*ggml_flash_kv_select_sparse_fn)(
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

// One streamed attention layer step executed on a single CUDA device.
// The CUDA backend overlaps copy_stream (H2D lookahead + delta D2H) with
// compute_stream (k_cpy, v_cpy, flash_attn) using 1- or 2-slot VRAM staging.
struct ggml_flash_kv_layer_step {
    int32_t layer_idx;
    int32_t device;
    int32_t slot; // 0 or 1 (ping-pong VRAM staging slot on this device)

    // Exact node pointers in the current graph for synchronization points.
    const struct ggml_tensor * k_cpy_node;
    const struct ggml_tensor * v_cpy_node;
    const struct ggml_tensor * last_node; // FA / KQV node consuming stage[slot]

    // Authoritative host KV (CUDA-pinned or NVMe host ring slot) and VRAM staging slot pointers.
    void * host_k;
    void * stage_k;
    void * host_v;
    void * stage_v;

    // Prior KV slice [h2d_*_off .. h2d_*_off + h2d_*_bytes) to upload host -> stage
    // before compute. For full attention, h2d_*_off == 0; for sliding-window attention
    // (SWA), h2d_*_off skips older masked-out rows (zeroed in VRAM on copy_stream).
    size_t h2d_k_off;
    size_t h2d_k_bytes;
    size_t h2d_v_off;
    size_t h2d_v_bytes;

    // Tail bytes [h2d_*_off + h2d_*_bytes .. clear_*_end) to zero in stage VRAM on
    // copy_stream so mixed head-dim / quant layers never expose stale FA padding rows.
    size_t clear_k_end;
    size_t clear_v_end;

    // Newly written KV slice [write_*_off .. write_*_off + write_*_bytes)
    // copied back stage -> host asynchronously right after last_node.
    size_t write_k_off;
    size_t write_k_bytes;
    size_t write_v_off;
    size_t write_v_bytes;

    // Optional Phase 5A / 5B callbacks (all NULL for Phase 4 dense pinned-RAM streaming).
    void *                          io_user_data;
    int32_t                         io_step_idx;
    ggml_flash_kv_prepare_h2d_fn    prepare_h2d;
    ggml_flash_kv_on_d2h_done_fn    on_d2h_done;

    // Optional Phase 5B sparse Top-K page streaming fields (NULL / 0 when dense).
    const struct ggml_tensor *      sparse_q_node;
    size_t                          sparse_stage_k_off;
    size_t                          sparse_stage_v_off;
    size_t                          sparse_compact_k_end;
    size_t                          sparse_compact_v_end;
    ggml_flash_kv_select_sparse_fn  select_sparse;

    // Optional Phase 6 GPU-resident sparse page cache fields (NULL / 0 when unused).
    // - When gpu_sparse_cache != NULL && gpu_sparse_n_tokens == 1 && gpu_sparse_top_k_pages > 0:
    //   100% GPU-side resident VRAM page cache (UVA miss gather + GPU Quest scoring + CUDA Graph safe).
    // - When gpu_sparse_cache != NULL && gpu_sparse_n_tokens > 1:
    //   Dense prefill step that updates GPU-resident K min/max descriptors directly on compute_stream.
    struct ggml_cuda_flash_kv_sparse_cache * gpu_sparse_cache;
    int32_t                                  gpu_sparse_layer_idx;
    uint32_t                                 gpu_sparse_write_row;
    uint32_t                                 gpu_sparse_n_tokens;
    uint32_t                                 gpu_sparse_total_pages;
    uint32_t                                 gpu_sparse_top_k_pages;
    uint32_t                                 gpu_sparse_select_k_pages;
    uint32_t                                 gpu_sparse_sink_pages;
    uint32_t                                 gpu_sparse_recent_pages;
    uint32_t                                 gpu_sparse_compact_store;
    uint32_t                                 gpu_sparse_decode_active;
};

#ifdef __cplusplus
}
#endif
