#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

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
};

#ifdef __cplusplus
}
#endif
