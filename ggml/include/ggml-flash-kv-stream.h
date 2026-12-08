#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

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

    // Authoritative host KV (CUDA-pinned) and VRAM staging slot pointers.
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
};

#ifdef __cplusplus
}
#endif
