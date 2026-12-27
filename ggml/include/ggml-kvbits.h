// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Apache-2.0 KVBits Direct Code-Space Attention (arXiv:2612.40502, "The 2KB Token"):
//   - Compresses all layers' K/V per token into one shared INT4 code vector z[t] of width R
//     (default R = 4096 -> 2048 B packed INT4 + 4 B FP32 scale = 2052 B/token across all layers).
//   - Each layer l attends directly to its cyclic slice S_l = [0..G_slice) U [G_slice + (off_l + k) % (R - G_slice))
//     with online softmax and folded output projection O = z_bar @ W_V (zero K/V materialization).
//   - Generated from Vane (.vane) zero-spill CUDA IR and exported via libggml.

#pragma once

#include "ggml.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_KVBITS_DEFAULT_R       4096
#define GGML_KVBITS_DEFAULT_G_SLICE 256
#define GGML_KVBITS_DEFAULT_B_SLICE 1280
#define GGML_KVBITS_DEFAULT_S_SLICE (GGML_KVBITS_DEFAULT_G_SLICE + GGML_KVBITS_DEFAULT_B_SLICE)

// Pack [T, R] FP32 shared token codes into symmetric signed INT4 ([-7, +7], R/2 bytes/token)
// with one per-token FP32 scale = max(|z_t|) / 7.0f. Returns 0 on success.
GGML_API int ggml_cuda_kvbits_pack_int4(
        const float * z_fp32,
        uint8_t     * z_packed,
        float       * z_scale,
        int32_t       T,
        int32_t       R,
        void        * stream_ptr);

// Direct code-space cyclic-slice online-softmax attention (zero K/V materialization):
//   score_t = attn_scale * (z_scale[t] * z[t, S_l] . q_tilde + c_bias[h] + q_raw . (R_t * mu[h]))
//   out     = (sum_t softmax(score)_t * z_scale[t] * z[t, S_l]) @ w_v
// Returns 0 on success (cudaError_t cast to int on failure, -1 on invalid arguments).
GGML_API int ggml_cuda_kvbits_cyclic_attn(
        const float   * q_tilde,      // [B, Hq, S_slice]
        const float   * q_raw,        // [B, Hq, D_head]
        const float   * mu,           // [Hq, D_head]
        const float   * c_bias,       // [Hq]
        const uint8_t * z_packed,     // [T, R / 2]
        const float   * z_scale,      // [T]
        const float   * w_v,          // [S_slice, D_val]
        const float   * inv_freq,     // [D_head / 2]
        float         * out,          // [B, Hq, D_val]
        int32_t         B,
        int32_t         Hq,
        int32_t         T,
        int32_t         R,
        int32_t         G_slice,
        int32_t         S_slice,
        int32_t         D_head,
        int32_t         D_val,
        int32_t         layer_offset,
        float           attn_scale,
        void          * stream_ptr);

// Host-callable end-to-end device helper (pack + direct attention + optional CUDA event timing).
// Returns 0 on success, 1 if CUDA is unavailable, negative on error.
GGML_API int ggml_cuda_kvbits_run_device_test(
        int           device,
        int32_t       B,
        int32_t       Hq,
        int32_t       T,
        int32_t       R,
        int32_t       G_slice,
        int32_t       S_slice,
        int32_t       D_head,
        int32_t       D_val,
        int32_t       layer_offset,
        float         attn_scale,
        const float * h_q_tilde,
        const float * h_q_raw,
        const float * h_mu,
        const float * h_c_bias,
        const float * h_z_fp32,
        const float * h_w_v,
        const float * h_inv_freq,
        uint8_t     * h_z_packed_out,
        float       * h_z_scale_out,
        float       * h_out,
        double      * out_kernel_us,
        int           benchmark_iters);

// Set active CUDA device / synchronize device for KVBits host runtime integration.
// Returns 0 on success, 1 if CUDA is unavailable, negative on error.
GGML_API int ggml_cuda_kvbits_set_device(int device);
GGML_API int ggml_cuda_kvbits_device_sync(int device);

// Multi-stream concurrent Split-K stress test (verifies race-free, UAF-free stream-ordered scratch
// across concurrent CUDA streams with interleaved T resizes).
// Returns 0 on success, 1 if CUDA is unavailable, negative on error.
GGML_API int ggml_cuda_kvbits_run_multistream_stress_test(
        int      device,
        int32_t  n_streams,
        int32_t  iters_per_stream,
        int32_t  B,
        int32_t  Hq,
        int32_t  R,
        int32_t  G_slice,
        int32_t  S_slice,
        int32_t  D_head,
        int32_t  D_val,
        double * out_max_abs_err);

#ifdef __cplusplus
}
#endif
