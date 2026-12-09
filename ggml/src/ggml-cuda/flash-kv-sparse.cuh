// SPDX-License-Identifier: MIT
#pragma once

#include "common.cuh"
#include "ggml-cuda.h"
#include "ggml-flash-kv-stream.h"

// Internal CUDA-backend hooks invoked by ggml-cuda.cu for Phase 6 GPU-resident sparse KV page cache.

// Upload per-step dynamic pass arguments for all GPU-resident sparse decode steps on `device`
// onto `stream` right before graph evaluation / cudaGraphLaunch.
void ggml_cuda_flash_kv_sparse_upload_pass_args(
        int device,
        const ggml_flash_kv_layer_step * steps,
        size_t n_steps,
        cudaStream_t stream);

// Prefill hook (n_tokens > 1): update GPU-resident K min/max descriptors directly from post-RoPE
// FP32 k_cur (or FP16 stage_k fallback) on `stream` and mark VRAM page cache cold.
void ggml_cuda_flash_kv_sparse_update_desc_prefill(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream);

// Final prefill hook (n_outputs > 0, tpages > pool_k): warm-seed the per-layer VRAM sparse
// page cache directly from stage_k/stage_v via VRAM->VRAM D2D copy (~35 us/layer at HBM
// speed instead of 100+ ms cold PCIe load on decode token 0).
void ggml_cuda_flash_kv_sparse_prefill_seed(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream);

// Decode pre-FA hook (n_tokens == 1, CUDA Graph capturable!):
//   1) 1-row UVA writeback to authoritative host KV + GPU descriptor update
//   2) Warp-parallel variance-damped Quest scoring + per-head Top-R extraction
//   3) Sharpness-ordered round-robin union + O(1) VRAM page-table hit/miss resolution
//   4) 128-bit vectorized UVA direct gather of ONLY cache-miss pages
void ggml_cuda_flash_kv_sparse_decode_prepare(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream);

// Decode post-FA hook (n_tokens == 1, CUDA Graph capturable!):
//   On page boundary (write_row % page_tokens == page_tokens - 1), D2D-copies completed
//   open page slot into the recent ring slot and updates page_to_slot / slot_to_page.
void ggml_cuda_flash_kv_sparse_decode_post_fa(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream);
