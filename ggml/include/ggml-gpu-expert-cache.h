// SPDX-License-Identifier: MIT
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_GPU_EXPERT_MAX_COMPONENTS 3
#define GGML_GPU_EXPERT_MAX_EXPERTS    1024
#define GGML_GPU_EXPERT_MAX_TOPK       64

enum ggml_gpu_expert_policy {
    GGML_GPU_EXPERT_POLICY_LRU  = 0,
    GGML_GPU_EXPERT_POLICY_SLRU = 1,
};

struct ggml_cuda_gpu_expert_cache;

// Per-layer descriptor for GPU-resident zero-sync MoE expert caching.
// Each MoE layer owns a compact VRAM slice tensor per weight component
// (shape [ne0, ne1, n_slots]) plus a persistent VRAM remap_ids tensor
// (shape [n_expert_used, 1], I32). Host expert tensors are UVA-pinned once
// at creation time so cache misses are gathered directly inside CUDA Graphs
// with zero GPU->CPU route readbacks and zero per-miss host cudaMemcpy calls.
struct ggml_gpu_expert_layer_desc {
    int32_t   layer_idx;
    int32_t   device;
    uint32_t  n_expert;
    uint32_t  n_expert_used;
    uint32_t  n_slots;
    uint32_t  n_components; // 2 (up_gate, down) or 3 (up, gate, down)
    void *    host_data[GGML_GPU_EXPERT_MAX_COMPONENTS];
    void *    vram_data[GGML_GPU_EXPERT_MAX_COMPONENTS];
    size_t    slice_bytes[GGML_GPU_EXPERT_MAX_COMPONENTS]; // nb[2] per expert
    int32_t * d_remap_ids;                                 // VRAM [n_expert_used]
};

// One execution step armed per graph pass on the layer's CUDA backend.
// Triggered right before `first_moe_node` on compute_stream (100% CUDA Graph capturable).
struct ggml_gpu_expert_step {
    struct ggml_cuda_gpu_expert_cache * cache;
    int32_t                             layer_idx;
    int32_t                             device;
    uint32_t                            n_expert_used;
    const struct ggml_tensor *          first_moe_node;
    const struct ggml_tensor *          ids_tensor;
    struct ggml_tensor *                remap_ids_tensor;
    const struct ggml_tensor *          route_ready_node; // optional: fork UVA gather right after this node to overlap Dense/Shared FFN
};

struct ggml_gpu_expert_stats {
    uint64_t steps;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t miss_bytes;
    uint64_t pinned_host_bytes;
    uint64_t vram_meta_bytes;
    uint32_t n_layers;
    uint32_t policy;
};

#ifdef GGML_USE_CUDA
GGML_API GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_destroy(
        struct ggml_cuda_gpu_expert_cache * cache);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_reset(
        struct ggml_cuda_gpu_expert_cache * cache);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_get_stats(
        const struct ggml_cuda_gpu_expert_cache * cache,
        struct ggml_gpu_expert_stats * out_stats);

GGML_API GGML_CALL void ggml_backend_cuda_set_gpu_expert_plan(
        ggml_backend_t backend,
        const struct ggml_gpu_expert_step * steps,
        int n_steps);
#endif

#ifdef __cplusplus
}
#endif
