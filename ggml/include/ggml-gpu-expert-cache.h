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
#define GGML_GPU_EXPERT_MAX_BATCH      64
#define GGML_GPU_EXPERT_MAX_TOPK       512

enum ggml_gpu_expert_policy {
    GGML_GPU_EXPERT_POLICY_LRU  = 0,
    GGML_GPU_EXPERT_POLICY_SLRU = 1,
};

enum ggml_gpu_expert_step_mode {
    GGML_GPU_EXPERT_STEP_DECODE              = 0, // resolve + UVA gather misses + remap_ids (1..16 tokens)
    GGML_GPU_EXPERT_STEP_PREFILL_OBSERVE     = 1, // accumulate prefill routing histogram (CPU MoE fallback)
    GGML_GPU_EXPERT_STEP_PREFILL_SEED        = 2, // accumulate histogram + bulk-seed top experts (CPU MoE fallback)
    GGML_GPU_EXPERT_STEP_PREFILL_STREAM      = 3, // GPU-streamed double-buffered chunked MoE prefill + observe
    GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED = 4, // GPU-streamed chunked MoE prefill + final warm-seed for decode
    GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD  = 5, // pre-attention lookahead router -> async prefetch on copy stream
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
    void *       host_data[GGML_GPU_EXPERT_MAX_COMPONENTS];
    void *       vram_data[GGML_GPU_EXPERT_MAX_COMPONENTS];
    size_t       slice_bytes[GGML_GPU_EXPERT_MAX_COMPONENTS]; // nb[2] per expert
    int32_t *    d_remap_ids;                                 // VRAM [n_expert_used]
    const char * host_file_path[GGML_GPU_EXPERT_MAX_COMPONENTS];   // optional backing GGUF path (O_DIRECT bounce)
    uint64_t     host_file_offset[GGML_GPU_EXPERT_MAX_COMPONENTS]; // byte offset of expert 0 in host_file_path
};

#define GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT   (1u << 0)
#define GGML_GPU_EXPERT_STEP_FLAG_SPEC_VERIFY (1u << 1)

// One execution step armed per graph pass on the layer's CUDA backend.
// Triggered right before `first_moe_node` on compute_stream (100% CUDA Graph capturable).
struct ggml_gpu_expert_step {
    struct ggml_cuda_gpu_expert_cache * cache;
    int32_t                             layer_idx;
    int32_t                             device;
    uint32_t                            n_expert_used;
    uint32_t                            n_tokens;             // 1..64 for DECODE, arbitrary ubatch for PREFILL_*
    uint32_t                            ids_row_stride_elems; // ids_tensor->nb[1] / sizeof(int32_t); 0 => contiguous
    uint32_t                            mode;                 // enum ggml_gpu_expert_step_mode
    const struct ggml_tensor *          first_moe_node;
    const struct ggml_tensor *          second_moe_node;  // down-proj MUL_MAT_ID node (for PREFILL_STREAM*)
    const struct ggml_tensor *          ids_tensor;
    struct ggml_tensor *                remap_ids_tensor;
    const struct ggml_tensor *          route_ready_node; // non-noop producer of ids_tensor (overlap fork or prefill observe/seed)
    const struct ggml_tensor *          weights_tensor;   // optional [1, k, n_tok] F32 routing weights (DSV41 PREFILL_STREAM)
    uint32_t                            flags;            // GGML_GPU_EXPERT_STEP_FLAG_*
};

struct ggml_gpu_expert_stats {
    uint64_t steps;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t miss_bytes;
    uint64_t seeded_experts;
    uint64_t prefetch_issued;
    uint64_t prefetch_hits;
    uint64_t prefetch_bytes;
    uint64_t prefill_chunks;
    uint64_t prefill_stream_bytes;
    uint64_t prefill_resident_saved_bytes;
    uint64_t pinned_host_bytes;
    uint64_t vram_meta_bytes;
    uint64_t p2p_hits;
    uint64_t p2p_bytes;
    uint64_t direct_io_reads;
    uint64_t direct_io_bytes;
    uint64_t l2_ram_hits;
    uint64_t l2_ram_hit_bytes;
    uint64_t l2_ram_misses;
    uint64_t l2_ram_capacity_bytes;
    uint32_t l2_ram_slots_total;
    uint32_t n_layers;
    uint32_t policy;
    uint64_t l2_victim_writes;
    uint64_t l2_victim_bytes;
    uint64_t l2_cross_prefetches;
    uint64_t l2_cross_prefetch_hits;
    uint64_t hybrid_cpu_experts;
    uint64_t hybrid_cpu_routes;
    uint64_t hybrid_cpu_bytes_saved;
};

// Optional Cross-GPU P2P overflow pool binding for a cached MoE layer.
// When `peer_device` is P2P-accessible from the layer's owning GPU (NVLink or
// PCIe P2P, or equal to the owning GPU for hierarchical/unit-test verification),
// misses for experts mapped in `h_peer_expert_to_slot` [n_expert] (slot >= 0)
// are gathered directly from `peer_vram_data[c]` inside CUDA Graphs with zero sync.
struct ggml_gpu_expert_peer_desc {
    int32_t         layer_idx;
    int32_t         peer_device;
    uint32_t        n_peer_slots;
    uint32_t        n_components;
    void *          peer_vram_data[GGML_GPU_EXPERT_MAX_COMPONENTS];
    const int32_t * h_peer_expert_to_slot; // [n_expert], -1 = not resident on peer
};

#ifdef GGML_USE_CUDA
GGML_API GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs);

// Extended constructor supporting an explicit Bounded Pinned RAM L2 budget (bytes):
//   - l2_ram_budget_bytes <  0 : auto (full UVA pinning when model fits host RAM;
//                                      auto bounded pinned L2 + io_uring O_DIRECT when over-RAM)
//   - l2_ram_budget_bytes == 0 : disable L2 RAM tier (pure UVA or bounce-only)
//   - l2_ram_budget_bytes >  0 : enforce bounded pinned L2 RAM tier capped to this many bytes
//                                (activating io_uring O_DIRECT backing on Linux for low-RAM PCs)
GGML_API GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create_v2(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs,
        int64_t l2_ram_budget_bytes);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_destroy(
        struct ggml_cuda_gpu_expert_cache * cache);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_reset(
        struct ggml_cuda_gpu_expert_cache * cache);

// Toggle zero-copy read-only L1-VRAM speculative draft mode (CacheSpec-MoE).
// When enabled, decode steps only run experts already resident in L1 VRAM
// (misses remap to -1 with 0 PCIe/NVMe gather, 0 eviction, 0 lookahead, and
// 0 cache-stats mutation) inside unbroken CUDA Graphs with zero re-capture.
GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_set_vram_draft(
        struct ggml_cuda_gpu_expert_cache * cache,
        bool enabled);

// Live resize a single layer's VRAM slot count (growing after prefill VRAM reclamation or
// shrinking back before a multi-turn prefill). D2D-copies min(old_slots, new_slots) warm
// resident expert weight slices from the layer's old VRAM slab into `new_desc->vram_data`
// and updates device metadata in-place without unpinning host weights or losing stats.
GGML_API GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_resize_layer(
        struct ggml_cuda_gpu_expert_cache * cache,
        const struct ggml_gpu_expert_layer_desc * new_desc);

GGML_API GGML_CALL void ggml_backend_cuda_gpu_expert_cache_get_stats(
        const struct ggml_cuda_gpu_expert_cache * cache,
        struct ggml_gpu_expert_stats * out_stats);

GGML_API GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_get_layer_pressure(
        const struct ggml_cuda_gpu_expert_cache * cache,
        int layer_idx,
        uint64_t * out_misses,
        uint64_t * out_tail_weight);

// Returns true when `dst_device` can directly access `src_device` VRAM via P2P
// (enabling CUDA peer access if needed). Always returns true when dst_device == src_device.
GGML_API GGML_CALL bool ggml_backend_cuda_gpu_expert_can_peer(
        int dst_device,
        int src_device);

// Attach, replace, or clear (when n_peer_slots == 0) a Cross-GPU P2P overflow expert pool
// for a cached MoE layer.
GGML_API GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_set_peer_pool(
        struct ggml_cuda_gpu_expert_cache * cache,
        const struct ggml_gpu_expert_peer_desc * peer_desc);

GGML_API GGML_CALL void ggml_backend_cuda_set_gpu_expert_plan(
        ggml_backend_t backend,
        const struct ggml_gpu_expert_step * steps,
        int n_steps);

// Returns true when `device` supports GPU-streamed double-buffered chunked MoE prefill
// using indexed Tensor Core MMQ for the given weight types and token batch size.
GGML_API GGML_CALL bool ggml_backend_cuda_gpu_expert_prefill_supported(
        int device,
        enum ggml_type type_up_or_ug,
        enum ggml_type type_gate_or_none,
        enum ggml_type type_down,
        int64_t n_tokens);

// Returns true when `device` supports native zero-scratch quantized-KV FlashAttention
// prefill/decode (in-kernel cp.async Q4_0/Q8_0 expansion without full-context K_f16/V_f16).
GGML_API GGML_CALL bool ggml_backend_cuda_has_native_qkv_fattn(
        int device,
        int head_dim_k,
        int head_dim_v,
        enum ggml_type type_k,
        enum ggml_type type_v);
#endif

#ifdef __cplusplus
}
#endif
