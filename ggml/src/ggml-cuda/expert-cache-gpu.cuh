// SPDX-License-Identifier: MIT
#pragma once

#include "common.cuh"
#include "ggml-gpu-expert-cache.h"

// Returns true iff the GPU expert cache executes purely on GPU without host sync
// (UVA zero-copy mode) and is therefore safe to capture inside CUDA Graphs.
// Over-RAM bounce-buffer mode returns false so CUDA Graphs are cleanly bypassed.
bool ggml_cuda_gpu_expert_cache_is_graph_safe(
        const struct ggml_cuda_gpu_expert_cache * cache);

// Per-step graph-safety check (100%-resident preloaded layers are always CUDA Graph safe).
bool ggml_cuda_gpu_expert_step_is_graph_safe(
        const ggml_gpu_expert_step & step);

// Execute GPU-resident expert cache lookup, LRU/SLRU eviction, ID remapping,
// and vectorized 128-bit UVA miss gather (or pinned bounce-buffer H2D gather
// in over-RAM mode) on compute_stream right before the layer's first MoE matmul node.
void ggml_cuda_gpu_expert_prepare(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream);

// Asynchronous decode resolve + overlapped UVA miss gather (100% CUDA Graph capturable):
// Runs 1-warp `gpu_expert_resolve_kernel` on `compute_stream` immediately after `route_ready_node`
// finishes (consuming `step.ids_tensor` before ggml_gallocr can reuse its buffer), then forks
// ONLY the vectorized UVA miss gather onto `aux_stream` so misses overlap with weights/Shared/Dense FFN.
// When `two_pass == true`, emits Pass-1 hit-only remap IDs (-1 for misses) into `d_remap_ids` and
// Pass-2 miss-only remap IDs (-2 for hits, preserving Pass-1 outputs) into `st.d_remap_misses`,
// enabling Pass-1 L1-hit MoE compute to overlap directly with miss PCIe/NVMe streaming!
void ggml_cuda_gpu_expert_prepare_decode_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event,
        bool         two_pass = false,
        cudaEvent_t  ug_done_event = nullptr);

// ESE v2.3.0 R1: Returns true iff `step` supports matrix-granularity (GATE+UP -> DOWN)
// pipelined 3-tier bounce streaming (Stage 0 signals `ug_done_event` so Pass-2 Up+Gate+SwiGLU
// overlaps directly with Stage 1 Down NVMe read + H2D DMA).
bool ggml_cuda_gpu_expert_is_matrix_pipelined(
        const ggml_gpu_expert_step & step);

// Waits for Stage 0 (Up+Gate) H2D enqueue on the 3-tier bounce prefetch worker.
void ggml_cuda_gpu_expert_wait_ug_host(
        struct ggml_cuda_gpu_expert_cache * cache);

// Split Hot-Pinned L1 [0..s_hot-1] + Transient Miss-Stream Scratchpad [s_hot..n_slots-1]
// for high-concurrency multi-slot decode (n_tokens = 2..64).
int32_t ggml_cuda_gpu_expert_transient_wave_count(
        const ggml_gpu_expert_step & step);

void ggml_cuda_gpu_expert_prepare_transient_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event);

void ggml_cuda_gpu_expert_prepare_transient_wave(
        const ggml_gpu_expert_step & step,
        int32_t      wave_idx,
        cudaStream_t compute_stream);

// ESE v2.3.0 R4: Micro-pass overflow decode when speculative/batch `n_tokens * k_used > n_slots`.
// Returns 1 when all routed slots fit in a single pass, or the number of micro-passes (2..8)
// needed to stay on fast graphed GPU DECODE instead of dropping to PREFILL_STREAM.
int32_t ggml_cuda_gpu_expert_micro_pass_count(
        const ggml_gpu_expert_step & step);

// Prepares micro-pass `pass_idx` in [0, n_passes) on compute_stream (tokens outside this pass's
// slice receive -2 sentinel to preserve prior micro-pass outputs bit-for-bit).
void ggml_cuda_gpu_expert_prepare_micro_pass(
        const ggml_gpu_expert_step & step,
        int32_t pass_idx,
        int32_t n_passes,
        cudaStream_t compute_stream);

// ESE v2.2.0 Pillar 4: Returns true iff `step` supports 2-pass Hit/Miss overlapped MoE
// execution inside a single unbroken CUDA Graph (Pass 1 runs L1 hits immediately while
// aux_stream fetches L1 misses; Pass 2 replays misses only with -2 hit-preserve sentinel).
bool ggml_cuda_gpu_expert_can_two_pass(
        const ggml_gpu_expert_step & step);

// Returns the persistent device pointer `st.d_remap_misses` for Pass-2 miss replay,
// or nullptr if unavailable.
void * ggml_cuda_gpu_expert_get_miss_remap_ptr(
        const ggml_gpu_expert_step & step);

// Pre-attention cross-layer speculative lookahead prefetch (100% CUDA Graph capturable):
// Executes 1-warp Top-K prediction + Probation-only victim selection on `compute_stream`
// immediately after `step.ids_tensor` (`pred_logits`, F32) finishes (before gallocr can
// reuse `pred_logits`'s memory), then forks the vectorized UVA gather onto `aux_stream`
// so predicted cache misses stream over PCIe concurrently with Attention / DeltaNet.
// Returns true iff work was forked onto `aux_stream` (and `done_event` was recorded).
bool ggml_cuda_gpu_expert_prefetch_lookahead_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  ready_event,
        cudaEvent_t  done_event);

// Ensures any in-flight Over-RAM bounce-mode lookahead prefetch worker has finished
// enqueueing its H2D copy and recording `done_event` on `aux_stream` before the caller
// invokes `cudaStreamWaitEvent(compute_stream, done_event, 0)`. No-op in UVA mode.
void ggml_cuda_gpu_expert_wait_prefetch_host(
        struct ggml_cuda_gpu_expert_cache * cache);

// ESE v3.0 Redesign #2: Zero-Repack Hybrid GPU + CPU Miss-Compute Crossover.
// Returns true iff `step` is eligible to execute cold L1 misses concurrently on CPU
// AVX2/FMA/VNNI threads against stock unrepacked GGUF weights (zero extra RAM, zero
// PCIe weight transfer, 100% inside unbroken CUDA Graphs via cuStreamWaitValue32_v2).
bool ggml_cuda_gpu_expert_is_hybrid_step(
        const ggml_gpu_expert_step & step);

// Awaits completion of concurrent CPU cold-miss compute (0 SM occupancy via
// cuStreamWaitValue32_v2) and scatters tiny [n_embd] FP32 partial rows into
// `step.second_moe_node` (down_proj output) before router-weighted reduction.
void ggml_cuda_gpu_expert_finish_hybrid_cpu(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream);

// One-time handoff from GPU-streamed prefill to decode (runs OUTSIDE CUDA Graph capture!).
// For any layer marked cache_dirty_from_prefill, adopts all already-resident VRAM slots
// in < 1 us (0 PCIe bytes) or bulk-reseeds if ESE_EXPERT_GPU_PREFILL_RESEED=1.
void ggml_cuda_gpu_expert_prepare_decode_handoff(
        const ggml_gpu_expert_step * steps,
        size_t n_steps,
        cudaStream_t compute_stream);

// Asynchronous prefill warm-seeding: observes routing frequencies on compute_stream
// (immediately consuming step.ids_tensor while live), then forks top-frequency
// selection + UVA bulk gather onto aux_stream so seeding overlaps with CPU MoE.
void ggml_cuda_gpu_expert_prepare_prefill_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event);

// Prepare GPU-streamed prefill pass at split entry:
// - On ubatch 1, promotes the top-R most frequent experts (from ubatch 0's histogram)
//   into the pinned resident zone [0..R-1] for ~40-45% PCIe savings & instant warm decode.
// - Enqueues Layer 0's lookahead H2D DMA onto copy_stream so it overlaps with Layer 0 attention.
void ggml_cuda_gpu_expert_prefill_begin_pass(
        const ggml_gpu_expert_step * steps,
        size_t n_steps,
        cudaStream_t compute_stream,
        cudaStream_t copy_stream);

// Execute GPU-streamed double-buffered chunked MoE prefill (up/gate + activation + down)
// reusing the layer's already-allocated VRAM expert slab (zero extra weight VRAM).
// Keeps top-R pinned resident experts in VRAM across ubatches, double-buffers the remaining
// experts over Hardware Copy Engine DMA overlapped with Tensor Core MMQ, and prefetches
// `next_step`'s first streamed chunks onto copy_stream to eliminate inter-layer PCIe bubbles.
void ggml_cuda_gpu_expert_prefill_stream_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_gpu_expert_step & step,
        const ggml_gpu_expert_step * next_step,
        ggml_tensor * par_node,
        ggml_tensor * down_node,
        cudaStream_t copy_stream);
