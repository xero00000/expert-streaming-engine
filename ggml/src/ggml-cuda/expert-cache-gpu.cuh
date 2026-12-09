// SPDX-License-Identifier: MIT
#pragma once

#include "common.cuh"
#include "ggml-gpu-expert-cache.h"

// Execute GPU-resident expert cache lookup, LRU/SLRU eviction, ID remapping,
// and vectorized 128-bit UVA miss gather on compute_stream right before the
// layer's first MoE matmul node. 100% CUDA Graph capturable, zero host sync.
void ggml_cuda_gpu_expert_prepare(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream);
