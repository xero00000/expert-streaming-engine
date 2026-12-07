#pragma once

#include "common.cuh"

#include <cstdlib>
#include <cstring>

static inline bool ggml_cuda_fattn_stable_batch_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("ESE_CUDA_ATTENTION_STABLE_BATCH");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_fattn_mma_f16_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
