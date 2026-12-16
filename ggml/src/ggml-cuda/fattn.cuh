#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_fattn_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// Cascade Attention two-stage log2-LSE merge (shared-prefix O0/LSE0 + private-suffix O1/LSE1 -> O/LSE).
void ggml_cuda_flash_attn_cascade_merge_f32(
        const float * o0, const float * lse0,
        const float * o1, const float * lse1,
        float * o_out, float * lse_out,
        int64_t n_rows, int32_t head_dim,
        cudaStream_t stream);
