#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_fused_rope_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst1, ggml_tensor * dst2);

bool ggml_cuda_op_fused_rms_rope_fast(ggml_backend_cuda_context & ctx, ggml_tensor * dst1, ggml_tensor * dst2);

bool ggml_cuda_op_fused_rms_rope_fast_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_rope_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst1, ggml_tensor * dst2);

// ESE v3.0 R8: Single-kernel fused inverse+forward Re-RoPE for CacheBlend / shifted KV prefix reuse.
// Rotates K rows in-place by exact position delta (new_pos - old_pos) in ONE trigonometric pass.
void ggml_cuda_re_rope_delta_f32(
        float * data, int ne0, int ne1, int n_rows, int s1, int s2, int n_dims,
        int32_t delta_pos, float freq_base, float freq_scale, bool is_neox, cudaStream_t stream);

void ggml_cuda_re_rope_delta_f16(
        half * data, int ne0, int ne1, int n_rows, int s1, int s2, int n_dims,
        int32_t delta_pos, float freq_base, float freq_scale, bool is_neox, cudaStream_t stream);
