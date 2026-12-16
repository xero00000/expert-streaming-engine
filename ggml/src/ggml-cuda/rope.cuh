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

// Single-kernel fused Delta Re-RoPE for CacheBlend: rotates cached K rows directly by
// delta_pos = (new_pos - old_pos) in-place or out-of-place without an inverse+forward pass.
void ggml_cuda_re_rope_delta_f32(
        const float * src, float * dst,
        int64_t n_rows, int32_t n_heads, int32_t head_dim, int32_t n_dims,
        const int32_t * delta_pos, float freq_base, float freq_scale, bool is_neox,
        cudaStream_t stream);

void ggml_cuda_re_rope_delta_f16(
        const half * src, half * dst,
        int64_t n_rows, int32_t n_heads, int32_t head_dim, int32_t n_dims,
        const int32_t * delta_pos, float freq_base, float freq_scale, bool is_neox,
        cudaStream_t stream);
