#include "fattn-vec-f32.cuh"
#include "fattn-vec-f32-interface.cuh"

void ggml_cuda_flash_attn_ext_vec_f32_512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_vec_f32_case<512, 512, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
        return;
    }
    if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
        ggml_cuda_flash_attn_ext_vec_f32_case<512, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
        return;
    }
    ggml_cuda_flash_attn_ext_vec_f32_case<512, 512, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
