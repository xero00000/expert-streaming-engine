#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_tensor * silu_dst = nullptr, ggml_tensor * state_cpy_dst = nullptr);
