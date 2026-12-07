#include "common.cuh"

void ggml_cuda_op_sinkhorn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_hc_post_ffn_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mul_unary, const ggml_tensor * add_node, ggml_tensor * hc_post);
