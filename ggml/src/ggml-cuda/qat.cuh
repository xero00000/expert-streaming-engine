#pragma once
#include "common.cuh"
void ggml_cuda_op_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv41_swiglu_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
