#include "common.cuh"

void ggml_cuda_op_hadamard(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_hadamard_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_out, bool write_f32 = true);
