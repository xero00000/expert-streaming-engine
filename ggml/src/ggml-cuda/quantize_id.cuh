#pragma once

#include "common.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

//static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
//static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

void quantize_mmq_q8_1_cuda_id(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda_id_broadcast(
        const float * x, const int32_t * inverse_ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t stride_token,
        int64_t ne0, int64_t n_tokens, int64_t n_expert_used, cudaStream_t stream);

void quantize_mmq_q8_1_cuda_id_1x_gather(
        ggml_cuda_pool & pool,
        const float * x, const int32_t * ids_dst, const int32_t * expert_bounds, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t stride_token, int64_t ne0_padded,
        int64_t n_experts, int64_t n_tokens, int64_t n_expert_used, cudaStream_t stream);

void quantize_mmq_q8_1_cuda_fused_mul_unary(
        const float * src_gate_or_ug, const float * src_up_or_null, void * dst_q8_1,
        const int32_t * ids_dst, const int32_t * expert_bounds,
        ggml_type type_down, ggml_unary_op unary_op, bool two_comp,
        int64_t n_experts, int64_t n_ff, int64_t n_ff_padded, int64_t ne_rows,
        float limit, cudaStream_t stream);
