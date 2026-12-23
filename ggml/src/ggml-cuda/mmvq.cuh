//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "common.cuh"
#include "mmvq-args.h"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
// sm_60 has no MMQ, so it uses MMVQ up to 16 columns: kernels for 9-12 columns (compiled for sm_60 only),
// launches of at most MMVQ_MAX_BATCH_SIZE columns for 13-16.
#define MMVQ_MAX_BATCH_SIZE_PASCAL 16
#define MMVQ_MAX_NCOLS_PASCAL 12

static inline int ggml_cuda_mmvq_max_batch_size(int cc) {
    return cc == CC_PASCAL && ggml_cuda_highest_compiled_arch(cc) == CC_PASCAL ? MMVQ_MAX_BATCH_SIZE_PASCAL : MMVQ_MAX_BATCH_SIZE;
}

void ggml_cuda_op_mul_mat_vec_q_biased(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_mmvq_type_supported(ggml_type src0_type);
bool ggml_cuda_mmvq_moe_batched_supported(ggml_type src0_type);
bool ggml_cuda_mmvq_moe_grouped_supported(ggml_type src0_type);
bool ggml_cuda_mmvq_moe_grouped_enabled();

bool ggml_cuda_mmvq_build_moe_groups(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * ids,
    int64_t n_tokens,
    ggml_cuda_pool_alloc<mmvq_moe_group> & out_groups,
    int & out_n_groups_max,
    cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q_id_batched(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const char * src1_ddq_i, float * dst_dd_i,
    int64_t n_tokens, int64_t nb12, int64_t nb1_tok, int64_t nb2, int64_t nb2_tok,
    int64_t src1_padded_row_size, cudaStream_t stream,
    const mmvq_moe_group * moe_groups = nullptr, int moe_n_groups_max = 0);

void ggml_cuda_op_fused_mul_mat_vec_q_id_batched(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const char * src1_ddq_i, float * dst_dd_i,
    int64_t n_tokens, int64_t nb1_tok, int64_t nb2, int64_t nb2_tok,
    int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, cudaStream_t stream,
    const mmvq_moe_group * moe_groups = nullptr, int moe_n_groups_max = 0);

void ggml_cuda_op_mul_mat_vec_q_3D(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_fused_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, cudaStream_t stream);
