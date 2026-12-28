//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "mmvq-templates.cuh"

static void ggml_cuda_op_mul_mat_vec_q_impl(ggml_backend_cuda_context & ctx, ggml_type type,
        const int64_t ne00, const int64_t ne0, const int64_t ne2,
        const int64_t nb02, const int64_t nb12, const int64_t nb2, const int64_t ids_nb0, const int64_t bias_nb1,
        const char * src0_dd_u, const char * src0_dd_g, const char * src1_ddq_i, float * dst_dd_i, const char * ids_data,
        const void * bias_u, const void * bias_g,
        const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
        const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, cudaStream_t stream,
        int n_tokens_moe = 0, uint64_t nb1_tok = 0, uint64_t nb2_tok = 0, uint64_t ids_nb1 = 0,
        const mmvq_moe_group * moe_groups = nullptr, int moe_n_groups_max = 0) {

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    if (src1_ncols > MMVQ_MAX_NCOLS_PASCAL) {
        const int64_t src1_col_size = src1_padded_row_size/QK8_1*sizeof(block_q8_1);
        for (int64_t i = 0; i < src1_ncols; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, type, ne00, ne0, ne2, nb02, nb12, nb2, ids_nb0, bias_nb1,
                    src0_dd_u, src0_dd_g, src1_ddq_i + i*src1_col_size, dst_dd_i + i*nrows_dst, ids_data, bias_u, bias_g,
                    row_low, row_high, std::min<int64_t>(src1_ncols - i, MMVQ_MAX_BATCH_SIZE), src1_padded_row_size,
                    unary_op, limit, stream);
        }
        return;
    }

    mmvq_args args{/* vx_u     */ src0_dd_u,
                   /* vx_g     */ src0_dd_g,
                   /* bias_u   */ bias_u,
                   /* bias_g   */ bias_g,
                   /* vy       */ src1_ddq_i,
                   /* dst      */ dst_dd_i,
                   /* ids_data */ ids_data,
                   /* ncols_x  */ int(ne00),
                   /* nrows_x  */ int(row_diff),
                   /* nrows_y  */ int(src1_padded_row_size),
                   /* ncols_y  */ int(src1_ncols),
                   /* nrows_dst*/ int(nrows_dst),
                   /* ne2      */ int(ne2),
                   /* nb02     */ uint64_t(nb02),
                   /* nb12     */ uint64_t(nb12),
                   /* nb2      */ uint64_t(nb2),
                   /* ids_nb0  */ uint64_t(ids_nb0),
                   /* bias_nb1 */ uint64_t(bias_nb1),
                   /* unary_op */ unary_op,
                   /* limit    */ limit > 1e-6f ? limit : INFINITY,
                   /* n_tokens_moe */ n_tokens_moe,
                   /* nb1_tok  */ nb1_tok,
                   /* nb2_tok  */ nb2_tok,
                   /* ids_nb1  */ ids_nb1,
                   /* moe_groups */ moe_groups,
                   /* moe_n_groups_max */ moe_n_groups_max
    };

    switch (type) {
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q2_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q4_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q4_1_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q5_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q5_1_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q6_0:
            mul_mat_vec_q6_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q8_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_tq2_0_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q2_K_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q3_K_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q4_K_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q5_K_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q6_K_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_iq2_xxs_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_iq2_xs_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_iq2_s_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_iq3_xxs_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_iq3_s_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_iq1_s_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_iq1_m_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_iq4_nl_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_mxfp4_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_iq4_xs_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQ2_T:
            mul_mat_vec_tq2_t_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQK6:
            mul_mat_vec_tqk6_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQK7:
            mul_mat_vec_tqk7_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQP5:
            mul_mat_vec_tqp5_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQP6:
            mul_mat_vec_tqp6_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_TQP7:
            mul_mat_vec_tqp7_q8_1_cuda(args, stream);
            break;
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ5_KS_R4:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            iqk_mul_mat_vec_q(type, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

}

void ggml_cuda_op_mul_mat_vec_q_3D(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src0->ne[2] == src1->ne[2] && src0->ne[2] == dst->ne[2]);

    const int64_t ne0 = dst->ne[0];

    const int64_t src1_row_size = ggml_row_size(GGML_TYPE_Q8_1, src1_padded_row_size);

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dst->ne[2],
        src0->nb[2], src1_row_size, dst->nb[2], 0, 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, nullptr, nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}

void ggml_cuda_op_mul_mat_vec_q_biased(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    if (bias) {
        if (bias->ne[0] != ne0) {
            printf("Oops: bias %s is %ld x %ld x %ld x %ld, dst %s is %ld x %ld x %ld x %ld\n",
                    bias->name, bias->ne[0], bias->ne[1], bias->ne[2], bias->ne[3],
                    dst->name, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
        }
        GGML_ASSERT(bias->ne[0] == ne0);
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        if (ggml_nrows(bias) != 1) {
            printf("Oops: bias %s is %ld x %ld x %ld x %ld\n", bias->name, bias->ne[0], bias->ne[1], bias->ne[2], bias->ne[3]);
        }
        GGML_ASSERT(ggml_nrows(bias) == 1);
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, 1, 0, 0, 0, 0, 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, nullptr, bias ? bias->data : nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}
void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {
    ggml_cuda_op_mul_mat_vec_q_biased(ctx, src0, src1, dst, nullptr, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high, src1_ncols,
            src1_padded_row_size, stream);
}

void ggml_cuda_op_mul_mat_vec_q_id(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && src1->ne[2] == 1);
    GGML_ASSERT(ids->ne[0] == dst->ne[2]);

    const int64_t ne0 = dst->ne[0];

    if (bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(bias->ne[0] == ne0);
        if (ids) {
            //GGML_ASSERT(bias->ne[1] == src0->ne[2]);
            GGML_ASSERT(bias->ne[2] == 1 && bias->ne[3] == 1);
        } else {
            GGML_ASSERT(ggml_nrows(bias) == 1);
        }
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dst->ne[2],
        src0->nb[2], src1->nb[2], dst->nb[2], ids->nb[0], bias ? bias->nb[1] : 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, (const char *)ids->data, bias ? bias->data : nullptr, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, GGML_UNARY_OP_COUNT, 0.0f, stream);

    GGML_UNUSED(src1_ddf_i);
}

void ggml_cuda_op_fused_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, cudaStream_t stream) {

    if (!bias_u && !bias_g) {
        GGML_ASSERT(unary_op == GGML_UNARY_OP_SILU ||
                    unary_op == GGML_UNARY_OP_RELU ||
                    unary_op == GGML_UNARY_OP_GELU ||
                    unary_op == GGML_UNARY_OP_SWIGLU_OAI);
    } else {
        GGML_ASSERT(unary_op == GGML_UNARY_OP_SWIGLU_OAI);
        GGML_ASSERT(bias_u && bias_g);
        GGML_ASSERT(bias_u->data && bias_g->data);
        GGML_ASSERT(bias_u->nb[1] == bias_g->nb[1]);
        GGML_ASSERT(bias_u->ne[0] == dst->ne[0]);
        GGML_ASSERT(bias_g->ne[0] == dst->ne[0]);
    }
    GGML_ASSERT(src0_dd_u && src0_dd_g);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1);
    // Dense verification vectors share weights while each token retains the
    // scalar fused reduction. Indexed expert launches keep their existing shape.
    const bool dense_batch = !ids && src1->ne[1] > 1;
    GGML_ASSERT(src1->ne[2] == 1 && (src1->ne[1] == 1 ||
                (dense_batch && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE)));
    GGML_ASSERT(!dense_batch || (src0->ne[2] == 1 && dst->ne[2] == 1 &&
                !bias_u && !bias_g && src1_ncols == src1->ne[1]));
    //if (ids && ids->ne[0] != dst->ne[2]) {
    //    printf("%s(%s->%s): unexpected situation\n", __func__, src0->name, dst->name);
    //    printf("  src0 = %ld x %ld x %ld x %ld\n", src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3]);
    //    printf("  src1 = %ld x %ld x %ld x %ld\n", src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
    //    printf("   ids = %ld x %ld x %ld x %ld\n", ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3]);
    //    printf("   dst = %ld x %ld x %ld x %ld\n", dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    //    GGML_ABORT("Fatal error");
    //}

    const int64_t ne0 = dst->ne[0];

    static const bool scalar_fused_vectors = [] {
        const char * value = std::getenv("ESE_CUDA_FUSED_BATCH_VECTOR");
        return value && strcmp(value, "1") == 0;
    }();
    const bool dense_scalar = dense_batch && (scalar_fused_vectors || !ggml_cuda_mmvq_moe_batched_supported(src0->type));

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, dense_scalar ? src1->ne[1] : dst->ne[2],
        dense_scalar ? 0 : src0->nb[2],
        dense_scalar ? ggml_row_size(GGML_TYPE_Q8_1, src1_padded_row_size) : src1->nb[2],
        dense_scalar ? dst->nb[1] : dst->nb[2],
        ids ? ids->nb[0] : 0, bias_u ? bias_u->nb[1] : 0,
        src0_dd_u, src0_dd_g, src1_ddq_i, dst_dd_i, ids ? (const char *)ids->data : nullptr,
        bias_u ? bias_u->data : nullptr, bias_g ? bias_g->data : nullptr,
        row_low, row_high, dense_scalar ? 1 : src1_ncols,
        src1_padded_row_size, unary_op, limit, stream);

    GGML_UNUSED(src1_ddf_i);
}

bool ggml_cuda_mmvq_moe_batched_supported(ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_T:
        case GGML_TYPE_TQK6:
        case GGML_TYPE_TQK7:
        case GGML_TYPE_TQP5:
        case GGML_TYPE_TQP6:
        case GGML_TYPE_TQP7:
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ5_KS_R4:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_mmvq_moe_grouped_supported(ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_T:
        case GGML_TYPE_TQK6:
        case GGML_TYPE_TQK7:
        case GGML_TYPE_TQP5:
        case GGML_TYPE_TQP6:
        case GGML_TYPE_TQP7:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_mmvq_moe_grouped_enabled() {
    static const bool enabled = []() {
        const char * v = getenv("ESE_CUDA_DISABLE_MOE_GROUPED_MMVQ");
        return !(v && strcmp(v, "1") == 0);
    }();
    return enabled;
}

static __device__ __forceinline__ void mmvq_emit_group_mask64(
        uint4 * __restrict__ groups_u4, int g_base, int my_id, int n_ids,
        uint32_t mask_lo, uint32_t mask_hi) {
    int cnt = 0;
    int g = g_base;
    uint32_t p0 = 0u, p1 = 0u;
    while (mask_lo) {
        const int q = __ffs(mask_lo) - 1;
        mask_lo &= mask_lo - 1u;
        const uint32_t sp = (uint32_t)(((q / n_ids) << 4) | ((q % n_ids) & 0x0F));
        if (cnt < 2) p0 |= (sp << (cnt * 16));
        else         p1 |= (sp << ((cnt - 2) * 16));
        if (++cnt == 4) {
            groups_u4[g++] = make_uint4((uint32_t)my_id, 4u, p0, p1);
            cnt = 0; p0 = 0u; p1 = 0u;
        }
    }
    while (mask_hi) {
        const int q = 32 + (__ffs(mask_hi) - 1);
        mask_hi &= mask_hi - 1u;
        const uint32_t sp = (uint32_t)(((q / n_ids) << 4) | ((q % n_ids) & 0x0F));
        if (cnt < 2) p0 |= (sp << (cnt * 16));
        else         p1 |= (sp << ((cnt - 2) * 16));
        if (++cnt == 4) {
            groups_u4[g++] = make_uint4((uint32_t)my_id, 4u, p0, p1);
            cnt = 0; p0 = 0u; p1 = 0u;
        }
    }
    if (cnt > 0) {
        groups_u4[g] = make_uint4((uint32_t)my_id, (uint32_t)cnt, p0, p1);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Ultra-fast 1-warp (S <= 32) zero-smem, zero-atomic warp-ballot group builder.
static __global__ void mmvq_build_moe_groups_warp32_kernel(
        const char * __restrict__ ids_data,
        int n_ids, int n_tokens, int64_t ids_nb0, uint64_t ids_nb1,
        mmvq_moe_group * __restrict__ groups) {
    const int S = n_tokens * n_ids;
    const int lane = threadIdx.x;
    uint4 * __restrict__ groups_u4 = reinterpret_cast<uint4 *>(groups);
    int32_t * __restrict__ n_groups_out = reinterpret_cast<int32_t *>(groups + S);

    int my_id = -2;
    if (lane < S) {
        const int tok = lane / n_ids;
        const int ie  = lane % n_ids;
        my_id = *(const int32_t *)(ids_data + tok * ids_nb1 + ie * ids_nb0);
    }
#if __CUDA_ARCH__ >= 700
    const uint32_t pos_mask = __ballot_sync(0xffffffffu, lane < S && my_id >= 0);
    const uint32_t match = (lane < S && my_id >= 0) ? __match_any_sync(pos_mask, my_id) : 0u;
    int chunks = 0;
    if (lane < S) {
        if (my_id >= 0) {
            if (lane == (__ffs(match) - 1)) {
                chunks = (__popc(match) + 3) >> 2;
            }
        } else if (my_id != -2) {
            chunks = 1;
        }
    }
    int off = chunks;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, off, d);
        if (lane >= d) off += v;
    }
    if (lane == 31) {
        *n_groups_out = off;
    }
    if (chunks > 0) {
        const int g_base = off - chunks;
        if (my_id >= 0) {
            mmvq_emit_group_mask64(groups_u4, g_base, my_id, n_ids, match, 0u);
        } else {
            const uint32_t sp = (uint32_t)(((lane / n_ids) << 4) | ((lane % n_ids) & 0x0F));
            groups_u4[g_base] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
#else
    __shared__ int32_t s_ids[32];
    __shared__ int32_t s_cnt;
    if (lane == 0) s_cnt = 0;
    s_ids[lane] = my_id;
    __syncthreads();
    if (lane < S) {
        if (my_id >= 0) {
            uint32_t match = 0u;
            bool is_first = true;
            for (int p = 0; p < S; ++p) {
                if (s_ids[p] == my_id) {
                    if (p < lane) { is_first = false; break; }
                    match |= (1u << p);
                }
            }
            if (is_first) {
                const int chunks = (__popc(match) + 3) >> 2;
                const int g_base = atomicAdd(&s_cnt, chunks);
                mmvq_emit_group_mask64(groups_u4, g_base, my_id, n_ids, match, 0u);
            }
        } else if (my_id != -2) {
            const int g_base = atomicAdd(&s_cnt, 1);
            const uint32_t sp = (uint32_t)(((lane / n_ids) << 4) | ((lane % n_ids) & 0x0F));
            groups_u4[g_base] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
    __syncthreads();
    if (lane == 0) *n_groups_out = s_cnt;
#endif
}

// Fast 2-warp (32 < S <= 64) zero-atomic group builder using hardware __match_any_sync + warp scan.
static __global__ void mmvq_build_moe_groups_warp64_kernel(
        const char * __restrict__ ids_data,
        int n_ids, int n_tokens, int64_t ids_nb0, uint64_t ids_nb1,
        mmvq_moe_group * __restrict__ groups) {
    const int S = n_tokens * n_ids;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_w0_total;

    uint4 * __restrict__ groups_u4 = reinterpret_cast<uint4 *>(groups);
    int32_t * __restrict__ n_groups_out = reinterpret_cast<int32_t *>(groups + S);

    int my_id = -2;
    if (tid < S) {
        const int tok = tid / n_ids;
        const int ie  = tid % n_ids;
        my_id = *(const int32_t *)(ids_data + tok * ids_nb1 + ie * ids_nb0);
    }
    s_ids[tid] = my_id;
    __syncthreads();

#if __CUDA_ARCH__ >= 700
    const uint32_t pos_mask = __ballot_sync(0xffffffffu, tid < S && my_id >= 0);
    const uint32_t match_self = (tid < S && my_id >= 0) ? __match_any_sync(pos_mask, my_id) : 0u;

    uint32_t match_lo = 0u, match_hi = 0u;
    int chunks = 0;
    if (tid < S) {
        if (my_id >= 0) {
            if (lane == (__ffs(match_self) - 1)) {
                if (wid == 0) {
                    match_lo = match_self;
                    for (int q = 32; q < S; ++q) {
                        if (s_ids[q] == my_id) {
                            match_hi |= (1u << (q - 32));
                        }
                    }
                    chunks = (__popc(match_lo) + __popc(match_hi) + 3) >> 2;
                } else {
                    bool seen_lo = false;
                    for (int p = 0; p < 32; ++p) {
                        if (s_ids[p] == my_id) {
                            seen_lo = true;
                            break;
                        }
                    }
                    if (!seen_lo) {
                        match_hi = match_self;
                        chunks = (__popc(match_hi) + 3) >> 2;
                    }
                }
            }
        } else if (my_id != -2) {
            chunks = 1;
        }
    }

    int off = chunks;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, off, d);
        if (lane >= d) off += v;
    }
    if (wid == 0 && lane == 31) {
        s_w0_total = off;
    }
    __syncthreads();

    const int w_offset = (wid == 0) ? 0 : s_w0_total;
    if (wid == 1 && lane == 31) {
        *n_groups_out = w_offset + off;
    }
    if (chunks > 0) {
        const int g_base = w_offset + (off - chunks);
        if (my_id >= 0) {
            mmvq_emit_group_mask64(groups_u4, g_base, my_id, n_ids, match_lo, match_hi);
        } else {
            const uint32_t sp = (uint32_t)(((tid / n_ids) << 4) | ((tid % n_ids) & 0x0F));
            groups_u4[g_base] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
#else
    __shared__ int32_t s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    if (tid < S) {
        if (my_id >= 0) {
            bool is_first = true;
            uint32_t mlo = 0u, mhi = 0u;
            for (int p = 0; p < S; ++p) {
                if (s_ids[p] == my_id) {
                    if (p < tid) { is_first = false; break; }
                    if (p < 32) mlo |= (1u << p); else mhi |= (1u << (p - 32));
                }
            }
            if (is_first) {
                const int chunks = (__popc(mlo) + __popc(mhi) + 3) >> 2;
                const int g_base = atomicAdd(&s_cnt, chunks);
                mmvq_emit_group_mask64(groups_u4, g_base, my_id, n_ids, mlo, mhi);
            }
        } else if (my_id != -2) {
            const int g_base = atomicAdd(&s_cnt, 1);
            const uint32_t sp = (uint32_t)(((tid / n_ids) << 4) | ((tid % n_ids) & 0x0F));
            groups_u4[g_base] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
    __syncthreads();
    if (tid == 0) *n_groups_out = s_cnt;
#endif
}
// Fast 4-warp (64 < S <= 128) zero-atomic group builder using hardware __match_any_sync + warp scan.
static __global__ void mmvq_build_moe_groups_warp128_kernel(
        const char * __restrict__ ids_data,
        int n_ids, int n_tokens, int64_t ids_nb0, uint64_t ids_nb1,
        mmvq_moe_group * __restrict__ groups) {
    const int S = n_tokens * n_ids;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_w_off[4];

    uint4 * __restrict__ groups_u4 = reinterpret_cast<uint4 *>(groups);
    int32_t * __restrict__ n_groups_out = reinterpret_cast<int32_t *>(groups + S);

    int my_id = -2;
    if (tid < S) {
        const int tok = tid / n_ids;
        const int ie  = tid % n_ids;
        my_id = *(const int32_t *)(ids_data + tok * ids_nb1 + ie * ids_nb0);
    }
    s_ids[tid] = my_id;
    __syncthreads();

#if __CUDA_ARCH__ >= 700
    const uint32_t pos_mask = __ballot_sync(0xffffffffu, tid < S && my_id >= 0);
    const uint32_t match_self = (tid < S && my_id >= 0) ? __match_any_sync(pos_mask, my_id) : 0u;

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    int chunks = 0;
    if (tid < S) {
        if (my_id >= 0) {
            if (lane == (__ffs(match_self) - 1)) {
                bool seen_prev = false;
                const int w_start = wid << 5;
                for (int p = 0; p < w_start; ++p) {
                    if (s_ids[p] == my_id) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    if (wid == 0) m0 = match_self;
                    else if (wid == 1) m1 = match_self;
                    else if (wid == 2) m2 = match_self;
                    else               m3 = match_self;
                    for (int q = w_start + 32; q < S; ++q) {
                        if (s_ids[q] == my_id) {
                            const int qw = q >> 5;
                            const uint32_t bit = 1u << (q & 31);
                            if (qw == 1) m1 |= bit;
                            else if (qw == 2) m2 |= bit;
                            else              m3 |= bit;
                        }
                    }
                    const int total_cnt = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
                    chunks = (total_cnt + 3) >> 2;
                }
            }
        } else if (my_id != -2) {
            chunks = 1;
        }
    }

    int off = chunks;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, off, d);
        if (lane >= d) off += v;
    }
    if (lane == 31) {
        s_w_off[wid] = off;
    }
    __syncthreads();

    int w_offset = 0;
    if (wid >= 1) w_offset += s_w_off[0];
    if (wid >= 2) w_offset += s_w_off[1];
    if (wid >= 3) w_offset += s_w_off[2];
    if (wid == 3 && lane == 31) {
        *n_groups_out = w_offset + off;
    }
    if (chunks > 0) {
        int g = w_offset + (off - chunks);
        if (my_id >= 0) {
            int cnt = 0;
            uint32_t p0 = 0u, p1 = 0u;
            const uint32_t masks[4] = { m0, m1, m2, m3 };
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t mm = masks[w];
                while (mm) {
                    const int q = (w << 5) + (__ffs(mm) - 1);
                    mm &= mm - 1u;
                    const uint32_t sp = (uint32_t)(((q / n_ids) << 4) | ((q % n_ids) & 0x0F));
                    if (cnt < 2) p0 |= (sp << (cnt * 16));
                    else         p1 |= (sp << ((cnt - 2) * 16));
                    if (++cnt == 4) {
                        groups_u4[g++] = make_uint4((uint32_t)my_id, 4u, p0, p1);
                        cnt = 0; p0 = 0u; p1 = 0u;
                    }
                }
            }
            if (cnt > 0) {
                groups_u4[g] = make_uint4((uint32_t)my_id, (uint32_t)cnt, p0, p1);
            }
        } else {
            const uint32_t sp = (uint32_t)(((tid / n_ids) << 4) | ((tid % n_ids) & 0x0F));
            groups_u4[g] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
#else
    __shared__ int32_t s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    if (tid < S) {
        if (my_id >= 0) {
            bool is_first = true;
            for (int p = 0; p < tid; ++p) {
                if (s_ids[p] == my_id) { is_first = false; break; }
            }
            if (is_first) {
                int cnt = 0; uint32_t p0 = 0u, p1 = 0u;
                for (int q = tid; q < S; ++q) {
                    if (s_ids[q] == my_id) {
                        const uint32_t sp = (uint32_t)(((q / n_ids) << 4) | ((q % n_ids) & 0x0F));
                        if (cnt < 2) p0 |= (sp << (cnt * 16)); else p1 |= (sp << ((cnt - 2) * 16));
                        if (++cnt == 4) {
                            const int g = atomicAdd(&s_cnt, 1);
                            groups_u4[g] = make_uint4((uint32_t)my_id, 4u, p0, p1);
                            cnt = 0; p0 = 0u; p1 = 0u;
                        }
                    }
                }
                if (cnt > 0) {
                    const int g = atomicAdd(&s_cnt, 1);
                    groups_u4[g] = make_uint4((uint32_t)my_id, (uint32_t)cnt, p0, p1);
                }
            }
        } else if (my_id != -2) {
            const int g = atomicAdd(&s_cnt, 1);
            const uint32_t sp = (uint32_t)(((tid / n_ids) << 4) | ((tid % n_ids) & 0x0F));
            groups_u4[g] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
    __syncthreads();
    if (tid == 0) *n_groups_out = s_cnt;
#endif
}
#endif

static __global__ void mmvq_build_moe_groups_kernel(
        const char * __restrict__ ids_data,
        int n_ids, int n_tokens, int64_t ids_nb0, uint64_t ids_nb1,
        mmvq_moe_group * __restrict__ groups) {
    const int S = n_tokens * n_ids;
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_group_count;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_group_count = 0;
    }
    uint4 * __restrict__ groups_u4 = reinterpret_cast<uint4 *>(groups);
    if (tid < S) {
        const int tok = tid / n_ids;
        const int ie  = tid % n_ids;
        s_ids[tid] = *(const int32_t *)(ids_data + tok * ids_nb1 + ie * ids_nb0);
    }
    __syncthreads();

    if (tid < S) {
        const int my_id = s_ids[tid];
        if (my_id >= 0) {
            bool is_first = true;
            for (int p = 0; p < tid; ++p) {
                if (s_ids[p] == my_id) {
                    is_first = false;
                    break;
                }
            }
            if (is_first) {
                int cnt = 0;
                uint32_t p0 = 0u, p1 = 0u;
                for (int q = tid; q < S; ++q) {
                    if (s_ids[q] == my_id) {
                        const int tok = q / n_ids;
                        const int ie  = q % n_ids;
                        const uint32_t sp = (uint32_t)((tok << 4) | (ie & 0x0F));
                        if (cnt < 2) {
                            p0 |= (sp << (cnt * 16));
                        } else {
                            p1 |= (sp << ((cnt - 2) * 16));
                        }
                        ++cnt;
                        if (cnt == 4) {
                            const int g = atomicAdd(&s_group_count, 1);
                            groups_u4[g] = make_uint4((uint32_t)my_id, 4u, p0, p1);
                            cnt = 0;
                            p0 = 0u;
                            p1 = 0u;
                        }
                    }
                }
                if (cnt > 0) {
                    const int g = atomicAdd(&s_group_count, 1);
                    groups_u4[g] = make_uint4((uint32_t)my_id, (uint32_t)cnt, p0, p1);
                }
            }
        } else if (my_id != -2) {
            const int g = atomicAdd(&s_group_count, 1);
            const int tok = tid / n_ids;
            const int ie  = tid % n_ids;
            const uint32_t sp = (uint32_t)((tok << 4) | (ie & 0x0F));
            groups_u4[g] = make_uint4((uint32_t)-3, 1u, sp, 0u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        *reinterpret_cast<int32_t *>(groups + S) = s_group_count;
    }
}

bool ggml_cuda_mmvq_build_moe_groups(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * ids,
    int64_t n_tokens,
    ggml_cuda_pool_alloc<mmvq_moe_group> & out_groups,
    int & out_n_groups_max,
    cudaStream_t stream) {

    GGML_UNUSED(ctx);
    out_n_groups_max = 0;
    if (!ggml_cuda_mmvq_moe_grouped_enabled() || ids == nullptr || ids->data == nullptr) {
        return false;
    }
    const int n_ids = (int)ids->ne[0];
    // For n_tokens == 2 on sparse MoE (E=128..256), ~80% of active experts have count==1,
    // so the packed 2-token x 2-row ungrouped kernel beats grouping overhead; engage at T >= 3.
    if (n_tokens < 3 || n_tokens > 64 || n_ids < 1 || n_ids > 16) {
        return false;
    }
    const int S = (int)n_tokens * n_ids;
    if (S > 512) {
        return false;
    }
    // Allocate S group slots + 1 trailing slot whose first int32 holds the exact active n_groups.
    out_groups.alloc(S + 1);
    out_n_groups_max = S;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (S <= 32) {
        mmvq_build_moe_groups_warp32_kernel<<<1, 32, 0, stream>>>(
            (const char *)ids->data, n_ids, (int)n_tokens, ids->nb[0], ids->nb[1], out_groups.get());
        return true;
    }
    if (S <= 64) {
        mmvq_build_moe_groups_warp64_kernel<<<1, 64, 0, stream>>>(
            (const char *)ids->data, n_ids, (int)n_tokens, ids->nb[0], ids->nb[1], out_groups.get());
        return true;
    }
    if (S <= 128) {
        mmvq_build_moe_groups_warp128_kernel<<<1, 128, 0, stream>>>(
            (const char *)ids->data, n_ids, (int)n_tokens, ids->nb[0], ids->nb[1], out_groups.get());
        return true;
    }
#endif
    const int n_threads = (S <= 256) ? 256 : 512;
    mmvq_build_moe_groups_kernel<<<1, n_threads, 0, stream>>>(
        (const char *)ids->data, n_ids, (int)n_tokens, ids->nb[0], ids->nb[1], out_groups.get());
    return true;
}

void ggml_cuda_op_mul_mat_vec_q_id_batched(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const char * src1_ddq_i, float * dst_dd_i,
    int64_t n_tokens, int64_t nb12, int64_t nb1_tok, int64_t nb2, int64_t nb2_tok,
    int64_t src1_padded_row_size, cudaStream_t stream,
    const mmvq_moe_group * moe_groups, int moe_n_groups_max) {

    GGML_ASSERT(ggml_cuda_mmvq_moe_batched_supported(src0->type));
    GGML_ASSERT(src1->ne[0] % QK8_1 == 0);
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= (moe_groups ? 64 : MMVQ_MAX_BATCH_SIZE));
    GGML_ASSERT(ids != nullptr);

    if (bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(bias->ne[0] == dst->ne[0]);
        GGML_ASSERT(bias->ne[2] == 1 && bias->ne[3] == 1);
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        src0->ne[0], dst->ne[0], ids->ne[0],
        src0->nb[2], nb12, nb2, ids->nb[0], bias ? bias->nb[1] : 0,
        src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, (const char *)ids->data,
        bias ? bias->data : nullptr, nullptr,
        0, src0->ne[1], 1, src1_padded_row_size,
        GGML_UNARY_OP_COUNT, 0.0f, stream,
        (int)n_tokens, (uint64_t)nb1_tok, (uint64_t)nb2_tok, (uint64_t)ids->nb[1],
        moe_groups, moe_n_groups_max);
}

void ggml_cuda_op_fused_mul_mat_vec_q_id_batched(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const char * src1_ddq_i, float * dst_dd_i,
    int64_t n_tokens, int64_t nb1_tok, int64_t nb2, int64_t nb2_tok,
    int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, cudaStream_t stream,
    const mmvq_moe_group * moe_groups, int moe_n_groups_max) {

    GGML_ASSERT(ggml_cuda_mmvq_moe_batched_supported(src0->type));
    GGML_ASSERT(src1->ne[0] % QK8_1 == 0);
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= (moe_groups ? 64 : MMVQ_MAX_BATCH_SIZE));
    GGML_ASSERT(ids != nullptr);
    GGML_ASSERT(src0_dd_u && src0_dd_g);
    if (!bias_u && !bias_g) {
        GGML_ASSERT(unary_op == GGML_UNARY_OP_SILU ||
                    unary_op == GGML_UNARY_OP_RELU ||
                    unary_op == GGML_UNARY_OP_GELU ||
                    unary_op == GGML_UNARY_OP_SWIGLU_OAI);
    } else {
        GGML_ASSERT(unary_op == GGML_UNARY_OP_SWIGLU_OAI);
        GGML_ASSERT(bias_u && bias_g && bias_u->data && bias_g->data);
        GGML_ASSERT(bias_u->nb[1] == bias_g->nb[1]);
        GGML_ASSERT(bias_u->ne[0] == dst->ne[0] && bias_g->ne[0] == dst->ne[0]);
    }

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        src0->ne[0], dst->ne[0], ids->ne[0],
        src0->nb[2], 0, nb2, ids->nb[0], bias_u ? bias_u->nb[1] : 0,
        src0_dd_u, src0_dd_g, src1_ddq_i, dst_dd_i, (const char *)ids->data,
        bias_u ? bias_u->data : nullptr, bias_g ? bias_g->data : nullptr,
        0, src0->ne[1], 1, src1_padded_row_size,
        unary_op, limit, stream,
        (int)n_tokens, (uint64_t)nb1_tok, (uint64_t)nb2_tok, (uint64_t)ids->nb[1],
        moe_groups, moe_n_groups_max);
}


bool ggml_cuda_mmvq_type_supported(ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ5_KS_R4:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_TQ2_T:
        case GGML_TYPE_TQK6:
        case GGML_TYPE_TQK7:
        case GGML_TYPE_TQP5:
        case GGML_TYPE_TQP6:
        case GGML_TYPE_TQP7:
            return true;
        default:
            return false;
    }
}
