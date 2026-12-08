#include "../mmvq-templates.cuh"

// Multi-row subwarp MoE down kernel for IQ2_S K=512 (2 superblocks):
// Caches the single Q8_1 block (8 ints + d8) in registers across 4 row-pairs (8 rows/warp)
// and reads iq2s_grid directly through L1 without 8 KB smem preload. Bit-exact.
template <int ROWS_LOOP>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * WARP_SIZE, 1)
#endif
static __global__ void k_iq2s_moe_subwarp16_multi(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const char * __restrict__ ids_data, const void * __restrict__ bias,
        const int ncols_x, const int nrows_x, const int nrows_dst,
        const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
        const int64_t ids_nb0, const int64_t bias_nb1,
        const int n_tokens_moe, const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1) {

    const int token_idx = threadIdx.y;
    if (token_idx >= n_tokens_moe) {
        return;
    }

    const int subwarp_id = threadIdx.x >> 4;
    const int sub_lane   = threadIdx.x & 15;
    const int ie         = blockIdx.y;
    const int base_row   = (blockIdx.x * ROWS_LOOP) * 2 + subwarp_id;

    float * cdst = (float *)((char *) dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 < 0) {
        if (sub_lane == 0) {
#pragma unroll
            for (int r = 0; r < ROWS_LOOP; ++r) {
                const int row = base_row + r * 2;
                if (row < nrows_dst) {
                    cdst[row] = 0.0f;
                }
            }
        }
        return;
    }

    const int blocks_per_row_x = ncols_x / QK_K; // 2
    const int kbx = sub_lane >> 3;               // 0..1
    const int iqs = 2 * (sub_lane & 7);          // 0,2,...,14

    const block_iq2_s * cx = (const block_iq2_s *)((const char *) vx + i02 * nb02);
    const block_q8_1 * y   = (const block_q8_1 *)((const char *) vy + token_idx * nb1_tok + ie * nb12);
    const float * b        = bias ? (const float *)((const char *) bias + i02 * bias_nb1) : nullptr;

    const block_q8_1 * yblk = &y[kbx * (QK_K / QK8_1) + iqs / 2];
    int u[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        u[l] = get_int_b4(yblk->qs, l);
    }
    const float d8 = __low2float(yblk->ds);

#pragma unroll
    for (int r = 0; r < ROWS_LOOP; ++r) {
        const int row = base_row + r * 2;
        if (row >= nrows_x) {
            break;
        }
        const block_iq2_s * bq2 = cx + (size_t) row * blocks_per_row_x + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
        const int ls0 = bq2->scales[iqs / 2] & 0x0F;
        const int ls1 = bq2->scales[iqs / 2] >> 4;

        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int idx = qs[l0 / 2] | ((qh << (8 - l0)) & 0x300);
            const uint2 gp = ((const uint2 *) iq2s_grid)[idx];
            const uint32_t sp = signs_packed_8[l0 / 2];
            const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
            const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi1);
            }
        }
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        float tmp = (__half2float(bq2->d) * d8) * sumi;

#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 16);
        }
        if (sub_lane == 0 && row < nrows_dst) {
            cdst[row] = tmp + (b ? b[row] : 0.0f);
        }
    }
}

void mul_mat_vec_iq2_s_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    if (args.n_tokens_moe > 0 && args.ids_data != nullptr &&
            !(args.vx_u && args.vx_g && args.unary_op != GGML_UNARY_OP_COUNT) &&
            args.ncols_x == 2 * QK_K && args.nrows_x >= 256) {
        constexpr int ROWS_LOOP = 4;
        const int64_t nblocks = (args.nrows_x + 2 * ROWS_LOOP - 1) / (2 * ROWS_LOOP);
        const dim3 block_nums(nblocks, args.ne2, 1);
        const dim3 block_dims(WARP_SIZE, args.n_tokens_moe, 1);
        k_iq2s_moe_subwarp16_multi<ROWS_LOOP><<<block_nums, block_dims, 0, stream>>>(
            args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
            args.ncols_x, args.nrows_x, args.nrows_dst,
            args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
            args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
        return;
    }
    mul_mat_vec_q_cuda<GGML_TYPE_IQ2_S>(args, stream);
}

