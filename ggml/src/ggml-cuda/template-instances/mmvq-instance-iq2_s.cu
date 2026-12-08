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

// Multi-row fused up+gate MoE kernel for IQ2_S on Turing (cc <= CC_TURING):
// Amortizes the 8 KB iq2s_grid smem preload + __syncthreads() 4x across 4 rows.
template <int ROWS_LOOP>
static __global__ void k_iq2s_moe_fused_ug_multi(
        const void * __restrict__ vup, const void * __restrict__ vgate,
        const void * __restrict__ vy, float * __restrict__ dst,
        const char * __restrict__ ids_data,
        const int ncols_x, const int nrows_x, const int nrows_dst,
        const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
        const int64_t ids_nb0, const int n_tokens_moe,
        const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1,
        const float limit) {
    __shared__ uint2 s_grid2[1024];
    const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int flat_nth = blockDim.y * WARP_SIZE;
    const uint2 * g_src = (const uint2 *) iq2s_grid;
    for (int idx = flat_tid; idx < 1024; idx += flat_nth) {
        s_grid2[idx] = g_src[idx];
    }
    __syncthreads();

    const int token_idx = threadIdx.y;
    if (token_idx >= n_tokens_moe) {
        return;
    }

    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_IQ2_S>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_IQ2_S>::qi;
    constexpr int vdr = get_vdr_mmvq(GGML_TYPE_IQ2_S);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    const int row0 = ROWS_LOOP * blockIdx.x;
    const int ie   = blockIdx.y;
    const int blocks_per_row_x = ncols_x / qk;

    float * cdst = (float *)((char *) dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 < 0) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int r = 0; r < ROWS_LOOP; ++r) {
                if (row0 + r < nrows_dst) {
                    cdst[row0 + r] = 0.0f;
                }
            }
        }
        return;
    }

    const char * cx_u = (const char *) vup   + i02 * nb02;
    const char * cx_g = (const char *) vgate + i02 * nb02;
    const block_q8_1 * y = (const block_q8_1 *)((const char *) vy + token_idx * nb1_tok + ie * nb12);
    const int kbx_start = threadIdx.x / (qi / vdr);
    const int kqs       = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll 1
    for (int r = 0; r < ROWS_LOOP; ++r) {
        const int row = row0 + r;
        if (row >= nrows_x) {
            break;
        }
        float tu = 0.0f;
        float tg = 0.0f;
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int blk = row * blocks_per_row_x + kbx;
            tu += vec_dot_iq2_s_q8_1_grid<true>(cx_u, &y[kby], blk, kqs, s_grid2);
            tg += vec_dot_iq2_s_q8_1_grid<true>(cx_g, &y[kby], blk, kqs, s_grid2);
        }
        tu = warp_reduce_sum(tu);
        tg = warp_reduce_sum(tg);
        if (threadIdx.x == 0 && row < nrows_dst) {
            float g = tg / (1.0f + expf(-tg));
            g = min(g, limit);
            cdst[row] = max(-limit, min(limit, tu)) * g;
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
    static const bool disable_ug_r4 = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_MOE_UG_R4");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    if (!disable_ug_r4 && args.n_tokens_moe > 0 && args.n_tokens_moe <= MMVQ_MAX_BATCH_SIZE &&
            args.ids_data != nullptr && args.vx_u != nullptr && args.vx_g != nullptr &&
            args.unary_op == GGML_UNARY_OP_SILU && args.bias_u == nullptr && args.bias_g == nullptr &&
            (args.ncols_x % QK_K) == 0 && args.nrows_x >= 128) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc <= CC_TURING) {
            constexpr int ROWS_LOOP = 4;
            const int64_t nblocks = (args.nrows_x + ROWS_LOOP - 1) / ROWS_LOOP;
            const dim3 block_nums(nblocks, args.ne2, 1);
            const dim3 block_dims(WARP_SIZE, args.n_tokens_moe, 1);
            k_iq2s_moe_fused_ug_multi<ROWS_LOOP><<<block_nums, block_dims, 0, stream>>>(
                args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                args.ncols_x, args.nrows_x, args.nrows_dst,
                args.nb02, args.nb12, args.nb2, args.ids_nb0, args.n_tokens_moe,
                args.nb1_tok, args.nb2_tok, args.ids_nb1, args.limit);
            return;
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_IQ2_S>(args, stream);
}

