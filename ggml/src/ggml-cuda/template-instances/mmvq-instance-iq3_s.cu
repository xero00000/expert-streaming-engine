#include "../mmvq-templates.cuh"

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1_smem_u(
        const block_iq3_s * __restrict__ bq3, const int u[8], const float d8,
        const int iqs, const uint32_t * __restrict__ s_grid) {
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t g1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const uint32_t sp = signs_packed_8[l0 / 2];
        const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
        const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
        sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
        sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return (__half2float(bq3->d) * d8) * sumi;
}

// Same-expert 4-warp/CTA subwarp16 MoE down kernel for K=512 (2 superblocks):
// All W warps (2*W subwarps) operate on the SAME (token_idx, ie) expert for contiguous
// DRAM row-buffer locality, 1x y L1 footprint, and balanced 4-subpartition occupancy.
template <int ROWS_LOOP, int W>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(W * WARP_SIZE, 1)
#endif
static __global__ void k_iq3s_moe_subwarp16_same_exp(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const char * __restrict__ ids_data, const void * __restrict__ bias,
        const int ncols_x, const int nrows_x, const int nrows_dst,
        const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
        const int64_t ids_nb0, const int64_t bias_nb1,
        const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1) {

    __shared__ uint32_t s_grid[512];
    const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int flat_nth = W * WARP_SIZE;
    for (int idx = flat_tid; idx < 512; idx += flat_nth) {
        s_grid[idx] = iq3s_grid[idx];
    }
    __syncthreads();

    const int token_idx  = blockIdx.z;
    const int ie         = blockIdx.y;
    const int subwarp_id = threadIdx.x >> 4;   // 0..1
    const int sub_lane   = threadIdx.x & 15;   // 0..15
    const int base_row   = ((blockIdx.x * W + threadIdx.y) * ROWS_LOOP) * 2 + subwarp_id;
    if (base_row >= nrows_x) {
        return;
    }

    float * cdst = (float *)((char *) dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 == -2) {
        return; // hit-preserve sentinel: keep Pass-1 / prior micro-pass output
    }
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

    const block_iq3_s * cx = (const block_iq3_s *)((const char *) vx + i02 * nb02);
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
        float tmp = vec_dot_iq3_s_q8_1_smem_u(cx + (size_t) row * blocks_per_row_x + kbx, u, d8, iqs, s_grid);

#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 16);
        }
        if (sub_lane == 0 && row < nrows_dst) {
            cdst[row] = tmp + (b ? b[row] : 0.0f);
        }
    }
}

// Same-expert 4-warp/CTA fused up+gate MoE kernel for IQ3_S:
// All W warps compute consecutive rows of the SAME (token_idx, ie) expert, sharing 2 KB s_grid
// and y (either cached in registers for K=2048 on Turing, or loaded once per (row, kbx) for u+g).
template <int ROWS_LOOP, int W, bool CACHE_Y_REG>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(W * WARP_SIZE, 1)
#endif
static __global__ void k_iq3s_moe_fused_ug_same_exp(
        const void * __restrict__ vup, const void * __restrict__ vgate,
        const void * __restrict__ vy, float * __restrict__ dst,
        const char * __restrict__ ids_data,
        const int ncols_x, const int nrows_x, const int nrows_dst,
        const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
        const int64_t ids_nb0,
        const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1,
        const float limit) {
    __shared__ uint32_t s_grid[512];
    const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int flat_nth = W * WARP_SIZE;
    for (int idx = flat_tid; idx < 512; idx += flat_nth) {
        s_grid[idx] = iq3s_grid[idx];
    }
    __syncthreads();

    const int token_idx = blockIdx.z;
    const int ie        = blockIdx.y;
    const int row0      = (blockIdx.x * W + threadIdx.y) * ROWS_LOOP;
    if (row0 >= nrows_x) {
        return;
    }

    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_IQ3_S>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_IQ3_S>::qi;
    constexpr int vdr = get_vdr_mmvq(GGML_TYPE_IQ3_S);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi; // 4

    const int blocks_per_row_x = ncols_x / qk;

    float * cdst = (float *)((char *) dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 == -2) {
        return; // hit-preserve sentinel: keep Pass-1 / prior micro-pass output
    }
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

    const block_iq3_s * cx_u = (const block_iq3_s *)((const char *) vup   + i02 * nb02);
    const block_iq3_s * cx_g = (const block_iq3_s *)((const char *) vgate + i02 * nb02);
    const block_q8_1 * y     = (const block_q8_1 *)((const char *) vy + token_idx * nb1_tok + ie * nb12);
    const int kbx_start = threadIdx.x / (qi / vdr);
    const int kqs       = vdr * (threadIdx.x % (qi / vdr));

    if constexpr (CACHE_Y_REG) {
        // Specialized for K=2048 (blocks_per_row_x == 8 = 2 iterations per thread):
        int u0[8], u1[8];
        const block_q8_1 * yb0 = &y[kbx_start * (qk / QK8_1) + kqs / 2];
        const block_q8_1 * yb1 = &y[(kbx_start + 4) * (qk / QK8_1) + kqs / 2];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            u0[l] = get_int_b4(yb0->qs, l);
            u1[l] = get_int_b4(yb1->qs, l);
        }
        const float d80 = __low2float(yb0->ds);
        const float d81 = __low2float(yb1->ds);

#pragma unroll 1
        for (int r = 0; r < ROWS_LOOP; ++r) {
            const int row = row0 + r;
            if (row >= nrows_x) {
                break;
            }
            const size_t roff = (size_t) row * blocks_per_row_x;
            float tu = vec_dot_iq3_s_q8_1_smem_u(cx_u + roff + kbx_start,     u0, d80, kqs, s_grid)
                     + vec_dot_iq3_s_q8_1_smem_u(cx_u + roff + kbx_start + 4, u1, d81, kqs, s_grid);
            float tg = vec_dot_iq3_s_q8_1_smem_u(cx_g + roff + kbx_start,     u0, d80, kqs, s_grid)
                     + vec_dot_iq3_s_q8_1_smem_u(cx_g + roff + kbx_start + 4, u1, d81, kqs, s_grid);
            tu = warp_reduce_sum(tu);
            tg = warp_reduce_sum(tg);
            if (threadIdx.x == 0 && row < nrows_dst) {
                float g = tg / (1.0f + expf(-tg));
                g = min(g, limit);
                cdst[row] = max(-limit, min(limit, tu)) * g;
            }
        }
    } else {
#pragma unroll 1
        for (int r = 0; r < ROWS_LOOP; ++r) {
            const int row = row0 + r;
            if (row >= nrows_x) {
                break;
            }
            float tu = 0.0f;
            float tg = 0.0f;
            const size_t roff = (size_t) row * blocks_per_row_x;
            for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const block_q8_1 * yblk = &y[kbx * (qk / QK8_1) + kqs / 2];
                int u[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    u[l] = get_int_b4(yblk->qs, l);
                }
                const float d8 = __low2float(yblk->ds);
                tu += vec_dot_iq3_s_q8_1_smem_u(cx_u + roff + kbx, u, d8, kqs, s_grid);
                tg += vec_dot_iq3_s_q8_1_smem_u(cx_g + roff + kbx, u, d8, kqs, s_grid);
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
}

void mul_mat_vec_iq3_s_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    static const bool disable_ug_r4 = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_MOE_UG_R4");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    if (!disable_ug_r4 && args.n_tokens_moe > 0 && args.ids_data != nullptr &&
            !(args.vx_u && args.vx_g && args.unary_op != GGML_UNARY_OP_COUNT) &&
            args.ncols_x == 2 * QK_K && args.nrows_x >= 256) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        const int nsm = ggml_cuda_info().devices[dev].nsm;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            constexpr int W = 4;
            if (cc <= CC_TURING || nsm < 56) {
                constexpr int R = 4;
                const int64_t nblocks = (args.nrows_x + 2 * W * R - 1) / (2 * W * R);
                k_iq3s_moe_subwarp16_same_exp<R, W><<<dim3(nblocks, args.ne2, args.n_tokens_moe), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                    args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                    args.nb1_tok, args.nb2_tok, args.ids_nb1);
            } else {
                constexpr int R = 2;
                const int64_t nblocks = (args.nrows_x + 2 * W * R - 1) / (2 * W * R);
                k_iq3s_moe_subwarp16_same_exp<R, W><<<dim3(nblocks, args.ne2, args.n_tokens_moe), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                    args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                    args.nb1_tok, args.nb2_tok, args.ids_nb1);
            }
            return;
        }
    }
    if (!disable_ug_r4 && args.n_tokens_moe > 0 && args.n_tokens_moe <= MMVQ_MAX_BATCH_SIZE &&
            args.ids_data != nullptr && args.vx_u != nullptr && args.vx_g != nullptr &&
            args.unary_op == GGML_UNARY_OP_SILU && args.bias_u == nullptr && args.bias_g == nullptr &&
            (args.ncols_x % QK_K) == 0 && args.nrows_x >= 128) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            constexpr int W = 4;
            if (cc <= CC_TURING) {
                constexpr int R = 4;
                const int64_t nblocks = (args.nrows_x + W * R - 1) / (W * R);
                if (args.ncols_x == 8 * QK_K) {
                    k_iq3s_moe_fused_ug_same_exp<R, W, true><<<dim3(nblocks, args.ne2, args.n_tokens_moe), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                        args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                        args.ncols_x, args.nrows_x, args.nrows_dst,
                        args.nb02, args.nb12, args.nb2, args.ids_nb0,
                        args.nb1_tok, args.nb2_tok, args.ids_nb1, args.limit);
                } else {
                    k_iq3s_moe_fused_ug_same_exp<R, W, false><<<dim3(nblocks, args.ne2, args.n_tokens_moe), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                        args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                        args.ncols_x, args.nrows_x, args.nrows_dst,
                        args.nb02, args.nb12, args.nb2, args.ids_nb0,
                        args.nb1_tok, args.nb2_tok, args.ids_nb1, args.limit);
                }
            } else {
                constexpr int R = 2;
                const int64_t nblocks = (args.nrows_x + W * R - 1) / (W * R);
                k_iq3s_moe_fused_ug_same_exp<R, W, false><<<dim3(nblocks, args.ne2, args.n_tokens_moe), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                    args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.nb1_tok, args.nb2_tok, args.ids_nb1, args.limit);
            }
            return;
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_IQ3_S>(args, stream);
}
