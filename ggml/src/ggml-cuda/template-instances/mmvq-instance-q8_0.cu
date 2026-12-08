#include "../mmvq-templates.cuh"

// Full-block subwarp Q8_0 MMVQ for short-K matrices (K=256 -> SUBWARP=8, e.g. HC mix_up [256 -> 8192]):
// Each thread processes an entire 32-element block_q8_0 (8 dp4a into one int32 sumi -> 4x fewer
// scale loads & FP32 ops than 4-threads/block) and reuses y across R=4 rows with zero barriers/smem.
template <int ncols_y, int SUBWARP, int R, int warps_per_block>
static __global__ void k_q80_subwarp_fullblk(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane / SUBWARP;
    const int sub_lane = lane % SUBWARP;
    constexpr int subs_per_warp = WARP_SIZE / SUBWARP;
    const int row0 = ((blockIdx.x * warps_per_block + threadIdx.y) * subs_per_warp + sub_id) * R;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK8_0;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const block_q8_0 * bq_base = (const block_q8_0 *) vx;
    const block_q8_1 * y       = (const block_q8_1 *) vy;

    float acc[ncols_y][R] = {};
    for (int kbx = sub_lane; kbx < blocks_per_row_x; kbx += SUBWARP) {
        int v[R][8];
        float d0[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0 * bq = bq_base + (size_t) min(row0 + r, nrows_x - 1) * blocks_per_row_x + kbx;
            d0[r] = __half2float(bq->d);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[r][k] = get_int_b2(bq->qs, k);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = &y[j * blocks_per_col_y + kbx];
            const int * yp = (const int *) yj->qs;
            const float d8 = __low2float(yj->ds);
            const int u0 = yp[0], u1 = yp[1], u2 = yp[2], u3 = yp[3];
            const int u4 = yp[4], u5 = yp[5], u6 = yp[6], u7 = yp[7];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s = 0;
                s = ggml_cuda_dp4a(v[r][0], u0, s);
                s = ggml_cuda_dp4a(v[r][1], u1, s);
                s = ggml_cuda_dp4a(v[r][2], u2, s);
                s = ggml_cuda_dp4a(v[r][3], u3, s);
                s = ggml_cuda_dp4a(v[r][4], u4, s);
                s = ggml_cuda_dp4a(v[r][5], u5, s);
                s = ggml_cuda_dp4a(v[r][6], u6, s);
                s = ggml_cuda_dp4a(v[r][7], u7, s);
                acc[j][r] += (d0[r] * d8) * float(s);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float val = acc[j][r];
#pragma unroll
            for (int mask = SUBWARP / 2; mask >= 1; mask >>= 1) {
                val += __shfl_xor_sync(0xffffffff, val, mask, SUBWARP);
            }
            if (sub_lane == 0 && row0 + r < nrows_x) {
                dst[j * nrows_dst + row0 + r] = val;
            }
        }
    }
}

template <int ncols_y>
static void launch_q80_shortk_ny(const mmvq_args & args, cudaStream_t stream) {
    constexpr int R = 4, W = 2, S = 8;
    constexpr int rows_per_cta = (WARP_SIZE / S) * W * R; // 32
    const int blocks = (args.nrows_x + rows_per_cta - 1) / rows_per_cta;
    k_q80_subwarp_fullblk<ncols_y, S, R, W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
        args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
}

void mul_mat_vec_q8_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    if (args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g == nullptr && args.bias_u == nullptr &&
            args.ne2 == 1 && args.ncols_x == 256 && args.nrows_x >= 1024 &&
            args.ncols_y >= 1 && args.ncols_y <= 4) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            switch (args.ncols_y) {
                case 1: launch_q80_shortk_ny<1>(args, stream); return;
                case 2: launch_q80_shortk_ny<2>(args, stream); return;
                case 3: launch_q80_shortk_ny<3>(args, stream); return;
                case 4: launch_q80_shortk_ny<4>(args, stream); return;
            }
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_Q8_0>(args, stream);
}

