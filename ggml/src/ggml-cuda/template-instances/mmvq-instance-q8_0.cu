#include "../mmvq-templates.cuh"

// Coalesced 2-lanes-per-block (SUBWARP=16) Q8_0 MMVQ for short-K matrices (K=256, e.g. HC mix_up [256 -> 8192]):
// 2 consecutive lanes share each 32-element block_q8_0 (cutting sector replays vs 1-lane/block) while
// caching y (4 int32 + d8 per column) in registers across R=4 rows with zero barriers/smem.
template <int ncols_y, int R, int warps_per_block>
static __global__ void k_q80_subwarp16_coal(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst) {
    const int lane   = threadIdx.x;
    const int sub_id = lane >> 4;        // 0..1 (2 rows per warp)
    const int sl     = lane & 15;        // 0..15
    const int kbx    = sl >> 1;          // 0..7 (8 blocks for K=256)
    const int qi     = (sl & 1) * 4;     // 0 or 4
    const int row0   = ((blockIdx.x * warps_per_block + threadIdx.y) * 2 + sub_id) * R;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK8_0;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const block_q8_0 * bq_base = (const block_q8_0 *) vx;
    const block_q8_1 * y       = (const block_q8_1 *) vy;

    int u[ncols_y][4];
    float d8[ncols_y];
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
        const block_q8_1 * yj = &y[j * blocks_per_col_y + kbx];
        u[j][0] = get_int_b4(yj->qs, qi + 0);
        u[j][1] = get_int_b4(yj->qs, qi + 1);
        u[j][2] = get_int_b4(yj->qs, qi + 2);
        u[j][3] = get_int_b4(yj->qs, qi + 3);
        d8[j]   = __low2float(yj->ds);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row >= nrows_x) {
            break;
        }
        const block_q8_0 * bq = bq_base + (size_t) row * blocks_per_row_x + kbx;
        const int v0 = get_int_b2(bq->qs, qi + 0);
        const int v1 = get_int_b2(bq->qs, qi + 1);
        const int v2 = get_int_b2(bq->qs, qi + 2);
        const int v3 = get_int_b2(bq->qs, qi + 3);
        const float d0 = __half2float(bq->d);

#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            int s = 0;
            s = ggml_cuda_dp4a(v0, u[j][0], s);
            s = ggml_cuda_dp4a(v1, u[j][1], s);
            s = ggml_cuda_dp4a(v2, u[j][2], s);
            s = ggml_cuda_dp4a(v3, u[j][3], s);
            float val = (d0 * d8[j]) * float(s);
#pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                val += __shfl_xor_sync(0xffffffff, val, mask, 16);
            }
            if (sl == 0) {
                dst[j * nrows_dst + row] = val;
            }
        }
    }
}

template <int ncols_y>
static void launch_q80_shortk_ny(const mmvq_args & args, cudaStream_t stream) {
    constexpr int R = 4, W = 2;
    constexpr int rows_per_cta = 2 * W * R; // 16
    const int blocks = (args.nrows_x + rows_per_cta - 1) / rows_per_cta;
    k_q80_subwarp16_coal<ncols_y, R, W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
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

