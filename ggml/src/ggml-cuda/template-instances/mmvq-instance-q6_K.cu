#include "../mmvq-templates.cuh"

// Barrier-free warp-per-2-rows Q6_K MMVQ for massive vocab matrices (output.weight [248320 x 2048])
// at multi-column decode (ncols_y = 2..4):
// Eliminates inter-warp __syncthreads() and 2304 B shared memory while preserving exact 32-lane
// per-block Q6_K decomposition (cutting RTX 3080 output.weight ncols_y=3 from 748 us -> 642 us).
template <int ncols_y, int warps_per_block>
static __global__ void k_q6k_warp_2rows_32(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst) {
    const int lane    = threadIdx.x; // 0..31 -> kqs
    const int warp_id = threadIdx.y;
    const int row0    = (blockIdx.x * warps_per_block + warp_id) * 2;
    if (row0 >= nrows_x) {
        return;
    }
    const int row1 = min(row0 + 1, nrows_x - 1);

    const int blocks_per_row_x = ncols_x / QK_K;
    const int blocks_per_col_y = nrows_y / QK8_1;

    const int bq8_offset   = 2 * QR6_K * (lane / (QI6_K / 2)) + (lane % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (lane / (QI6_K / 2)) + (lane % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((lane % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_idx       = (QI6_K / 4) * (lane / (QI6_K / 2)) + lane % (QI6_K / 4);
    const int q8_iqs       = lane % QI8_1;

    const block_q6_K * bq_base = (const block_q6_K *) vx;
    const block_q8_1 * y       = (const block_q8_1 *) vy;

    float acc0[ncols_y] = {};
    float acc1[ncols_y] = {};

    for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
        const int kby = kbx * (QK_K / QK8_1);
        const block_q6_K * bq0 = bq_base + (size_t) row0 * blocks_per_row_x + kbx;
        const block_q6_K * bq1 = bq_base + (size_t) row1 * blocks_per_row_x + kbx;

        const int vl0 = get_int_b2(bq0->ql, lane);
        const int vh0 = get_int_b2(bq0->qh, qh_idx) >> vh_shift;
        const int vi0_r0 = __vsubss4((vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x30303030), 0x20202020);
        const int vi1_r0 = __vsubss4(((vl0 >> 4) & 0x0F0F0F0F) | (vh0 & 0x30303030), 0x20202020);
        const int sc0_r0 = (int) bq0->scales[scale_offset + 0];
        const int sc1_r0 = (int) bq0->scales[scale_offset + 4];
        const float d0_f = __half2float(bq0->d);

        const int vl1 = get_int_b2(bq1->ql, lane);
        const int vh1 = get_int_b2(bq1->qh, qh_idx) >> vh_shift;
        const int vi0_r1 = __vsubss4((vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x30303030), 0x20202020);
        const int vi1_r1 = __vsubss4(((vl1 >> 4) & 0x0F0F0F0F) | (vh1 & 0x30303030), 0x20202020);
        const int sc0_r1 = (int) bq1->scales[scale_offset + 0];
        const int sc1_r1 = (int) bq1->scales[scale_offset + 4];
        const float d1_f = __half2float(bq1->d);

#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = &y[j * blocks_per_col_y + kby + bq8_offset];
            const int u0 = get_int_b4(yj[0].qs, q8_iqs);
            const int u1 = get_int_b4(yj[2].qs, q8_iqs);
            const float d8_0 = __low2float(yj[0].ds);
            const float d8_1 = __low2float(yj[2].ds);

            acc0[j] += d0_f * (d8_0 * float(ggml_cuda_dp4a(vi0_r0, u0, 0) * sc0_r0)
                             + d8_1 * float(ggml_cuda_dp4a(vi1_r0, u1, 0) * sc1_r0));
            acc1[j] += d1_f * (d8_0 * float(ggml_cuda_dp4a(vi0_r1, u0, 0) * sc0_r1)
                             + d8_1 * float(ggml_cuda_dp4a(vi1_r1, u1, 0) * sc1_r1));
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
        const float sum0 = warp_reduce_sum(acc0[j]);
        const float sum1 = warp_reduce_sum(acc1[j]);
        if (lane == 0) {
            dst[j * nrows_dst + row0] = sum0;
            if (row0 + 1 < nrows_x) {
                dst[j * nrows_dst + row0 + 1] = sum1;
            }
        }
    }
}

void mul_mat_vec_q6_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    if (args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g == nullptr && args.bias_u == nullptr &&
            args.ne2 == 1 && args.nrows_x >= 32768 &&
            (args.ncols_x % QK_K) == 0 &&
            args.ncols_y >= 2 && args.ncols_y <= 4) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            constexpr int W = 2;
            const int blocks = (args.nrows_x + 2 * W - 1) / (2 * W);
            const dim3 block_dims(WARP_SIZE, W, 1);
            const dim3 block_nums(blocks, 1, 1);
            switch (args.ncols_y) {
                case 2:
                    k_q6k_warp_2rows_32<2, W><<<block_nums, block_dims, 0, stream>>>(
                        args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
                    return;
                case 3:
                    k_q6k_warp_2rows_32<3, W><<<block_nums, block_dims, 0, stream>>>(
                        args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
                    return;
                case 4:
                    k_q6k_warp_2rows_32<4, W><<<block_nums, block_dims, 0, stream>>>(
                        args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
                    return;
            }
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_Q6_K>(args, stream);
}

