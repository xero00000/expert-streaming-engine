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
            if (sl == 0 && row < nrows_dst) {
                dst[j * nrows_dst + row] = val;
            }
        }
    }
}

// Coalesced 2-lanes-per-block warp-per-row Q8_0 MMVQ for K=512 (16 blocks = 1 pass, zero barriers/smem),
// e.g. shared-expert down projection [512 -> 2048].
template <int ncols_y, int R, int warps_per_block>
static __global__ void k_q80_k512_coal(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst) {
    const int lane = threadIdx.x;
    const int kbx  = lane >> 1;      // 0..15
    const int qi   = (lane & 1) * 4; // 0 or 4
    const int row0 = (blockIdx.x * warps_per_block + threadIdx.y) * R;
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
            float val = warp_reduce_sum((d0 * d8[j]) * float(s));
            if (lane == 0 && row < nrows_dst) {
                dst[j * nrows_dst + row] = val;
            }
        }
    }
}

// Barrier-free 4-lanes/block fused up+gate SILU Q8_0 kernel (Turing): zero smem, zero barriers,
// 2 warps/CTA = 2 rows/CTA, reading y once for both up and gate.
template <int ncols_y, int warps_per_block>
static __global__ void k_q80_fused_ug_4l(
        const void * __restrict__ vup,
        const void * __restrict__ vgate,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst,
        const float limit) {
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * warps_per_block + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    const int kbx0 = lane >> 2;      // 0..7
    const int qi   = (lane & 3) * 2; // 0,2,4,6

    const int blocks_per_row_x = ncols_x / QK8_0;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const block_q8_0 * ru = (const block_q8_0 *) vup   + (size_t) row * blocks_per_row_x;
    const block_q8_0 * rg = (const block_q8_0 *) vgate + (size_t) row * blocks_per_row_x;
    const block_q8_1 * y  = (const block_q8_1 *) vy;

    float acc_u[ncols_y] = {};
    float acc_g[ncols_y] = {};
    for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += 8) {
        const block_q8_0 * bu = ru + kbx;
        const block_q8_0 * bg = rg + kbx;
        const int vu0 = get_int_b2(bu->qs, qi + 0);
        const int vu1 = get_int_b2(bu->qs, qi + 1);
        const float du = __half2float(bu->d);

        const int vg0 = get_int_b2(bg->qs, qi + 0);
        const int vg1 = get_int_b2(bg->qs, qi + 1);
        const float dg = __half2float(bg->d);

#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = &y[j * blocks_per_col_y + kbx];
            const int u0 = get_int_b4(yj->qs, qi + 0);
            const int u1 = get_int_b4(yj->qs, qi + 1);
            const float d8 = __low2float(yj->ds);

            int su = ggml_cuda_dp4a(vu0, u0, 0);
            su     = ggml_cuda_dp4a(vu1, u1, su);
            acc_u[j] += (du * d8) * float(su);

            int sg = ggml_cuda_dp4a(vg0, u0, 0);
            sg     = ggml_cuda_dp4a(vg1, u1, sg);
            acc_g[j] += (dg * d8) * float(sg);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
        const float su = warp_reduce_sum(acc_u[j]);
        const float sg = warp_reduce_sum(acc_g[j]);
        if (lane == 0 && row < nrows_dst) {
            float g = sg / (1.0f + expf(-sg));
            g = min(g, limit);
            dst[j * nrows_dst + row] = max(-limit, min(limit, su)) * g;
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

template <int ncols_y>
static void launch_q80_k512_ny(const mmvq_args & args, int cc, cudaStream_t stream) {
    if (cc <= CC_TURING) {
        constexpr int R = 4, W = 2;
        const int blocks = (args.nrows_x + R * W - 1) / (R * W);
        k_q80_k512_coal<ncols_y, R, W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
            args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
    } else {
        constexpr int R = 2, W = 4;
        const int blocks = (args.nrows_x + R * W - 1) / (R * W);
        k_q80_k512_coal<ncols_y, R, W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
            args.vx_u, args.vy, args.dst, args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
    }
}

template <int ncols_y>
static void launch_q80_fused_ug_ny(const mmvq_args & args, cudaStream_t stream) {
    constexpr int W = 2;
    const int blocks = (args.nrows_x + W - 1) / W;
    k_q80_fused_ug_4l<ncols_y, W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
        args.vx_u, args.vx_g, args.vy, args.dst,
        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.limit);
}

void mul_mat_vec_q8_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    static const bool disable_shexp = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_Q80_SHEXP");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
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
    if (!disable_shexp && args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g == nullptr && args.bias_u == nullptr &&
            args.ne2 == 1 && args.ncols_x == 512 && args.nrows_x >= 512 &&
            args.ncols_y >= 1 && args.ncols_y <= 4) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            switch (args.ncols_y) {
                case 1: launch_q80_k512_ny<1>(args, cc, stream); return;
                case 2: launch_q80_k512_ny<2>(args, cc, stream); return;
                case 3: launch_q80_k512_ny<3>(args, cc, stream); return;
                case 4: launch_q80_k512_ny<4>(args, cc, stream); return;
            }
        }
    }
    if (!disable_shexp && args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g != nullptr && args.unary_op == GGML_UNARY_OP_SILU &&
            args.bias_u == nullptr && args.bias_g == nullptr &&
            args.ne2 == 1 && (args.ncols_x % QK8_0) == 0 && args.ncols_x >= 1024 &&
            args.nrows_x >= 128 && args.nrows_x <= 2048 &&
            args.ncols_y >= 1 && args.ncols_y <= 4) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc <= CC_TURING) {
            switch (args.ncols_y) {
                case 1: launch_q80_fused_ug_ny<1>(args, stream); return;
                case 2: launch_q80_fused_ug_ny<2>(args, stream); return;
                case 3: launch_q80_fused_ug_ny<3>(args, stream); return;
                case 4: launch_q80_fused_ug_ny<4>(args, stream); return;
            }
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_Q8_0>(args, stream);
}
