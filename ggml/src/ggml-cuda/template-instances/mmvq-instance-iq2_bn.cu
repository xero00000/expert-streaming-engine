#include "../iqk_mmvq_templates.cuh"

__device__ __forceinline__ void vec_dot_iq2_bn_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    float scale = *(const float *)vbq;
    const block_iq2_bn * bq2 = (const block_iq2_bn *)((const char *)vbq + sizeof(float)) + kbx;

    // iqs is 0 or 1

#if __CUDA_ARCH__ >= MIN_CC_DP4A // lowest compute capability for integer intrinsics
    auto qs  = (const int *)bq2->qs + 2*iqs;
    auto q8l = (const int *)bq8_1[0].qs + 2*iqs;
    auto q8h = (const int *)bq8_1[1].qs + 2*iqs;
    int sumi1 = 0, sumi2 = 0, sumi3 = 0, sumi4 = 0;
    for (int j = 0; j < 2; ++j) {
        int vl = qs[j];
        int vh = qs[j] >> 4;
        sumi1 = ggml_cuda_dp4a(vl & 0x03030303, q8l[j+0], sumi1);
        sumi2 = ggml_cuda_dp4a(vl & 0x0c0c0c0c, q8l[j+4], sumi2);
        sumi3 = ggml_cuda_dp4a(vh & 0x03030303, q8h[j+0], sumi3);
        sumi4 = ggml_cuda_dp4a(vh & 0x0c0c0c0c, q8h[j+4], sumi4);
    }
    auto d8l = __half22float2(bq8_1[0].ds);
    auto d8h = __half22float2(bq8_1[1].ds);
    *result += scale * (d8l.x * (sumi1 + 0.25f*sumi2) + d8h.x * (sumi3 + 0.25f * sumi4) - 0.5f*d8l.y - 0.5f*d8h.y);
#else
    int sumi1 = 0, sumi2 = 0, sumi3 = 0, sumi4 = 0;
    auto q8l = bq8_1[0].qs + 8*iqs;
    auto q8h = bq8_1[1].qs + 8*iqs;
    auto qs  = bq2->qs + 8*iqs;
    for (int j = 0; j < 8; ++j) {
        sumi1 += q8l[j+ 0] * (qs[j] & 0x03);
        sumi2 += q8l[j+16] * (qs[j] & 0x0c);
        sumi3 += q8h[j+ 0] * (qs[j] & 0x30);
        sumi4 += q8h[j+16] * (qs[j] & 0xc0);
    }
    auto d8l = __half22float2(bq8_1[0].ds);
    auto d8h = __half22float2(bq8_1[1].ds);
    *result += scale * (d8l.x * (sumi1 + 0.25f*sumi2) + 0.0625f * d8h.x*(sumi3 + 0.25f*sumi4) - 0.5f*d8l.y - 0.5f*d8h.y);
#endif
}

__device__ __forceinline__ void vec_dot_pq2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_pq2_0 * bq = (const block_pq2_0 *) vbq + kbx;

    // iqs selects which of the 4 chunks of 32 elements of the 128-element block to process (0-3)
    const float       d2 = bq->d;
    const int16_t   * qs = (const int16_t *) bq->qs + iqs * 4;
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

#if __CUDA_ARCH__ >= MIN_CC_DP4A // lowest compute capability for integer intrinsics
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = ((const int *) bq8_1_chunk->qs)[2*j + 0];
        const int v  = ((const int *) bq8_1_chunk->qs)[2*j + 1];

        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);

        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    *result += d2 * d8 * sumi;
#else
    int sumi = 0;
    for (int j = 0; j < 8; ++j) {
        sumi += bq8_1_chunk->qs[4*j + 0] * (((bq->qs[8*iqs + j] >> 0) & 0x03) - 1);
        sumi += bq8_1_chunk->qs[4*j + 1] * (((bq->qs[8*iqs + j] >> 2) & 0x03) - 1);
        sumi += bq8_1_chunk->qs[4*j + 2] * (((bq->qs[8*iqs + j] >> 4) & 0x03) - 1);
        sumi += bq8_1_chunk->qs[4*j + 3] * (((bq->qs[8*iqs + j] >> 6) & 0x03) - 1);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    *result += d2 * d8 * sumi;
#endif
}

void mul_mat_vec_iq2_bn_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_BN, 1, vec_dot_iq2_bn_q8_1>(args, stream);
}

// Barrier-free warp-multi-row PQ2_0 MMVQ:
// - 1 warp (32 lanes) owns rows_per_warp rows and processes 8 PQ2_0 blocks (1024 elems) per iter,
//   eliminating inter-warp __syncthreads(), shared memory, and idle lanes on 5120/6144/17408 dims.
// - Loads each 32-element Q8_1 block once into registers and reuses it across rows_per_warp rows.
template <int ncols_y, int rows_per_warp, int warps_per_block>
static __global__ void k_pq2_0_warp_mmvq(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const float * __restrict__ bias,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_y,
        const int nrows_dst) {
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int row0    = (blockIdx.x * warps_per_block + warp_id) * rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK_PQ2_0;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const int iqs = lane & 3;

    const block_pq2_0 * bq_base = (const block_pq2_0 *) vx;
    const block_q8_1  * y       = (const block_q8_1  *) vy;

    const block_pq2_0 * row_ptr[rows_per_warp];
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        row_ptr[r] = bq_base + (size_t) min(row0 + r, nrows_x - 1) * blocks_per_row_x;
    }

    float acc[ncols_y][rows_per_warp] = {};

    for (int kbx = lane >> 2; kbx < blocks_per_row_x; kbx += 8) {
        const int kby = kbx * 4 + iqs;
        if constexpr (ncols_y == 1) {
            const block_q8_1 * y0 = y + kby;
            const int * yq = (const int *) y0->qs;
            const int u0 = yq[0], u1 = yq[1], u2 = yq[2], u3 = yq[3];
            const int u4 = yq[4], u5 = yq[5], u6 = yq[6], u7 = yq[7];
            const float d8 = __low2float(y0->ds);

#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                const block_pq2_0 * bq = row_ptr[r] + kbx;
                const uint16_t * qs = (const uint16_t *) bq->qs + iqs * 4;
                const int q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
                const float d2 = bq->d;

                int sumi = 0;
#if __CUDA_ARCH__ >= MIN_CC_DP4A
                {
                    const int qe = __byte_perm(0x020100FF, 0x020100FF, q0 >> 0);
                    const int qo = __byte_perm(0x020100FF, 0x020100FF, q0 >> 2);
                    sumi = ggml_cuda_dp4a(u0, __byte_perm(qe, qo, 0x5140), sumi);
                    sumi = ggml_cuda_dp4a(u1, __byte_perm(qe, qo, 0x7362), sumi);
                }
                {
                    const int qe = __byte_perm(0x020100FF, 0x020100FF, q1 >> 0);
                    const int qo = __byte_perm(0x020100FF, 0x020100FF, q1 >> 2);
                    sumi = ggml_cuda_dp4a(u2, __byte_perm(qe, qo, 0x5140), sumi);
                    sumi = ggml_cuda_dp4a(u3, __byte_perm(qe, qo, 0x7362), sumi);
                }
                {
                    const int qe = __byte_perm(0x020100FF, 0x020100FF, q2 >> 0);
                    const int qo = __byte_perm(0x020100FF, 0x020100FF, q2 >> 2);
                    sumi = ggml_cuda_dp4a(u4, __byte_perm(qe, qo, 0x5140), sumi);
                    sumi = ggml_cuda_dp4a(u5, __byte_perm(qe, qo, 0x7362), sumi);
                }
                {
                    const int qe = __byte_perm(0x020100FF, 0x020100FF, q3 >> 0);
                    const int qo = __byte_perm(0x020100FF, 0x020100FF, q3 >> 2);
                    sumi = ggml_cuda_dp4a(u6, __byte_perm(qe, qo, 0x5140), sumi);
                    sumi = ggml_cuda_dp4a(u7, __byte_perm(qe, qo, 0x7362), sumi);
                }
#else
                for (int jj = 0; jj < 8; ++jj) {
                    sumi += y0->qs[4*jj + 0] * (((bq->qs[8*iqs + jj] >> 0) & 0x03) - 1);
                    sumi += y0->qs[4*jj + 1] * (((bq->qs[8*iqs + jj] >> 2) & 0x03) - 1);
                    sumi += y0->qs[4*jj + 2] * (((bq->qs[8*iqs + jj] >> 4) & 0x03) - 1);
                    sumi += y0->qs[4*jj + 3] * (((bq->qs[8*iqs + jj] >> 6) & 0x03) - 1);
                }
#endif
                acc[0][r] += d2 * d8 * sumi;
            }
        } else {
            // Multi-column decode (ncols_y = 2..8): unpack each weight row once and apply to all columns.
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                const block_pq2_0 * bq = row_ptr[r] + kbx;
                const uint16_t * qs = (const uint16_t *) bq->qs + iqs * 4;
                const float d2 = bq->d;
#if __CUDA_ARCH__ >= MIN_CC_DP4A
                int wq[8];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int q  = qs[jj];
                    const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
                    const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
                    wq[2*jj + 0] = __byte_perm(qe, qo, 0x5140);
                    wq[2*jj + 1] = __byte_perm(qe, qo, 0x7362);
                }
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const block_q8_1 * yj = y + j * blocks_per_col_y + kby;
                    const int * yq = (const int *) yj->qs;
                    int sumi = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sumi = ggml_cuda_dp4a(yq[k], wq[k], sumi);
                    }
                    acc[j][r] += d2 * __low2float(yj->ds) * sumi;
                }
#else
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const block_q8_1 * yj = y + j * blocks_per_col_y + kby;
                    int sumi = 0;
                    for (int jj = 0; jj < 8; ++jj) {
                        sumi += yj->qs[4*jj + 0] * (((bq->qs[8*iqs + jj] >> 0) & 0x03) - 1);
                        sumi += yj->qs[4*jj + 1] * (((bq->qs[8*iqs + jj] >> 2) & 0x03) - 1);
                        sumi += yj->qs[4*jj + 2] * (((bq->qs[8*iqs + jj] >> 4) & 0x03) - 1);
                        sumi += yj->qs[4*jj + 3] * (((bq->qs[8*iqs + jj] >> 6) & 0x03) - 1);
                    }
                    acc[j][r] += d2 * __low2float(yj->ds) * sumi;
                }
#endif
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            const float sum = warp_reduce_sum(acc[j][r]);
            if (lane == 0 && (row0 + r < nrows_dst)) {
                dst[j * nrows_dst + row0 + r] = bias ? sum + bias[row0 + r] : sum;
            }
        }
    }
}

template <int warps_per_block>
static __global__ void k_pq2_0_warp_fused_up_gate_1(
        const void * __restrict__ vup,
        const void * __restrict__ vgate,
        const void * __restrict__ vy,
        const float * __restrict__ bias_u,
        const float * __restrict__ bias_g,
        float * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int nrows_dst,
        const ggml_unary_op unary_op,
        const float limit) {
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int row     = blockIdx.x * warps_per_block + warp_id;
    if (row >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK_PQ2_0;
    const int iqs = lane & 3;

    const block_pq2_0 * row_u = (const block_pq2_0 *) vup   + (size_t) row * blocks_per_row_x;
    const block_pq2_0 * row_g = (const block_pq2_0 *) vgate + (size_t) row * blocks_per_row_x;
    const block_q8_1  * y     = (const block_q8_1  *) vy;

    float acc_u = 0.0f;
    float acc_g = 0.0f;

    for (int kbx = lane >> 2; kbx < blocks_per_row_x; kbx += 8) {
        const int kby = kbx * 4 + iqs;
        const block_q8_1 * y0 = y + kby;
        const int * yq = (const int *) y0->qs;
        const int u0 = yq[0], u1 = yq[1], u2 = yq[2], u3 = yq[3];
        const int u4 = yq[4], u5 = yq[5], u6 = yq[6], u7 = yq[7];
        const float d8 = __low2float(y0->ds);

        auto dot_row = [&](const block_pq2_0 * rp) -> float {
            const block_pq2_0 * bq = rp + kbx;
            const uint16_t * qs = (const uint16_t *) bq->qs + iqs * 4;
            const int q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
            const float d2 = bq->d;
            int sumi = 0;
#if __CUDA_ARCH__ >= MIN_CC_DP4A
            {
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q0 >> 0);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q0 >> 2);
                sumi = ggml_cuda_dp4a(u0, __byte_perm(qe, qo, 0x5140), sumi);
                sumi = ggml_cuda_dp4a(u1, __byte_perm(qe, qo, 0x7362), sumi);
            }
            {
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q1 >> 0);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q1 >> 2);
                sumi = ggml_cuda_dp4a(u2, __byte_perm(qe, qo, 0x5140), sumi);
                sumi = ggml_cuda_dp4a(u3, __byte_perm(qe, qo, 0x7362), sumi);
            }
            {
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q2 >> 0);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q2 >> 2);
                sumi = ggml_cuda_dp4a(u4, __byte_perm(qe, qo, 0x5140), sumi);
                sumi = ggml_cuda_dp4a(u5, __byte_perm(qe, qo, 0x7362), sumi);
            }
            {
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q3 >> 0);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q3 >> 2);
                sumi = ggml_cuda_dp4a(u6, __byte_perm(qe, qo, 0x5140), sumi);
                sumi = ggml_cuda_dp4a(u7, __byte_perm(qe, qo, 0x7362), sumi);
            }
#else
            for (int jj = 0; jj < 8; ++jj) {
                sumi += y0->qs[4*jj + 0] * (((bq->qs[8*iqs + jj] >> 0) & 0x03) - 1);
                sumi += y0->qs[4*jj + 1] * (((bq->qs[8*iqs + jj] >> 2) & 0x03) - 1);
                sumi += y0->qs[4*jj + 2] * (((bq->qs[8*iqs + jj] >> 4) & 0x03) - 1);
                sumi += y0->qs[4*jj + 3] * (((bq->qs[8*iqs + jj] >> 6) & 0x03) - 1);
            }
#endif
            return d2 * d8 * sumi;
        };

        acc_u += dot_row(row_u);
        acc_g += dot_row(row_g);
    }

    float u = warp_reduce_sum(acc_u);
    float g = warp_reduce_sum(acc_g);
    if (lane == 0 && row < nrows_dst) {
        if (bias_u) u += bias_u[row];
        if (bias_g) g += bias_g[row];
        float r;
        if (unary_op == GGML_UNARY_OP_SWIGLU_OAI && !bias_u) {
            constexpr float alpha = 1.702f;
            constexpr float oai_limit = 7.0f;
            g = fminf(g, oai_limit);
            u = fmaxf(fminf(u, oai_limit), -oai_limit);
            r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
        } else {
            switch (unary_op) {
                case GGML_UNARY_OP_SILU:
                    g = g / (1.0f + expf(-g));
                    g = min(g, limit);
                    r = max(-limit, min(limit, u)) * g;
                    break;
                case GGML_UNARY_OP_RELU:
                    r = fmaxf(g, 0.0f) * u;
                    break;
                case GGML_UNARY_OP_GELU: {
                    constexpr float GELU_COEF_A    = 0.044715f;
                    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                    r = 0.5f * g * u * (1.0f + tanhf(SQRT_2_OVER_PI * g * (1.0f + GELU_COEF_A * g * g)));
                } break;
                default: {
                    constexpr float alpha = 1.702f;
                    constexpr float oai_limit = 7.0f;
                    g = fminf(g, oai_limit);
                    u = fmaxf(fminf(u, oai_limit), -oai_limit);
                    r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
                } break;
            }
        }
        dst[row] = r;
    }
}

void mul_mat_vec_pq2_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    static const bool disable_warp_pq2 = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_WARP_PQ2");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (!disable_warp_pq2 &&
            args.ids_data == nullptr && args.vx_g != nullptr &&
            args.unary_op != GGML_UNARY_OP_COUNT &&
            args.ne2 == 1 && args.ncols_y == 1 &&
            (args.ncols_x % QK_PQ2_0) == 0) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            constexpr int W = 4;
            const int blocks = (args.nrows_x + W - 1) / W;
            k_pq2_0_warp_fused_up_gate_1<W><<<dim3(blocks, 1, 1), dim3(WARP_SIZE, W, 1), 0, stream>>>(
                args.vx_u, args.vx_g, args.vy,
                (const float *)args.bias_u, (const float *)args.bias_g, args.dst,
                args.ncols_x, args.nrows_x, args.nrows_dst, args.unary_op, args.limit);
            return;
        }
    }
    if (!disable_warp_pq2 &&
            args.ids_data == nullptr && args.vx_g == nullptr &&
            args.ne2 == 1 && args.ncols_y >= 1 && args.ncols_y <= 8 &&
            (args.ncols_x % QK_PQ2_0) == 0) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            constexpr int W = 4;
            auto launch_rpw = [&](auto ncols_tag, auto rpw_tag) {
                constexpr int NY  = decltype(ncols_tag)::value;
                constexpr int RPW = decltype(rpw_tag)::value;
                const int blocks = (args.nrows_x + RPW * W - 1) / (RPW * W);
                const dim3 block_dims(WARP_SIZE, W, 1);
                const dim3 block_nums(blocks, 1, 1);
                k_pq2_0_warp_mmvq<NY, RPW, W><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vy, (const float *)args.bias_u, args.dst,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst);
            };
            switch (args.ncols_y) {
                case 1: launch_rpw(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}); return;
                case 2: launch_rpw(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); return;
                case 3: launch_rpw(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}); return;
                case 4: launch_rpw(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
                case 5: launch_rpw(std::integral_constant<int, 5>{}, std::integral_constant<int, 1>{}); return;
                case 6: launch_rpw(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{}); return;
                case 7: launch_rpw(std::integral_constant<int, 7>{}, std::integral_constant<int, 1>{}); return;
                case 8: launch_rpw(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}); return;
            }
        }
    }
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_PQ2_0, 1, vec_dot_pq2_0_q8_1>(args, stream);
}

