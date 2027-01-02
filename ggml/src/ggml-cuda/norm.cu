#include "norm.cuh"

template <int block_size, typename T>
static __global__ void norm_f32(const T * x, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float2 mean_var = make_float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = (float)x[row*ncols + col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var);
    if (block_size > WARP_SIZE) {
        __shared__ float2 s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = mean_var;
        }
        __syncthreads();
        mean_var = s_sum[lane_id];
        mean_var = warp_reduce_sum(mean_var);
    }

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[row*ncols + col] = (T)(((float)x[row*ncols + col] - mean) * inv_std);
    }
}

template <int block_size, typename T>
static __global__ void fused_norm_f32(const T * x, const float * c, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float2 mean_var = make_float2(0.f, 0.f);

    if constexpr (std::is_same_v<T, block_q8_0>) {
        static_assert(block_size % QK8_0 == 0);
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)xr[col / QK8_0].d * xr[col / QK8_0].qs[col % QK8_0];
            mean_var.x += xi;
            mean_var.y += xi * xi;
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)x[row*ncols + col];
            mean_var.x += xi;
            mean_var.y += xi * xi;
        }
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var);
    if (block_size > WARP_SIZE) {
        __shared__ float2 s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = mean_var;
        }
        __syncthreads();
        mean_var = s_sum[lane_id];
        mean_var = warp_reduce_sum(mean_var);
    }

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    if constexpr (std::is_same_v<T, block_q8_0>) {
        static_assert(block_size % QK8_0 == 0);
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = ((float)xr[col/QK8_0].d*xr[col/QK8_0].qs[col%QK8_0] - mean) * inv_std * c[col];
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = ((float)x[row*ncols + col] - mean) * inv_std * c[col];
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    int start = blockIdx.x * group_size;
    int end = start + group_size;

    start += threadIdx.x;

    if (end >= ne_elements) {
        end = ne_elements;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = warp_reduce_sum(tmp);
    }

    float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = warp_reduce_sum(tmp);
    }

    float variance = tmp / group_size;
    float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size>
static __global__ void rms_norm_f32(const float * x, float * dst, const int ncols, const float eps, const float out_scale) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row*ncols + col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps) * out_scale;

    for (int col = tid; col < ncols; col += block_size) {
        dst[row*ncols + col] = scale * x[row*ncols + col];
    }
}

template <int block_size>
static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f;

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row * ncols + col];
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[row * ncols + col] = scale * x[row * ncols + col];
    }
}

template <int block_size>
static __global__ void rms_norm_f32_nc(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps, const float out_scale) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps) * out_scale;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

template <int block_size>
static __global__ void l2_norm_f32_nc(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample * stride_sample + channel * stride_channel + row * stride_row;
    dst += ((sample * nchannels + channel) * nrows + row) * ncols;

    float tmp = 0.0f;

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

template <int block_size, typename src_t>
static __global__ void fused_rms_norm_f32(const src_t * x, const float * y, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    if constexpr (std::is_same_v<src_t, block_q8_0>) {
        static_assert(block_size % QK8_0 == 0);
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)xr[col / QK8_0].d * xr[col / QK8_0].qs[col % QK8_0];
            tmp += xi * xi;
        }
    } else if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = __bfloat162float(x[row*ncols + col]);
            tmp += xi * xi;
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)x[row*ncols + col];
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (std::is_same_v<src_t, block_q8_0>) {
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * (float)xr[col / QK8_0].d * xr[col / QK8_0].qs[col % QK8_0];
        }
    } else if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * __bfloat162float(x[row*ncols + col]);
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * (float)x[row*ncols + col];
        }
    }
}

template <int block_size, bool strided_gate, bool emit_q8_1 = false, bool is_silu = false>
static __global__ void fused_rms_norm_mul_sigmoid_f32(
        const float * __restrict__ x,
        const float * __restrict__ y,
        const char  * __restrict__ gate,
        float       * __restrict__ dst,
        const int    ncols,
        const int    heads_per_tok,
        const size_t gate_nb1,
        const float  eps,
        block_q8_1  * __restrict__ q8_1_dst = nullptr) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * xr = x + (size_t) row * ncols;
    float tmp = 0.0f;
    float xi_reg = 0.0f;
    if constexpr (emit_q8_1) {
        // Instantiated only for block_size == 128, ncols == 128, WARP_SIZE == QK8_1.
        xi_reg = xr[tid];
        tmp = xi_reg * xi_reg;
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xr[col];
            tmp += xi * xi;
        }
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(tmp / ncols + eps);
    const float * gr;
    if constexpr (strided_gate) {
        const int tok  = row / heads_per_tok;
        const int head = row - tok * heads_per_tok;
        gr = (const float *)(gate + (size_t) tok * gate_nb1) + (size_t) head * ncols;
    } else {
        gr = (const float *)gate + (size_t) row * ncols;
    }
    float * dr = dst + (size_t) row * ncols;
    if constexpr (emit_q8_1) {
        const float gv = gr[tid];
        const float g_act = is_silu ? (gv / (1.0f + expf(-gv))) : (1.0f / (1.0f + expf(-gv)));
        const float out = (scale * y[tid] * xi_reg) * g_act;
        dr[tid] = out;

        const float amax = warp_reduce_max(fabsf(out));
        const float qsum = warp_reduce_sum(out);
        const float d = amax / 127.0f;
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        const int64_t ib = (int64_t) row * (block_size / QK8_1) + warp_id;
        q8_1_dst[ib].qs[lane_id] = amax == 0.0f ? 0 : (int8_t)roundf(out / d);
        if (lane_id == 0) {
            reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
            reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float gv = gr[col];
            const float g_act = is_silu ? (gv / (1.0f + expf(-gv))) : (1.0f / (1.0f + expf(-gv)));
            dr[col] = (scale * y[col] * xr[col]) * g_act;
        }
    }
}

static bool ese_cuda_vec4_norm_enabled() {
    static const bool enabled = []() {
        const char * v = getenv("ESE_CUDA_DISABLE_VEC4_NORM");
        return !(v && strcmp(v, "1") == 0);
    }();
    return enabled;
}

template <int block_size, int max_vecs, bool grouped, bool exact, bool emit_q8_1 = false>
static __global__ void fused_rms_norm_f32_vec4_gen(
        const float * x, const float * __restrict__ y, float * dst,
        const int ncols, const int ngroups, const float eps,
        block_q8_1 * __restrict__ q8_1_dst = nullptr) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nvec = ncols >> 2;

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) row * ncols);
    float4 vx[max_vecs];
    float tmp = 0.0f;

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        } else if (col4 < nvec) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        }
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(tmp / ncols + eps);
    const float4 * y4 = reinterpret_cast<const float4 *>(y + (grouped ? (size_t) ncols * (row % ngroups) : 0));
    float4 * dst4 = reinterpret_cast<float4 *>(dst + (size_t) row * ncols);
    const int lane8 = tid & 7;
    const int64_t row_ib_base = (int64_t) row * (ncols / QK8_1);

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const bool active = exact || (col4 < nvec);
        if (active) {
            const float4 yi = y4[col4];
            out = make_float4(scale * yi.x * vx[v].x, scale * yi.y * vx[v].y,
                              scale * yi.z * vx[v].z, scale * yi.w * vx[v].w);
            dst4[col4] = out;
        }
        if constexpr (emit_q8_1) {
            // 8 consecutive threads x float4 = 32 consecutive floats = 1 exact block_q8_1.
            // Execute warp shuffle unconditionally across all 32 lanes (ncols % 32 == 0 guarantees
            // all 8 threads of any 8-lane sub-group share identical `active`).
            float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
            float qsum = (out.x + out.y) + (out.z + out.w);
#pragma unroll
            for (int mask = 4; mask >= 1; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 8));
                qsum += __shfl_xor_sync(0xffffffff, qsum, mask, 8);
            }
            if (active) {
                const float d = amax / 127.0f;
                const int64_t ib = row_ib_base + (col4 >> 3);
                const int base_q = lane8 << 2;
                q8_1_dst[ib].qs[base_q + 0] = amax == 0.0f ? 0 : (int8_t)roundf(out.x / d);
                q8_1_dst[ib].qs[base_q + 1] = amax == 0.0f ? 0 : (int8_t)roundf(out.y / d);
                q8_1_dst[ib].qs[base_q + 2] = amax == 0.0f ? 0 : (int8_t)roundf(out.z / d);
                q8_1_dst[ib].qs[base_q + 3] = amax == 0.0f ? 0 : (int8_t)roundf(out.w / d);
                if (lane8 == 0) {
                    reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
                    reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
                }
            }
        }
    }
}

static __global__ void fused_grouped_rms_norm_64_q8_1(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ngroups, const float eps, block_q8_1 * __restrict__ q8_1_dst) {
    // 64 threads = 2 warps = 2 exact block_q8_1 per 64-element head (NemoChonk GDP v=64!)
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const float xi = x[(size_t) row * 64 + tid];
    float tmp = warp_reduce_sum(xi * xi);
    __shared__ float s_sum[2];
    const int wid = tid >> 5;
    const int lid = tid & 31;
    if (lid == 0) s_sum[wid] = tmp;
    __syncthreads();
    const float scale = rsqrtf((s_sum[0] + s_sum[1]) / 64.0f + eps);
    const float out = scale * y[(size_t) (row % ngroups) * 64 + tid] * xi;
    dst[(size_t) row * 64 + tid] = out;

    const float amax = warp_reduce_max(fabsf(out));
    const float qsum = warp_reduce_sum(out);
    const float d = amax / 127.0f;
    const int64_t ib = (int64_t) row * 2 + wid;
    q8_1_dst[ib].qs[lid] = amax == 0.0f ? 0 : (int8_t)roundf(out / d);
    if (lid == 0) {
        reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
        reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
    }
}

template <int block_size, int max_vecs, bool exact>
static __global__ void fused_add_rms_norm_f32_vec4(
        const float * a, const float * b, const float * __restrict__ c,
        float * dst_add, float * dst, const int ncols, const float eps) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nvec = ncols >> 2;

    const float4 * a4 = reinterpret_cast<const float4 *>(a + (size_t) row * ncols);
    const float4 * b4 = reinterpret_cast<const float4 *>(b + (size_t) row * ncols);
    float4 * da4      = reinterpret_cast<float4 *>(dst_add + (size_t) row * ncols);
    float4 vx[max_vecs];
    float tmp = 0.0f;

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 ai = a4[col4];
            const float4 bi = b4[col4];
            const float4 xi = make_float4(ai.x + bi.x, ai.y + bi.y, ai.z + bi.z, ai.w + bi.w);
            vx[v] = xi;
            da4[col4] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        } else if (col4 < nvec) {
            const float4 ai = a4[col4];
            const float4 bi = b4[col4];
            const float4 xi = make_float4(ai.x + bi.x, ai.y + bi.y, ai.z + bi.z, ai.w + bi.w);
            vx[v] = xi;
            da4[col4] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        }
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(tmp / ncols + eps);
    const float4 * c4 = reinterpret_cast<const float4 *>(c);
    float4 * dst4     = reinterpret_cast<float4 *>(dst + (size_t) row * ncols);

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 ci = c4[col4];
            dst4[col4] = make_float4(scale * ci.x * vx[v].x, scale * ci.y * vx[v].y,
                                     scale * ci.z * vx[v].z, scale * ci.w * vx[v].w);
        } else if (col4 < nvec) {
            const float4 ci = c4[col4];
            dst4[col4] = make_float4(scale * ci.x * vx[v].x, scale * ci.y * vx[v].y,
                                     scale * ci.z * vx[v].z, scale * ci.w * vx[v].w);
        }
    }
}

template <int block_size, int max_vecs, bool exact>
static __global__ void fused_rms_add_f32_vec4(
        const int ncols, float * dst,
        const float * x, const float * __restrict__ c, const float * a, const float eps) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nvec = ncols >> 2;

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) row * ncols);
    float4 vx[max_vecs];
    float tmp = 0.0f;

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        } else if (col4 < nvec) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        }
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(tmp / ncols + eps);
    const float4 * c4 = reinterpret_cast<const float4 *>(c);
    const float4 * a4 = reinterpret_cast<const float4 *>(a + (size_t) row * ncols);
    float4 * dst4     = reinterpret_cast<float4 *>(dst + (size_t) row * ncols);

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 ci = c4[col4];
            const float4 ai = a4[col4];
            dst4[col4] = make_float4(fmaf(scale * ci.x, vx[v].x, ai.x), fmaf(scale * ci.y, vx[v].y, ai.y),
                                     fmaf(scale * ci.z, vx[v].z, ai.z), fmaf(scale * ci.w, vx[v].w, ai.w));
        } else if (col4 < nvec) {
            const float4 ci = c4[col4];
            const float4 ai = a4[col4];
            dst4[col4] = make_float4(fmaf(scale * ci.x, vx[v].x, ai.x), fmaf(scale * ci.y, vx[v].y, ai.y),
                                     fmaf(scale * ci.z, vx[v].z, ai.z), fmaf(scale * ci.w, vx[v].w, ai.w));
        }
    }
}

template <int block_size, int max_vecs, bool exact>
static __global__ void fused_rms_rms_add_f32_vec4(
        const int ncols, float * dst,
        const float * x1, const float * __restrict__ c1,
        const float * x2, const float * __restrict__ c2, const float eps) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nvec = ncols >> 2;

    const float4 * x1_4 = reinterpret_cast<const float4 *>(x1 + (size_t) row * ncols);
    const float4 * x2_4 = reinterpret_cast<const float4 *>(x2 + (size_t) row * ncols);
    float4 vx1[max_vecs];
    float4 vx2[max_vecs];
    float tmp1 = 0.0f, tmp2 = 0.0f;

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 a1 = x1_4[col4];
            const float4 a2 = x2_4[col4];
            vx1[v] = a1;
            vx2[v] = a2;
            tmp1 = fmaf(a1.x, a1.x, tmp1); tmp1 = fmaf(a1.y, a1.y, tmp1);
            tmp1 = fmaf(a1.z, a1.z, tmp1); tmp1 = fmaf(a1.w, a1.w, tmp1);
            tmp2 = fmaf(a2.x, a2.x, tmp2); tmp2 = fmaf(a2.y, a2.y, tmp2);
            tmp2 = fmaf(a2.z, a2.z, tmp2); tmp2 = fmaf(a2.w, a2.w, tmp2);
        } else if (col4 < nvec) {
            const float4 a1 = x1_4[col4];
            const float4 a2 = x2_4[col4];
            vx1[v] = a1;
            vx2[v] = a2;
            tmp1 = fmaf(a1.x, a1.x, tmp1); tmp1 = fmaf(a1.y, a1.y, tmp1);
            tmp1 = fmaf(a1.z, a1.z, tmp1); tmp1 = fmaf(a1.w, a1.w, tmp1);
            tmp2 = fmaf(a2.x, a2.x, tmp2); tmp2 = fmaf(a2.y, a2.y, tmp2);
            tmp2 = fmaf(a2.z, a2.z, tmp2); tmp2 = fmaf(a2.w, a2.w, tmp2);
        }
    }

    tmp1 = warp_reduce_sum(tmp1);
    tmp2 = warp_reduce_sum(tmp2);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[2 * 32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[2 * warp_id + 0] = tmp1;
            s_sum[2 * warp_id + 1] = tmp2;
        }
        __syncthreads();
        tmp1 = lane_id < block_size / WARP_SIZE ? s_sum[2 * lane_id + 0] : 0.0f;
        tmp2 = lane_id < block_size / WARP_SIZE ? s_sum[2 * lane_id + 1] : 0.0f;
        tmp1 = warp_reduce_sum(tmp1);
        tmp2 = warp_reduce_sum(tmp2);
    }

    const float scale1 = rsqrtf(tmp1 / ncols + eps);
    const float scale2 = rsqrtf(tmp2 / ncols + eps);
    const float4 * c1_4 = reinterpret_cast<const float4 *>(c1);
    const float4 * c2_4 = reinterpret_cast<const float4 *>(c2);
    float4 * dst4       = reinterpret_cast<float4 *>(dst + (size_t) row * ncols);

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 k1 = c1_4[col4];
            const float4 k2 = c2_4[col4];
            dst4[col4] = make_float4(
                fmaf(scale1 * k1.x, vx1[v].x, scale2 * k2.x * vx2[v].x),
                fmaf(scale1 * k1.y, vx1[v].y, scale2 * k2.y * vx2[v].y),
                fmaf(scale1 * k1.z, vx1[v].z, scale2 * k2.z * vx2[v].z),
                fmaf(scale1 * k1.w, vx1[v].w, scale2 * k2.w * vx2[v].w));
        } else if (col4 < nvec) {
            const float4 k1 = c1_4[col4];
            const float4 k2 = c2_4[col4];
            dst4[col4] = make_float4(
                fmaf(scale1 * k1.x, vx1[v].x, scale2 * k2.x * vx2[v].x),
                fmaf(scale1 * k1.y, vx1[v].y, scale2 * k2.y * vx2[v].y),
                fmaf(scale1 * k1.z, vx1[v].z, scale2 * k2.z * vx2[v].z),
                fmaf(scale1 * k1.w, vx1[v].w, scale2 * k2.w * vx2[v].w));
        }
    }
}

template <int block_size, int max_vecs, bool exact>
static __global__ void fused_rms_add_rms_f32_vec4(
        const int ncols, float * dst1, float * dst2,
        const float * x, const float * __restrict__ c1, const float * __restrict__ c2,
        const float * a, const float eps1, const float eps2) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nvec = ncols >> 2;

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) row * ncols);
    float4 vx[max_vecs];
    float tmp = 0.0f;

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        } else if (col4 < nvec) {
            const float4 xi = x4[col4];
            vx[v] = xi;
            tmp = fmaf(xi.x, xi.x, tmp);
            tmp = fmaf(xi.y, xi.y, tmp);
            tmp = fmaf(xi.z, xi.z, tmp);
            tmp = fmaf(xi.w, xi.w, tmp);
        }
    }

    __shared__ float s_sum1[32];
    __shared__ float s_sum2[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        if (lane_id == 0) {
            s_sum1[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum1[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale1 = rsqrtf(tmp / ncols + eps1);
    const float4 * c1_4 = reinterpret_cast<const float4 *>(c1);
    const float4 * a4   = reinterpret_cast<const float4 *>(a + (size_t) row * ncols);
    float4 * d1_4       = reinterpret_cast<float4 *>(dst1 + (size_t) row * ncols);

    tmp = 0.0f;
#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 k1 = c1_4[col4];
            const float4 ai = a4[col4];
            const float4 yi = make_float4(
                fmaf(scale1 * k1.x, vx[v].x, ai.x), fmaf(scale1 * k1.y, vx[v].y, ai.y),
                fmaf(scale1 * k1.z, vx[v].z, ai.z), fmaf(scale1 * k1.w, vx[v].w, ai.w));
            vx[v] = yi;
            d1_4[col4] = yi;
            tmp = fmaf(yi.x, yi.x, tmp);
            tmp = fmaf(yi.y, yi.y, tmp);
            tmp = fmaf(yi.z, yi.z, tmp);
            tmp = fmaf(yi.w, yi.w, tmp);
        } else if (col4 < nvec) {
            const float4 k1 = c1_4[col4];
            const float4 ai = a4[col4];
            const float4 yi = make_float4(
                fmaf(scale1 * k1.x, vx[v].x, ai.x), fmaf(scale1 * k1.y, vx[v].y, ai.y),
                fmaf(scale1 * k1.z, vx[v].z, ai.z), fmaf(scale1 * k1.w, vx[v].w, ai.w));
            vx[v] = yi;
            d1_4[col4] = yi;
            tmp = fmaf(yi.x, yi.x, tmp);
            tmp = fmaf(yi.y, yi.y, tmp);
            tmp = fmaf(yi.z, yi.z, tmp);
            tmp = fmaf(yi.w, yi.w, tmp);
        }
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        if (lane_id == 0) {
            s_sum2[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum2[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale2 = rsqrtf(tmp / ncols + eps2);
    const float4 * c2_4 = reinterpret_cast<const float4 *>(c2);
    float4 * d2_4       = reinterpret_cast<float4 *>(dst2 + (size_t) row * ncols);

#pragma unroll
    for (int v = 0; v < max_vecs; ++v) {
        const int col4 = tid + v * block_size;
        if constexpr (exact) {
            const float4 k2 = c2_4[col4];
            d2_4[col4] = make_float4(scale2 * k2.x * vx[v].x, scale2 * k2.y * vx[v].y,
                                     scale2 * k2.z * vx[v].z, scale2 * k2.w * vx[v].w);
        } else if (col4 < nvec) {
            const float4 k2 = c2_4[col4];
            d2_4[col4] = make_float4(scale2 * k2.x * vx[v].x, scale2 * k2.y * vx[v].y,
                                     scale2 * k2.z * vx[v].z, scale2 * k2.w * vx[v].w);
        }
    }
}

template <int block_size, int vecs_per_thread, bool grouped, bool emit_q8_1 = false>
static __global__ void fused_rms_norm_f32_vec4(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int ngroups, const float eps,
        block_q8_1 * __restrict__ q8_1_dst = nullptr) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) row * ncols);
    float4 vx[vecs_per_thread];
    float tmp = 0.0f;

#pragma unroll
    for (int v = 0; v < vecs_per_thread; ++v) {
        const float4 xi = x4[tid + v * block_size];
        vx[v] = xi;
        tmp = fmaf(xi.x, xi.x, tmp);
        tmp = fmaf(xi.y, xi.y, tmp);
        tmp = fmaf(xi.z, xi.z, tmp);
        tmp = fmaf(xi.w, xi.w, tmp);
    }

    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float scale = rsqrtf(tmp / ncols + eps);
    const float4 * y4 = reinterpret_cast<const float4 *>(y + (grouped ? (size_t) ncols * (row % ngroups) : 0));
    float4 * dst4 = reinterpret_cast<float4 *>(dst + (size_t) row * ncols);
    const int lane8 = tid & 7;
    const int64_t row_ib_base = (int64_t) row * (ncols / QK8_1);

#pragma unroll
    for (int v = 0; v < vecs_per_thread; ++v) {
        const int col4 = tid + v * block_size;
        const float4 yi = y4[col4];
        float4 out;
        out.x = scale * yi.x * vx[v].x;
        out.y = scale * yi.y * vx[v].y;
        out.z = scale * yi.z * vx[v].z;
        out.w = scale * yi.w * vx[v].w;
        dst4[col4] = out;
        if constexpr (emit_q8_1) {
            // 8 consecutive threads x float4 = 32 consecutive floats = 1 exact block_q8_1.
            float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
            float qsum = (out.x + out.y) + (out.z + out.w);
#pragma unroll
            for (int mask = 4; mask >= 1; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 8));
                qsum += __shfl_xor_sync(0xffffffff, qsum, mask, 8);
            }
            const float d = amax / 127.0f;
            const int64_t ib = row_ib_base + (col4 >> 3);
            const int base_q = lane8 << 2;
            q8_1_dst[ib].qs[base_q + 0] = amax == 0.0f ? 0 : (int8_t)roundf(out.x / d);
            q8_1_dst[ib].qs[base_q + 1] = amax == 0.0f ? 0 : (int8_t)roundf(out.y / d);
            q8_1_dst[ib].qs[base_q + 2] = amax == 0.0f ? 0 : (int8_t)roundf(out.z / d);
            q8_1_dst[ib].qs[base_q + 3] = amax == 0.0f ? 0 : (int8_t)roundf(out.w / d);
            if (lane8 == 0) {
                reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
                reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
            }
        }
    }
}

template <int block_size, typename src_t>
static __global__ void fused_grouped_rms_norm_f32(const src_t * x, const float * y, float * dst, const int ncols, int ngroups, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    if constexpr (std::is_same_v<src_t, block_q8_0>) {
        static_assert(block_size % QK8_0 == 0);
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)xr[col / QK8_0].d * xr[col / QK8_0].qs[col % QK8_0];
            tmp += xi * xi;
        }
    } else if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = __bfloat162float(x[row*ncols + col]);
            tmp += xi * xi;
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = (float)x[row*ncols + col];
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    y += ncols * (row % ngroups);

    if constexpr (std::is_same_v<src_t, block_q8_0>) {
        auto xr = x + (row*ncols)/QK8_0;
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * (float)xr[col / QK8_0].d * xr[col / QK8_0].qs[col % QK8_0];
        }
    } else if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * __bfloat162float(x[row*ncols + col]);
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            dst[row*ncols + col] = scale * y[col] * (float)x[row*ncols + col];
        }
    }
}

template <int block_size, typename src_t>
static __global__ void fused_rms_norm_f32_nc(
        const src_t * x, const float * y, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    //const int channel   = blockIdx.y * blockDim.y + threadIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = (float)x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        //if constexpr (block_size == 1024) {
        //    tmp = s_sum[lane_id];
        //} else {
        //    tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        //}
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * y[col] * (float)x[col];
    }
}

template <typename T>
static void norm_f32_cuda(const T * x, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, T><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, T><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps);
    }
}

static void group_norm_f32_cuda(const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

static void rms_norm_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, const float eps, const float out_scale, cudaStream_t stream) {
    // Why did we have this assert?
    //GGML_ASSERT(ncols % WARP_SIZE == 0);
    if (ncols <= 128) {
        // Threads >= 128 do 0 iterations when ncols <= 128, so 128 threads preserve exact reduction order.
        const dim3 block_dims(128, 1, 1);
        rms_norm_f32<128><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps, out_scale);
    } else if (ncols < 1024) {
        constexpr int kBlockSize = 256;
        const dim3 block_dims(kBlockSize, 1, 1);
        rms_norm_f32<kBlockSize><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps, out_scale);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps, out_scale);
    }
}

static void rms_norm_f32_nc_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, const float out_scale, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols <= 128) {
        // Match contiguous rows: 128 threads preserve the exact same 4-warp reduction order as 256
        // (warps 4..7 were idle and contributed 0.0f) while doubling active blocks/SM.
        const dim3 block_dims(128, 1, 1);
        rms_norm_f32_nc<128><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps, out_scale);
    } else if (ncols < 1024) {
        constexpr int kBlockSize = 256;
        const dim3 block_dims(kBlockSize, 1, 1);
        rms_norm_f32_nc<kBlockSize><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps, out_scale);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_f32_nc<1024><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps, out_scale);
    }
}

static void l2_norm_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    constexpr int kBlockSize = 256;
    if (ncols < 1024) {
        const dim3 block_dims(kBlockSize, 1, 1);
        l2_norm_f32<kBlockSize><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        l2_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(x, dst, ncols, eps);
    }
}

static void l2_norm_f32_nc_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        l2_norm_f32_nc<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        l2_norm_f32_nc<1024><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

template <typename src_t>
static void fused_rms_norm_f32_cuda(const src_t * x, const float * y, float * dst,
        const int ncols, const int nrows, const float eps, bool is_norm, cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    if (is_norm) {
        if (ncols < kBlockSize) {
            switch (ncols) {
                case  32: fused_norm_f32< 32><<<nrows,  32, 0, stream>>>(x, y, dst, ncols, eps); break;
                case  64: fused_norm_f32< 64><<<nrows,  64, 0, stream>>>(x, y, dst, ncols, eps); break;
                case  96: fused_norm_f32< 96><<<nrows,  96, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 128: fused_norm_f32<128><<<nrows, 128, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 160: fused_norm_f32<160><<<nrows, 160, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 192: fused_norm_f32<192><<<nrows, 192, 0, stream>>>(x, y, dst, ncols, eps); break;
                default : fused_norm_f32<224><<<nrows, 224, 0, stream>>>(x, y, dst, ncols, eps); break;
            }
        }
        else if (ncols < 1024) {
            const dim3 block_dims(kBlockSize, 1, 1);
            fused_norm_f32<kBlockSize><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, eps);
        } else {
            const dim3 block_dims(1024, 1, 1);
            fused_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, eps);
        }
    } else {
        if constexpr (std::is_same_v<src_t, float>) {
            const bool aligned16 = ((((uintptr_t)x | (uintptr_t)y | (uintptr_t)dst) & 15) == 0);
            if (aligned16 && ncols == 1024) {
                fused_rms_norm_f32_vec4<256, 1, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps);
                return;
            }
            if (aligned16 && ncols == 2048) {
                fused_rms_norm_f32_vec4<256, 2, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps);
                return;
            }
            if (aligned16 && ncols == 4096) {
                fused_rms_norm_f32_vec4<256, 4, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps);
                return;
            }
            if (ese_cuda_vec4_norm_enabled() && aligned16 && (ncols & 3) == 0) {
                if constexpr (WARP_SIZE == 32) {
                    if (ncols == 128) { fused_rms_norm_f32_vec4_gen< 32, 1, false, true><<<nrows,  32, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                }
                if (ncols == 256)  { fused_rms_norm_f32_vec4_gen< 64, 1, false, true><<<nrows,  64, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols == 512)  { fused_rms_norm_f32_vec4_gen<128, 1, false, true><<<nrows, 128, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols == 3072) { fused_rms_norm_f32_vec4_gen<256, 3, false, true><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols == 5120) { fused_rms_norm_f32_vec4_gen<256, 5, false, true><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols > 1024 && ncols < 2048)  { fused_rms_norm_f32_vec4_gen<256, 2, false, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols > 2048 && ncols < 3072)  { fused_rms_norm_f32_vec4_gen<256, 3, false, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols > 3072 && ncols < 4096)  { fused_rms_norm_f32_vec4_gen<256, 4, false, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols > 4096 && ncols <= 6144) { fused_rms_norm_f32_vec4_gen<256, 6, false, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
                if (ncols > 6144 && ncols <= 8192) { fused_rms_norm_f32_vec4_gen<256, 8, false, false><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, 1, eps); return; }
            }
        }
        if (ncols < kBlockSize) {
            switch (ncols) {
                case  32: fused_rms_norm_f32< 32><<<nrows,  32, 0, stream>>>(x, y, dst, ncols, eps); break;
                case  64: fused_rms_norm_f32< 64><<<nrows,  64, 0, stream>>>(x, y, dst, ncols, eps); break;
                case  96: fused_rms_norm_f32< 96><<<nrows,  96, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 128: fused_rms_norm_f32<128><<<nrows, 128, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 160: fused_rms_norm_f32<160><<<nrows, 160, 0, stream>>>(x, y, dst, ncols, eps); break;
                case 192: fused_rms_norm_f32<192><<<nrows, 192, 0, stream>>>(x, y, dst, ncols, eps); break;
                default : fused_rms_norm_f32<224><<<nrows, 224, 0, stream>>>(x, y, dst, ncols, eps); break;
            }
        }
        else if (ncols < 1024) {
            const dim3 block_dims(kBlockSize, 1, 1);
            fused_rms_norm_f32<kBlockSize><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, eps);
        } else {
            const dim3 block_dims(1024, 1, 1);
            fused_rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, eps);
        }
    }
}

template <typename src_t>
static void fused_grouped_rms_norm_f32_cuda(const src_t * x, const float * y, float * dst,
        const int ncols, const int nrows, const float eps, int ngroups, cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    if constexpr (std::is_same_v<src_t, float>) {
        const bool aligned16 = ((((uintptr_t)x | (uintptr_t)y | (uintptr_t)dst) & 15) == 0);
        if (aligned16 && ncols == 1024) {
            fused_rms_norm_f32_vec4<256, 1, true><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, ngroups, eps);
            return;
        }
        if (aligned16 && ncols == 2048) {
            fused_rms_norm_f32_vec4<256, 2, true><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, ngroups, eps);
            return;
        }
        if (aligned16 && ncols == 4096) {
            fused_rms_norm_f32_vec4<256, 4, true><<<nrows, 256, 0, stream>>>(x, y, dst, ncols, ngroups, eps);
            return;
        }
    }
    if (ncols < kBlockSize) {
        switch (ncols) {
            case  32: fused_grouped_rms_norm_f32< 32><<<nrows,  32, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            case  64: fused_grouped_rms_norm_f32< 64><<<nrows,  64, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            case  96: fused_grouped_rms_norm_f32< 96><<<nrows,  96, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            case 128: fused_grouped_rms_norm_f32<128><<<nrows, 128, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            case 160: fused_grouped_rms_norm_f32<160><<<nrows, 160, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            case 192: fused_grouped_rms_norm_f32<192><<<nrows, 192, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
            default : fused_grouped_rms_norm_f32<224><<<nrows, 224, 0, stream>>>(x, y, dst, ncols, ngroups, eps); break;
        }
    }
    else if (ncols < 1024) {
        const dim3 block_dims(kBlockSize, 1, 1);
        fused_grouped_rms_norm_f32<kBlockSize><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, ngroups, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_grouped_rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(x, y, dst, ncols, ngroups, eps);
    }
}

template <typename src_t>
static void fused_rms_norm_f32_nc_cuda(
        const src_t * x, const float * y, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        fused_rms_norm_f32_nc<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, y, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        //constexpr int kBlockSize = 256;

        //if (nchannels%4 == 0) {
        //    const dim3 blocks_num(nrows, nchannels/4, nsamples);
        //    const dim3 block_dims(kBlockSize, 4, 1);
        //    fused_rms_norm_f32_nc<kBlockSize><<<blocks_num, block_dims, 0, stream>>>(x, y, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        //} else {
        //    const dim3 block_dims(kBlockSize, 1, 1);
        //    fused_rms_norm_f32_nc<kBlockSize><<<blocks_num, block_dims, 0, stream>>>(x, y, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        //}
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_rms_norm_f32_nc<1024><<<blocks_num, block_dims, 0, stream>>>(x, y, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F32) {
        norm_f32_cuda(src0_d, dst_d, ne00, nrows, eps, stream);
    } else {
        norm_f32_cuda((const half *)src0_d, dst_d, ne00, nrows, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_dst, float out_scale) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)(scale_dst ? scale_dst->data : dst->data);
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    const int64_t ne00 = src0->ne[0];
    if (ggml_is_contiguous(src0)) {
        const int64_t nrows = ggml_nrows(src0);
        rms_norm_f32_cuda(src0_d, dst_d, ne00, nrows, eps, out_scale, stream);
    } else {
        auto ts0 = ggml_type_size(src0->type);
        GGML_ASSERT(src0->nb[0] == ts0);
        auto s01 = src0->nb[1] / ts0;
        auto s02 = src0->nb[2] / ts0;
        auto s03 = src0->nb[3] / ts0;
        rms_norm_f32_nc_cuda(src0_d, dst_d, ne00, src0->ne[1], src0->ne[2], src0->ne[3], s01, s02, s03, eps, out_scale, stream);
    }
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const int64_t ne00 = src0->ne[0];
    if (ggml_is_contiguous(src0)) {
        const int64_t nrows = ggml_nrows(src0);
        l2_norm_f32_cuda(src0_d, dst_d, ne00, nrows, eps, stream);
    } else {
        const size_t ts0 = ggml_type_size(src0->type);
        GGML_ASSERT(src0->nb[0] == ts0);
        const int64_t s01 = src0->nb[1] / ts0;
        const int64_t s02 = src0->nb[2] / ts0;
        const int64_t s03 = src0->nb[3] / ts0;
        l2_norm_f32_nc_cuda(src0_d, dst_d, ne00, src0->ne[1], src0->ne[2], src0->ne[3], s01, s02, s03, eps, stream);
    }
}

bool ggml_cuda_op_fused_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_dst) {
    if (!q8_1_dst || !dst->src[1]) return false;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) || src0->ne[0] != src1->ne[0] || ggml_nrows(src1) != 1) {
        return false;
    }
    const float * x = (const float *)src0->data;
    const float * y = (const float *)src1->data;
    float * d       = (float *)dst->data;
    if ((((uintptr_t)x | (uintptr_t)y | (uintptr_t)d) & 15) != 0) return false;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    const int ngroups = dst->op_params[1];
    const int64_t ne00 = src0->ne[0];
    cudaStream_t stream = ctx.stream();
    block_q8_1 * q8 = (block_q8_1 *)q8_1_dst;

    if (ngroups > 1) {
        if (ne00 % ngroups != 0) return false;
        const int ncols = (int)(ne00 / ngroups);
        const int nrows = (int)(ggml_nrows(src0) * ngroups);
        if (ncols == 64 && WARP_SIZE == QK8_1) {
            fused_grouped_rms_norm_64_q8_1<<<nrows, 64, 0, stream>>>(x, y, d, ngroups, eps, q8);
            return true;
        }
        if (ncols == 128) {
            fused_rms_norm_f32_vec4_gen< 32, 1, true, true, true><<<nrows,  32, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if (ncols == 256) {
            fused_rms_norm_f32_vec4_gen< 64, 1, true, true, true><<<nrows,  64, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if (ncols == 512) {
            fused_rms_norm_f32_vec4_gen<128, 1, true, true, true><<<nrows, 128, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if (ncols == 1024) {
            fused_rms_norm_f32_vec4<256, 1, true, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if (ncols == 2048) {
            fused_rms_norm_f32_vec4<256, 2, true, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if (ncols == 4096) {
            fused_rms_norm_f32_vec4<256, 4, true, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        if ((ncols % QK8_1) == 0 && ncols > 1024 && ncols <= 8192) {
            if (ncols <= 2048) { fused_rms_norm_f32_vec4_gen<256, 2, true, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8); return true; }
            if (ncols <= 3072) { fused_rms_norm_f32_vec4_gen<256, 3, true, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8); return true; }
            if (ncols <= 4096) { fused_rms_norm_f32_vec4_gen<256, 4, true, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8); return true; }
            if (ncols <= 6144) { fused_rms_norm_f32_vec4_gen<256, 6, true, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8); return true; }
            fused_rms_norm_f32_vec4_gen<256, 8, true, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, ngroups, eps, q8);
            return true;
        }
        return false;
    }

    const int ncols = (int)ne00;
    const int nrows = (int)ggml_nrows(src0);
    if (ncols == 1024) {
        fused_rms_norm_f32_vec4<256, 1, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8);
        return true;
    }
    if (ncols == 2048) {
        fused_rms_norm_f32_vec4<256, 2, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8);
        return true;
    }
    if (ncols == 4096) {
        fused_rms_norm_f32_vec4<256, 4, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8);
        return true;
    }
    if ((ncols % QK8_1) == 0 && ncols >= 128 && ncols <= 8192) {
        if (ncols == 128)  { fused_rms_norm_f32_vec4_gen< 32, 1, false, true,  true><<<nrows,  32, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols == 256)  { fused_rms_norm_f32_vec4_gen< 64, 1, false, true,  true><<<nrows,  64, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols == 512)  { fused_rms_norm_f32_vec4_gen<128, 1, false, true,  true><<<nrows, 128, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols == 3072) { fused_rms_norm_f32_vec4_gen<256, 3, false, true,  true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols == 5120) { fused_rms_norm_f32_vec4_gen<256, 5, false, true,  true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols <  1024) { fused_rms_norm_f32_vec4_gen<256, 1, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols <  2048) { fused_rms_norm_f32_vec4_gen<256, 2, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols <  3072) { fused_rms_norm_f32_vec4_gen<256, 3, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols <  4096) { fused_rms_norm_f32_vec4_gen<256, 4, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        if (ncols <= 6144) { fused_rms_norm_f32_vec4_gen<256, 6, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8); return true; }
        fused_rms_norm_f32_vec4_gen<256, 8, false, false, true><<<nrows, 256, 0, stream>>>(x, y, d, ncols, 1, eps, q8);
        return true;
    }
    return false;
}

void ggml_cuda_op_fused_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool is_norm) {
    if (!dst->src[1]) {
        ggml_cuda_op_rms_norm(ctx, dst);
        return;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
               (ggml_is_contiguous(src0) && src0->type == GGML_TYPE_Q8_0));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == src1->ne[0]);
    GGML_ASSERT(ggml_nrows(src1) == 1);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    int ngroups = dst->op_params[1];

    const int64_t ne00 = src0->ne[0];

    if (ngroups > 1) {
        GGML_ASSERT(!is_norm);
        GGML_ASSERT(ggml_is_contiguous(src0));
        GGML_ASSERT(ne00 % ngroups == 0);
        const int64_t ne00_g = ne00 / ngroups;
        const int64_t nrows = ggml_nrows(src0) * ngroups;
        if (src0->type == GGML_TYPE_F32) {
            fused_grouped_rms_norm_f32_cuda(src0_d, src1_d, dst_d, ne00_g, nrows, eps, ngroups, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            fused_grouped_rms_norm_f32_cuda((const half *)src0_d, src1_d, dst_d, ne00_g, nrows, eps, ngroups, stream);
        } else if (src0->type == GGML_TYPE_Q8_0) {
            fused_grouped_rms_norm_f32_cuda((const block_q8_0 *)src0_d, src1_d, dst_d, ne00_g, nrows, eps, ngroups, stream);
        } else {
            fused_grouped_rms_norm_f32_cuda((const nv_bfloat16 *)src0_d, src1_d, dst_d, ne00_g, nrows, eps, ngroups, stream);
        }
        return;
    }

    if (ggml_is_contiguous(src0)) {
        const int64_t nrows = ggml_nrows(src0);
        if (src0->type == GGML_TYPE_F32) {
            fused_rms_norm_f32_cuda(src0_d, src1_d, dst_d, ne00, nrows, eps, is_norm, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            fused_rms_norm_f32_cuda((const half *)src0_d, src1_d, dst_d, ne00, nrows, eps, is_norm, stream);
        } else if (src0->type == GGML_TYPE_Q8_0) {
            fused_rms_norm_f32_cuda((const block_q8_0 *)src0_d, src1_d, dst_d, ne00, nrows, eps, is_norm, stream);
        } else {
            fused_rms_norm_f32_cuda((const nv_bfloat16 *)src0_d, src1_d, dst_d, ne00, nrows, eps, is_norm, stream);
        }
    } else {
        if (is_norm) {
            GGML_ABORT("Non-contiguous norm is not implemented");
        }
        auto ts0 = ggml_type_size(src0->type);
        GGML_ASSERT(src0->nb[0] == ts0);
        auto s01 = src0->nb[1] / ts0;
        auto s02 = src0->nb[2] / ts0;
        auto s03 = src0->nb[3] / ts0;
        if (src0->type == GGML_TYPE_F32) {
            fused_rms_norm_f32_nc_cuda(src0_d, src1_d, dst_d, ne00, src0->ne[1], src0->ne[2], src0->ne[3], s01, s02, s03, eps, stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            fused_rms_norm_f32_nc_cuda((const nv_bfloat16 *)src0_d, src1_d, dst_d, ne00, src0->ne[1], src0->ne[2], src0->ne[3], s01, s02, s03, eps, stream);
        } else {
            fused_rms_norm_f32_nc_cuda((const half *)src0_d, src1_d, dst_d, ne00, src0->ne[1], src0->ne[2], src0->ne[3], s01, s02, s03, eps, stream);
        }
    }
}

template <int block_size>
static __global__ void fused_add_rms_norm_f32(const float * a, const float * b, const float * c,
        float * dst_add, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[row*ncols + col] + b[row*ncols + col];
        tmp += xi * xi;
        dst_add[row*ncols + col] = xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[row*ncols + col] = scale * c[col] * dst_add[row*ncols + col];
    }
}

template <int block_size>
static __global__ void fused_add_add_rms_norm_f32(const float * a1, const float * a2, const float * b, const float * c,
        float * dst_add, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a1[row*ncols + col] + a2[row*ncols + col] + b[row*ncols + col];
        tmp += xi * xi;
        dst_add[row*ncols + col] = xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[row*ncols + col] = scale * c[col] * dst_add[row*ncols + col];
    }
}

static void fused_add_rms_norm_f32_cuda(const float * a, const float * b, const float * c, float * dst_add, float * dst,
        const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    if (ese_cuda_vec4_norm_enabled() && (ncols & 3) == 0 &&
            ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)c | (uintptr_t)dst_add | (uintptr_t)dst) & 15) == 0)) {
        if (ncols == 1024) { fused_add_rms_norm_f32_vec4<256, 1, true><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols == 2048) { fused_add_rms_norm_f32_vec4<256, 2, true><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols == 3072) { fused_add_rms_norm_f32_vec4<256, 3, true><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols == 4096) { fused_add_rms_norm_f32_vec4<256, 4, true><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols == 5120) { fused_add_rms_norm_f32_vec4<256, 5, true><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols > 1024 && ncols < 2048)  { fused_add_rms_norm_f32_vec4<256, 2, false><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols > 2048 && ncols < 3072)  { fused_add_rms_norm_f32_vec4<256, 3, false><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols > 3072 && ncols < 4096)  { fused_add_rms_norm_f32_vec4<256, 4, false><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols > 4096 && ncols <= 6144) { fused_add_rms_norm_f32_vec4<256, 6, false><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
        if (ncols > 6144 && ncols <= 8192) { fused_add_rms_norm_f32_vec4<256, 8, false><<<nrows, 256, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps); return; }
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_add_rms_norm_f32<256><<<nrows, block_dims, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_add_rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(a, b, c, dst_add, dst, ncols, eps);
    }
}

void ggml_cuda_op_fused_add_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    //const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(add->data == src0->data);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(add->src[0]));
    GGML_ASSERT(ggml_is_contiguous(add->src[1]));
    GGML_ASSERT(ggml_are_same_shape(add->src[0], add->src[1]));
    GGML_ASSERT(ggml_are_same_shape(add->src[0], src0));
    GGML_ASSERT(add->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(add->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == src1->ne[0]);
    GGML_ASSERT(ggml_nrows(src1) == 1);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    const int64_t ne00 = src0->ne[0];

    const int64_t nrows = ggml_nrows(src0);
    fused_add_rms_norm_f32_cuda((const float *)add->src[0]->data, (const float *)add->src[1]->data,
            src1_d, (float *)add->data, dst_d, ne00, nrows, eps, stream);
}

static void fused_add_add_rms_norm_f32_cuda(const float * a1, const float * a2, const float * b, const float * c, float * dst_add, float * dst,
        const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_add_add_rms_norm_f32<256><<<nrows, block_dims, 0, stream>>>(a1, a2, b, c, dst_add, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_add_add_rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(a1, a2, b, c, dst_add, dst, ncols, eps);
    }
}

void ggml_cuda_op_fused_add_add_rms_norm(ggml_backend_cuda_context & ctx,
        ggml_tensor * add1, ggml_tensor * add2, ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    //const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(add1->data == add2->src[0]->data);
    GGML_ASSERT(add2->data == src0->data);
    GGML_ASSERT(ggml_is_contiguous(src0));
    //GGML_ASSERT(ggml_is_contiguous(add->src[0]));
    //GGML_ASSERT(ggml_is_contiguous(add->src[1]));
    //GGML_ASSERT(ggml_are_same_shape(add->src[0], add->src[1]));
    //GGML_ASSERT(ggml_are_same_shape(add->src[0], src0));
    //GGML_ASSERT(add->src[0]->type == GGML_TYPE_F32);
    //GGML_ASSERT(add->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == src1->ne[0]);
    GGML_ASSERT(ggml_nrows(src1) == 1);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    const int64_t ne00 = src0->ne[0];

    const int64_t nrows = ggml_nrows(src0);
    fused_add_add_rms_norm_f32_cuda((const float *)add1->src[0]->data, (const float *)add1->src[1]->data, (const float *)add2->src[1]->data,
            src1_d, (float *)add2->data, dst_d, ne00, nrows, eps, stream);
}

template <int block_size>
static __global__ void fused_rms_rms_norm_f32(int ncols, int nrows1, int nrows2, size_t nb1, size_t nb2, float eps,
        const char *x1, const char * x2, const float * c1, const float * c2, float * y1, float * y2) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    auto x_row = (const float *)(row < nrows1 ? x1 + row*nb1 : x2 + (row - nrows1)*nb2);

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x_row[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = lane_id < block_size/WARP_SIZE ? s_sum[lane_id] : 0.0f;
        tmp = warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    auto dst = row < nrows1 ? y1 + row*ncols : y2 + (row - nrows1)*ncols;
    auto   c = row < nrows1 ? c1 : c2;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * c[col] * x_row[col];
    }
}

static void fused_rms_rms_norm_f32_cuda(int ncols, int nrows1, int nrows2, size_t nb1, size_t nb2, float eps,
        const char * x1, const char * x2, const float * c1, const float * c2, float * y1, float * y2, cudaStream_t stream) {
    GGML_ASSERT(ncols % WARP_SIZE == 0);
    int nrows = nrows1 + nrows2;
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_rms_rms_norm_f32<256><<<nrows, block_dims, 0, stream>>>(ncols, nrows1, nrows2, nb1, nb2, eps, x1, x2, c1, c2, y1, y2);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_rms_rms_norm_f32<1024><<<nrows, block_dims, 0, stream>>>(ncols, nrows1, nrows2, nb1, nb2, eps, x1, x2, c1, c2, y1, y2);
    }
}

void ggml_cuda_op_fused_rms_rms_norm([[maybe_unused]] ggml_backend_cuda_context & ctx, [[maybe_unused]] ggml_tensor * rms1, [[maybe_unused]] ggml_tensor * rms2) {
    GGML_ASSERT(rms1->ne[2] == 1 && rms1->ne[3] == 1);
    GGML_ASSERT(rms2->ne[2] == 1 && rms2->ne[3] == 1);
    GGML_ASSERT(rms1->ne[0] == rms2->ne[0]);
    GGML_ASSERT(rms1->type == GGML_TYPE_F32);
    GGML_ASSERT(rms2->type == GGML_TYPE_F32);
    GGML_ASSERT(rms1->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(rms2->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(rms1->src[0]->ne[0] == rms1->src[1]->ne[0]);
    GGML_ASSERT(rms2->src[0]->ne[0] == rms2->src[1]->ne[0]);
    GGML_ASSERT(ggml_nrows(rms1->src[1]) == 1);
    GGML_ASSERT(ggml_nrows(rms2->src[1]) == 1);
    GGML_ASSERT(rms1->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(rms2->src[1]->type == GGML_TYPE_F32);

    float eps1, eps2;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));
    GGML_ASSERT(eps1 == eps2);

    fused_rms_rms_norm_f32_cuda(rms1->ne[0], rms1->ne[1], rms2->ne[1], rms1->nb[1], rms2->nb[1], eps1,
            (const char  *)rms1->src[0]->data, (const char *)rms2->src[0]->data,
            (const float *)rms1->src[1]->data, (const float *)rms2->src[1]->data,
            (float *)rms1->data, (float *)rms2->data, ctx.stream());


}

template <int block_size, typename src_t>
static __global__ void fused_rms_rms_add_f32(int ncols, int nrows, float * dst,
        const src_t * x1, const float * c1, const src_t * x2, const float * c2, float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    auto x1_row = x1 + row*ncols;
    auto x2_row = x2 + row*ncols;

    float tmp1 = 0.0f, tmp2 = 0.0f;

    for (int col = tid; col < ncols; col += block_size) {
        const float xi1 = (float)x1_row[col];
        const float xi2 = (float)x2_row[col];
        tmp1 += xi1 * xi1;
        tmp2 += xi2 * xi2;
    }

    tmp1 = warp_reduce_sum(tmp1);
    tmp2 = warp_reduce_sum(tmp2);
    if (block_size > WARP_SIZE) {
        __shared__ float s_sum[2*WARP_SIZE];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[2*warp_id+0] = tmp1;
            s_sum[2*warp_id+1] = tmp2;
        }
        __syncthreads();
        tmp1 = lane_id < block_size/WARP_SIZE ? s_sum[2*lane_id+0] : 0.0f;
        tmp2 = lane_id < block_size/WARP_SIZE ? s_sum[2*lane_id+1] : 0.0f;
        tmp1 = warp_reduce_sum(tmp1);
        tmp2 = warp_reduce_sum(tmp2);
    }

    const float mean1 = tmp1 / ncols;
    const float mean2 = tmp2 / ncols;
    const float scale1 = rsqrtf(mean1 + eps);
    const float scale2 = rsqrtf(mean2 + eps);

    dst += row*ncols;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale1 * c1[col] * (float)x1_row[col] + scale2 * c2[col] * (float)x2_row[col];
    }
}

template <typename src_t>
static void fused_rms_rms_add_f32_cuda(int ncols, int nrows, float * dst,
        const src_t * x1, const float * c1, const src_t * x2, const float * c2,
        float eps, cudaStream_t stream) {
    if constexpr (std::is_same_v<src_t, float>) {
        if (ese_cuda_vec4_norm_enabled() && (ncols & 3) == 0 &&
                ((((uintptr_t)dst | (uintptr_t)x1 | (uintptr_t)c1 | (uintptr_t)x2 | (uintptr_t)c2) & 15) == 0)) {
            if (ncols == 1024) { fused_rms_rms_add_f32_vec4<256, 1, true><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols == 2048) { fused_rms_rms_add_f32_vec4<256, 2, true><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols == 3072) { fused_rms_rms_add_f32_vec4<256, 3, true><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols == 4096) { fused_rms_rms_add_f32_vec4<256, 4, true><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols > 1024 && ncols < 2048) { fused_rms_rms_add_f32_vec4<256, 2, false><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols > 2048 && ncols < 3072) { fused_rms_rms_add_f32_vec4<256, 3, false><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
            if (ncols > 3072 && ncols < 4096) { fused_rms_rms_add_f32_vec4<256, 4, false><<<nrows, 256, 0, stream>>>(ncols, dst, x1, c1, x2, c2, eps); return; }
        }
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_rms_rms_add_f32<256><<<nrows, block_dims, 0, stream>>>(ncols, nrows, dst, x1, c1, x2, c2, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_rms_rms_add_f32<1024><<<nrows, block_dims, 0, stream>>>(ncols, nrows, dst, x1, c1, x2, c2, eps);
    }
}

void ggml_cuda_op_fused_rms_rms_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(dst->src[0], dst->src[2]));
    GGML_ASSERT(ggml_are_same_shape(dst->src[0], dst));
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    GGML_ASSERT(ggml_is_contiguous(dst->src[2]));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nrows(dst->src[1]) == 1 && dst->src[1]->ne[0] == dst->src[0]->ne[0]);
    GGML_ASSERT(ggml_nrows(dst->src[3]) == 1 && dst->src[3]->ne[0] == dst->src[2]->ne[0]);
    GGML_ASSERT(dst->src[0]->type == dst->src[2]->type);
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_F32 && dst->src[3]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    int nrows = ggml_nrows(dst);
    int ncols = dst->ne[0];

    if (dst->src[0]->type == GGML_TYPE_F32) {
        fused_rms_rms_add_f32_cuda(ncols, nrows, (float *)dst->data,
                (const float *)dst->src[0]->data, (const float *)dst->src[1]->data,
                (const float *)dst->src[2]->data, (const float *)dst->src[3]->data,
                eps, ctx.stream());
    }
    else if (dst->src[0]->type == GGML_TYPE_F16) {
        fused_rms_rms_add_f32_cuda(ncols, nrows, (float *)dst->data,
                (const half *)dst->src[0]->data, (const float *)dst->src[1]->data,
                (const half *)dst->src[2]->data, (const float *)dst->src[3]->data,
                eps, ctx.stream());
    }
    else if (dst->src[0]->type == GGML_TYPE_BF16) {
        fused_rms_rms_add_f32_cuda(ncols, nrows, (float *)dst->data,
                (const nv_bfloat16 *)dst->src[0]->data, (const float *)dst->src[1]->data,
                (const nv_bfloat16 *)dst->src[2]->data, (const float *)dst->src[3]->data,
                eps, ctx.stream());
    }
    else {
        GGML_ABORT("Not implemented");
    }
}

template <int block_size, typename src_t>
static __global__ void fused_rms_add_rms_f32(int ncols, float * dst1, float * dst2,
        const src_t * x, const float * c1, const float * c2, const float * a, float eps1, float eps2) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    x    += row*ncols;
    a    += row*ncols;
    dst1 += row*ncols;
    dst2 += row*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float xc = (float)x[col];
        tmp += xc*xc;
    }

    __shared__ float sum[block_size/WARP_SIZE];

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    tmp = warp_reduce_sum(tmp);
    if (lane_id == 0) sum[warp_id] = tmp;
    __syncthreads();
    tmp = lane_id < block_size/WARP_SIZE ? sum[lane_id] : 0.0f;
    tmp = warp_reduce_sum(tmp);

    float scale1 = rsqrtf(tmp/ncols + eps1);

    tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float y = scale1 * c1[col] * (float)x[col] + a[col];
        //dst1[col] = y;
        tmp += y*y;
    }

    tmp = warp_reduce_sum(tmp);
    if (lane_id == 0) sum[warp_id] = tmp;
    __syncthreads();
    tmp = lane_id < block_size/WARP_SIZE ? sum[lane_id] : 0.0f;
    tmp = warp_reduce_sum(tmp);

    float scale2 = rsqrtf(tmp/ncols + eps2);

    for (int col = tid; col < ncols; col += block_size) {
        float y   = scale1 * c1[col] * (float)x[col] + a[col];
        dst2[col] = scale2 * c2[col] * y;
        dst1[col] = y;
    }
}

template <typename src_t>
static void fused_rms_add_rms_f32_cuda(int ncols, int nrows, float * dst1, float * dst2,
        const src_t * x, const float * c1, const float * c2, const float * a,
        float eps1, float eps2, cudaStream_t stream) {
    if constexpr (std::is_same_v<src_t, float>) {
        if (ese_cuda_vec4_norm_enabled() && (ncols & 3) == 0 &&
                ((((uintptr_t)dst1 | (uintptr_t)dst2 | (uintptr_t)x | (uintptr_t)c1 | (uintptr_t)c2 | (uintptr_t)a) & 15) == 0)) {
            if (ncols == 1024) { fused_rms_add_rms_f32_vec4<256, 1, true><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols == 2048) { fused_rms_add_rms_f32_vec4<256, 2, true><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols == 3072) { fused_rms_add_rms_f32_vec4<256, 3, true><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols == 4096) { fused_rms_add_rms_f32_vec4<256, 4, true><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols == 5120) { fused_rms_add_rms_f32_vec4<256, 5, true><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols > 1024 && ncols < 2048)  { fused_rms_add_rms_f32_vec4<256, 2, false><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols > 2048 && ncols < 3072)  { fused_rms_add_rms_f32_vec4<256, 3, false><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols > 3072 && ncols < 4096)  { fused_rms_add_rms_f32_vec4<256, 4, false><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
            if (ncols > 4096 && ncols <= 6144) { fused_rms_add_rms_f32_vec4<256, 6, false><<<nrows, 256, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2); return; }
        }
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_rms_add_rms_f32<256><<<nrows, block_dims, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_rms_add_rms_f32<1024><<<nrows, block_dims, 0, stream>>>(ncols, dst1, dst2, x, c1, c2, a, eps1, eps2);
    }
}

void ggml_cuda_op_fused_rms_add_rms(ggml_backend_cuda_context & ctx, ggml_tensor * rms2) {
    GGML_ASSERT(ggml_is_contiguous(rms2->src[0]) && ggml_is_contiguous(rms2));
    GGML_ASSERT(ggml_are_same_shape(rms2->src[0], rms2));
    auto add1 = rms2->src[0];
    GGML_ASSERT(add1->op == GGML_OP_ADD);
    GGML_ASSERT(ggml_are_same_shape(add1->src[0], add1->src[1]));
    GGML_ASSERT(ggml_is_contiguous(add1->src[0]) && ggml_is_contiguous(add1->src[1]));
    GGML_ASSERT(rms2->type == GGML_TYPE_F32 && rms2->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(add1->type == GGML_TYPE_F32 && add1->src[1]->type == GGML_TYPE_F32);
    auto rms1 = add1->src[0];
    GGML_ASSERT(rms1->op == GGML_OP_FUSED_RMS_NORM);
    auto src0 = rms1->src[0];
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(rms1));
    GGML_ASSERT(ggml_are_same_shape(src0, rms1));
    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32);

    float eps1, eps2;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F32) {
        fused_rms_add_rms_f32_cuda(rms2->ne[0], ggml_nrows(rms2), (float *)add1->data, (float *)rms2->data,
                (const float *)src0->data, (const float *)rms1->src[1]->data,
                (const float *)rms2->src[1]->data, (const float *)add1->src[1]->data, eps1, eps2, ctx.stream());
    }
    else if (src0->type == GGML_TYPE_F16) {
        fused_rms_add_rms_f32_cuda(rms2->ne[0], ggml_nrows(rms2), (float *)add1->data, (float *)rms2->data,
                (const half  *)src0->data, (const float *)rms1->src[1]->data,
                (const float *)rms2->src[1]->data, (const float *)add1->src[1]->data, eps1, eps2, ctx.stream());
    }
    else {
        fused_rms_add_rms_f32_cuda(rms2->ne[0], ggml_nrows(rms2), (float *)add1->data, (float *)rms2->data,
                (const nv_bfloat16 *)src0->data, (const float *)rms1->src[1]->data,
                (const float *)rms2->src[1]->data, (const float *)add1->src[1]->data, eps1, eps2, ctx.stream());
    }
}

template <int block_size, typename src_t>
static __global__ void fused_rms_add_f32(int ncols, float * dst,
        const src_t * x, const float * c, const float * a, float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    x   += row*ncols;
    a   += row*ncols;
    dst += row*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float xc = (float)x[col];
        tmp += xc*xc;
    }

    __shared__ float sum[block_size/WARP_SIZE];

    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    tmp = warp_reduce_sum(tmp);
    if (lane_id == 0) sum[warp_id] = tmp;
    __syncthreads();
    tmp = lane_id < block_size/WARP_SIZE ? sum[lane_id] : 0.0f;
    tmp = warp_reduce_sum(tmp);

    float scale = rsqrtf(tmp/ncols + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * c[col] * (float)x[col] + a[col];
    }
}

template <typename src_t>
static void fused_rms_add_f32_cuda(int ncols, int nrows, float * dst,
        const src_t * x, const float * c, const float * a,
        float eps, cudaStream_t stream) {
    if constexpr (std::is_same_v<src_t, float>) {
        if (ese_cuda_vec4_norm_enabled() && (ncols & 3) == 0 &&
                ((((uintptr_t)dst | (uintptr_t)x | (uintptr_t)c | (uintptr_t)a) & 15) == 0)) {
            if (ncols == 1024) { fused_rms_add_f32_vec4<256, 1, true><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols == 2048) { fused_rms_add_f32_vec4<256, 2, true><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols == 3072) { fused_rms_add_f32_vec4<256, 3, true><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols == 4096) { fused_rms_add_f32_vec4<256, 4, true><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols == 5120) { fused_rms_add_f32_vec4<256, 5, true><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols > 1024 && ncols < 2048)  { fused_rms_add_f32_vec4<256, 2, false><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols > 2048 && ncols < 3072)  { fused_rms_add_f32_vec4<256, 3, false><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols > 3072 && ncols < 4096)  { fused_rms_add_f32_vec4<256, 4, false><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols > 4096 && ncols <= 6144) { fused_rms_add_f32_vec4<256, 6, false><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
            if (ncols > 6144 && ncols <= 8192) { fused_rms_add_f32_vec4<256, 8, false><<<nrows, 256, 0, stream>>>(ncols, dst, x, c, a, eps); return; }
        }
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        fused_rms_add_f32<256><<<nrows, block_dims, 0, stream>>>(ncols, dst, x, c, a, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        fused_rms_add_f32<1024><<<nrows, block_dims, 0, stream>>>(ncols, dst, x, c, a, eps);
    }
}

void ggml_cuda_op_fused_rms_add(ggml_backend_cuda_context & ctx, ggml_tensor * add) {
    GGML_ASSERT(ggml_are_same_shape(add->src[0], add->src[1]));
    GGML_ASSERT(add->op == GGML_OP_ADD);
    auto rms = add->src[0];
    auto src = rms->src[0];
    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_are_same_shape(src, rms));
    GGML_ASSERT(ggml_are_same_shape(add, rms));
    GGML_ASSERT(src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_BF16);
    GGML_ASSERT(rms->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(add->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nrows(rms->src[1]) == 1);

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    if (src->type == GGML_TYPE_F32) {
        fused_rms_add_f32_cuda(rms->ne[0], ggml_nrows(rms), (float *)add->data,
                (const float *)src->data, (const float *)rms->src[1]->data,
                (const float *)add->src[1]->data, eps, ctx.stream());
    } else if (src->type == GGML_TYPE_F16) {
        fused_rms_add_f32_cuda(rms->ne[0], ggml_nrows(rms), (float *)add->data,
                (const half *)src->data, (const float *)rms->src[1]->data,
                (const float *)add->src[1]->data, eps, ctx.stream());
    } else {
        fused_rms_add_f32_cuda(rms->ne[0], ggml_nrows(rms), (float *)add->data,
                (const nv_bfloat16 *)src->data, (const float *)rms->src[1]->data,
                (const float *)add->src[1]->data, eps, ctx.stream());
    }
}

bool ggml_cuda_op_fused_rms_norm_mul_sigmoid(ggml_backend_cuda_context & ctx,
        const ggml_tensor * norm_node, const ggml_tensor * gate_src, ggml_tensor * dst,
        void * q8_1_dst, bool * emitted_q8_1, bool is_silu) {
    if (emitted_q8_1) *emitted_q8_1 = false;
    if (!norm_node || !gate_src || !dst) return false;
    if (norm_node->op != GGML_OP_FUSED_RMS_NORM || norm_node->op_params[1] != 0) return false;
    const ggml_tensor * x = norm_node->src[0];
    const ggml_tensor * y = norm_node->src[1];
    if (!x || !y) return false;
    if (x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        gate_src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || ggml_nrows(y) != 1) return false;
    if (y->ne[0] != x->ne[0] || !ggml_are_same_shape(x, dst)) return false;

    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    if (ncols <= 0 || nrows <= 0 || (ncols % WARP_SIZE) != 0) return false;

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const bool strided = !ggml_is_contiguous(gate_src);
    int heads_per_tok = 1;
    size_t gate_nb1 = 0;
    if (strided) {
        if (gate_src->ne[2] != 1 || gate_src->ne[3] != 1 || gate_src->nb[0] != sizeof(float)) return false;
        if ((gate_src->ne[0] % ncols) != 0 || gate_src->ne[0] * gate_src->ne[1] != ncols * nrows) return false;
        heads_per_tok = (int)(gate_src->ne[0] / ncols);
        gate_nb1 = gate_src->nb[1];
    } else {
        if (ggml_nelements(gate_src) != ncols * nrows) return false;
    }

    auto launch = [&](auto strided_tag, auto silu_tag) {
        constexpr bool S = decltype(strided_tag)::value;
        constexpr bool L = decltype(silu_tag)::value;
        if (ncols == 128) {
            if (q8_1_dst != nullptr && WARP_SIZE == QK8_1) {
                fused_rms_norm_mul_sigmoid_f32<128, S, true, L><<<(unsigned int)nrows, 128, 0, ctx.stream()>>>(
                        (const float *)x->data, (const float *)y->data, (const char *)gate_src->data,
                        (float *)dst->data, (int)ncols, heads_per_tok, gate_nb1, eps,
                        (block_q8_1 *)q8_1_dst);
                if (emitted_q8_1) *emitted_q8_1 = true;
            } else {
                fused_rms_norm_mul_sigmoid_f32<128, S, false, L><<<(unsigned int)nrows, 128, 0, ctx.stream()>>>(
                        (const float *)x->data, (const float *)y->data, (const char *)gate_src->data,
                        (float *)dst->data, (int)ncols, heads_per_tok, gate_nb1, eps);
            }
        } else if (ncols == 64) {
            fused_rms_norm_mul_sigmoid_f32<64, S, false, L><<<(unsigned int)nrows, 64, 0, ctx.stream()>>>(
                    (const float *)x->data, (const float *)y->data, (const char *)gate_src->data,
                    (float *)dst->data, (int)ncols, heads_per_tok, gate_nb1, eps);
        } else if (ncols < 1024) {
            fused_rms_norm_mul_sigmoid_f32<256, S, false, L><<<(unsigned int)nrows, 256, 0, ctx.stream()>>>(
                    (const float *)x->data, (const float *)y->data, (const char *)gate_src->data,
                    (float *)dst->data, (int)ncols, heads_per_tok, gate_nb1, eps);
        } else {
            fused_rms_norm_mul_sigmoid_f32<1024, S, false, L><<<(unsigned int)nrows, 1024, 0, ctx.stream()>>>(
                    (const float *)x->data, (const float *)y->data, (const char *)gate_src->data,
                    (float *)dst->data, (int)ncols, heads_per_tok, gate_nb1, eps);
        }
    };
    if (strided) {
        if (is_silu) launch(std::true_type{}, std::true_type{});
        else         launch(std::true_type{}, std::false_type{});
    } else {
        if (is_silu) launch(std::false_type{}, std::true_type{});
        else         launch(std::false_type{}, std::false_type{});
    }
    return true;
}
