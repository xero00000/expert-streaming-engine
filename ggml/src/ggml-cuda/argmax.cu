#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval || (val == maxval && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -FLT_MAX;
                argmax = -1;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

template <int kBlockSize>
static __global__ void argmax_f32_part(
        const float * __restrict__ x,
        float       * __restrict__ part_val,
        int32_t     * __restrict__ part_idx,
        const int64_t ncols,
        const int     n_parts) {
    const int64_t row  = blockIdx.y;
    const int     part = blockIdx.x;
    const int     tid  = threadIdx.x;

    const float * rowx = x + row * ncols;
    const int64_t vec_cols = ncols >> 2;
    const bool aligned16 = (((uintptr_t) rowx & 15) == 0);

    float maxval = -FLT_MAX;
    int   argmax = -1;

    const int64_t stride_vec = (int64_t) n_parts * kBlockSize;
    if (aligned16) {
        const float4 * rowx4 = reinterpret_cast<const float4 *>(rowx);
        for (int64_t v = (int64_t) part * kBlockSize + tid; v < vec_cols; v += stride_vec) {
            const float4 q = rowx4[v];
            const int base = (int) (v << 2);
            if (q.x > maxval || (q.x == maxval && (argmax < 0 || base + 0 < argmax))) { maxval = q.x; argmax = base + 0; }
            if (q.y > maxval || (q.y == maxval && (argmax < 0 || base + 1 < argmax))) { maxval = q.y; argmax = base + 1; }
            if (q.z > maxval || (q.z == maxval && (argmax < 0 || base + 2 < argmax))) { maxval = q.z; argmax = base + 2; }
            if (q.w > maxval || (q.w == maxval && (argmax < 0 || base + 3 < argmax))) { maxval = q.w; argmax = base + 3; }
        }
        if (part == 0) {
            for (int64_t col = (vec_cols << 2) + tid; col < ncols; col += kBlockSize) {
                const float val = rowx[col];
                if (val > maxval || (val == maxval && (argmax < 0 || (int) col < argmax))) {
                    maxval = val;
                    argmax = (int) col;
                }
            }
        }
    } else {
        for (int64_t col = (int64_t) part * kBlockSize + tid; col < ncols; col += stride_vec) {
            const float val = rowx[col];
            if (val > maxval || (val == maxval && (argmax < 0 || (int) col < argmax))) {
                maxval = val;
                argmax = (int) col;
            }
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    constexpr int n_warps = kBlockSize / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    __shared__ float shared_maxval[n_warps];
    __shared__ int   shared_argmax[n_warps];
    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
    }
    __syncthreads();

    if (warp_id == 0) {
        if (lane_id < n_warps) {
            maxval = shared_maxval[lane_id];
            argmax = shared_argmax[lane_id];
        } else {
            maxval = -FLT_MAX;
            argmax = -1;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
            const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            part_val[row * n_parts + part] = maxval;
            part_idx[row * n_parts + part] = argmax;
        }
    }
}

static __global__ void argmax_f32_final(
        const float   * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t       * __restrict__ dst,
        const int       n_parts) {
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    for (int i = tid; i < n_parts; i += blockDim.x) {
        const float val = part_val[row * n_parts + i];
        const int   col = part_idx[row * n_parts + i];
        if (col >= 0 && (val > maxval || (val == maxval && (argmax < 0 || col < argmax)))) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (col >= 0 && (val > maxval || (val == maxval && (argmax < 0 || col < argmax)))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    if (n_warps > 1) {
        __shared__ float shared_maxval[32];
        __shared__ int   shared_argmax[32];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -FLT_MAX;
                argmax = -1;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (col >= 0 && (val > maxval || (val == maxval && (argmax < 0 || col < argmax)))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }
    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

static __device__ __forceinline__ void online_softmax_merge(
        float & m, int & idx, float & s,
        const float vm, const int vidx, const float vs) {
    if (vidx < 0) return;
    if (idx < 0) {
        m = vm; idx = vidx; s = vs;
        return;
    }
    if (vm > m) {
        s = s * __expf(m - vm) + vs;
        m = vm;
        idx = vidx;
    } else {
        s += vs * __expf(vm - m);
        if (vm == m && vidx < idx) {
            idx = vidx;
        }
    }
}

static __global__ void argmax_prob_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;
    const float * rowx = x + row * ncols;

    float maxval  = -FLT_MAX;
    int   argmax  = -1;
    float sum_exp = 0.0f;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        online_softmax_merge(maxval, argmax, sum_exp, rowx[col], col, 1.0f);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
        online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        __shared__ float shared_sumexp[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
            shared_sumexp[warp_id] = sum_exp;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval  = shared_maxval[lane_id];
                argmax  = shared_argmax[lane_id];
                sum_exp = shared_sumexp[lane_id];
            } else {
                maxval  = -FLT_MAX;
                argmax  = -1;
                sum_exp = 0.0f;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
                online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        const float p = (argmax >= 0 && sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        dst[2 * row + 0] = argmax;
        dst[2 * row + 1] = __float_as_int(p);
    }
}

template <int kBlockSize>
static __global__ void argmax_prob_f32_part(
        const float * __restrict__ x,
        float       * __restrict__ part_val,
        int32_t     * __restrict__ part_idx,
        float       * __restrict__ part_sum,
        const int64_t ncols,
        const int     n_parts) {
    const int64_t row  = blockIdx.y;
    const int     part = blockIdx.x;
    const int     tid  = threadIdx.x;

    const float * rowx = x + row * ncols;
    const int64_t vec_cols = ncols >> 2;
    const bool aligned16 = (((uintptr_t) rowx & 15) == 0);

    float maxval  = -FLT_MAX;
    int   argmax  = -1;
    float sum_exp = 0.0f;

    const int64_t stride_vec = (int64_t) n_parts * kBlockSize;
    if (aligned16) {
        const float4 * rowx4 = reinterpret_cast<const float4 *>(rowx);
        for (int64_t v = (int64_t) part * kBlockSize + tid; v < vec_cols; v += stride_vec) {
            const float4 q = rowx4[v];
            const int base = (int) (v << 2);
            online_softmax_merge(maxval, argmax, sum_exp, q.x, base + 0, 1.0f);
            online_softmax_merge(maxval, argmax, sum_exp, q.y, base + 1, 1.0f);
            online_softmax_merge(maxval, argmax, sum_exp, q.z, base + 2, 1.0f);
            online_softmax_merge(maxval, argmax, sum_exp, q.w, base + 3, 1.0f);
        }
        if (part == 0) {
            for (int64_t col = (vec_cols << 2) + tid; col < ncols; col += kBlockSize) {
                online_softmax_merge(maxval, argmax, sum_exp, rowx[col], (int) col, 1.0f);
            }
        }
    } else {
        for (int64_t col = (int64_t) part * kBlockSize + tid; col < ncols; col += stride_vec) {
            online_softmax_merge(maxval, argmax, sum_exp, rowx[col], (int) col, 1.0f);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
        online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
    }

    constexpr int n_warps = kBlockSize / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    __shared__ float shared_maxval[n_warps];
    __shared__ int   shared_argmax[n_warps];
    __shared__ float shared_sumexp[n_warps];
    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
        shared_sumexp[warp_id] = sum_exp;
    }
    __syncthreads();
    if (warp_id == 0) {
        if (lane_id < n_warps) {
            maxval  = shared_maxval[lane_id];
            argmax  = shared_argmax[lane_id];
            sum_exp = shared_sumexp[lane_id];
        } else {
            maxval  = -FLT_MAX;
            argmax  = -1;
            sum_exp = 0.0f;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
            const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
            const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
            online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
        }
        if (lane_id == 0) {
            part_val[row * n_parts + part] = maxval;
            part_idx[row * n_parts + part] = argmax;
            part_sum[row * n_parts + part] = sum_exp;
        }
    }
}

static __global__ void argmax_prob_f32_final(
        const float   * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        const float   * __restrict__ part_sum,
        int32_t       * __restrict__ dst,
        const int       n_parts) {
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    float maxval  = -FLT_MAX;
    int   argmax  = -1;
    float sum_exp = 0.0f;
    for (int i = tid; i < n_parts; i += blockDim.x) {
        online_softmax_merge(maxval, argmax, sum_exp,
                part_val[row * n_parts + i],
                part_idx[row * n_parts + i],
                part_sum[row * n_parts + i]);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
        online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    if (n_warps > 1) {
        __shared__ float shared_maxval[32];
        __shared__ int   shared_argmax[32];
        __shared__ float shared_sumexp[32];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
            shared_sumexp[warp_id] = sum_exp;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval  = shared_maxval[lane_id];
                argmax  = shared_argmax[lane_id];
                sum_exp = shared_sumexp[lane_id];
            } else {
                maxval  = -FLT_MAX;
                argmax  = -1;
                sum_exp = 0.0f;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float vm = __shfl_down_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   vi = __shfl_down_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                const float vs = __shfl_down_sync(0xFFFFFFFF, sum_exp, offset, WARP_SIZE);
                online_softmax_merge(maxval, argmax, sum_exp, vm, vi, vs);
            }
        }
    }
    if (warp_id == 0 && lane_id == 0) {
        const float p = (argmax >= 0 && sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        dst[2 * row + 0] = argmax;
        dst[2 * row + 1] = __float_as_int(p);
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const bool with_prob = (dst->op_params[0] != 0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // For large vocab rows (e.g. 248K logits) with small batch size, parallelize across SMs
    // using a persistent per-context workspace so CUDA Graph capture never touches ctx.pool().
    if (ne00 >= 16384 && nrows <= (int64_t) ggml_backend_cuda_context::k_argmax_workspace_max_rows) {
        constexpr int kBlockSize = 256;
        constexpr int kParts     = (int) ggml_backend_cuda_context::k_argmax_workspace_parts;
        if (void * ws = ctx.get_argmax_workspace()) {
            const size_t n_slots = ggml_backend_cuda_context::k_argmax_workspace_max_rows * kParts;
            float   * part_val = static_cast<float *>(ws);
            int32_t * part_idx = reinterpret_cast<int32_t *>(part_val + n_slots);
            float   * part_sum = reinterpret_cast<float *>(part_idx + n_slots);
            const dim3 grid_part(kParts, (unsigned int) nrows, 1);
            if (with_prob) {
                argmax_prob_f32_part<kBlockSize><<<grid_part, kBlockSize, 0, stream>>>(
                        src0_d, part_val, part_idx, part_sum, ne00, kParts);
                argmax_prob_f32_final<<<(unsigned int) nrows, 64, 0, stream>>>(
                        part_val, part_idx, part_sum, dst_d, kParts);
            } else {
                argmax_f32_part<kBlockSize><<<grid_part, kBlockSize, 0, stream>>>(
                        src0_d, part_val, part_idx, ne00, kParts);
                argmax_f32_final<<<(unsigned int) nrows, 64, 0, stream>>>(
                        part_val, part_idx, dst_d, kParts);
            }
            return;
        }
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    if (with_prob) {
        argmax_prob_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
    } else {
        argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
    }
}
