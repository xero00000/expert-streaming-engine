#include "common.cuh"
#include "delta-net.cuh"
#include <vector>
#include <cmath>
// Note: cstdlib/cstring are transitively included via common.cuh -> cuda_runtime.h.
// Do NOT add explicit includes here — conda nvcc's host compiler picks up a
// mismatched glibc sysroot that defines _Float32/64/128 types incompatible
// with this nvcc version, causing 100+ errors on stdlib.h / wchar.h.

// Delta Net Linear Attention Kernel for Qwen3-Next (HEAD_DIM=128)
// State layout: [S_v, S_v*H_v, 1, n_seqs] (column-major)

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Pure IEEE-754 RNE BF16 <-> FP32 helpers (works identically on sm_75, sm_86, sm_89+, HIP, MUSA).
static __device__ __forceinline__ float dn_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ uint16_t dn_f32_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x00007FFFu + lsb) >> 16);
}

template <typename T>
static __device__ __forceinline__ size_t dn_state_offset(size_t elem_off) {
    return elem_off;
}
template <>
__device__ __forceinline__ size_t dn_state_offset<block_q8_0>(size_t elem_off) {
    return elem_off >> 5;
}

template <typename T>
static __device__ __forceinline__ float4 dn_load_state4(const T * ptr, int lane);
template <>
__device__ __forceinline__ float4 dn_load_state4<float>(const float * ptr, int lane) {
    return reinterpret_cast<const float4 *>(ptr)[lane];
}
template <>
__device__ __forceinline__ float4 dn_load_state4<uint16_t>(const uint16_t * ptr, int lane) {
    const uint2 v = reinterpret_cast<const uint2 *>(ptr)[lane];
    return make_float4(
        dn_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)),
        dn_bf16_to_f32(static_cast<uint16_t>(v.x >> 16)),
        dn_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)),
        dn_bf16_to_f32(static_cast<uint16_t>(v.y >> 16)));
}
template <>
__device__ __forceinline__ float4 dn_load_state4<block_q8_0>(const block_q8_0 * ptr, int lane) {
    const block_q8_0 & blk = ptr[lane >> 3];
    const float d = __half2float(blk.d);
    const int o = (lane & 7) * 4;
    return make_float4(
        static_cast<float>(blk.qs[o + 0]) * d,
        static_cast<float>(blk.qs[o + 1]) * d,
        static_cast<float>(blk.qs[o + 2]) * d,
        static_cast<float>(blk.qs[o + 3]) * d);
}

template <typename T>
static __device__ __forceinline__ void dn_store_state4(T * ptr, int lane, float a, float b, float c, float d);
template <>
__device__ __forceinline__ void dn_store_state4<float>(float * ptr, int lane, float a, float b, float c, float d) {
    reinterpret_cast<float4 *>(ptr)[lane] = make_float4(a, b, c, d);
}
template <>
__device__ __forceinline__ void dn_store_state4<uint16_t>(uint16_t * ptr, int lane, float a, float b, float c, float d) {
    const uint32_t lo = static_cast<uint32_t>(dn_f32_to_bf16_rn(a)) | (static_cast<uint32_t>(dn_f32_to_bf16_rn(b)) << 16);
    const uint32_t hi = static_cast<uint32_t>(dn_f32_to_bf16_rn(c)) | (static_cast<uint32_t>(dn_f32_to_bf16_rn(d)) << 16);
    reinterpret_cast<uint2 *>(ptr)[lane] = make_uint2(lo, hi);
}
template <>
__device__ __forceinline__ void dn_store_state4<block_q8_0>(block_q8_0 * ptr, int lane, float a, float b, float c, float d) {
    // 8 consecutive lanes x 4 floats = 32 floats = 1 exact block_q8_0!
    float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    block_q8_0 & blk = ptr[lane >> 3];
    if ((lane & 7) == 0) {
        blk.d = __float2half(sc);
    }
    const int o = (lane & 7) * 4;
    blk.qs[o + 0] = static_cast<int8_t>(__float2int_rn(a * inv_sc));
    blk.qs[o + 1] = static_cast<int8_t>(__float2int_rn(b * inv_sc));
    blk.qs[o + 2] = static_cast<int8_t>(__float2int_rn(c * inv_sc));
    blk.qs[o + 3] = static_cast<int8_t>(__float2int_rn(d * inv_sc));
}

template <typename T>
static __device__ __forceinline__ float dn_load_state1(const T * ptr, int idx);
template <>
__device__ __forceinline__ float dn_load_state1<float>(const float * ptr, int idx) {
    return ptr[idx];
}
template <>
__device__ __forceinline__ float dn_load_state1<uint16_t>(const uint16_t * ptr, int idx) {
    return dn_bf16_to_f32(ptr[idx]);
}
template <>
__device__ __forceinline__ float dn_load_state1<block_q8_0>(const block_q8_0 * ptr, int idx) {
    const block_q8_0 & blk = ptr[idx >> 5];
    return static_cast<float>(blk.qs[idx & 31]) * __half2float(blk.d);
}

template <typename T>
static __device__ __forceinline__ void dn_store_state1(T * ptr, int idx, float v);
template <>
__device__ __forceinline__ void dn_store_state1<float>(float * ptr, int idx, float v) {
    ptr[idx] = v;
}
template <>
__device__ __forceinline__ void dn_store_state1<uint16_t>(uint16_t * ptr, int idx, float v) {
    ptr[idx] = dn_f32_to_bf16_rn(v);
}
template <>
__device__ __forceinline__ void dn_store_state1<block_q8_0>(block_q8_0 * ptr, int idx, float v) {
    // Full warp of 32 lanes writes 1 exact contiguous block_q8_0 (idx & 31 == lane).
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    block_q8_0 & blk = ptr[idx >> 5];
    if ((idx & 31) == 0) {
        blk.d = __float2half(sc);
    }
    blk.qs[idx & 31] = static_cast<int8_t>(__float2int_rn(v * inv_sc));
}

template <int block_size>
__device__ __forceinline__ float reduce_sum(float x, float * s) {
    x = warp_reduce_sum(x);
    if constexpr (block_size > WARP_SIZE) {
        //__shared__ float s[block_size/WARP_SIZE];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s[warp_id] = x;
        }
        __syncthreads();
        x = lane_id < block_size/WARP_SIZE ? s[lane_id] : 0.0f;
        x = warp_reduce_sum(x);
    }
    return x;
}

template <int HEAD_DIM, int block_size, int NORM_MODE = 0, bool FUSED_BA = false, int ROWS_PER_WARP = 1, typename StateInT = float, typename StateOutT = float>
__global__ void delta_net_recurrent_f32(
    const float * __restrict__ q,         // [HEAD_DIM, n_tokens, n_heads, n_seqs]
    const float * __restrict__ k,         // [HEAD_DIM, n_tokens, n_heads, n_seqs]
    const float * __restrict__ v,         // [HEAD_DIM, n_tokens, n_heads, n_seqs]
    const float * __restrict__ g,         // [n_tokens, 1, n_heads, n_seqs]
    const float * __restrict__ beta_in,   // [1, n_tokens, n_heads, n_seqs]
    const StateInT * state_in,            // [HEAD_DIM, HEAD_DIM*n_heads, 1, n_seqs], aliases state_out when fused
    float * __restrict__ dst,             // output
    StateOutT * state_out,                // new state
    float * __restrict__ saved_states,
    const int64_t n_heads,
    const int64_t gqa_ratio,
    const int repeat_type,
    const int64_t n_tokens,
    const int64_t n_seqs,
    const bool kda,
    size_t vnb1, size_t vnb2, size_t vnb3,
    size_t qnb1 = 0, size_t qnb2 = 0, size_t qnb3 = 0,
    size_t knb1 = 0, size_t knb2 = 0, size_t knb3 = 0,
    float q_eps = 0.0f, float q_out_scale = 1.0f,
    float k_eps = 0.0f, float k_out_scale = 1.0f,
    const float * __restrict__ a_raw = nullptr,
    const float * __restrict__ dt_bias = nullptr,
    const float * __restrict__ ssm_a = nullptr,
    size_t anb1 = 0,
    const float * __restrict__ b_raw = nullptr,
    size_t bnb1 = 0,
    bool compact_ckpt = false,
    bool reset_state = false) {
    constexpr int num_warps = block_size / WARP_SIZE;
    constexpr int blocks_per_head = HEAD_DIM / (num_warps * ROWS_PER_WARP);
    constexpr int elems_per_lane = HEAD_DIM / WARP_SIZE;
    static_assert(HEAD_DIM % (num_warps * ROWS_PER_WARP) == 0 && HEAD_DIM % WARP_SIZE == 0, "bad HEAD_DIM");

    const int batch_idx    = blockIdx.x / (blocks_per_head * n_heads);
    const int sub_head_idx = blockIdx.x % (blocks_per_head * n_heads);
    const int head_idx     = sub_head_idx / blocks_per_head;
    const int sub_idx      = sub_head_idx % blocks_per_head;
    const int head_idx_kq  = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);
    const int tid          = threadIdx.x;
    const int warp_id      = tid / WARP_SIZE;
    const int lane         = tid % WARP_SIZE;
    const int row_base     = (sub_idx * num_warps + warp_id) * ROWS_PER_WARP;

    // Strides for input tensors (column-major)
    // Q/K/V: [HEAD_DIM, n_tokens, n_heads, n_seqs]
    const int64_t qkv_stride_token = HEAD_DIM;
    const int64_t qkv_stride_head = HEAD_DIM * n_tokens;
    const int64_t qkv_stride_batch = HEAD_DIM * n_tokens * n_heads;
    const int64_t qkv_stride_batch_kq = qkv_stride_batch / gqa_ratio;

    // G/Beta: [n_tokens, 1, n_heads, n_seqs] / [1, n_tokens, n_heads, n_seqs]
    const int64_t g_stride_batch = (kda ? HEAD_DIM : 1) * n_tokens * n_heads;

    // State: [HEAD_DIM, HEAD_DIM*n_heads, 1, n_seqs]
    // Canonical ESE DeltaNet state layout is [key, value] = key + value*HEAD_DIM.
    // Each warp owns one value row (row_out) and its 32 lanes stripe across keys
    // (col = lane + i*32) for 100% coalesced 128-byte loads/stores and warp-only reductions.
    const int64_t state_head_offset = head_idx * HEAD_DIM * HEAD_DIM;
    const int64_t state_batch_stride = HEAD_DIM * HEAD_DIM * n_heads;

    // State step stride for save_all_states: HEAD_DIM^2 * n_heads * n_seqs
    const int64_t state_step_stride = HEAD_DIM * HEAD_DIM * n_heads * n_seqs;

    // Pointers for this batch/head
    const float * q_ptr = NORM_MODE == 0
        ? (q + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head)
        : (q + batch_idx * qnb3 + head_idx_kq * qnb2);
    const float * k_ptr = NORM_MODE == 0
        ? (k + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head)
        : (k + batch_idx * knb3 + head_idx_kq * knb2);
    const float * v_ptr = v + batch_idx * vnb3 + head_idx * vnb2;
    const float * g_ptr = g + batch_idx * g_stride_batch + head_idx * (kda ? HEAD_DIM * n_tokens : 1);
    const float * beta_ptr = beta_in + batch_idx * (n_tokens * n_heads) +
        (kda ? head_idx * n_tokens : head_idx);
    const StateInT * state_src = state_in + dn_state_offset<StateInT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    // Output layout: [head_v_dim, num_v_heads, n_seq_tokens, n_seqs]
    float * out_base = dst + batch_idx * (HEAD_DIM * n_heads * n_tokens) + head_idx * HEAD_DIM;
    const int64_t out_token_stride = HEAD_DIM * n_heads;
    StateOutT * state_dst = state_out + dn_state_offset<StateOutT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    // Shared memory for Q and K (all n_tokens hoisted when NORM_MODE != 0 && elems_per_lane == 4)
    extern __shared__ float smem[];
    float * sQ = smem;
    float * sK = (NORM_MODE != 0 && elems_per_lane == 4 && num_warps >= 2)
        ? (sQ + n_tokens * HEAD_DIM)
        : (sQ + HEAD_DIM);

    const float scale = rsqrtf((float)HEAD_DIM);

    __shared__ float sum_helper[num_warps];
    __shared__ float s_g_beta[8][2];

    // Keep this warp's state row(s) in registers, coalesced across keys.
    // For HEAD_DIM == 128 (elems_per_lane == 4), pack 4 consecutive keys per lane for 128-bit float4 loads/stores.
    float state_local[ROWS_PER_WARP][elems_per_lane];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row_out = row_base + r;
        if (reset_state) {
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                state_local[r][i] = 0.0f;
            }
        } else if constexpr (elems_per_lane == 4) {
            const float4 sv = dn_load_state4<StateInT>(state_src + dn_state_offset<StateInT>((size_t) row_out * HEAD_DIM), lane);
            state_local[r][0] = sv.x;
            state_local[r][1] = sv.y;
            state_local[r][2] = sv.z;
            state_local[r][3] = sv.w;
        } else {
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int col = lane + i * WARP_SIZE;
                state_local[r][i] = dn_load_state1<StateInT>(state_src, row_out * HEAD_DIM + col);
            }
        }
    }

    if constexpr (NORM_MODE != 0 && elems_per_lane == 4 && num_warps >= 2) {
        // Hoist Q/K normalization and fused gate/beta computation for ALL n_tokens (<=8)
        // in parallel across warps with ONE single __syncthreads() for the entire kernel.
        for (int idx = warp_id; idx < 2 * (int)n_tokens; idx += num_warps) {
            const int tok = idx >> 1;
            if ((idx & 1) == 0) {
                const float4 qv = reinterpret_cast<const float4 *>(q_ptr + tok * qnb1)[lane];
                float tmp = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
                tmp = warp_reduce_sum(tmp);
                float nrm;
                if constexpr (NORM_MODE == 1) {
                    nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + q_eps) * q_out_scale;
                } else {
                    nrm = rsqrtf(fmaxf(tmp, q_eps * q_eps));
                }
                reinterpret_cast<float4 *>(sQ + tok * HEAD_DIM)[lane] = make_float4(
                    (qv.x * nrm) * scale, (qv.y * nrm) * scale, (qv.z * nrm) * scale, (qv.w * nrm) * scale);
            } else {
                const float4 kv = reinterpret_cast<const float4 *>(k_ptr + tok * knb1)[lane];
                float tmp = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
                tmp = warp_reduce_sum(tmp);
                float nrm;
                if constexpr (NORM_MODE == 1) {
                    nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + k_eps) * k_out_scale;
                } else {
                    nrm = rsqrtf(fmaxf(tmp, k_eps * k_eps));
                }
                reinterpret_cast<float4 *>(sK + tok * HEAD_DIM)[lane] = make_float4(
                    kv.x * nrm, kv.y * nrm, kv.z * nrm, kv.w * nrm);
            }
        }
        if constexpr (FUSED_BA && num_warps >= 3) {
            // Run on an idle warp when n_tokens <= 3 (warps 0..5 do Q/K, warp 6 does all gates/betas in parallel).
            const int ba_warp = (2 * (int)n_tokens < num_warps) ? (num_warps - 1) : 2;
            if (warp_id == ba_warp && lane < (int)n_tokens) {
                const float av = a_raw[lane * anb1 + head_idx];
                const float x  = av + dt_bias[head_idx];
                float sp;
                if (x > 20.0f) {
                    sp = x;
                } else if (x < -86.5f) {
                    sp = 0.0f;
                } else {
                    // Exact pure-FP32 softplus (~1 ULP vs double, immune to --use_fast_math, zero FP64 reg bloat).
                    const float k_f = rintf(x * 1.4426950408889634f);
                    const int   k   = (int)k_f;
                    float r = fmaf(-k_f, 0.693145751953125f, x);
                    r = fmaf(-k_f, 1.428606765330187e-6f, r);
                    float p = 1.98412698e-4f;
                    p = fmaf(p, r, 1.38888889e-3f);
                    p = fmaf(p, r, 8.33333333e-3f);
                    p = fmaf(p, r, 4.16666667e-2f);
                    p = fmaf(p, r, 1.66666667e-1f);
                    p = fmaf(p, r, 5.0e-1f);
                    p = fmaf(p, r, 1.0f);
                    p = fmaf(p, r, 1.0f);
                    const float u = p * __int_as_float((k + 127) << 23);
                    float z;
                    int m = 0;
                    if (u < 0.41421356f) {
                        z = __fdiv_rn(u, 2.0f + u);
                    } else {
                        const float y = 1.0f + u;
                        const uint32_t yi = __float_as_uint(y);
                        m = (int)((yi + 0x004a0000u) >> 23) - 127;
                        const float f = __uint_as_float(yi - ((uint32_t)m << 23));
                        z = __fdiv_rn(f - 1.0f, f + 1.0f);
                    }
                    const float z2 = z * z;
                    float lp = 1.0f / 9.0f;
                    lp = fmaf(lp, z2, 1.0f / 7.0f);
                    lp = fmaf(lp, z2, 1.0f / 5.0f);
                    lp = fmaf(lp, z2, 1.0f / 3.0f);
                    lp = fmaf(lp, z2, 1.0f);
                    const float log_f = 2.0f * z * lp;
                    sp = fmaf((float)m, 0.693145751953125f, fmaf((float)m, 1.428606765330187e-6f, log_f));
                }
                const float gv = ssm_a[head_idx] * sp;
                s_g_beta[lane][0] = expf(fminf(gv, 50.0f));
                const float bv = b_raw[lane * bnb1 + head_idx];
                s_g_beta[lane][1] = sigmoid_f(bv);
            }
        }
        __syncthreads();
    }

    for (int64_t t = 0; t < n_tokens; t++) {
        float attn_score;
        float4 kv4, qv4;
        if constexpr (NORM_MODE != 0 && elems_per_lane == 4 && num_warps >= 2) {
            kv4 = reinterpret_cast<const float4 *>(sK + t * HEAD_DIM)[lane];
            qv4 = reinterpret_cast<const float4 *>(sQ + t * HEAD_DIM)[lane];
            attn_score = warp_reduce_sum(fmaf(qv4.x, kv4.x, fmaf(qv4.y, kv4.y, fmaf(qv4.z, kv4.z, qv4.w * kv4.w))));
        } else {
            float sum_kq = 0.0f;
            for (int i = tid; i < HEAD_DIM; i += block_size) {
                const float qv = q_ptr[t * qkv_stride_token + i] * scale;
                const float kv = k_ptr[t * qkv_stride_token + i];
                sQ[i] = qv;
                sK[i] = kv;
                sum_kq += kv * qv;
            }

            // reduce_sum executes __syncthreads() before reading sum_helper, which also
            // publishes sQ and sK to all warps in the block.
            attn_score = reduce_sum<block_size>(sum_kq, sum_helper);
            if constexpr (elems_per_lane == 4) {
                kv4 = reinterpret_cast<const float4 *>(sK)[lane];
                qv4 = reinterpret_cast<const float4 *>(sQ)[lane];
            }
        }

        const float beta_val = FUSED_BA ? s_g_beta[t][1] : sigmoid_f(beta_ptr[kda ? t : t * n_heads]);
        const float decay    = FUSED_BA ? s_g_beta[t][0] : (kda ? 1.0f : expf(fminf(g_ptr[t * n_heads], 50.0f)));

        if (kda) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if constexpr (elems_per_lane == 4) {
                    const float4 gv = reinterpret_cast<const float4 *>(g_ptr + t * HEAD_DIM)[lane];
                    state_local[r][0] *= expf(fminf(gv.x, 50.0f));
                    state_local[r][1] *= expf(fminf(gv.y, 50.0f));
                    state_local[r][2] *= expf(fminf(gv.z, 50.0f));
                    state_local[r][3] *= expf(fminf(gv.w, 50.0f));
                } else {
#pragma unroll
                    for (int i = 0; i < elems_per_lane; ++i) {
                        const int col = lane + i * WARP_SIZE;
                        state_local[r][i] *= expf(fminf(g_ptr[t * HEAD_DIM + col], 50.0f));
                    }
                }
            }
        }

        if (saved_states && t < n_tokens - 1 && compact_ckpt) {
            if constexpr (elems_per_lane == 4) {
                if (sub_idx == 0 && warp_id == 0) {
                    float * log_head = saved_states + state_batch_stride + (size_t(t) * n_heads + head_idx) * 260;
                    reinterpret_cast<float4 *>(log_head)[lane] = kv4;
                    if (lane == 0) {
                        log_head[256] = decay;
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row_out = row_base + r;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            if constexpr (elems_per_lane == 4) {
                sum1 = fmaf(state_local[r][0], kv4.x, fmaf(state_local[r][1], kv4.y, fmaf(state_local[r][2], kv4.z, state_local[r][3] * kv4.w)));
                sum2 = fmaf(state_local[r][0], qv4.x, fmaf(state_local[r][1], qv4.y, fmaf(state_local[r][2], qv4.z, state_local[r][3] * qv4.w)));
            } else {
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    sum1 += state_local[r][i] * sK[col];
                    sum2 += state_local[r][i] * sQ[col];
                }
            }
            sum1 = warp_reduce_sum(sum1);
            sum2 = warp_reduce_sum(sum2);

            const float sv_new = beta_val * (v_ptr[t * vnb1 + row_out] - sum1 * decay);
            if (lane == 0) {
                out_base[t * out_token_stride + row_out] = sum2 * decay + sv_new * attn_score;
            }

            if constexpr (elems_per_lane == 4) {
                state_local[r][0] = fminf(fmaxf(fmaf(decay, state_local[r][0], sv_new * kv4.x), -1e6f), 1e6f);
                state_local[r][1] = fminf(fmaxf(fmaf(decay, state_local[r][1], sv_new * kv4.y), -1e6f), 1e6f);
                state_local[r][2] = fminf(fmaxf(fmaf(decay, state_local[r][2], sv_new * kv4.z), -1e6f), 1e6f);
                state_local[r][3] = fminf(fmaxf(fmaf(decay, state_local[r][3], sv_new * kv4.w), -1e6f), 1e6f);
            } else {
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    float new_state_val = decay * state_local[r][i] + sv_new * sK[col];
                    new_state_val = fminf(fmaxf(new_state_val, -1e6f), 1e6f);
                    state_local[r][i] = new_state_val;
                }
            }

            // Save per-step state if requested (coalesced across keys)
            if (saved_states && t < n_tokens - 1) {
                if constexpr (elems_per_lane == 4) {
                    if (compact_ckpt) {
                        if (lane == 0) {
                            float * log_head = saved_states + state_batch_stride + (size_t(t) * n_heads + head_idx) * 260;
                            log_head[128 + row_out] = sv_new;
                        }
                    } else {
                        float * state_step_dst = saved_states + batch_idx * state_batch_stride + state_head_offset + t * state_step_stride;
                        reinterpret_cast<float4 *>(state_step_dst + row_out * HEAD_DIM)[lane] =
                            make_float4(state_local[r][0], state_local[r][1], state_local[r][2], state_local[r][3]);
                    }
                } else {
                    float * state_step_dst = saved_states + batch_idx * state_batch_stride + state_head_offset + t * state_step_stride;
#pragma unroll
                    for (int i = 0; i < elems_per_lane; ++i) {
                        const int col = lane + i * WARP_SIZE;
                        state_step_dst[row_out * HEAD_DIM + col] = state_local[r][i];
                    }
                }
            }
        }

        if constexpr (!(NORM_MODE != 0 && elems_per_lane == 4 && num_warps >= 2)) {
            if (t + 1 < n_tokens) {
                __syncthreads();
            }
        }
    }
    // Copy the final state to its destination (coalesced across keys)
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row_out = row_base + r;
        if constexpr (elems_per_lane == 4) {
            dn_store_state4<StateOutT>(state_dst + dn_state_offset<StateOutT>((size_t) row_out * HEAD_DIM), lane,
                state_local[r][0], state_local[r][1], state_local[r][2], state_local[r][3]);
        } else {
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int col = lane + i * WARP_SIZE;
                dn_store_state1<StateOutT>(state_dst, row_out * HEAD_DIM + col, state_local[r][i]);
            }
        }
    }
}

// 1-launch indexed multi-run GatedDeltaNet kernel (contiguous disjoint runs per seq_id + optional deferred rank-1 log).
// Keeps S_0 in registers across the entire run, eliminating 16..64x per-run graph fragmentation and enabling
// zero-replay multi-slot speculative verification (leaving state_all untouched while emitting compact 260-float logs).
template <int HEAD_DIM, int block_size, typename StateT, int ROWS_PER_WARP, bool QWEN4EXP_L2, bool READ_ONLY>
__global__ void delta_net_indexed_runs(
    const float * __restrict__ conv_silu,  // [conv_dim, n_tokens]
    const float * __restrict__ g_in,       // [n_heads, n_tokens]
    const float * __restrict__ beta_in,    // [n_heads, n_tokens]
    StateT * state_all,                    // [HEAD_DIM, HEAD_DIM * n_heads, n_slots]
    const int32_t * __restrict__ runs,     // [3 * n_runs] = {tok_start, tok_len, raw_seq}
    float * __restrict__ dn_log,           // optional [260 * n_heads, max_steps, n_slots]
    float * __restrict__ dst,              // [HEAD_DIM, n_heads, n_tokens]
    const int64_t n_heads_kq,
    const int64_t n_heads,
    const int repeat_type,
    const size_t conv_nb1_f,
    const size_t state_slot_stride_elems,
    const size_t log_step_stride_f,
    const size_t log_slot_stride_f,
    const int log_max_steps) {
    constexpr int num_warps = block_size / WARP_SIZE;
    constexpr int blocks_per_head = HEAD_DIM / (num_warps * ROWS_PER_WARP);
    constexpr int elems_per_lane = HEAD_DIM / WARP_SIZE;
    static_assert(HEAD_DIM % (num_warps * ROWS_PER_WARP) == 0 && HEAD_DIM % WARP_SIZE == 0, "bad HEAD_DIM");

    const int run_idx      = blockIdx.x / (blocks_per_head * n_heads);
    const int sub_head_idx = blockIdx.x % (blocks_per_head * n_heads);
    const int head_idx     = sub_head_idx / blocks_per_head;
    const int sub_idx      = sub_head_idx % blocks_per_head;
    const int gqa_ratio    = (int)(n_heads / n_heads_kq);
    const int head_idx_kq  = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (int)n_heads_kq;

    const int tid      = threadIdx.x;
    const int warp_id  = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int row_base = (sub_idx * num_warps + warp_id) * ROWS_PER_WARP;

    const int tok_start   = runs[3 * run_idx + 0];
    const int tok_len     = runs[3 * run_idx + 1];
    const int32_t raw_seq = runs[3 * run_idx + 2];
    const bool reset_slot = (raw_seq & 0x40000000) != 0;
    const bool deferred   = (raw_seq & 0x20000000) != 0;
    const int32_t slot    = raw_seq & 0x1FFFFFFF;

    StateT * state_head = state_all + (size_t) slot * state_slot_stride_elems + dn_state_offset<StateT>((size_t) head_idx * HEAD_DIM * HEAD_DIM);

    float state_local[ROWS_PER_WARP][elems_per_lane];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row_out = row_base + r;
        if (reset_slot) {
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                state_local[r][i] = 0.0f;
            }
        } else if constexpr (elems_per_lane == 4) {
            const float4 sv = dn_load_state4<StateT>(state_head + dn_state_offset<StateT>((size_t) row_out * HEAD_DIM), lane);
            state_local[r][0] = sv.x;
            state_local[r][1] = sv.y;
            state_local[r][2] = sv.z;
            state_local[r][3] = sv.w;
        } else {
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int col = lane + i * WARP_SIZE;
                state_local[r][i] = dn_load_state1<StateT>(state_head, row_out * HEAD_DIM + col);
            }
        }
    }

    const float scale = rsqrtf((float) HEAD_DIM);
    __shared__ float sQ[HEAD_DIM];
    __shared__ float sK[HEAD_DIM];

    for (int step = 0; step < tok_len; ++step) {
        const int tok = tok_start + step;
        const float * conv_row = conv_silu + (size_t) tok * conv_nb1_f;
        const float * q_ptr = conv_row + head_idx_kq * HEAD_DIM;
        const float * k_ptr = conv_row + (n_heads_kq + head_idx_kq) * HEAD_DIM;
        const float * v_ptr = conv_row + (2 * n_heads_kq) * HEAD_DIM + head_idx * HEAD_DIM;

        if (warp_id == 0) {
            if constexpr (elems_per_lane == 4) {
                const float4 qv = reinterpret_cast<const float4 *>(q_ptr)[lane];
                float tmp = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
                tmp = warp_reduce_sum(tmp);
                float nrm;
                if constexpr (QWEN4EXP_L2) {
                    nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale;
                } else {
                    nrm = rsqrtf(fmaxf(tmp, 1.0e-12f));
                }
                const float sc = nrm * scale;
                reinterpret_cast<float4 *>(sQ)[lane] = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
            } else {
                float tmp = 0.0f;
                float qv[elems_per_lane];
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const float x = q_ptr[lane + i * WARP_SIZE];
                    qv[i] = x;
                    tmp += x * x;
                }
                tmp = warp_reduce_sum(tmp);
                const float nrm = QWEN4EXP_L2
                    ? rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale
                    : rsqrtf(fmaxf(tmp, 1.0e-12f));
                const float sc = nrm * scale;
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    sQ[lane + i * WARP_SIZE] = qv[i] * sc;
                }
            }
        } else if (warp_id == 1) {
            if constexpr (elems_per_lane == 4) {
                const float4 kv = reinterpret_cast<const float4 *>(k_ptr)[lane];
                float tmp = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
                tmp = warp_reduce_sum(tmp);
                float nrm;
                if constexpr (QWEN4EXP_L2) {
                    nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale;
                } else {
                    nrm = rsqrtf(fmaxf(tmp, 1.0e-12f));
                }
                reinterpret_cast<float4 *>(sK)[lane] = make_float4(kv.x * nrm, kv.y * nrm, kv.z * nrm, kv.w * nrm);
            } else {
                float tmp = 0.0f;
                float kv[elems_per_lane];
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const float x = k_ptr[lane + i * WARP_SIZE];
                    kv[i] = x;
                    tmp += x * x;
                }
                tmp = warp_reduce_sum(tmp);
                const float nrm = QWEN4EXP_L2
                    ? rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale
                    : rsqrtf(fmaxf(tmp, 1.0e-12f));
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    sK[lane + i * WARP_SIZE] = kv[i] * nrm;
                }
            }
        }
        __syncthreads();

        float * out_base = dst + ((size_t) tok * n_heads + head_idx) * HEAD_DIM;
        const float beta_val = sigmoid_f(beta_in[(size_t) tok * n_heads + head_idx]);
        const float decay    = expf(fminf(g_in[(size_t) tok * n_heads + head_idx], 50.0f));

        if constexpr (elems_per_lane == 4) {
            const float4 qv4 = reinterpret_cast<const float4 *>(sQ)[lane];
            const float4 kv4 = reinterpret_cast<const float4 *>(sK)[lane];
            const float attn_score = warp_reduce_sum(fmaf(qv4.x, kv4.x, fmaf(qv4.y, kv4.y, fmaf(qv4.z, kv4.z, qv4.w * kv4.w))));

            float * log_head = nullptr;
            if (deferred && dn_log != nullptr && step < log_max_steps) {
                log_head = dn_log + (size_t) slot * log_slot_stride_f + (size_t) step * log_step_stride_f + (size_t) head_idx * 260;
                if (sub_idx == 0 && warp_id == 0) {
                    reinterpret_cast<float4 *>(log_head)[lane] = kv4;
                    if (lane == 0) {
                        log_head[256] = decay;
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row_out = row_base + r;
                float sum1 = fmaf(state_local[r][0], kv4.x, fmaf(state_local[r][1], kv4.y, fmaf(state_local[r][2], kv4.z, state_local[r][3] * kv4.w)));
                float sum2 = fmaf(state_local[r][0], qv4.x, fmaf(state_local[r][1], qv4.y, fmaf(state_local[r][2], qv4.z, state_local[r][3] * qv4.w)));
                sum1 = warp_reduce_sum(sum1);
                sum2 = warp_reduce_sum(sum2);

                const float sv_new = beta_val * (v_ptr[row_out] - sum1 * decay);
                if (lane == 0) {
                    out_base[row_out] = sum2 * decay + sv_new * attn_score;
                    if (log_head != nullptr) {
                        log_head[128 + row_out] = sv_new;
                    }
                }
                state_local[r][0] = fminf(fmaxf(fmaf(decay, state_local[r][0], sv_new * kv4.x), -1e6f), 1e6f);
                state_local[r][1] = fminf(fmaxf(fmaf(decay, state_local[r][1], sv_new * kv4.y), -1e6f), 1e6f);
                state_local[r][2] = fminf(fmaxf(fmaf(decay, state_local[r][2], sv_new * kv4.z), -1e6f), 1e6f);
                state_local[r][3] = fminf(fmaxf(fmaf(decay, state_local[r][3], sv_new * kv4.w), -1e6f), 1e6f);
            }
        } else {
            float attn_dot = 0.0f;
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int col = lane + i * WARP_SIZE;
                attn_dot += sQ[col] * sK[col];
            }
            const float attn_score = warp_reduce_sum(attn_dot);

#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row_out = row_base + r;
                float sum1 = 0.0f, sum2 = 0.0f;
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    sum1 += state_local[r][i] * sK[col];
                    sum2 += state_local[r][i] * sQ[col];
                }
                sum1 = warp_reduce_sum(sum1);
                sum2 = warp_reduce_sum(sum2);
                const float sv_new = beta_val * (v_ptr[row_out] - sum1 * decay);
                if (lane == 0) {
                    out_base[row_out] = sum2 * decay + sv_new * attn_score;
                }
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    state_local[r][i] = fminf(fmaxf(fmaf(decay, state_local[r][i], sv_new * sK[col]), -1e6f), 1e6f);
                }
            }
        }

        if (step + 1 < tok_len) {
            __syncthreads();
        }
    }

    if constexpr (!READ_ONLY) {
        if (!deferred) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row_out = row_base + r;
                if constexpr (elems_per_lane == 4) {
                    dn_store_state4<StateT>(state_head + dn_state_offset<StateT>((size_t) row_out * HEAD_DIM), lane,
                        state_local[r][0], state_local[r][1], state_local[r][2], state_local[r][3]);
                } else {
#pragma unroll
                    for (int i = 0; i < elems_per_lane; ++i) {
                        const int col = lane + i * WARP_SIZE;
                        dn_store_state1<StateT>(state_head, row_out * HEAD_DIM + col, state_local[r][i]);
                    }
                }
            }
        }
    }
}

// 1-launch CUDA-Graph-safe indexed multi-sequence GatedDeltaNet decode kernel (n_tokens == 1 per unique seq_id).
// Performs fused Q/K L2-norm, exact FP32 recurrence in registers, and in-place F32 or BF16 state update!
template <int HEAD_DIM, int block_size, typename StateT, int ROWS_PER_WARP, bool QWEN4EXP_L2, bool READ_ONLY>
__global__ void delta_net_indexed_multi_seq(
    const float * __restrict__ conv_silu,  // [conv_dim, n_seqs]
    const float * __restrict__ g_in,       // [n_heads, n_seqs]
    const float * __restrict__ beta_in,    // [n_heads, n_seqs]
    StateT * state_all,                    // [HEAD_DIM, HEAD_DIM * n_heads, n_slots]
    const int32_t * __restrict__ seq_ids,  // [n_seqs] (bit 30 = reset, low 30 bits = slot)
    float * __restrict__ dst,              // [HEAD_DIM, n_heads, n_seqs]
    const int64_t n_heads_kq,
    const int64_t n_heads,
    const int repeat_type,
    const size_t conv_nb1_f,               // stride between tokens in conv_silu (in floats)
    const size_t state_slot_stride_elems) { // stride between slots in state_all (in StateT elems)
    constexpr int num_warps = block_size / WARP_SIZE;
    constexpr int blocks_per_head = HEAD_DIM / (num_warps * ROWS_PER_WARP);
    constexpr int elems_per_lane = HEAD_DIM / WARP_SIZE;
    static_assert(HEAD_DIM % (num_warps * ROWS_PER_WARP) == 0 && HEAD_DIM % WARP_SIZE == 0, "bad HEAD_DIM");

    const int batch_idx    = blockIdx.x / (blocks_per_head * n_heads);
    const int sub_head_idx = blockIdx.x % (blocks_per_head * n_heads);
    const int head_idx     = sub_head_idx / blocks_per_head;
    const int sub_idx      = sub_head_idx % blocks_per_head;
    const int gqa_ratio    = (int)(n_heads / n_heads_kq);
    const int head_idx_kq  = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (int)n_heads_kq;

    const int tid      = threadIdx.x;
    const int warp_id  = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int row_base = (sub_idx * num_warps + warp_id) * ROWS_PER_WARP;

    const int32_t raw_seq    = seq_ids[batch_idx];
    const bool    reset_slot = (raw_seq & 0x40000000) != 0;
    const int32_t slot       = raw_seq & 0x3FFFFFFF;

    const float * conv_row = conv_silu + (size_t) batch_idx * conv_nb1_f;
    const float * q_ptr = conv_row + head_idx_kq * HEAD_DIM;
    const float * k_ptr = conv_row + (n_heads_kq + head_idx_kq) * HEAD_DIM;
    const float * v_ptr = conv_row + (2 * n_heads_kq) * HEAD_DIM + head_idx * HEAD_DIM;

    const float scale = rsqrtf((float) HEAD_DIM);
    __shared__ float sQ[HEAD_DIM];
    __shared__ float sK[HEAD_DIM];

    if (warp_id == 0) {
        if constexpr (elems_per_lane == 4) {
            const float4 qv = reinterpret_cast<const float4 *>(q_ptr)[lane];
            float tmp = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            tmp = warp_reduce_sum(tmp);
            float nrm;
            if constexpr (QWEN4EXP_L2) {
                nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale;
            } else {
                nrm = rsqrtf(fmaxf(tmp, 1.0e-12f));
            }
            const float sc = nrm * scale;
            reinterpret_cast<float4 *>(sQ)[lane] = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
        } else {
            float tmp = 0.0f;
            float qv[elems_per_lane];
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const float x = q_ptr[lane + i * WARP_SIZE];
                qv[i] = x;
                tmp += x * x;
            }
            tmp = warp_reduce_sum(tmp);
            const float nrm = QWEN4EXP_L2
                ? rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale
                : rsqrtf(fmaxf(tmp, 1.0e-12f));
            const float sc = nrm * scale;
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                sQ[lane + i * WARP_SIZE] = qv[i] * sc;
            }
        }
    } else if (warp_id == 1) {
        if constexpr (elems_per_lane == 4) {
            const float4 kv = reinterpret_cast<const float4 *>(k_ptr)[lane];
            float tmp = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            tmp = warp_reduce_sum(tmp);
            float nrm;
            if constexpr (QWEN4EXP_L2) {
                nrm = rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale;
            } else {
                nrm = rsqrtf(fmaxf(tmp, 1.0e-12f));
            }
            reinterpret_cast<float4 *>(sK)[lane] = make_float4(kv.x * nrm, kv.y * nrm, kv.z * nrm, kv.w * nrm);
        } else {
            float tmp = 0.0f;
            float kv[elems_per_lane];
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const float x = k_ptr[lane + i * WARP_SIZE];
                kv[i] = x;
                tmp += x * x;
            }
            tmp = warp_reduce_sum(tmp);
            const float nrm = QWEN4EXP_L2
                ? rsqrtf(tmp * (1.0f / (float)HEAD_DIM) + (1.0e-6f / (float)HEAD_DIM)) * scale
                : rsqrtf(fmaxf(tmp, 1.0e-12f));
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                sK[lane + i * WARP_SIZE] = kv[i] * nrm;
            }
        }
    }
    __syncthreads();

    StateT * state_head = state_all + (size_t) slot * state_slot_stride_elems + dn_state_offset<StateT>((size_t) head_idx * HEAD_DIM * HEAD_DIM);
    float * out_base = dst + ((size_t) batch_idx * n_heads + head_idx) * HEAD_DIM;

    const float beta_val = sigmoid_f(beta_in[batch_idx * n_heads + head_idx]);
    const float decay    = expf(fminf(g_in[batch_idx * n_heads + head_idx], 50.0f));

    if constexpr (elems_per_lane == 4) {
        const float4 qv4 = reinterpret_cast<const float4 *>(sQ)[lane];
        const float4 kv4 = reinterpret_cast<const float4 *>(sK)[lane];
        const float attn_score = warp_reduce_sum(fmaf(qv4.x, kv4.x, fmaf(qv4.y, kv4.y, fmaf(qv4.z, kv4.z, qv4.w * kv4.w))));

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row_out = row_base + r;
            float4 sv = reset_slot ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                   : dn_load_state4<StateT>(state_head + dn_state_offset<StateT>((size_t) row_out * HEAD_DIM), lane);
            float sum1 = fmaf(sv.x, kv4.x, fmaf(sv.y, kv4.y, fmaf(sv.z, kv4.z, sv.w * kv4.w)));
            float sum2 = fmaf(sv.x, qv4.x, fmaf(sv.y, qv4.y, fmaf(sv.z, qv4.z, sv.w * qv4.w)));
            sum1 = warp_reduce_sum(sum1);
            sum2 = warp_reduce_sum(sum2);

            const float sv_new = beta_val * (v_ptr[row_out] - sum1 * decay);
            if (lane == 0) {
                out_base[row_out] = sum2 * decay + sv_new * attn_score;
            }
            if constexpr (!READ_ONLY) {
                const float n0 = fminf(fmaxf(fmaf(decay, sv.x, sv_new * kv4.x), -1e6f), 1e6f);
                const float n1 = fminf(fmaxf(fmaf(decay, sv.y, sv_new * kv4.y), -1e6f), 1e6f);
                const float n2 = fminf(fmaxf(fmaf(decay, sv.z, sv_new * kv4.z), -1e6f), 1e6f);
                const float n3 = fminf(fmaxf(fmaf(decay, sv.w, sv_new * kv4.w), -1e6f), 1e6f);
                dn_store_state4<StateT>(state_head + dn_state_offset<StateT>((size_t) row_out * HEAD_DIM), lane, n0, n1, n2, n3);
            }
        }
    } else {
        float attn_dot = 0.0f;
#pragma unroll
        for (int i = 0; i < elems_per_lane; ++i) {
            const int col = lane + i * WARP_SIZE;
            attn_dot += sQ[col] * sK[col];
        }
        const float attn_score = warp_reduce_sum(attn_dot);

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row_out = row_base + r;
            float sv[elems_per_lane];
            float sum1 = 0.0f, sum2 = 0.0f;
#pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int col = lane + i * WARP_SIZE;
                const float s = reset_slot ? 0.0f : dn_load_state1<StateT>(state_head, row_out * HEAD_DIM + col);
                sv[i] = s;
                sum1 += s * sK[col];
                sum2 += s * sQ[col];
            }
            sum1 = warp_reduce_sum(sum1);
            sum2 = warp_reduce_sum(sum2);
            const float sv_new = beta_val * (v_ptr[row_out] - sum1 * decay);
            if (lane == 0) {
                out_base[row_out] = sum2 * decay + sv_new * attn_score;
            }
            if constexpr (!READ_ONLY) {
#pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    const float ns = fminf(fmaxf(fmaf(decay, sv[i], sv_new * sK[col]), -1e6f), 1e6f);
                    dn_store_state1<StateT>(state_head, row_out * HEAD_DIM + col, ns);
                }
            }
        }
    }
}

template <int HEAD_DIM, int block_size, int tile, typename StateInT = float, typename StateOutT = float>
__global__ void __launch_bounds__(block_size, 3) delta_net_tiled_f32(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    const float * __restrict__ g,
    const float * __restrict__ beta_in,
    const StateInT * state_in,
    float * __restrict__ dst,
    StateOutT * state_out,
    float * __restrict__ saved_states,
    const int64_t n_heads,
    const int64_t gqa_ratio,
    const int repeat_type,
    const int64_t n_tokens,
    const int64_t n_seqs,
    size_t vnb1, size_t vnb2, size_t vnb3,
    bool reset_state = false) {
    constexpr int warps_per_head = HEAD_DIM/WARP_SIZE;
    constexpr int num_warps = block_size/WARP_SIZE;
    constexpr int ncol = HEAD_DIM/num_warps;
    static_assert(ncol % 4 == 0, "columns per thread must be a multiple of 4");
    const int batch_idx = blockIdx.x / (warps_per_head*n_heads);
    const int sub_head_idx  = blockIdx.x % (warps_per_head*n_heads);
    const int head_idx = sub_head_idx / warps_per_head;
    const int sub_idx  = sub_head_idx % warps_per_head;
    const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);
    const int tid = threadIdx.x;

    const int64_t qkv_stride_token = HEAD_DIM;
    const int64_t qkv_stride_head = HEAD_DIM * n_tokens;
    const int64_t qkv_stride_batch = HEAD_DIM * n_tokens * n_heads;
    const int64_t qkv_stride_batch_kq = qkv_stride_batch / gqa_ratio;
    const int64_t g_stride_batch = n_tokens * n_heads;
    const int64_t state_head_offset = head_idx * HEAD_DIM * HEAD_DIM;
    const int64_t state_batch_stride = HEAD_DIM * HEAD_DIM * n_heads;
    const int64_t state_step_stride = HEAD_DIM * HEAD_DIM * n_heads * n_seqs;

    const float * q_ptr = q + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head;
    const float * k_ptr = k + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head;
    const float * v_ptr = v + batch_idx * vnb3 + head_idx * vnb2;
    const float * g_ptr = g + batch_idx * g_stride_batch + head_idx;
    const float * beta_ptr = beta_in + batch_idx * g_stride_batch + head_idx;
    const StateInT * state_src = state_in + dn_state_offset<StateInT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    float * out_base = dst + batch_idx * (HEAD_DIM * n_heads * n_tokens) + head_idx * HEAD_DIM;
    const int64_t out_token_stride = HEAD_DIM * n_heads;
    StateOutT * state_dst = state_out + dn_state_offset<StateOutT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    const float scale = rsqrtf((float)HEAD_DIM);

    __shared__ float4 sQ4[tile][HEAD_DIM/4];
    __shared__ float4 sK4[tile][HEAD_DIM/4];
    __shared__ float sV[tile][WARP_SIZE];
    __shared__ float s_attn[tile], s_beta[tile], s_decay[tile];
    __shared__ float s_part[tile][num_warps];

    const int row = tid % WARP_SIZE;
    const int col_idx_0 = tid / WARP_SIZE;
    const int row_out = row + sub_idx * WARP_SIZE;

    constexpr int WARP_SIZE_S = WARP_SIZE + 1;
    __shared__ float s_trans[WARP_SIZE][WARP_SIZE_S];
    constexpr int k_per_chunk = WARP_SIZE / num_warps;
    static_assert(WARP_SIZE % num_warps == 0, "bad num_warps");

    // Load canonical ESE [key, value] state (key + value*HEAD_DIM) coalesced via 32x32 smem transpose.
    float state_local[ncol];
    if (reset_state) {
#pragma unroll
        for (int i = 0; i < ncol; ++i) {
            state_local[i] = 0.0f;
        }
    } else {
        for (int t_c = 0; t_c < HEAD_DIM / WARP_SIZE; ++t_c) {
            const int col_base = t_c * WARP_SIZE;
#pragma unroll
            for (int k = 0; k < k_per_chunk; ++k) {
                const int r = col_idx_0 + k * num_warps;
                s_trans[r][row] = dn_load_state1<StateInT>(state_src, (sub_idx * WARP_SIZE + r) * HEAD_DIM + col_base + row);
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < k_per_chunk; ++k) {
                const int c = col_idx_0 + k * num_warps;
                state_local[t_c * k_per_chunk + k] = s_trans[row][c];
            }
            __syncthreads();
        }
    }

    auto store_state = [&](auto * dst_ptr) {
        using DstElemT = typename std::remove_pointer<decltype(dst_ptr)>::type;
        for (int t_c = 0; t_c < HEAD_DIM / WARP_SIZE; ++t_c) {
            const int col_base = t_c * WARP_SIZE;
#pragma unroll
            for (int k = 0; k < k_per_chunk; ++k) {
                const int c = col_idx_0 + k * num_warps;
                s_trans[row][c] = state_local[t_c * k_per_chunk + k];
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < k_per_chunk; ++k) {
                const int r = col_idx_0 + k * num_warps;
                dn_store_state1<DstElemT>(dst_ptr, (sub_idx * WARP_SIZE + r) * HEAD_DIM + col_base + row, s_trans[r][row]);
            }
            __syncthreads();
        }
    };

    __shared__ float2 all_sum[2][WARP_SIZE_S*num_warps];

    constexpr int n_ld  = tile*HEAD_DIM/block_size;
    constexpr int n_ldv = (tile*WARP_SIZE + block_size - 1)/block_size;
    static_assert(tile*HEAD_DIM % block_size == 0, "tile*HEAD_DIM must be a multiple of the block size");
    static_assert(tile % num_warps == 0 && tile <= block_size, "bad tile");
    float rq[n_ld], rk[n_ld], rv[n_ldv], rg = 0.0f, rb = 0.0f;
    auto load_tile = [&](int64_t tt0) {
#pragma unroll
        for (int it = 0; it < n_ld; ++it) {
            const int i = it*block_size + tid;
            const int64_t t = tt0 + i / HEAD_DIM;
            const int d = i % HEAD_DIM;
            rq[it] = t < n_tokens ? q_ptr[t * qkv_stride_token + d] : 0.0f;
            rk[it] = t < n_tokens ? k_ptr[t * qkv_stride_token + d] : 0.0f;
        }
#pragma unroll
        for (int it = 0; it < n_ldv; ++it) {
            const int i = it*block_size + tid;
            const int64_t t = tt0 + i / WARP_SIZE;
            rv[it] = i < tile*WARP_SIZE && t < n_tokens ? v_ptr[t * vnb1 + sub_idx * WARP_SIZE + i % WARP_SIZE] : 0.0f;
        }
        if (tid < tile && tt0 + tid < n_tokens) {
            rg = g_ptr[(tt0 + tid)*n_heads];
            rb = beta_ptr[(tt0 + tid)*n_heads];
        }
    };
    load_tile(0);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += tile) {
        const int nt = min((int64_t)tile, n_tokens - t0);
        __syncthreads();
#pragma unroll
        for (int it = 0; it < n_ld; ++it) {
            const int i = it*block_size + tid;
            const int j = i / HEAD_DIM, d = i % HEAD_DIM;
            const int p = (d % num_warps)*ncol + d / num_warps;
            ((float *)sQ4[j])[p] = rq[it] * scale;
            ((float *)sK4[j])[p] = rk[it];
        }
#pragma unroll
        for (int it = 0; it < n_ldv; ++it) {
            const int i = it*block_size + tid;
            if (i < tile*WARP_SIZE) {
                sV[i / WARP_SIZE][i % WARP_SIZE] = rv[it];
            }
        }
        if (tid < nt) {
            s_beta[tid]  = sigmoid_f(rb);
            s_decay[tid] = expf(fminf(rg, 50.0f));
        }
        __syncthreads();
        if (t0 + tile < n_tokens) {
            load_tile(t0 + tile);
        }
        {
            float x[tile];
#pragma unroll
            for (int j = 0; j < tile; ++j) {
                x[j] = 0.0f;
                for (int i = tid; i < HEAD_DIM; i += block_size) {
                    const int p = (i % num_warps)*ncol + i / num_warps;
                    x[j] += ((const float *)sK4[j])[p] * ((const float *)sQ4[j])[p];
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
#pragma unroll
                for (int j = 0; j < tile; ++j) {
                    x[j] += __shfl_xor_sync(0xffffffff, x[j], mask, 32);
                }
            }
            if (row == 0) {
#pragma unroll
                for (int j = 0; j < tile; ++j) {
                    s_part[j][col_idx_0] = x[j];
                }
            }
        }
        __syncthreads();
        {
            constexpr int nj = tile/num_warps;
            float y[nj];
#pragma unroll
            for (int m = 0; m < nj; ++m) {
                y[m] = row < num_warps ? s_part[col_idx_0 + m*num_warps][row] : 0.0f;
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
#pragma unroll
                for (int m = 0; m < nj; ++m) {
                    y[m] += __shfl_xor_sync(0xffffffff, y[m], mask, 32);
                }
            }
            if (row == 0) {
#pragma unroll
                for (int m = 0; m < nj; ++m) {
                    s_attn[col_idx_0 + m*num_warps] = y[m];
                }
            }
        }
        __syncthreads();

        for (int j = 0; j < nt; ++j) {
            const int64_t t = t0 + j;
            float2 * sums = all_sum[j & 1];

            const float4 * k4 = sK4[j] + col_idx_0*(ncol/4);
            const float4 * q4 = sQ4[j] + col_idx_0*(ncol/4);
            float kr[ncol];
            float sum1 = 0, sum2 = 0;
#pragma unroll
            for (int m = 0; m < ncol/4; ++m) {
                const float4 kk = k4[m];
                const float4 qq = q4[m];
                kr[4*m+0] = kk.x; kr[4*m+1] = kk.y; kr[4*m+2] = kk.z; kr[4*m+3] = kk.w;
                sum1 += state_local[4*m+0] * kk.x; sum2 += state_local[4*m+0] * qq.x;
                sum1 += state_local[4*m+1] * kk.y; sum2 += state_local[4*m+1] * qq.y;
                sum1 += state_local[4*m+2] * kk.z; sum2 += state_local[4*m+2] * qq.z;
                sum1 += state_local[4*m+3] * kk.w; sum2 += state_local[4*m+3] * qq.w;
            }
            sums[col_idx_0*WARP_SIZE_S + row] = make_float2(sum1, sum2);

            __syncthreads();

            sum1 = sum2 = 0;
#pragma unroll
            for (int i = 0; i < num_warps; ++i) {
                const float2 s2 = sums[i*WARP_SIZE_S + row];
                sum1 += s2.x;
                sum2 += s2.y;
            }

            const float decay = s_decay[j];
            float sv_new = s_beta[j] * (sV[j][row] - sum1 * decay);
            if (col_idx_0 == 0) {
                out_base[t * out_token_stride + row_out] = sum2 * decay + sv_new * s_attn[j];
            }

#pragma unroll
            for (int i = 0; i < ncol; ++i) {
                float new_state_val = decay * state_local[i] + sv_new * kr[i];
                new_state_val = fminf(fmaxf(new_state_val, -1e6f), 1e6f);
                state_local[i] = new_state_val;
            }

            if (saved_states && t < n_tokens - 1) {
                float * state_step_dst = saved_states + batch_idx * state_batch_stride + state_head_offset + t * state_step_stride;
                store_state(state_step_dst);
            }
        }
    }
    store_state(state_dst);
}

// Wave-3 Optimized Tiled FP32 DeltaNet prefill kernel (HEAD_DIM=128):
// Keeps the zero-SHFL per-token layout of delta_net_tiled_f32 while:
//  (1) dropping kr[32] to cut registers from ~158-166 -> <=128 (unlocks 4 CTAs/SM = +33% occupancy),
//  (2) replacing scalar strided load_tile/permute with coalesced 128-bit float4 loads/stores,
//  (3) computing s_attn[0..tile-1] via 1-pass warp-parallel float4 dot products (saving 2 __syncthreads()/tile).
template <int HEAD_DIM, int block_size, int tile, typename StateInT = float, typename StateOutT = float>
__global__ void __launch_bounds__(block_size, 4) delta_net_tiled_f32_v2(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    const float * __restrict__ g,
    const float * __restrict__ beta_in,
    const StateInT * state_in,
    float * __restrict__ dst,
    StateOutT * state_out,
    float * __restrict__ saved_states,
    const int64_t n_heads,
    const int64_t gqa_ratio,
    const int repeat_type,
    const int64_t n_tokens,
    const int64_t n_seqs,
    size_t vnb1, size_t vnb2, size_t vnb3,
    bool reset_state = false) {

    constexpr int warps_per_head = HEAD_DIM / WARP_SIZE;
    constexpr int num_warps      = block_size / WARP_SIZE;
    constexpr int ncol           = HEAD_DIM / num_warps;
    static_assert(HEAD_DIM == 128 && num_warps == 4 && ncol == 32, "v2 expects HEAD_DIM=128, block_size=128");

    const int batch_idx    = blockIdx.x / (warps_per_head * n_heads);
    const int sub_head_idx = blockIdx.x % (warps_per_head * n_heads);
    const int head_idx     = sub_head_idx / warps_per_head;
    const int sub_idx      = sub_head_idx % warps_per_head;
    const int head_idx_kq  = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);
    const int tid          = threadIdx.x;
    const int row          = tid % WARP_SIZE;
    const int col_idx_0    = tid / WARP_SIZE;
    const int row_out      = row + sub_idx * WARP_SIZE;

    const int64_t qkv_stride_head     = HEAD_DIM * n_tokens;
    const int64_t qkv_stride_batch    = HEAD_DIM * n_tokens * n_heads;
    const int64_t qkv_stride_batch_kq = qkv_stride_batch / gqa_ratio;
    const int64_t g_stride_batch      = n_tokens * n_heads;
    const int64_t state_head_offset   = head_idx * HEAD_DIM * HEAD_DIM;
    const int64_t state_batch_stride  = HEAD_DIM * HEAD_DIM * n_heads;
    const int64_t state_step_stride   = HEAD_DIM * HEAD_DIM * n_heads * n_seqs;

    const float * q_ptr     = q + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head;
    const float * k_ptr     = k + batch_idx * qkv_stride_batch_kq + head_idx_kq * qkv_stride_head;
    const float * v_ptr     = v + batch_idx * vnb3 + head_idx * vnb2;
    const float * g_ptr     = g + batch_idx * g_stride_batch + head_idx;
    const float * beta_ptr  = beta_in + batch_idx * g_stride_batch + head_idx;
    const StateInT * state_src = state_in + dn_state_offset<StateInT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    float * out_base = dst + batch_idx * (HEAD_DIM * n_heads * n_tokens) + head_idx * HEAD_DIM;
    const int64_t out_token_stride = HEAD_DIM * n_heads;
    StateOutT * state_dst = state_out + dn_state_offset<StateOutT>((size_t) batch_idx * state_batch_stride + state_head_offset);

    const float scale = rsqrtf((float)HEAD_DIM);

    __shared__ float4 sQ4[tile][HEAD_DIM / 4];
    __shared__ float4 sK4[tile][HEAD_DIM / 4];
    __shared__ float  sV[tile][WARP_SIZE + 1];
    __shared__ float  s_attn[tile], s_beta[tile], s_decay[tile];

    constexpr int WARP_SIZE_S = WARP_SIZE + 1;
    __shared__ float s_trans[WARP_SIZE][WARP_SIZE_S];
    __shared__ float2 all_sum[2][WARP_SIZE_S * num_warps];

    // Load canonical ESE [key, value] state (key + value*HEAD_DIM) coalesced via 32x32 smem transpose.
    // Thread (col_idx_0, row) holds contiguous key chunk [col_idx_0*32 .. col_idx_0*32 + 31] for value row_out!
    float state_local[ncol];
    if (reset_state) {
#pragma unroll
        for (int c = 0; c < ncol; ++c) {
            state_local[c] = 0.0f;
        }
    } else {
        const int key_chunk_base = col_idx_0 * 32;
        for (int blk = 0; blk < 4; ++blk) {
            const int src_col_base = blk * 32;
#pragma unroll
            for (int r0 = 0; r0 < 32; r0 += num_warps) {
                const int r = r0 + col_idx_0;
                s_trans[r][row] = dn_load_state1<StateInT>(state_src, (sub_idx * WARP_SIZE + r) * HEAD_DIM + src_col_base + row);
            }
            __syncthreads();
            if (blk == col_idx_0) {
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    state_local[c] = s_trans[row][c];
                }
            }
            __syncthreads();
        }
        (void)key_chunk_base;
    }

    auto store_state = [&](auto * dst_ptr) {
        using DstElemT = typename std::remove_pointer<decltype(dst_ptr)>::type;
        for (int blk = 0; blk < 4; ++blk) {
            const int dst_col_base = blk * 32;
            if (blk == col_idx_0) {
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    s_trans[row][c] = state_local[c];
                }
            }
            __syncthreads();
#pragma unroll
            for (int r0 = 0; r0 < 32; r0 += num_warps) {
                const int r = r0 + col_idx_0;
                dn_store_state1<DstElemT>(dst_ptr, (sub_idx * WARP_SIZE + r) * HEAD_DIM + dst_col_base + row, s_trans[r][row]);
            }
            __syncthreads();
        }
    };

    constexpr int n_tok_per_warp = tile / num_warps; // 8 / 4 = 2 tokens per warp
    static_assert(tile % num_warps == 0, "tile must be divisible by num_warps");
    float4 rq[n_tok_per_warp], rk[n_tok_per_warp];
    float  rv[n_tok_per_warp], rg[n_tok_per_warp], rb[n_tok_per_warp];

    auto prefetch_tile = [&](int64_t tt0) {
#pragma unroll
        for (int u = 0; u < n_tok_per_warp; ++u) {
            const int j = col_idx_0 + u * num_warps;
            const int64_t t = tt0 + j;
            if (t < n_tokens) {
                rq[u] = reinterpret_cast<const float4 *>(q_ptr + t * HEAD_DIM)[row];
                rk[u] = reinterpret_cast<const float4 *>(k_ptr + t * HEAD_DIM)[row];
                rv[u] = v_ptr[t * vnb1 + sub_idx * WARP_SIZE + row];
                if (row == 0) {
                    rg[u] = g_ptr[t * n_heads];
                    rb[u] = beta_ptr[t * n_heads];
                }
            }
        }
    };
    prefetch_tile(0);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += tile) {
        const int nt = (int)min((int64_t)tile, n_tokens - t0);
        if (t0 > 0) {
            __syncthreads();
        }
        // Commit prefetched float4 tile into smem and compute warp-reduced s_attn in 1 pass!
#pragma unroll
        for (int u = 0; u < n_tok_per_warp; ++u) {
            const int j = col_idx_0 + u * num_warps;
            if (j < nt) {
                const float4 qvs = make_float4(rq[u].x * scale, rq[u].y * scale, rq[u].z * scale, rq[u].w * scale);
                const float4 kv  = rk[u];
                sQ4[j][row] = qvs;
                sK4[j][row] = kv;
                sV[j][row]  = rv[u];
                float dot = fmaf(qvs.x, kv.x, fmaf(qvs.y, kv.y, fmaf(qvs.z, kv.z, qvs.w * kv.w)));
                dot = warp_reduce_sum(dot);
                if (row == 0) {
                    s_attn[j]  = dot;
                    s_beta[j]  = sigmoid_f(rb[u]);
                    s_decay[j] = expf(fminf(rg[u], 50.0f));
                }
            }
        }
        __syncthreads();
        // Overlap next tile's coalesced float4 HBM loads with all 8 tokens of FP32 recurrence!
        if (t0 + tile < n_tokens) {
            prefetch_tile(t0 + tile);
        }

        for (int j = 0; j < nt; ++j) {
            const int64_t t = t0 + j;
            float2 * sums = all_sum[j & 1];

            const float4 * k4 = sK4[j] + col_idx_0 * (ncol / 4);
            const float4 * q4 = sQ4[j] + col_idx_0 * (ncol / 4);
            float sum1 = 0.0f, sum2 = 0.0f;
#pragma unroll
            for (int m = 0; m < ncol / 4; ++m) {
                const float4 kk = k4[m];
                const float4 qq = q4[m];
                sum1 = fmaf(state_local[4 * m + 0], kk.x, sum1); sum2 = fmaf(state_local[4 * m + 0], qq.x, sum2);
                sum1 = fmaf(state_local[4 * m + 1], kk.y, sum1); sum2 = fmaf(state_local[4 * m + 1], qq.y, sum2);
                sum1 = fmaf(state_local[4 * m + 2], kk.z, sum1); sum2 = fmaf(state_local[4 * m + 2], qq.z, sum2);
                sum1 = fmaf(state_local[4 * m + 3], kk.w, sum1); sum2 = fmaf(state_local[4 * m + 3], qq.w, sum2);
            }
            sums[col_idx_0 * WARP_SIZE_S + row] = make_float2(sum1, sum2);

            __syncthreads();

            sum1 = 0.0f; sum2 = 0.0f;
#pragma unroll
            for (int i = 0; i < num_warps; ++i) {
                const float2 s2 = sums[i * WARP_SIZE_S + row];
                sum1 += s2.x;
                sum2 += s2.y;
            }

            const float decay = s_decay[j];
            const float sv_new = s_beta[j] * (sV[j][row] - sum1 * decay);
            if (col_idx_0 == 0) {
                out_base[t * out_token_stride + row_out] = sum2 * decay + sv_new * s_attn[j];
            }

#pragma unroll
            for (int m = 0; m < ncol / 4; ++m) {
                // Uniform broadcast LDS.128 from smem (0 bank conflicts, saves 32 live registers!)
                const float4 kk = k4[m];
                state_local[4 * m + 0] = fminf(fmaxf(fmaf(decay, state_local[4 * m + 0], sv_new * kk.x), -1e6f), 1e6f);
                state_local[4 * m + 1] = fminf(fmaxf(fmaf(decay, state_local[4 * m + 1], sv_new * kk.y), -1e6f), 1e6f);
                state_local[4 * m + 2] = fminf(fmaxf(fmaf(decay, state_local[4 * m + 2], sv_new * kk.z), -1e6f), 1e6f);
                state_local[4 * m + 3] = fminf(fmaxf(fmaf(decay, state_local[4 * m + 3], sv_new * kk.w), -1e6f), 1e6f);
            }

            if (saved_states && t < n_tokens - 1) {
                float * state_step_dst = saved_states + batch_idx * state_batch_stride + state_head_offset + t * state_step_stride;
                store_state(state_step_dst);
            }
        }
    }
    store_state(state_dst);
}

template <typename StateInT, typename StateOutT>
static void delta_net_typed_cuda(
    const float * q,
    const float * k,
    const float * v,
    const float * g,
    const float * beta,
    const StateInT * state_in,
    float * dst,
    StateOutT * state_out,      // where the new state goes: src7 when fused, otherwise dst's tail
    float * saved_states,
    const int64_t head_dim,
    const int64_t n_tokens,
    const int64_t n_heads,
    const int64_t gqa_ratio,
    const int     repeat_type,
    const bool    kda,
    const int64_t n_seqs,
    size_t vnb1, size_t vnb2, size_t vnb3,
    const int device_id,
    const int cc, // compute capability (e.g., 890 for SM 8.9, 1200 for SM 12.0)
    cudaStream_t stream,
    bool compact_ckpt = false,
    bool reset_state = false) {
    GGML_UNUSED(device_id);
    GGML_UNUSED(cc);

    if (head_dim != 64 && head_dim != 128) {
        GGML_ABORT("Unsupported delta net head size");
    }

    GGML_ASSERT(head_dim % WARP_SIZE == 0);
    const size_t smem_size = 2 * head_dim * sizeof(float);

    if (n_tokens <= 8 || kda) {
        constexpr int threads_per_block = 256;
        constexpr int num_warps = threads_per_block / WARP_SIZE;
        const int num_blocks = n_seqs * n_heads * (head_dim / num_warps);
        if (head_dim == 64) {
            delta_net_recurrent_f32<64, threads_per_block, 0, false, 1, StateInT, StateOutT><<<num_blocks, threads_per_block, smem_size, stream>>>(
                    q, k, v, g, beta, state_in, dst, state_out, saved_states, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, kda, vnb1, vnb2, vnb3,
                    0, 0, 0, 0, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f, nullptr, nullptr, nullptr, 0, nullptr, 0, false, reset_state);
        } else {
            delta_net_recurrent_f32<128, threads_per_block, 0, false, 1, StateInT, StateOutT><<<num_blocks, threads_per_block, smem_size, stream>>>(
                    q, k, v, g, beta, state_in, dst, state_out, saved_states, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, kda, vnb1, vnb2, vnb3,
                    0, 0, 0, 0, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f, nullptr, nullptr, nullptr, 0, nullptr, 0, compact_ckpt, reset_state);
        }
    } else {
        constexpr int threads_per_block = 128;
        constexpr int tile = 8;
        const int num_blocks = n_seqs * n_heads * (head_dim / WARP_SIZE);
        if (head_dim == 64) {
            delta_net_tiled_f32<64, threads_per_block, tile, StateInT, StateOutT><<<num_blocks, threads_per_block, 0, stream>>>(
                    q, k, v, g, beta, state_in, dst, state_out, saved_states, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, reset_state);
        } else {
            static const int tiled_v2_mode = []() -> int {
                const char * e = std::getenv("ESE_CUDA_GDN_TILED_V2");
                if (!e || !*e) return 1; // default on: float4 prefetch + no kr[32] -> <=128 regs, 4 CTAs/SM
                return std::atoi(e);     // 0 = legacy delta_net_tiled_f32, 1 = v2
            }();
            if (tiled_v2_mode != 0) {
                delta_net_tiled_f32_v2<128, threads_per_block, 8, StateInT, StateOutT><<<num_blocks, threads_per_block, 0, stream>>>(
                        q, k, v, g, beta, state_in, dst, state_out, saved_states, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, reset_state);
            } else {
                delta_net_tiled_f32<128, threads_per_block, tile, StateInT, StateOutT><<<num_blocks, threads_per_block, 0, stream>>>(
                        q, k, v, g, beta, state_in, dst, state_out, saved_states, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, reset_state);
            }
        }
    }

    CUDA_CHECK(cudaGetLastError());
}

// Native rectangular Householder Gated Delta Product (GDP) fused CUDA kernel
// (e.g., NemoChonk D=128, V=64, R=3: eliminates 50% zero-padding, 2 dummy q=0 steps,
//  and 13 separate pre/post kernels per layer across 33/41 layers!).
template <int D, int V, int R, int BLOCK_SIZE, int ROWS_PER_WARP>
__global__ void delta_net_gdp_f32(
        const float * __restrict__ mixed,      // [channels, n_tokens]
        const float * __restrict__ g_in,       // [n_heads, n_tokens]
        const float * __restrict__ beta_raw,   // [n_heads * R, n_tokens]
        const float *              state_in,   // [D, V, n_heads] (may alias state_out)
        float * __restrict__       out_dst,    // [V, n_heads, n_tokens]
        float *                    state_out,  // [D, V, n_heads]
        float * __restrict__       saved_steps,// [(n_tokens - 1) * D * V * n_heads] or nullptr
        const int64_t n_heads,
        const int64_t n_tokens) {
    constexpr int num_warps       = BLOCK_SIZE / WARP_SIZE;
    constexpr int rows_per_block  = num_warps * ROWS_PER_WARP;
    constexpr int blocks_per_head = V / rows_per_block;
    constexpr int elems_per_lane  = D / WARP_SIZE;
    static_assert(V % rows_per_block == 0 && D % WARP_SIZE == 0 && elems_per_lane == 4, "bad GDP template dims");
    static_assert(num_warps >= R + 2, "need at least R+2 warps for parallel Q/K/V load");

    const int head_idx = (int) blockIdx.x / blocks_per_head;
    const int sub_idx  = (int) blockIdx.x % blocks_per_head;
    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int row_base = (sub_idx * num_warps + warp_id) * ROWS_PER_WARP;

    const int64_t channels   = n_heads * (D + R * (D + V));
    const int64_t state_size = (int64_t) D * V * n_heads;
    const int64_t head_off   = (int64_t) head_idx * D * V;

    const float * state_src = state_in  + head_off;
    float *       state_dst = state_out + head_off;
    float *       out_base  = out_dst   + (int64_t) head_idx * V;
    const int64_t out_tok_stride = (int64_t) V * n_heads;

    const float q_scale = rsqrtf((float) D);
    constexpr float eps2 = 1e-12f;

    __shared__ float sQ[D];
    __shared__ float sK[R][D];
    __shared__ float sV[R][V];
    __shared__ float s_beta[R];
    __shared__ float s_exp_g;

    float state_local[ROWS_PER_WARP][4];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        const float4 sv = reinterpret_cast<const float4 *>(state_src + (size_t) (row_base + rw) * D)[lane];
        state_local[rw][0] = sv.x;
        state_local[rw][1] = sv.y;
        state_local[rw][2] = sv.z;
        state_local[rw][3] = sv.w;
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * row_m = mixed + t * channels;

        // Warps 0..R load & L2-normalize Q and K[0..R-1] in parallel; warp R+1 loads V[0..R-1], g, beta[0..R-1].
        if (warp_id == 0) {
            const float * q_ptr = row_m + (int64_t) head_idx * D;
            const float4 qv = reinterpret_cast<const float4 *>(q_ptr)[lane];
            float ss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
            ss = warp_reduce_sum(ss);
            const float inv = rsqrtf(fmaxf(ss, eps2)) * q_scale;
            reinterpret_cast<float4 *>(sQ)[lane] = make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv);
        } else if (warp_id >= 1 && warp_id <= R) {
            const int s = warp_id - 1;
            const float * k_ptr = row_m + n_heads * D + ((int64_t) s * n_heads + head_idx) * D;
            const float4 kv = reinterpret_cast<const float4 *>(k_ptr)[lane];
            float ss = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
            ss = warp_reduce_sum(ss);
            const float inv = rsqrtf(fmaxf(ss, eps2));
            reinterpret_cast<float4 *>(sK[s])[lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
        } else if (warp_id == R + 1) {
            const float * v_base = row_m + n_heads * D * (1 + R);
#pragma unroll
            for (int s = 0; s < R; ++s) {
                const float * v_ptr = v_base + ((int64_t) s * n_heads + head_idx) * V;
#pragma unroll
                for (int j = lane; j < V; j += WARP_SIZE) {
                    sV[s][j] = v_ptr[j];
                }
            }
            if (lane == 0) {
                s_exp_g = expf(g_in[t * n_heads + head_idx]);
            }
            if (lane < R) {
                s_beta[lane] = sigmoid_f(beta_raw[(t * R + lane) * n_heads + head_idx]);
            }
        }
        __syncthreads();

        const float exp_g = s_exp_g;
#pragma unroll
        for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
            state_local[rw][0] *= exp_g;
            state_local[rw][1] *= exp_g;
            state_local[rw][2] *= exp_g;
            state_local[rw][3] *= exp_g;
        }

#pragma unroll
        for (int s = 0; s < R; ++s) {
            const float4 kv = reinterpret_cast<const float4 *>(sK[s])[lane];
            const float beta = s_beta[s];
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                float dot = state_local[rw][0] * kv.x + state_local[rw][1] * kv.y +
                            state_local[rw][2] * kv.z + state_local[rw][3] * kv.w;
                dot = warp_reduce_sum(dot);
                const float delta = (sV[s][row_base + rw] - dot) * beta;
                state_local[rw][0] += kv.x * delta;
                state_local[rw][1] += kv.y * delta;
                state_local[rw][2] += kv.z * delta;
                state_local[rw][3] += kv.w * delta;
            }
        }

        const float4 qv = reinterpret_cast<const float4 *>(sQ)[lane];
#pragma unroll
        for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
            float o = state_local[rw][0] * qv.x + state_local[rw][1] * qv.y +
                      state_local[rw][2] * qv.z + state_local[rw][3] * qv.w;
            o = warp_reduce_sum(o);
            if (lane == 0) {
                out_base[t * out_tok_stride + row_base + rw] = o;
            }
        }

        if (saved_steps != nullptr && t < n_tokens - 1) {
            float * save_dst = saved_steps + t * state_size + head_off;
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                reinterpret_cast<float4 *>(save_dst + (size_t) (row_base + rw) * D)[lane] =
                    make_float4(state_local[rw][0], state_local[rw][1], state_local[rw][2], state_local[rw][3]);
            }
        }

        if (t + 1 < n_tokens) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        reinterpret_cast<float4 *>(state_dst + (size_t) (row_base + rw) * D)[lane] =
            make_float4(state_local[rw][0], state_local[rw][1], state_local[rw][2], state_local[rw][3]);
    }
}

__global__ void delta_net_gdp_generic_f32(
        const float * __restrict__ mixed,
        const float * __restrict__ g_in,
        const float * __restrict__ beta_raw,
        const float *              state_in,
        float * __restrict__       out_dst,
        float *                    state_out,
        float * __restrict__       saved_steps,
        const int64_t n_heads,
        const int64_t D,
        const int64_t V,
        const int64_t R,
        const int64_t n_tokens) {
    const int head_idx = (int) blockIdx.x;
    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int n_warps  = (int) blockDim.x / WARP_SIZE;

    const int64_t channels   = n_heads * (D + R * (D + V));
    const int64_t state_size = D * V * n_heads;
    const int64_t head_off   = (int64_t) head_idx * D * V;

    const float * state_src = state_in  + head_off;
    float *       state_dst = state_out + head_off;
    float *       out_base  = out_dst   + (int64_t) head_idx * V;
    const int64_t out_tok_stride = V * n_heads;

    const float q_scale = rsqrtf((float) D);
    constexpr float eps2 = 1e-12f;

    extern __shared__ float smem[];
    float * sQ   = smem;
    float * sK   = sQ + D;
    float * sSt  = sK + D;

    for (int64_t idx = tid; idx < D * V; idx += (int64_t) blockDim.x) {
        sSt[idx] = state_src[idx];
    }
    __syncthreads();

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * row_m = mixed + t * channels;
        const float exp_g = expf(g_in[t * n_heads + head_idx]);
        for (int64_t idx = tid; idx < D * V; idx += (int64_t) blockDim.x) {
            sSt[idx] *= exp_g;
        }
        __syncthreads();

        for (int64_t s = 0; s < R; ++s) {
            if (warp_id == 0) {
                const float * k_ptr = row_m + n_heads * D + (s * n_heads + head_idx) * D;
                float ss = 0.0f;
                for (int64_t i = lane; i < D; i += WARP_SIZE) {
                    const float x = k_ptr[i];
                    ss += x * x;
                }
                ss = warp_reduce_sum(ss);
                const float inv = rsqrtf(fmaxf(ss, eps2));
                for (int64_t i = lane; i < D; i += WARP_SIZE) {
                    sK[i] = k_ptr[i] * inv;
                }
            }
            __syncthreads();

            const float * v_ptr = row_m + n_heads * D * (1 + R) + (s * n_heads + head_idx) * V;
            const float beta = sigmoid_f(beta_raw[(t * R + s) * n_heads + head_idx]);
            for (int64_t row = warp_id; row < V; row += n_warps) {
                float * s_row = sSt + row * D;
                float dot = 0.0f;
                for (int64_t i = lane; i < D; i += WARP_SIZE) {
                    dot += s_row[i] * sK[i];
                }
                dot = warp_reduce_sum(dot);
                const float delta = (v_ptr[row] - dot) * beta;
                for (int64_t i = lane; i < D; i += WARP_SIZE) {
                    s_row[i] += sK[i] * delta;
                }
            }
            __syncthreads();
        }

        if (warp_id == 0) {
            const float * q_ptr = row_m + (int64_t) head_idx * D;
            float ss = 0.0f;
            for (int64_t i = lane; i < D; i += WARP_SIZE) {
                const float x = q_ptr[i];
                ss += x * x;
            }
            ss = warp_reduce_sum(ss);
            const float inv = rsqrtf(fmaxf(ss, eps2)) * q_scale;
            for (int64_t i = lane; i < D; i += WARP_SIZE) {
                sQ[i] = q_ptr[i] * inv;
            }
        }
        __syncthreads();

        for (int64_t row = warp_id; row < V; row += n_warps) {
            const float * s_row = sSt + row * D;
            float o = 0.0f;
            for (int64_t i = lane; i < D; i += WARP_SIZE) {
                o += s_row[i] * sQ[i];
            }
            o = warp_reduce_sum(o);
            if (lane == 0) {
                out_base[t * out_tok_stride + row] = o;
            }
        }

        if (saved_steps != nullptr && t < n_tokens - 1) {
            float * save_dst = saved_steps + t * state_size + head_off;
            for (int64_t idx = tid; idx < D * V; idx += (int64_t) blockDim.x) {
                save_dst[idx] = sSt[idx];
            }
        }
        __syncthreads();
    }

    for (int64_t idx = tid; idx < D * V; idx += (int64_t) blockDim.x) {
        state_dst[idx] = sSt[idx];
    }
}

void ggml_cuda_op_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op_params[2] == -1) {
        // 1-launch CUDA-Graph-safe indexed multi-sequence GatedDeltaNet decode (1 token per unique seq_id).
        const ggml_tensor * src_conv = dst->src[0];
        const ggml_tensor * src_g    = dst->src[3];
        const ggml_tensor * src_beta = dst->src[4];
        ggml_tensor       * src_st   = dst->src[5];
        const ggml_tensor * src_sids = dst->src[6];

        const int     repeat_type = dst->op_params[0];
        const int64_t num_k_heads = dst->op_params[1] & 0xFFFF;
        const int64_t num_v_heads = (dst->op_params[1] >> 16) & 0xFFFF;
        const int64_t head_dim    = (dst->op_params[3] >> 16) & 0xFFFF;
        const bool    read_only   = (dst->op_params[3] & 1) != 0;
        const bool    qwen4exp_l2 = (dst->op_params[3] & 2) != 0;
        const int64_t n_seqs      = src_conv->ne[1];
        const bool    st_bf16     = (src_st->type == GGML_TYPE_BF16);
        const bool    st_q8       = (src_st->type == GGML_TYPE_Q8_0);

        GGML_ASSERT(head_dim == 64 || head_dim == 128);
        GGML_ASSERT(src_st->type == GGML_TYPE_F32 || src_st->type == GGML_TYPE_BF16 || src_st->type == GGML_TYPE_Q8_0);

        constexpr int block_size    = 256;
        constexpr int num_warps     = block_size / WARP_SIZE;
        constexpr int rows_per_warp = 2;
        const int num_blocks = (int)(n_seqs * num_v_heads * (head_dim / (num_warps * rows_per_warp)));
        const size_t conv_nb1_f = src_conv->nb[1] / sizeof(float);
        const size_t elem_sz = st_q8 ? sizeof(block_q8_0) : (st_bf16 ? sizeof(uint16_t) : sizeof(float));
        GGML_ASSERT((src_st->nb[2] % elem_sz) == 0);
        const size_t slot_stride_elems = src_st->nb[2] / elem_sz;

        auto launch = [&](auto hd_tag, auto st_tag, auto l2_tag, auto ro_tag) {
            constexpr int  HD = decltype(hd_tag)::value;
            using          ST = typename decltype(st_tag)::type;
            constexpr bool L2 = decltype(l2_tag)::value;
            constexpr bool RO = decltype(ro_tag)::value;
            delta_net_indexed_multi_seq<HD, block_size, ST, rows_per_warp, L2, RO><<<num_blocks, block_size, 0, ctx.stream()>>>(
                    (const float *) src_conv->data,
                    (const float *) src_g->data,
                    (const float *) src_beta->data,
                    (ST *) src_st->data,
                    (const int32_t *) src_sids->data,
                    (float *) dst->data,
                    num_k_heads, num_v_heads, repeat_type,
                    conv_nb1_f, slot_stride_elems);
        };
        auto dispatch_ro = [&](auto hd_tag, auto st_tag, auto l2_tag) {
            if (read_only) launch(hd_tag, st_tag, l2_tag, std::true_type{});
            else           launch(hd_tag, st_tag, l2_tag, std::false_type{});
        };
        auto dispatch_l2 = [&](auto hd_tag, auto st_tag) {
            if (qwen4exp_l2) dispatch_ro(hd_tag, st_tag, std::true_type{});
            else             dispatch_ro(hd_tag, st_tag, std::false_type{});
        };
        struct dn_tag_q8   { using type = block_q8_0; };
        struct dn_tag_bf16 { using type = uint16_t; };
        struct dn_tag_f32  { using type = float; };
        auto dispatch_st = [&](auto hd_tag) {
            if (st_q8)        dispatch_l2(hd_tag, dn_tag_q8{});
            else if (st_bf16) dispatch_l2(hd_tag, dn_tag_bf16{});
            else              dispatch_l2(hd_tag, dn_tag_f32{});
        };
        if (head_dim == 128) dispatch_st(std::integral_constant<int, 128>{});
        else                 dispatch_st(std::integral_constant<int, 64>{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (dst->op_params[2] == -2) {
        // 1-launch indexed multi-run GatedDeltaNet (contiguous disjoint runs + optional deferred rank-1 log).
        const ggml_tensor * src_conv = dst->src[0];
        const ggml_tensor * src_g    = dst->src[3];
        const ggml_tensor * src_beta = dst->src[4];
        ggml_tensor       * src_st   = dst->src[5];
        const ggml_tensor * src_runs = dst->src[6];
        ggml_tensor       * src_log  = dst->src[7];

        const int     repeat_type = dst->op_params[0];
        const int64_t num_k_heads = dst->op_params[1] & 0xFFFF;
        const int64_t num_v_heads = (dst->op_params[1] >> 16) & 0xFFFF;
        const int64_t head_dim    = (dst->op_params[3] >> 16) & 0xFFFF;
        const bool    read_only   = (dst->op_params[3] & 1) != 0;
        const bool    qwen4exp_l2 = (dst->op_params[3] & 2) != 0;
        const int64_t n_runs      = src_runs->ne[0] / 3;
        const bool    st_bf16     = (src_st->type == GGML_TYPE_BF16);
        const bool    st_q8       = (src_st->type == GGML_TYPE_Q8_0);

        GGML_ASSERT(head_dim == 64 || head_dim == 128);
        GGML_ASSERT(src_st->type == GGML_TYPE_F32 || src_st->type == GGML_TYPE_BF16 || src_st->type == GGML_TYPE_Q8_0);
        GGML_ASSERT(n_runs > 0);
        GGML_ASSERT(src_log == nullptr || src_log->type == GGML_TYPE_F32);

        constexpr int block_size    = 256;
        constexpr int num_warps     = block_size / WARP_SIZE;
        constexpr int rows_per_warp = 2;
        const int num_blocks = (int)(n_runs * num_v_heads * (head_dim / (num_warps * rows_per_warp)));
        const size_t conv_nb1_f = src_conv->nb[1] / sizeof(float);
        const size_t elem_sz = st_q8 ? sizeof(block_q8_0) : (st_bf16 ? sizeof(uint16_t) : sizeof(float));
        GGML_ASSERT((src_st->nb[2] % elem_sz) == 0);
        const size_t slot_stride_elems = src_st->nb[2] / elem_sz;
        const size_t log_step_f = src_log ? (src_log->nb[1] / sizeof(float)) : 0;
        const size_t log_slot_f = src_log ? (src_log->nb[2] / sizeof(float)) : 0;
        const int    log_max    = src_log ? (int) src_log->ne[1] : 0;
        float      * log_ptr    = src_log ? (float *) src_log->data : nullptr;

        auto launch = [&](auto hd_tag, auto st_tag, auto l2_tag, auto ro_tag) {
            constexpr int  HD = decltype(hd_tag)::value;
            using          ST = typename decltype(st_tag)::type;
            constexpr bool L2 = decltype(l2_tag)::value;
            constexpr bool RO = decltype(ro_tag)::value;
            delta_net_indexed_runs<HD, block_size, ST, rows_per_warp, L2, RO><<<num_blocks, block_size, 0, ctx.stream()>>>(
                    (const float *) src_conv->data,
                    (const float *) src_g->data,
                    (const float *) src_beta->data,
                    (ST *) src_st->data,
                    (const int32_t *) src_runs->data,
                    log_ptr,
                    (float *) dst->data,
                    num_k_heads, num_v_heads, repeat_type,
                    conv_nb1_f, slot_stride_elems,
                    log_step_f, log_slot_f, log_max);
        };
        auto dispatch_ro = [&](auto hd_tag, auto st_tag, auto l2_tag) {
            if (read_only) launch(hd_tag, st_tag, l2_tag, std::true_type{});
            else           launch(hd_tag, st_tag, l2_tag, std::false_type{});
        };
        auto dispatch_l2 = [&](auto hd_tag, auto st_tag) {
            if (qwen4exp_l2) dispatch_ro(hd_tag, st_tag, std::true_type{});
            else             dispatch_ro(hd_tag, st_tag, std::false_type{});
        };
        struct dn_tag_q8   { using type = block_q8_0; };
        struct dn_tag_bf16 { using type = uint16_t; };
        struct dn_tag_f32  { using type = float; };
        auto dispatch_st = [&](auto hd_tag) {
            if (st_q8)        dispatch_l2(hd_tag, dn_tag_q8{});
            else if (st_bf16) dispatch_l2(hd_tag, dn_tag_bf16{});
            else              dispatch_l2(hd_tag, dn_tag_f32{});
        };
        if (head_dim == 128) dispatch_st(std::integral_constant<int, 128>{});
        else                 dispatch_st(std::integral_constant<int, 64>{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (dst->op_params[2] >= 2) {
        const ggml_tensor * src_mixed = dst->src[0];
        const ggml_tensor * src_g     = dst->src[3];
        const ggml_tensor * src_beta  = dst->src[4];
        const ggml_tensor * src_state = dst->src[5];
        const ggml_tensor * src_saved = dst->src[6];
        const ggml_tensor * src_alias = dst->src[7];

        const int64_t h        = dst->op_params[0];
        const int64_t d        = dst->op_params[1];
        const int64_t r        = dst->op_params[2];
        const int64_t v        = dst->op_params[3];
        const int64_t n_tokens = src_mixed->ne[1];
        const int64_t out_size = v * h * n_tokens;
        const int64_t st_size  = d * v * h;

        GGML_ASSERT(src_mixed->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(dst) == out_size + st_size);
        if (src_alias) {
            GGML_ASSERT(src_alias->data == src_state->data);
            GGML_ASSERT(ggml_nelements(src_alias) == st_size);
        }

        float * out_ptr   = (float *) dst->data;
        float * state_out = src_alias ? (float *) src_alias->data : (out_ptr + out_size);
        float * saved_ptr = src_saved ? (float *) src_saved->data : nullptr;
        cudaStream_t stream = ctx.stream();

        if (d == 128 && v == 64 && r == 3) {
            constexpr int block_size    = 256;
            constexpr int rows_per_warp = 4;
            constexpr int blocks_per_h  = 64 / ((block_size / WARP_SIZE) * rows_per_warp);
            delta_net_gdp_f32<128, 64, 3, block_size, rows_per_warp><<<(int) (h * blocks_per_h), block_size, 0, stream>>>(
                    (const float *) src_mixed->data,
                    (const float *) src_g->data,
                    (const float *) src_beta->data,
                    (const float *) src_state->data,
                    out_ptr, state_out, saved_ptr, h, n_tokens);
        } else {
            const size_t smem = (size_t) (2 * d + d * v) * sizeof(float);
            delta_net_gdp_generic_f32<<<(int) h, 256, smem, stream>>>(
                    (const float *) src_mixed->data,
                    (const float *) src_g->data,
                    (const float *) src_beta->data,
                    (const float *) src_state->data,
                    out_ptr, state_out, saved_ptr, h, d, v, r, n_tokens);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const ggml_tensor * src0 = dst->src[0];  // q
    const ggml_tensor * src1 = dst->src[1];  // k
    const ggml_tensor * src2 = dst->src[2];  // v
    const ggml_tensor * src3 = dst->src[3];  // g
    const ggml_tensor * src4 = dst->src[4];  // beta
    const ggml_tensor * src5 = dst->src[5];  // state
    const ggml_tensor * src6 = dst->src[6];  // when not null, state for token 0...n_token-1
    const ggml_tensor * src7 = dst->src[7];  // when not null, the slot the fused state goes to

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t head_dim = src0->ne[0];
    const int64_t n_tokens = src0->ne[1];
    const int64_t n_heads = src2->ne[2];
    const int64_t n_heads_kq = src0->ne[2];
    const int64_t n_seqs = src0->ne[3];
    GGML_ASSERT(n_heads % n_heads_kq == 0);
    const int64_t gqa_ratio = n_heads / n_heads_kq;

    // Dimension validation
    // Q/K: [head_dim, n_tokens, n_heads, n_seqs]
    GGML_ASSERT(src1->ne[0] == head_dim && src1->ne[1] == n_tokens && src1->ne[2] == n_heads_kq && src1->ne[3] == n_seqs);
    // V: [head_dim, n_tokens, n_heads, n_seqs]
    GGML_ASSERT(src2->ne[0] == head_dim && src2->ne[1] == n_tokens && src2->ne[2] == n_heads && src2->ne[3] == n_seqs);
    // G: [n_tokens, 1, n_heads, n_seqs]
    // 2026-05-26: g accepted in either [n_tokens, 1, n_heads, n_seqs] (sequential
    // legacy) or [1, n_tokens, n_heads, n_seqs] (matches beta, unblocks chunked).
    // Memory layout is identical; only the ggml shape interpretation differs.
    // Both paths through this function use g_stride_batch = n_tokens * n_heads
    // and index via [t * n_heads] — that math is unaffected by which dim is 1.
    GGML_ASSERT(((src3->ne[0] == n_tokens && src3->ne[1] == 1) ||
                 (src3->ne[0] == 1 && src3->ne[1] == n_tokens)) &&
                src3->ne[2] == n_heads && src3->ne[3] == n_seqs ||
                (src3->ne[0] == head_dim && src3->ne[1] == n_tokens &&
                 src3->ne[2] == n_heads && src3->ne[3] == n_seqs));
    // Beta: [1, n_tokens, n_heads, n_seqs]
    GGML_ASSERT(src4->ne[0] == 1 && src4->ne[1] == n_tokens && src4->ne[2] == n_heads && src4->ne[3] == n_seqs);
    // State: [head_dim, head_dim*n_heads, 1, n_seqs]
    GGML_ASSERT(src5->ne[0] == head_dim && src5->ne[1] == head_dim * n_heads && src5->ne[2] == 1 && src5->ne[3] == n_seqs);

    // Verify output tensor size
    const int64_t output_size = head_dim * n_tokens * n_heads * n_seqs;
    const int64_t state_size = head_dim * head_dim * n_heads * n_seqs;

    int repeat_type = dst->op_params[0];
    if (src6) {
        GGML_ASSERT(src6->type == GGML_TYPE_F32);
        GGML_ASSERT(src6->ne[0] >= (n_tokens - 1)*state_size);
    }
    if (src7) {
        // the copy was fused away, so the state goes into the op's own input - the alias is
        // safe for the reason spelled out at ggml_delta_net_find_state_cpy()
        GGML_ASSERT(src7->data == src5->data);
        GGML_ASSERT(src7->type == src5->type);
        GGML_ASSERT(ggml_is_contiguous(src7));
        GGML_ASSERT(ggml_nelements(src7) == state_size);
    }

    const int64_t expected_size = output_size + state_size;
    GGML_ASSERT(ggml_nelements(dst) == expected_size);

    GGML_ASSERT(head_dim <= 256);  // Reasonable limit for shared memory

    // 2026-05-26: chunked GDN dispatch (ported from mainline am17an branch
    // commit 8ea2990). The chunked kernel runs the GDN prefill in O(C^2)
    // per-chunk + O(C*N) reduction, much faster than the per-token sequential
    // recurrence for large n_tokens. Engages when ALL conditions hold:
    //   * not KDA (gate dim equals 1, not S_v)
    //   * n_tokens > 1 (it's a prefill, not single-token decode)
    //   * head_dim == 128 (only shape the chunked kernel targets)
    //   * src6 (saved_steps for speculative-decoding checkpoint) is null —
    //     the chunked kernel doesn't write per-step state.
    //   * g and beta have matching strides — ik_llama.cpp's qwen3next graph
    //     builder constructs g as [n_tokens, 1, n_heads, n_seqs] and beta as
    //     [1, n_tokens, n_heads, n_seqs] (different strides). The chunked
    //     kernel asserts same_stride(g, beta). Falling back keeps the model
    //     working but means chunked never fires until we either (a) align
    //     the graph builder, or (b) extend the kernel to handle ik_llama's
    //     layout. TODO: aligning g/beta in build_qwen3next.cpp is the next
    //     port step. For now, the dispatch compiles + the binary loads but
    //     chunked is dormant.
    // Otherwise falls through to the existing sequential per-token kernel.
    // Do not mistake [tokens, 1, heads, sequences] scalar decay for per-key
    // KDA when tokens == head_dim. KDA also has a full token axis.
    const bool kda = src3->ne[0] == head_dim && src3->ne[1] == n_tokens;
    // Chunked TF32 WMMA WY prefill on Ampere+ (cc >= 800): opt-in via GDN_CHUNK=1.
    // Matched RTX 3080 (sm_86) A/B on Qwen4-35B confirmed delta_net_tiled_f32 is
    // +3.8% (-ub 1024) to +5.0% (-ub 2048) faster than GDN_CHUNK=1 while avoiding
    // ~128 MiB extra scratch VRAM and 6 extra kernel launches/layer.
    static const int _gdn_chunk_mode = []() -> int {
        const char * e = std::getenv("GDN_CHUNK");
        if (!e || !*e || *e == '0') return 0; // default off: delta_net_tiled_f32 is faster
        return 1;
    }();
    const bool state_in_bf16  = (src5->type == GGML_TYPE_BF16);
    const bool state_out_bf16 = (src7 != nullptr && src7->type == GGML_TYPE_BF16);
    const bool state_in_q8    = (src5->type == GGML_TYPE_Q8_0);
    const bool state_out_q8   = (src7 != nullptr && src7->type == GGML_TYPE_Q8_0);
    const bool reset_state    = (dst->op_params[3] & 1) != 0;

    const int gdn_cc = ggml_cuda_info().devices[ctx.device].cc;
    if (_gdn_chunk_mode != 0 && !state_in_bf16 && !state_out_bf16 && !state_in_q8 && !state_out_q8 && !reset_state && gdn_cc >= 750 && !kda && n_tokens >= 64 && head_dim == 128 && src6 == nullptr &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous_rows(src2) &&
        ggml_is_contiguous(src5)) {
        ggml_tensor * src_q_mut    = dst->src[0];
        ggml_tensor * src_k_mut    = dst->src[1];
        ggml_tensor * src_v_mut    = dst->src[2];
        ggml_tensor * src_g_mut    = dst->src[3];
        ggml_tensor * src_beta_mut = dst->src[4];

        int64_t saved_q_ne[4], saved_k_ne[4], saved_v_ne[4], saved_g_ne[4], saved_b_ne[4];
        size_t  saved_q_nb[4], saved_k_nb[4], saved_v_nb[4], saved_g_nb[4], saved_b_nb[4];
        for (int i = 0; i < 4; i++) {
            saved_q_ne[i] = src_q_mut->ne[i];    saved_q_nb[i] = src_q_mut->nb[i];
            saved_k_ne[i] = src_k_mut->ne[i];    saved_k_nb[i] = src_k_mut->nb[i];
            saved_v_ne[i] = src_v_mut->ne[i];    saved_v_nb[i] = src_v_mut->nb[i];
            saved_g_ne[i] = src_g_mut->ne[i];    saved_g_nb[i] = src_g_mut->nb[i];
            saved_b_ne[i] = src_beta_mut->ne[i]; saved_b_nb[i] = src_beta_mut->nb[i];
        }

        // Swap ne[1]<->ne[2] and nb[1]<->nb[2] for q, k, v to expose [S, H, T, Sq] with exact strides
        // (zero-copy even when v is interleaved with z along dim 3).
        std::swap(src_q_mut->ne[1], src_q_mut->ne[2]);
        std::swap(src_q_mut->nb[1], src_q_mut->nb[2]);
        std::swap(src_k_mut->ne[1], src_k_mut->ne[2]);
        std::swap(src_k_mut->nb[1], src_k_mut->nb[2]);
        std::swap(src_v_mut->ne[1], src_v_mut->ne[2]);
        std::swap(src_v_mut->nb[1], src_v_mut->nb[2]);

        // Match sequential kernel indexing for non-KDA g and beta: batch*(T*H) + t*H + h.
        const size_t stride_h = sizeof(float);
        const size_t stride_t = (size_t)n_heads * sizeof(float);
        const size_t stride_s = (size_t)n_heads * (size_t)n_tokens * sizeof(float);
        src_g_mut->ne[0] = 1;    src_g_mut->ne[1] = n_heads; src_g_mut->ne[2] = n_tokens; src_g_mut->ne[3] = n_seqs;
        src_g_mut->nb[0] = 4;    src_g_mut->nb[1] = stride_h; src_g_mut->nb[2] = stride_t; src_g_mut->nb[3] = stride_s;
        src_beta_mut->ne[0] = 1; src_beta_mut->ne[1] = n_heads; src_beta_mut->ne[2] = n_tokens; src_beta_mut->ne[3] = n_seqs;
        src_beta_mut->nb[0] = 4; src_beta_mut->nb[1] = stride_h; src_beta_mut->nb[2] = stride_t; src_beta_mut->nb[3] = stride_s;

        delta_net_chunk(ctx, dst);

        for (int i = 0; i < 4; i++) {
            src_q_mut->ne[i]    = saved_q_ne[i]; src_q_mut->nb[i]    = saved_q_nb[i];
            src_k_mut->ne[i]    = saved_k_ne[i]; src_k_mut->nb[i]    = saved_k_nb[i];
            src_v_mut->ne[i]    = saved_v_ne[i]; src_v_mut->nb[i]    = saved_v_nb[i];
            src_g_mut->ne[i]    = saved_g_ne[i]; src_g_mut->nb[i]    = saved_g_nb[i];
            src_beta_mut->ne[i] = saved_b_ne[i]; src_beta_mut->nb[i] = saved_b_nb[i];
        }
        return;
    }

    // Get device info from ctx (avoids calling CUDA runtime APIs inside dispatch)
    const int device_id = ctx.device;
    const int cc = ggml_cuda_info().devices[device_id].cc;

    const bool compact_ckpt = (dst->op_params[1] == 1 && head_dim == 128 && n_seqs == 1 && !kda && src6 != nullptr);
    if (state_in_q8) {
        if (state_out_q8) {
            delta_net_typed_cuda<block_q8_0, block_q8_0>(
                (const float *)src0->data, (const float *)src1->data, (const float *)src2->data,
                (const float *)src3->data, (const float *)src4->data, (const block_q8_0 *)src5->data,
                (float *)dst->data, (block_q8_0 *)src7->data, src6 ? (float *)src6->data : nullptr,
                head_dim, n_tokens, n_heads, gqa_ratio, repeat_type, kda, n_seqs,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                device_id, cc, ctx.stream(), compact_ckpt, reset_state);
        } else {
            delta_net_typed_cuda<block_q8_0, float>(
                (const float *)src0->data, (const float *)src1->data, (const float *)src2->data,
                (const float *)src3->data, (const float *)src4->data, (const block_q8_0 *)src5->data,
                (float *)dst->data, src7 ? (float *)src7->data : (float *)dst->data + output_size,
                src6 ? (float *)src6->data : nullptr,
                head_dim, n_tokens, n_heads, gqa_ratio, repeat_type, kda, n_seqs,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                device_id, cc, ctx.stream(), compact_ckpt, reset_state);
        }
    } else if (state_in_bf16) {
        if (state_out_bf16) {
            delta_net_typed_cuda<uint16_t, uint16_t>(
                (const float *)src0->data, (const float *)src1->data, (const float *)src2->data,
                (const float *)src3->data, (const float *)src4->data, (const uint16_t *)src5->data,
                (float *)dst->data, (uint16_t *)src7->data, src6 ? (float *)src6->data : nullptr,
                head_dim, n_tokens, n_heads, gqa_ratio, repeat_type, kda, n_seqs,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                device_id, cc, ctx.stream(), compact_ckpt, reset_state);
        } else {
            delta_net_typed_cuda<uint16_t, float>(
                (const float *)src0->data, (const float *)src1->data, (const float *)src2->data,
                (const float *)src3->data, (const float *)src4->data, (const uint16_t *)src5->data,
                (float *)dst->data, src7 ? (float *)src7->data : (float *)dst->data + output_size,
                src6 ? (float *)src6->data : nullptr,
                head_dim, n_tokens, n_heads, gqa_ratio, repeat_type, kda, n_seqs,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                device_id, cc, ctx.stream(), compact_ckpt, reset_state);
        }
    } else {
        delta_net_typed_cuda<float, float>(
            (const float *)src0->data, (const float *)src1->data, (const float *)src2->data,
            (const float *)src3->data, (const float *)src4->data, (const float *)src5->data,
            (float *)dst->data, src7 ? (float *)src7->data : (float *)dst->data + output_size,
            src6 ? (float *)src6->data : nullptr,
            head_dim, n_tokens, n_heads, gqa_ratio, repeat_type, kda, n_seqs,
            src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
            device_id, cc, ctx.stream(), compact_ckpt, reset_state);
    }

}

void ggml_cuda_op_delta_net_fused_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_delta_net_qk_norm & qk_norm) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src2 = dst->src[2];
    const ggml_tensor * src3 = dst->src[3];
    const ggml_tensor * src4 = dst->src[4];
    const ggml_tensor * src5 = dst->src[5];
    const ggml_tensor * src6 = dst->src[6];
    const ggml_tensor * src7 = dst->src[7];

    const int64_t head_dim   = src0->ne[0];
    const int64_t n_tokens   = src0->ne[1];
    const int64_t n_heads    = src2->ne[2];
    const int64_t n_heads_kq = src0->ne[2];
    const int64_t n_seqs     = src0->ne[3];
    const int64_t gqa_ratio  = n_heads / n_heads_kq;
    const int64_t output_size = head_dim * n_tokens * n_heads * n_seqs;
    const int     repeat_type = dst->op_params[0];

    GGML_ASSERT(head_dim == 128 && n_tokens <= 8 && (qk_norm.norm_mode == 1 || qk_norm.norm_mode == 2));

    constexpr int threads_per_block = 256;
    constexpr int num_warps = threads_per_block / WARP_SIZE;
    constexpr int rows_per_warp = 2;
    const int num_blocks = (int)(n_seqs * n_heads * (head_dim / (num_warps * rows_per_warp)));
    const size_t smem_size = 2 * (size_t)n_tokens * head_dim * sizeof(float);

    float * saved_states = src6 ? (float *)src6->data : nullptr;
    const bool state_in_bf16  = (src5->type == GGML_TYPE_BF16);
    const bool state_out_bf16 = (src7 != nullptr && src7->type == GGML_TYPE_BF16);
    const bool state_in_q8    = (src5->type == GGML_TYPE_Q8_0);
    const bool state_out_q8   = (src7 != nullptr && src7->type == GGML_TYPE_Q8_0);
    const bool reset_state    = (dst->op_params[3] & 1) != 0;

    const bool compact_ckpt = (dst->op_params[1] == 1 && head_dim == 128 && n_seqs == 1 && src6 != nullptr);
    auto launch = [&](auto norm_tag, auto ba_tag) {
        constexpr int NM = decltype(norm_tag)::value;
        constexpr bool FB = decltype(ba_tag)::value;
        if (state_in_q8 && state_out_q8) {
            delta_net_recurrent_f32<128, threads_per_block, NM, FB, rows_per_warp, block_q8_0, block_q8_0><<<num_blocks, threads_per_block, smem_size, ctx.stream()>>>(
                qk_norm.q_raw, qk_norm.k_raw,
                (const float *)src2->data, (const float *)src3->data, (const float *)src4->data,
                (const block_q8_0 *)src5->data, (float *)dst->data, (block_q8_0 *)src7->data, saved_states,
                n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, false,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                qk_norm.qnb1, qk_norm.qnb2, qk_norm.qnb3,
                qk_norm.knb1, qk_norm.knb2, qk_norm.knb3,
                qk_norm.q_eps, qk_norm.q_out_scale,
                qk_norm.k_eps, qk_norm.k_out_scale,
                qk_norm.a_raw, qk_norm.dt_bias, qk_norm.ssm_a, qk_norm.anb1,
                qk_norm.b_raw, qk_norm.bnb1, compact_ckpt, reset_state);
        } else if (state_in_q8) {
            float * state_out = src7 ? (float *)src7->data : (float *)dst->data + output_size;
            delta_net_recurrent_f32<128, threads_per_block, NM, FB, rows_per_warp, block_q8_0, float><<<num_blocks, threads_per_block, smem_size, ctx.stream()>>>(
                qk_norm.q_raw, qk_norm.k_raw,
                (const float *)src2->data, (const float *)src3->data, (const float *)src4->data,
                (const block_q8_0 *)src5->data, (float *)dst->data, state_out, saved_states,
                n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, false,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                qk_norm.qnb1, qk_norm.qnb2, qk_norm.qnb3,
                qk_norm.knb1, qk_norm.knb2, qk_norm.knb3,
                qk_norm.q_eps, qk_norm.q_out_scale,
                qk_norm.k_eps, qk_norm.k_out_scale,
                qk_norm.a_raw, qk_norm.dt_bias, qk_norm.ssm_a, qk_norm.anb1,
                qk_norm.b_raw, qk_norm.bnb1, compact_ckpt, reset_state);
        } else if (state_in_bf16 && state_out_bf16) {
            delta_net_recurrent_f32<128, threads_per_block, NM, FB, rows_per_warp, uint16_t, uint16_t><<<num_blocks, threads_per_block, smem_size, ctx.stream()>>>(
                qk_norm.q_raw, qk_norm.k_raw,
                (const float *)src2->data, (const float *)src3->data, (const float *)src4->data,
                (const uint16_t *)src5->data, (float *)dst->data, (uint16_t *)src7->data, saved_states,
                n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, false,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                qk_norm.qnb1, qk_norm.qnb2, qk_norm.qnb3,
                qk_norm.knb1, qk_norm.knb2, qk_norm.knb3,
                qk_norm.q_eps, qk_norm.q_out_scale,
                qk_norm.k_eps, qk_norm.k_out_scale,
                qk_norm.a_raw, qk_norm.dt_bias, qk_norm.ssm_a, qk_norm.anb1,
                qk_norm.b_raw, qk_norm.bnb1, compact_ckpt, reset_state);
        } else if (state_in_bf16) {
            float * state_out = src7 ? (float *)src7->data : (float *)dst->data + output_size;
            delta_net_recurrent_f32<128, threads_per_block, NM, FB, rows_per_warp, uint16_t, float><<<num_blocks, threads_per_block, smem_size, ctx.stream()>>>(
                qk_norm.q_raw, qk_norm.k_raw,
                (const float *)src2->data, (const float *)src3->data, (const float *)src4->data,
                (const uint16_t *)src5->data, (float *)dst->data, state_out, saved_states,
                n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, false,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                qk_norm.qnb1, qk_norm.qnb2, qk_norm.qnb3,
                qk_norm.knb1, qk_norm.knb2, qk_norm.knb3,
                qk_norm.q_eps, qk_norm.q_out_scale,
                qk_norm.k_eps, qk_norm.k_out_scale,
                qk_norm.a_raw, qk_norm.dt_bias, qk_norm.ssm_a, qk_norm.anb1,
                qk_norm.b_raw, qk_norm.bnb1, compact_ckpt, reset_state);
        } else {
            float * state_out = src7 ? (float *)src7->data : (float *)dst->data + output_size;
            delta_net_recurrent_f32<128, threads_per_block, NM, FB, rows_per_warp, float, float><<<num_blocks, threads_per_block, smem_size, ctx.stream()>>>(
                qk_norm.q_raw, qk_norm.k_raw,
                (const float *)src2->data, (const float *)src3->data, (const float *)src4->data,
                (const float *)src5->data, (float *)dst->data, state_out, saved_states,
                n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, false,
                src2->nb[1]/sizeof(float), src2->nb[2]/sizeof(float), src2->nb[3]/sizeof(float),
                qk_norm.qnb1, qk_norm.qnb2, qk_norm.qnb3,
                qk_norm.knb1, qk_norm.knb2, qk_norm.knb3,
                qk_norm.q_eps, qk_norm.q_out_scale,
                qk_norm.k_eps, qk_norm.k_out_scale,
                qk_norm.a_raw, qk_norm.dt_bias, qk_norm.ssm_a, qk_norm.anb1,
                qk_norm.b_raw, qk_norm.bnb1, compact_ckpt, reset_state);
        }
    };
    if (qk_norm.norm_mode == 1) {
        if (qk_norm.fuse_ba) launch(std::integral_constant<int, 1>{}, std::true_type{});
        else                 launch(std::integral_constant<int, 1>{}, std::false_type{});
    } else {
        if (qk_norm.fuse_ba) launch(std::integral_constant<int, 2>{}, std::true_type{});
        else                 launch(std::integral_constant<int, 2>{}, std::false_type{});
    }
    CUDA_CHECK(cudaGetLastError());
}
