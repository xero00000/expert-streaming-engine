// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-Room Apache-2.0 KVBits Direct Code-Space Attention CUDA Kernels (arXiv:2612.40502)
// Derived from Vane (.vane) examples/kernels/kvbits_cyclic_attn.vane zero-spill CUDA IR,
// accelerated with:
//   - Register-resident q_tilde and z_bar accumulators (zero SMEM R/W in the token loop)
//   - Single-pass packed-register 4-token micro-batching (1 CTA barrier per 4 tokens, 1x z_packed read)
//   - FlashDecoding Split-K across sequence length T for full multi-SM occupancy
// Default R = 4096 (2048 B/tok INT4 + 4 B FP32 scale), G_SLICE = 256, B_SLICE = 1280.

#include "ggml-kvbits.h"
#include "common.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <thread>
#include <vector>

namespace {

static constexpr int32_t KVBITS_THREADS   = 256;
static constexpr int32_t KVBITS_NWARPS    = KVBITS_THREADS / 32;
static constexpr int32_t KVBITS_MAX_KREG  = 8; // up to 256 * 8 = 2048 slice coords 100% in registers
static constexpr int32_t KVBITS_TILE_T    = 4;
static constexpr int32_t KVBITS_MAX_SPLIT = 32;

static __device__ __forceinline__ int32_t ese_kvbits_unpack_s4(uint8_t packed, int32_t is_hi) {
    int32_t v;
    const uint32_t b = static_cast<uint32_t>(packed);
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    if (is_hi == 0) {
        asm("bfe.s32 %0, %1, 0, 4;" : "=r"(v) : "r"(b));
    } else {
        asm("bfe.s32 %0, %1, 4, 4;" : "=r"(v) : "r"(b));
    }
#else
    const int32_t nibble = static_cast<int32_t>((b >> (is_hi ? 4 : 0)) & 0xFu);
    v = (nibble >= 8) ? (nibble - 16) : nibble;
#endif
    return v;
}

static __device__ __forceinline__ int32_t ese_kvbits_unpack_reg_s4(uint32_t packed_word, int32_t k) {
    int32_t v;
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    const uint32_t bit_pos = static_cast<uint32_t>(k << 2);
    asm("bfe.s32 %0, %1, %2, 4;" : "=r"(v) : "r"(packed_word), "r"(bit_pos));
#else
    const int32_t nibble = static_cast<int32_t>((packed_word >> (k << 2)) & 0xFu);
    v = (nibble >= 8) ? (nibble - 16) : nibble;
#endif
    return v;
}

static __global__ void ese_kvbits_pack_int4_kernel(
        const float * __restrict__ z_fp32,    // [T, R]
        uint8_t     * __restrict__ z_packed,  // [T, R / 2]
        float       * __restrict__ z_scale,   // [T]
        int32_t                    T,
        int32_t                    R) {
    const int32_t t = blockIdx.x;
    if (t >= T) return;

    const int32_t tid   = threadIdx.x;
    const int32_t lane  = tid & 31;
    const int32_t warp  = tid >> 5;
    const int32_t nwarp = (blockDim.x + 31) >> 5;
    const float * row   = z_fp32 + static_cast<int64_t>(t) * R;

    float amax = 0.0f;
    for (int32_t j = tid; j < R; j += blockDim.x) {
        amax = fmaxf(amax, fabsf(row[j]));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    __shared__ float s_max[32];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();

    if (tid == 0) {
        float gmax = 0.0f;
        for (int32_t w = 0; w < nwarp; ++w) {
            gmax = fmaxf(gmax, s_max[w]);
        }
        const float sc = (gmax > 0.0f) ? (gmax / 7.0f) : 1.0f;
        z_scale[t] = sc;
        s_max[0]   = (gmax > 0.0f) ? (7.0f / gmax) : 0.0f;
    }
    __syncthreads();

    const float inv_sc = s_max[0];
    const int32_t r_bytes = R >> 1;
    uint8_t * dst = z_packed + static_cast<int64_t>(t) * r_bytes;

    for (int32_t b = tid; b < r_bytes; b += blockDim.x) {
        const float v0 = row[2 * b] * inv_sc;
        const float v1 = row[2 * b + 1] * inv_sc;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0, -7.0f), 7.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1, -7.0f), 7.0f));
        dst[b] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

// Fast register-resident Split-K direct code-space attention kernel (S_slice <= 2048).
// When n_splits == 1, writes final output O = z_bar @ W_V directly into `out`.
// When n_splits > 1, writes partial (m_s, l_s, z_bar_s) into `partial_ml` and `partial_zbar`.
static __global__ __launch_bounds__(KVBITS_THREADS, 2) void ese_kvbits_cyclic_attn_fast_kernel(
        const float   * __restrict__ q_tilde,      // [B, Hq, S_slice]
        const float   * __restrict__ q_raw,        // [B, Hq, D_head]
        const float   * __restrict__ mu,           // [Hq, D_head]
        const float   * __restrict__ c_bias,       // [Hq]
        const uint8_t * __restrict__ z_packed,     // [T, R / 2]
        const float   * __restrict__ z_scale,      // [T]
        const float   * __restrict__ w_v,          // [S_slice, D_val] (used when n_splits == 1)
        const float   * __restrict__ inv_freq,     // [D_head / 2]
        float         * __restrict__ out,          // [B, Hq, D_val]   (used when n_splits == 1)
        float         * __restrict__ partial_ml,   // [B * Hq, n_splits, 2]
        float         * __restrict__ partial_zbar, // [B * Hq, n_splits, S_slice]
        int32_t                      B,
        int32_t                      Hq,
        int32_t                      T,
        int32_t                      R,
        int32_t                      G_slice,
        int32_t                      S_slice,
        int32_t                      D_head,
        int32_t                      D_val,
        int32_t                      layer_offset,
        float                        attn_scale,
        int32_t                      n_splits) {
    const int32_t bh = blockIdx.x;
    const int32_t sp = blockIdx.y;
    if (bh >= B * Hq || sp >= n_splits) return;

    const int32_t tid   = threadIdx.x;
    const int32_t lane  = tid & 31;
    const int32_t warp  = tid >> 5;
    const int32_t h     = bh % Hq;

    const int32_t chunk   = (T + n_splits - 1) / n_splits;
    const int32_t t_begin = sp * chunk;
    const int32_t t_end   = min(T, t_begin + chunk);

    if (t_begin >= t_end) {
        if (n_splits == 1) {
            for (int32_t dv = tid; dv < D_val; dv += KVBITS_THREADS) {
                out[static_cast<int64_t>(bh) * D_val + dv] = 0.0f;
            }
        } else {
            if (tid == 0) {
                const int64_t ml_idx = (static_cast<int64_t>(bh) * n_splits + sp) * 2;
                partial_ml[ml_idx + 0] = -1e30f;
                partial_ml[ml_idx + 1] = 0.0f;
            }
            float * dst_z = partial_zbar + (static_cast<int64_t>(bh) * n_splits + sp) * S_slice;
            for (int32_t j = tid; j < S_slice; j += KVBITS_THREADS) {
                dst_z[j] = 0.0f;
            }
        }
        return;
    }

    const int32_t r_bytes  = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t d_half   = D_head >> 1;
    const int32_t k_cnt    = (S_slice - tid + KVBITS_THREADS - 1) / KVBITS_THREADS;

    // Precompute this thread's cyclic byte offsets & hi/lo flags + load q_tilde once into registers
    float   r_qtilde[KVBITS_MAX_KREG];
    float   r_zbar[KVBITS_MAX_KREG];
    int32_t r_byte_off[KVBITS_MAX_KREG];
    int32_t r_is_hi[KVBITS_MAX_KREG];

    const float * qt_row = q_tilde + static_cast<int64_t>(bh) * S_slice;
    #pragma unroll
    for (int32_t k = 0; k < KVBITS_MAX_KREG; ++k) {
        const int32_t j = tid + k * KVBITS_THREADS;
        if (j < S_slice) {
            r_qtilde[k] = qt_row[j];
            r_zbar[k]   = 0.0f;
            int32_t coord = j;
            if (j >= G_slice) {
                int32_t off = layer_offset + (j - G_slice);
                if (off >= ring_len) off -= ring_len;
                coord = G_slice + off;
            }
            r_byte_off[k] = coord >> 1;
            r_is_hi[k]    = coord & 1;
        } else {
            r_qtilde[k]   = 0.0f;
            r_zbar[k]     = 0.0f;
            r_byte_off[k] = 0;
            r_is_hi[k]    = 0;
        }
    }

    // RoPE mean dot state in registers (only active for tid < d_half when D_head <= 512)
    float r_q0 = 0.0f, r_q1 = 0.0f, r_mu0 = 0.0f, r_mu1 = 0.0f, r_freq = 0.0f;
    const bool rope_in_reg = (d_half <= KVBITS_THREADS);
    if (rope_in_reg && tid < d_half) {
        const int64_t q_base  = static_cast<int64_t>(bh) * D_head + 2 * tid;
        const int64_t mu_base = static_cast<int64_t>(h)  * D_head + 2 * tid;
        r_q0   = q_raw[q_base];
        r_q1   = q_raw[q_base + 1];
        r_mu0  = mu[mu_base];
        r_mu1  = mu[mu_base + 1];
        r_freq = inv_freq[tid];
    }

    const float bias_h = c_bias[h];
    __shared__ float s_red[KVBITS_TILE_T][KVBITS_NWARPS];

    float m_max = -1e30f;
    float l_sum = 0.0f;

    // 4-token micro-batched loop: 1x z_packed read (nibbles cached in 4 uint32 regs) + 1 barrier per 4 tokens
    for (int32_t t0 = t_begin; t0 < t_end; t0 += KVBITS_TILE_T) {
        const int32_t nt = min(KVBITS_TILE_T, t_end - t0);
        uint32_t packed_tok[KVBITS_TILE_T];
        float    sc_tok[KVBITS_TILE_T];

        #pragma unroll
        for (int32_t u = 0; u < KVBITS_TILE_T; ++u) {
            packed_tok[u] = 0u;
            sc_tok[u]     = 0.0f;
            if (u < nt) {
                const int32_t t = t0 + u;
                const uint8_t * z_row = z_packed + static_cast<int64_t>(t) * r_bytes;
                const float sc = z_scale[t];
                sc_tok[u] = sc;

                float ld = 0.0f;
                uint32_t pk = 0u;
                for (int32_t k = 0; k < k_cnt; ++k) {
                    const int32_t qv = ese_kvbits_unpack_s4(z_row[r_byte_off[k]], r_is_hi[k]);
                    pk |= (static_cast<uint32_t>(qv) & 0xFu) << (k << 2);
                    ld = fmaf(static_cast<float>(qv), r_qtilde[k], ld);
                }
                packed_tok[u] = pk;
                ld *= sc;

                if (rope_in_reg) {
                    if (tid < d_half) {
                        float s, c;
                        __sincosf(static_cast<float>(t) * r_freq, &s, &c);
                        const float rmu0 = r_mu0 * c - r_mu1 * s;
                        const float rmu1 = r_mu0 * s + r_mu1 * c;
                        ld = fmaf(r_q0, rmu0, ld);
                        ld = fmaf(r_q1, rmu1, ld);
                    }
                } else {
                    const int64_t q_off  = static_cast<int64_t>(bh) * D_head;
                    const int64_t mu_off = static_cast<int64_t>(h)  * D_head;
                    for (int32_t p = tid; p < d_half; p += KVBITS_THREADS) {
                        float s, c;
                        __sincosf(static_cast<float>(t) * inv_freq[p], &s, &c);
                        const float mu0 = mu[mu_off + 2 * p];
                        const float mu1 = mu[mu_off + 2 * p + 1];
                        ld = fmaf(q_raw[q_off + 2 * p],     mu0 * c - mu1 * s, ld);
                        ld = fmaf(q_raw[q_off + 2 * p + 1], mu0 * s + mu1 * c, ld);
                    }
                }

                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    ld += __shfl_xor_sync(0xffffffffu, ld, offset);
                }
                if (lane == 0) {
                    s_red[u][warp] = ld;
                }
            }
        }
        __syncthreads();

        // Every thread computes identical (m_new, alpha, p[0..nt-1]) directly from 8 warp sums (no 2nd barrier!)
        float scores[KVBITS_TILE_T];
        float m_tile = m_max;
        #pragma unroll
        for (int32_t u = 0; u < KVBITS_TILE_T; ++u) {
            if (u < nt) {
                float total = 0.0f;
                #pragma unroll
                for (int32_t w = 0; w < KVBITS_NWARPS; ++w) {
                    total += s_red[u][w];
                }
                const float sc_val = attn_scale * (total + bias_h);
                scores[u] = sc_val;
                m_tile = fmaxf(m_tile, sc_val);
            }
        }

        const float alpha = (t0 == t_begin) ? 0.0f : expf(m_max - m_tile);
        float l_tile = l_sum * alpha;
        float pw_sc[KVBITS_TILE_T];
        #pragma unroll
        for (int32_t u = 0; u < KVBITS_TILE_T; ++u) {
            if (u < nt) {
                const float pw = expf(scores[u] - m_tile);
                l_tile += pw;
                pw_sc[u] = pw * sc_tok[u];
            } else {
                pw_sc[u] = 0.0f;
            }
        }
        m_max = m_tile;
        l_sum = l_tile;

        // Rescale r_zbar once per 4 tokens and accumulate all 4 tokens straight from packed uint32 registers
        for (int32_t k = 0; k < k_cnt; ++k) {
            float acc = r_zbar[k] * alpha;
            #pragma unroll
            for (int32_t u = 0; u < KVBITS_TILE_T; ++u) {
                if (u < nt) {
                    const int32_t qv = ese_kvbits_unpack_reg_s4(packed_tok[u], k);
                    acc = fmaf(pw_sc[u], static_cast<float>(qv), acc);
                }
            }
            r_zbar[k] = acc;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        extern __shared__ __align__(16) float s_zbar[];
        const float inv_l = 1.0f / l_sum;
        for (int32_t k = 0; k < k_cnt; ++k) {
            s_zbar[tid + k * KVBITS_THREADS] = r_zbar[k] * inv_l;
        }
        __syncthreads();

        // Cooperative folded output projection: O = z_bar @ W_V
        // Partition 256 threads across D_val columns (4 threads/col for D_val=64)
        if (D_val <= KVBITS_THREADS && (KVBITS_THREADS % D_val) == 0) {
            const int32_t groups = KVBITS_THREADS / D_val;
            const int32_t dv     = tid % D_val;
            const int32_t grp    = tid / D_val;
            float acc = 0.0f;
            for (int32_t j = grp; j < S_slice; j += groups) {
                acc = fmaf(s_zbar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
            }
            // Reduce across groups sharing the same dv via SMEM
            __shared__ float s_out_red[KVBITS_THREADS];
            s_out_red[tid] = acc;
            __syncthreads();
            if (grp == 0) {
                float sum = s_out_red[dv];
                for (int32_t g = 1; g < groups; ++g) {
                    sum += s_out_red[g * D_val + dv];
                }
                out[static_cast<int64_t>(bh) * D_val + dv] = sum;
            }
        } else {
            for (int32_t dv = tid; dv < D_val; dv += KVBITS_THREADS) {
                float acc = 0.0f;
                for (int32_t j = 0; j < S_slice; ++j) {
                    acc = fmaf(s_zbar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
                }
                out[static_cast<int64_t>(bh) * D_val + dv] = acc;
            }
        }
    } else {
        if (tid == 0) {
            const int64_t ml_idx = (static_cast<int64_t>(bh) * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
        float * dst_z = partial_zbar + (static_cast<int64_t>(bh) * n_splits + sp) * S_slice;
        for (int32_t k = 0; k < k_cnt; ++k) {
            dst_z[tid + k * KVBITS_THREADS] = r_zbar[k];
        }
    }
}

// Merge partial Split-K accumulators and run single folded output projection O = z_bar @ W_V.
static __global__ __launch_bounds__(KVBITS_THREADS, 2) void ese_kvbits_splitk_merge_kernel(
        const float * __restrict__ partial_ml,   // [B * Hq, n_splits, 2]
        const float * __restrict__ partial_zbar, // [B * Hq, n_splits, S_slice]
        const float * __restrict__ w_v,          // [S_slice, D_val]
        float       * __restrict__ out,          // [B * Hq, D_val]
        int32_t                    BH,
        int32_t                    S_slice,
        int32_t                    D_val,
        int32_t                    n_splits) {
    const int32_t bh  = blockIdx.x;
    if (bh >= BH) return;
    const int32_t tid = threadIdx.x;

    __shared__ float s_w[KVBITS_MAX_SPLIT];
    if (tid == 0) {
        const float * ml_row = partial_ml + static_cast<int64_t>(bh) * n_splits * 2;
        float m_global = -1e30f;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            if (ml_row[2 * sp + 1] > 0.0f) {
                m_global = fmaxf(m_global, ml_row[2 * sp + 0]);
            }
        }
        float l_global = 0.0f;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            const float ls = ml_row[2 * sp + 1];
            const float w  = (ls > 0.0f) ? expf(ml_row[2 * sp + 0] - m_global) : 0.0f;
            s_w[sp] = w;
            l_global += w * ls;
        }
        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            s_w[sp] *= inv_l;
        }
    }
    __syncthreads();

    extern __shared__ __align__(16) float s_zbar[];
    const float * z_base = partial_zbar + static_cast<int64_t>(bh) * n_splits * S_slice;
    for (int32_t j = tid; j < S_slice; j += KVBITS_THREADS) {
        float acc = 0.0f;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            acc = fmaf(s_w[sp], z_base[static_cast<int64_t>(sp) * S_slice + j], acc);
        }
        s_zbar[j] = acc;
    }
    __syncthreads();

    if (D_val <= KVBITS_THREADS && (KVBITS_THREADS % D_val) == 0) {
        const int32_t groups = KVBITS_THREADS / D_val;
        const int32_t dv     = tid % D_val;
        const int32_t grp    = tid / D_val;
        float acc = 0.0f;
        for (int32_t j = grp; j < S_slice; j += groups) {
            acc = fmaf(s_zbar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
        }
        __shared__ float s_out_red[KVBITS_THREADS];
        s_out_red[tid] = acc;
        __syncthreads();
        if (grp == 0) {
            float sum = s_out_red[dv];
            for (int32_t g = 1; g < groups; ++g) {
                sum += s_out_red[g * D_val + dv];
            }
            out[static_cast<int64_t>(bh) * D_val + dv] = sum;
        }
    } else {
        for (int32_t dv = tid; dv < D_val; dv += KVBITS_THREADS) {
            float acc = 0.0f;
            for (int32_t j = 0; j < S_slice; ++j) {
                acc = fmaf(s_zbar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
            }
            out[static_cast<int64_t>(bh) * D_val + dv] = acc;
        }
    }
}

// Generic fallback for S_slice > 2048 (direct Vane SMEM path).
static __global__ void ese_kvbits_cyclic_attn_smem_fallback_kernel(
        const float   * __restrict__ q_tilde,
        const float   * __restrict__ q_raw,
        const float   * __restrict__ mu,
        const float   * __restrict__ c_bias,
        const uint8_t * __restrict__ z_packed,
        const float   * __restrict__ z_scale,
        const float   * __restrict__ w_v,
        const float   * __restrict__ inv_freq,
        float         * __restrict__ out,
        int32_t B, int32_t Hq, int32_t T,
        int32_t R, int32_t G_slice, int32_t S_slice,
        int32_t D_head, int32_t D_val, int32_t layer_offset, float attn_scale) {
    const int32_t bh = blockIdx.x;
    if (bh >= B * Hq) return;
    const int32_t tid = threadIdx.x;
    if (T <= 0) {
        for (int32_t dv = tid; dv < D_val; dv += blockDim.x) {
            out[static_cast<int64_t>(bh) * D_val + dv] = 0.0f;
        }
        return;
    }

    const int32_t h        = bh % Hq;
    const int32_t lane     = tid & 31;
    const int32_t warp     = tid >> 5;
    const int32_t n_warps  = (blockDim.x + 31) >> 5;
    const int32_t r_bytes  = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t d_half   = D_head >> 1;

    extern __shared__ __align__(16) float smem[];
    float * s_q_tilde  = smem;
    float * s_z_bar    = s_q_tilde + S_slice;
    float * s_q_raw    = s_z_bar + S_slice;
    float * s_mu       = s_q_raw + D_head;
    float * s_inv_freq = s_mu + D_head;
    float * s_red      = s_inv_freq + d_half;
    float * s_ctrl     = s_red + 32;

    for (int32_t j = tid; j < S_slice; j += blockDim.x) {
        s_q_tilde[j] = q_tilde[static_cast<int64_t>(bh) * S_slice + j];
        s_z_bar[j]   = 0.0f;
    }
    for (int32_t d = tid; d < D_head; d += blockDim.x) {
        s_q_raw[d] = q_raw[static_cast<int64_t>(bh) * D_head + d];
        s_mu[d]    = mu[static_cast<int64_t>(h) * D_head + d];
    }
    for (int32_t p = tid; p < d_half; p += blockDim.x) {
        s_inv_freq[p] = inv_freq[p];
    }
    if (tid == 0) {
        s_ctrl[0] = -1e30f;
        s_ctrl[1] = 0.0f;
        s_ctrl[2] = 0.0f;
        s_ctrl[3] = 0.0f;
    }
    __syncthreads();

    const float bias_h = c_bias[h];
    for (int32_t t = 0; t < T; ++t) {
        const uint8_t * z_row = z_packed + static_cast<int64_t>(t) * r_bytes;
        const float sc_t = z_scale[t];

        float local_dot = 0.0f;
        for (int32_t j = tid; j < S_slice; j += blockDim.x) {
            int32_t coord = j;
            if (j >= G_slice) {
                int32_t off = layer_offset + (j - G_slice);
                if (off >= ring_len) off -= ring_len;
                coord = G_slice + off;
            }
            const int32_t qv = ese_kvbits_unpack_s4(z_row[coord >> 1], coord & 1);
            local_dot = fmaf(static_cast<float>(qv) * sc_t, s_q_tilde[j], local_dot);
        }
        for (int32_t p = tid; p < d_half; p += blockDim.x) {
            float s, c;
            __sincosf(static_cast<float>(t) * s_inv_freq[p], &s, &c);
            const float mu0 = s_mu[2 * p];
            const float mu1 = s_mu[2 * p + 1];
            local_dot = fmaf(s_q_raw[2 * p],     mu0 * c - mu1 * s, local_dot);
            local_dot = fmaf(s_q_raw[2 * p + 1], mu0 * s + mu1 * c, local_dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_dot += __shfl_xor_sync(0xffffffffu, local_dot, offset);
        }
        if (lane == 0) s_red[warp] = local_dot;
        __syncthreads();

        if (tid == 0) {
            float total_dot = 0.0f;
            for (int32_t w = 0; w < n_warps; ++w) total_dot += s_red[w];
            const float score = attn_scale * (total_dot + bias_h);
            const float m_old = s_ctrl[0];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (t == 0) ? 0.0f : expf(m_old - m_new);
            const float pw    = expf(score - m_new);
            s_ctrl[0] = m_new;
            s_ctrl[1] = s_ctrl[1] * alpha + pw;
            s_ctrl[2] = alpha;
            s_ctrl[3] = pw;
        }
        __syncthreads();

        const float alpha = s_ctrl[2];
        const float pw    = s_ctrl[3];
        for (int32_t j = tid; j < S_slice; j += blockDim.x) {
            int32_t coord = j;
            if (j >= G_slice) {
                int32_t off = layer_offset + (j - G_slice);
                if (off >= ring_len) off -= ring_len;
                coord = G_slice + off;
            }
            const int32_t qv = ese_kvbits_unpack_s4(z_row[coord >> 1], coord & 1);
            s_z_bar[j] = fmaf(pw, static_cast<float>(qv) * sc_t, s_z_bar[j] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / s_ctrl[1];
    for (int32_t j = tid; j < S_slice; j += blockDim.x) s_z_bar[j] *= inv_l;
    __syncthreads();

    for (int32_t dv = tid; dv < D_val; dv += blockDim.x) {
        float acc = 0.0f;
        for (int32_t j = 0; j < S_slice; ++j) {
            acc = fmaf(s_z_bar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
        }
        out[static_cast<int64_t>(bh) * D_val + dv] = acc;
    }
}

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
static bool kvbits_device_supports_mem_pools(int dev) {
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES];
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return false;
    int val = cached[dev].load(std::memory_order_relaxed);
    if (val != 0) {
        return val > 0;
    }
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess) {
        supported = 0;
    }
    cached[dev].store(supported ? 1 : -1, std::memory_order_relaxed);
    return supported != 0;
}
#endif

} // namespace

extern "C" int ggml_cuda_kvbits_pack_int4(
        const float * z_fp32,
        uint8_t     * z_packed,
        float       * z_scale,
        int32_t       T,
        int32_t       R,
        void        * stream_ptr) {
    if (!z_fp32 || !z_packed || !z_scale || T < 0 || R <= 0 || (R & 1) != 0) {
        return -1;
    }
    if (T == 0) return 0;
    const int32_t threads = 256;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    ese_kvbits_pack_int4_kernel<<<dim3(T, 1, 1), dim3(threads, 1, 1), 0, stream>>>(
            z_fp32, z_packed, z_scale, T, R);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ggml_cuda_kvbits_cyclic_attn(
        const float   * q_tilde,
        const float   * q_raw,
        const float   * mu,
        const float   * c_bias,
        const uint8_t * z_packed,
        const float   * z_scale,
        const float   * w_v,
        const float   * inv_freq,
        float         * out,
        int32_t         B,
        int32_t         Hq,
        int32_t         T,
        int32_t         R,
        int32_t         G_slice,
        int32_t         S_slice,
        int32_t         D_head,
        int32_t         D_val,
        int32_t         layer_offset,
        float           attn_scale,
        void          * stream_ptr) {
    if (!q_tilde || !q_raw || !mu || !c_bias || !z_packed || !z_scale || !w_v || !inv_freq || !out) {
        return -1;
    }
    if (B <= 0 || Hq <= 0 || T < 0 || R <= 0 || (R & 1) != 0 || G_slice < 0 ||
            S_slice <= 0 || G_slice > S_slice || S_slice > R || D_head <= 0 || (D_head & 1) != 0 || D_val <= 0) {
        return -1;
    }
    const int32_t ring_len = R - G_slice;
    const int32_t norm_off = (ring_len > 0) ? ((layer_offset % ring_len + ring_len) % ring_len) : 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (S_slice <= KVBITS_THREADS * KVBITS_MAX_KREG) {
        const int32_t BH = B * Hq;
        int32_t n_splits = 1;
        if (T >= 1024) {
            // Aim for >= 256 active CTAs (saturating desktop/datacenter GPUs) with >= 256 tokens/split
            const int32_t target_splits = std::max<int32_t>(1, 512 / std::max<int32_t>(1, BH));
            const int32_t max_by_t      = std::max<int32_t>(1, T / 256);
            n_splits = std::min<int32_t>({KVBITS_MAX_SPLIT, target_splits, max_by_t});
        }

        const size_t smem_zbar = ((static_cast<size_t>(S_slice) * sizeof(float) + 15u) / 16u) * 16u;
        if (n_splits == 1) {
            ese_kvbits_cyclic_attn_fast_kernel<<<dim3(BH, 1, 1), dim3(KVBITS_THREADS, 1, 1), smem_zbar, stream>>>(
                    q_tilde, q_raw, mu, c_bias, z_packed, z_scale, w_v, inv_freq, out,
                    nullptr, nullptr,
                    B, Hq, T, R, G_slice, S_slice, D_head, D_val, norm_off, attn_scale, 1);
            return static_cast<int>(cudaGetLastError());
        }

        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
            return -2;
        }
        const size_t ml_floats     = static_cast<size_t>(BH) * n_splits * 2;
        const size_t ml_aligned    = ((ml_floats + 3u) / 4u) * 4u;
        const size_t zbar_floats   = static_cast<size_t>(BH) * n_splits * S_slice;
        const size_t scratch_bytes = (ml_aligned + zbar_floats) * sizeof(float);

        float * scratch = nullptr;
        bool used_async_alloc = false;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
        if (kvbits_device_supports_mem_pools(dev)) {
            if (cudaMallocAsync(&scratch, scratch_bytes, stream) == cudaSuccess) {
                used_async_alloc = true;
            } else {
                (void) cudaGetLastError();
                scratch = nullptr;
            }
        }
#endif
        if (!scratch) {
            if (cudaMalloc(&scratch, scratch_bytes) != cudaSuccess) {
                return -2;
            }
        }

        auto free_scratch = [&]() -> cudaError_t {
            if (!scratch) return cudaSuccess;
            cudaError_t ferr = cudaSuccess;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
            if (used_async_alloc) {
                ferr = cudaFreeAsync(scratch, stream);
                scratch = nullptr;
                return ferr;
            }
#endif
            (void) cudaStreamSynchronize(stream);
            ferr = cudaFree(scratch);
            scratch = nullptr;
            return ferr;
        };

        float * partial_ml   = scratch;
        float * partial_zbar = scratch + ml_aligned;

        ese_kvbits_cyclic_attn_fast_kernel<<<dim3(BH, n_splits, 1), dim3(KVBITS_THREADS, 1, 1), 0, stream>>>(
                q_tilde, q_raw, mu, c_bias, z_packed, z_scale, nullptr, inv_freq, nullptr,
                partial_ml, partial_zbar,
                B, Hq, T, R, G_slice, S_slice, D_head, D_val, norm_off, attn_scale, n_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            (void) free_scratch();
            return static_cast<int>(err);
        }

        ese_kvbits_splitk_merge_kernel<<<dim3(BH, 1, 1), dim3(KVBITS_THREADS, 1, 1), smem_zbar, stream>>>(
                partial_ml, partial_zbar, w_v, out, BH, S_slice, D_val, n_splits);
        err = cudaGetLastError();
        cudaError_t ferr = free_scratch();
        return static_cast<int>(err != cudaSuccess ? err : ferr);
    }

    // Generic SMEM fallback for S_slice > 2048
    const int32_t threads = 128;
    const size_t smem_floats = static_cast<size_t>(2 * S_slice + 2 * D_head + (D_head >> 1) + 36);
    const size_t smem_bytes  = ((smem_floats * sizeof(float) + 15u) / 16u) * 16u;
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__)) && !defined(GGML_USE_MUSA)
    if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
                ese_kvbits_cyclic_attn_smem_fallback_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
        if (attr_err != cudaSuccess) {
            return static_cast<int>(attr_err);
        }
    }
#endif
    ese_kvbits_cyclic_attn_smem_fallback_kernel<<<dim3(B * Hq, 1, 1), dim3(threads, 1, 1), smem_bytes, stream>>>(
            q_tilde, q_raw, mu, c_bias, z_packed, z_scale, w_v, inv_freq, out,
            B, Hq, T, R, G_slice, S_slice, D_head, D_val, norm_off, attn_scale);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ggml_cuda_kvbits_run_device_test(
        int           device,
        int32_t       B,
        int32_t       Hq,
        int32_t       T,
        int32_t       R,
        int32_t       G_slice,
        int32_t       S_slice,
        int32_t       D_head,
        int32_t       D_val,
        int32_t       layer_offset,
        float         attn_scale,
        const float * h_q_tilde,
        const float * h_q_raw,
        const float * h_mu,
        const float * h_c_bias,
        const float * h_z_fp32,
        const float * h_w_v,
        const float * h_inv_freq,
        uint8_t     * h_z_packed_out,
        float       * h_z_scale_out,
        float       * h_out,
        double      * out_kernel_us,
        int           benchmark_iters) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 1;
    }
    if (device < 0 || device >= dev_count) {
        device = 0;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return -2;
    }

    const size_t sz_qt  = static_cast<size_t>(B) * Hq * S_slice * sizeof(float);
    const size_t sz_qr  = static_cast<size_t>(B) * Hq * D_head * sizeof(float);
    const size_t sz_mu  = static_cast<size_t>(Hq) * D_head * sizeof(float);
    const size_t sz_cb  = static_cast<size_t>(Hq) * sizeof(float);
    const size_t sz_zf  = static_cast<size_t>(T) * R * sizeof(float);
    const size_t sz_zp  = static_cast<size_t>(T) * (R >> 1);
    const size_t sz_zs  = static_cast<size_t>(T) * sizeof(float);
    const size_t sz_wv  = static_cast<size_t>(S_slice) * D_val * sizeof(float);
    const size_t sz_if  = static_cast<size_t>(D_head >> 1) * sizeof(float);
    const size_t sz_out = static_cast<size_t>(B) * Hq * D_val * sizeof(float);

    float   * d_qt = nullptr, * d_qr = nullptr, * d_mu = nullptr, * d_cb = nullptr;
    float   * d_zf = nullptr, * d_zs = nullptr, * d_wv = nullptr, * d_if = nullptr, * d_out = nullptr;
    uint8_t * d_zp = nullptr;

    int rc = 0;
    auto cleanup = [&]() {
        if (d_qt)  cudaFree(d_qt);
        if (d_qr)  cudaFree(d_qr);
        if (d_mu)  cudaFree(d_mu);
        if (d_cb)  cudaFree(d_cb);
        if (d_zf)  cudaFree(d_zf);
        if (d_zp)  cudaFree(d_zp);
        if (d_zs)  cudaFree(d_zs);
        if (d_wv)  cudaFree(d_wv);
        if (d_if)  cudaFree(d_if);
        if (d_out) cudaFree(d_out);
    };

    if (cudaMalloc(&d_qt,  sz_qt)  != cudaSuccess ||
        cudaMalloc(&d_qr,  sz_qr)  != cudaSuccess ||
        cudaMalloc(&d_mu,  sz_mu)  != cudaSuccess ||
        cudaMalloc(&d_cb,  sz_cb)  != cudaSuccess ||
        cudaMalloc(&d_zf,  sz_zf)  != cudaSuccess ||
        cudaMalloc(&d_zp,  sz_zp)  != cudaSuccess ||
        cudaMalloc(&d_zs,  sz_zs)  != cudaSuccess ||
        cudaMalloc(&d_wv,  sz_wv)  != cudaSuccess ||
        cudaMalloc(&d_if,  sz_if)  != cudaSuccess ||
        cudaMalloc(&d_out, sz_out) != cudaSuccess) {
        cleanup();
        return -3;
    }

    cudaMemcpy(d_qt, h_q_tilde,  sz_qt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qr, h_q_raw,    sz_qr, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mu, h_mu,       sz_mu, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cb, h_c_bias,   sz_cb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_zf, h_z_fp32,   sz_zf, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wv, h_w_v,      sz_wv, cudaMemcpyHostToDevice);
    cudaMemcpy(d_if, h_inv_freq, sz_if, cudaMemcpyHostToDevice);

    rc = ggml_cuda_kvbits_pack_int4(d_zf, d_zp, d_zs, T, R, nullptr);
    if (rc != 0) { cleanup(); return -4; }

    rc = ggml_cuda_kvbits_cyclic_attn(
            d_qt, d_qr, d_mu, d_cb, d_zp, d_zs, d_wv, d_if, d_out,
            B, Hq, T, R, G_slice, S_slice, D_head, D_val, layer_offset, attn_scale, nullptr);
    if (rc != 0) { cleanup(); return -5; }
    if (cudaDeviceSynchronize() != cudaSuccess) { cleanup(); return -6; }

    if (out_kernel_us && benchmark_iters > 0) {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < benchmark_iters; ++it) {
            rc = ggml_cuda_kvbits_cyclic_attn(
                    d_qt, d_qr, d_mu, d_cb, d_zp, d_zs, d_wv, d_if, d_out,
                    B, Hq, T, R, G_slice, S_slice, D_head, D_val, layer_offset, attn_scale, nullptr);
            if (rc != 0) break;
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_kernel_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(benchmark_iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        if (rc != 0) { cleanup(); return -7; }
    }

    if (h_z_packed_out) cudaMemcpy(h_z_packed_out, d_zp,  sz_zp,  cudaMemcpyDeviceToHost);
    if (h_z_scale_out)  cudaMemcpy(h_z_scale_out,  d_zs,  sz_zs,  cudaMemcpyDeviceToHost);
    if (h_out)          cudaMemcpy(h_out,          d_out, sz_out, cudaMemcpyDeviceToHost);

    cleanup();
    return 0;
}

extern "C" int ggml_cuda_kvbits_set_device(int device) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 1;
    }
    if (device < 0 || device >= dev_count) {
        return -1;
    }
    return cudaSetDevice(device) == cudaSuccess ? 0 : -2;
}

extern "C" int ggml_cuda_kvbits_device_sync(int device) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 1;
    }
    if (device >= 0 && device < dev_count) {
        if (cudaSetDevice(device) != cudaSuccess) {
            return -2;
        }
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -3;
}

extern "C" int ggml_cuda_kvbits_run_multistream_stress_test(
        int      device,
        int32_t  n_streams,
        int32_t  iters_per_stream,
        int32_t  B,
        int32_t  Hq,
        int32_t  R,
        int32_t  G_slice,
        int32_t  S_slice,
        int32_t  D_head,
        int32_t  D_val,
        double * out_max_abs_err) {
    if (n_streams <= 0 || iters_per_stream <= 0 || B <= 0 || Hq <= 0 ||
            R <= 0 || (R & 1) != 0 || G_slice < 0 || S_slice <= 0 || G_slice > S_slice ||
            S_slice > R || D_head <= 0 || (D_head & 1) != 0 || D_val <= 0) {
        return -1;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 1;
    }
    if (device < 0 || device >= dev_count) {
        device = 0;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return -2;
    }

    // Interleaved Split-K sequence lengths forcing distinct n_splits and scratch sizes concurrently
    const int32_t k_T_choices[3] = { 1024, 2048, 4096 };
    const int32_t T_max = 4096;
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(D_head));

    struct stream_slot {
        cudaStream_t stream = nullptr;
        float   * d_qt = nullptr, * d_qr = nullptr, * d_mu = nullptr, * d_cb = nullptr;
        float   * d_zf = nullptr, * d_zs = nullptr, * d_wv = nullptr, * d_if = nullptr;
        uint8_t * d_zp = nullptr;
        float   * d_out[3] = { nullptr, nullptr, nullptr };
        std::vector<float> ref_out[3];
        std::vector<float> got_out[3];
        int32_t layer_offset = 0;
    };

    const size_t n_qt  = static_cast<size_t>(B) * Hq * S_slice;
    const size_t n_qr  = static_cast<size_t>(B) * Hq * D_head;
    const size_t n_mu  = static_cast<size_t>(Hq) * D_head;
    const size_t n_cb  = static_cast<size_t>(Hq);
    const size_t n_zf  = static_cast<size_t>(T_max) * R;
    const size_t n_zp  = static_cast<size_t>(T_max) * (R >> 1);
    const size_t n_zs  = static_cast<size_t>(T_max);
    const size_t n_wv  = static_cast<size_t>(S_slice) * D_val;
    const size_t n_if  = static_cast<size_t>(D_head >> 1);
    const size_t n_out = static_cast<size_t>(B) * Hq * D_val;

    std::vector<stream_slot> slots(static_cast<size_t>(n_streams));
    auto cleanup = [&]() {
        (void) cudaSetDevice(device);
        for (auto & s : slots) {
            if (s.stream) cudaStreamDestroy(s.stream);
            if (s.d_qt) cudaFree(s.d_qt);
            if (s.d_qr) cudaFree(s.d_qr);
            if (s.d_mu) cudaFree(s.d_mu);
            if (s.d_cb) cudaFree(s.d_cb);
            if (s.d_zf) cudaFree(s.d_zf);
            if (s.d_zp) cudaFree(s.d_zp);
            if (s.d_zs) cudaFree(s.d_zs);
            if (s.d_wv) cudaFree(s.d_wv);
            if (s.d_if) cudaFree(s.d_if);
            for (int k = 0; k < 3; ++k) {
                if (s.d_out[k]) cudaFree(s.d_out[k]);
            }
        }
    };

    auto det_val = [](uint64_t seed, size_t idx, float amp) -> float {
        uint64_t x = seed + idx * 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= (x >> 31);
        const float u = static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return (u * 2.0f - 1.0f) * amp;
    };

    const int32_t ring_len = R - G_slice;
    for (int32_t s = 0; s < n_streams; ++s) {
        auto & sl = slots[static_cast<size_t>(s)];
        sl.layer_offset = (ring_len > 0) ? ((s * 768) % ring_len) : 0;
        if (cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&sl.d_qt, n_qt * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_qr, n_qr * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_mu, n_mu * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_cb, n_cb * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_zf, n_zf * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_zp, n_zp) != cudaSuccess ||
            cudaMalloc(&sl.d_zs, n_zs * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_wv, n_wv * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sl.d_if, n_if * sizeof(float)) != cudaSuccess) {
            cleanup();
            return -3;
        }
        for (int k = 0; k < 3; ++k) {
            if (cudaMalloc(&sl.d_out[k], n_out * sizeof(float)) != cudaSuccess) {
                cleanup();
                return -3;
            }
            sl.ref_out[k].resize(n_out);
            sl.got_out[k].resize(n_out);
        }

        const uint64_t seed = 10007ULL * static_cast<uint64_t>(s + 1);
        std::vector<float> h_qt(n_qt), h_qr(n_qr), h_mu(n_mu), h_cb(n_cb), h_zf(n_zf), h_wv(n_wv), h_if(n_if);
        for (size_t i = 0; i < n_qt; ++i) h_qt[i] = det_val(seed + 1, i, 0.08f);
        for (size_t i = 0; i < n_qr; ++i) h_qr[i] = det_val(seed + 2, i, 0.35f);
        for (size_t i = 0; i < n_mu; ++i) h_mu[i] = det_val(seed + 3, i, 0.35f);
        for (size_t i = 0; i < n_cb; ++i) h_cb[i] = det_val(seed + 4, i, 0.25f);
        for (size_t i = 0; i < n_zf; ++i) h_zf[i] = det_val(seed + 5, i, 0.40f);
        for (size_t i = 0; i < n_wv; ++i) h_wv[i] = det_val(seed + 6, i, 0.10f);
        for (size_t p = 0; p < n_if; ++p) {
            h_if[p] = powf(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(D_head));
        }

        if (cudaMemcpy(sl.d_qt, h_qt.data(), n_qt * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_qr, h_qr.data(), n_qr * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_mu, h_mu.data(), n_mu * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_cb, h_cb.data(), n_cb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_zf, h_zf.data(), n_zf * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_wv, h_wv.data(), n_wv * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sl.d_if, h_if.data(), n_if * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return -4;
        }

        if (ggml_cuda_kvbits_pack_int4(sl.d_zf, sl.d_zp, sl.d_zs, T_max, R, sl.stream) != 0 ||
            cudaStreamSynchronize(sl.stream) != cudaSuccess) {
            cleanup();
            return -5;
        }

        // Capture isolated serial reference for each T choice (1024, 2048, 4096) on this stream
        for (int k = 0; k < 3; ++k) {
            if (ggml_cuda_kvbits_cyclic_attn(
                    sl.d_qt, sl.d_qr, sl.d_mu, sl.d_cb, sl.d_zp, sl.d_zs, sl.d_wv, sl.d_if, sl.d_out[k],
                    B, Hq, k_T_choices[k], R, G_slice, S_slice, D_head, D_val,
                    sl.layer_offset, attn_scale, sl.stream) != 0 ||
                cudaStreamSynchronize(sl.stream) != cudaSuccess ||
                cudaMemcpy(sl.ref_out[k].data(), sl.d_out[k], n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cleanup();
                return -6;
            }
        }
    }

    // Launch all streams concurrently from separate host threads with interleaved T resizes (1024 <-> 2048 <-> 4096)
    std::atomic<int32_t> ready_count{0};
    std::atomic<bool>    go_flag{false};
    std::atomic<int>     first_err{0};
    std::vector<double>  thread_max_err(static_cast<size_t>(n_streams), 0.0);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_streams));

    for (int32_t s = 0; s < n_streams; ++s) {
        workers.emplace_back([&, s]() {
            if (cudaSetDevice(device) != cudaSuccess) {
                first_err.store(-10, std::memory_order_relaxed);
                ready_count.fetch_add(1, std::memory_order_release);
                return;
            }
            auto & sl = slots[static_cast<size_t>(s)];
            ready_count.fetch_add(1, std::memory_order_release);
            while (!go_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            double local_max = 0.0;
            for (int32_t it = 0; it < iters_per_stream; ++it) {
                const int k = (s + it) % 3;
                const int rc = ggml_cuda_kvbits_cyclic_attn(
                        sl.d_qt, sl.d_qr, sl.d_mu, sl.d_cb, sl.d_zp, sl.d_zs, sl.d_wv, sl.d_if, sl.d_out[k],
                        B, Hq, k_T_choices[k], R, G_slice, S_slice, D_head, D_val,
                        sl.layer_offset, attn_scale, sl.stream);
                if (rc != 0) {
                    first_err.store(-11, std::memory_order_relaxed);
                    return;
                }
                // Periodically validate without breaking concurrency on every step
                if ((it % 3) == 2 || it == iters_per_stream - 1) {
                    if (cudaStreamSynchronize(sl.stream) != cudaSuccess) {
                        first_err.store(-12, std::memory_order_relaxed);
                        return;
                    }
                    for (int ck = 0; ck < 3; ++ck) {
                        if (cudaMemcpy(sl.got_out[ck].data(), sl.d_out[ck], n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                            first_err.store(-13, std::memory_order_relaxed);
                            return;
                        }
                        for (size_t i = 0; i < n_out; ++i) {
                            if (!std::isfinite(sl.got_out[ck][i])) {
                                first_err.store(-14, std::memory_order_relaxed);
                                return;
                            }
                            const double diff = std::fabs(static_cast<double>(sl.got_out[ck][i]) - static_cast<double>(sl.ref_out[ck][i]));
                            if (diff > local_max) local_max = diff;
                        }
                    }
                }
            }
            if (cudaStreamSynchronize(sl.stream) != cudaSuccess) {
                first_err.store(-15, std::memory_order_relaxed);
                return;
            }
            thread_max_err[static_cast<size_t>(s)] = local_max;
        });
    }

    while (ready_count.load(std::memory_order_acquire) < n_streams) {
        std::this_thread::yield();
    }
    go_flag.store(true, std::memory_order_release);
    for (auto & th : workers) {
        th.join();
    }

    double overall_max = 0.0;
    for (double e : thread_max_err) {
        if (e > overall_max) overall_max = e;
    }
    if (out_max_abs_err) {
        *out_max_abs_err = overall_max;
    }
    const int ferr = first_err.load(std::memory_order_relaxed);
    cleanup();
    return ferr;
}
