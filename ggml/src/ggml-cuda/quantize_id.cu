#include "quantize_id.cuh"
#include "mmq.cuh"
#include <algorithm>
#include <cstdint>
#include <type_traits>

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + (i0 / (4*QK8_1))*ne1 + blockIdx.x;                    // block index in channel
    const int64_t iqs = i0 % (4*QK8_1);                                             // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        const float d = 1.0f / d_inv;

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    float d = 1.0f / d_inv;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        d = max(-65504.0f, min(65504.f, d));
        sum = max(-65504.0f, min(65504.f, sum));
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

// Gate/up MoE projections broadcast one activation row to every routed expert.
// Quantize the row once and scatter the exact q8_1 block to the expert-sorted
// compact rows instead of loading and quantizing it n_expert_used times.
template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1_broadcast(
        const float * __restrict__ x, const int32_t * __restrict__ inverse_ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int n_tokens, const int n_expert_used) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x*blockIdx.y + threadIdx.x)*4;
    if (i0 >= ne0) {
        return;
    }

    const int token = blockIdx.x;
    const float4 * x4 = (const float4 *) x;
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const float4 xi = i0 < ne00 ? x4[(token*stride_token + i0)/4]
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = 127.0f / amax;
    const char4 q = make_char4(roundf(xi.x*d_inv), roundf(xi.y*d_inv),
                               roundf(xi.z*d_inv), roundf(xi.w*d_inv));
    const int64_t block = i0 / (4*QK8_1);
    const int64_t iqs   = i0 % (4*QK8_1);
    const int64_t n_compact = (int64_t) n_tokens*n_expert_used;

    for (int slot = 0; slot < n_expert_used; ++slot) {
        const int compact = inverse_ids[token*n_expert_used + slot];
        if (compact < 0) {
            continue;
        }
        const int64_t ib = block*n_compact + compact;
        ((char4 *) y[ib].qs)[iqs/4] = q;

        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs/16] = sum;
            }
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs/64] = 1.0f / d_inv;
            }
        } else if (iqs % 32 == 0) {
            float d = 1.0f / d_inv;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                d   = max(-65504.0f, min(65504.0f, d));
                sum = max(-65504.0f, min(65504.0f, sum));
                y[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs/32] = d;
            }
        }
    }
}

void quantize_mmq_q8_1_cuda_id(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);
    GGML_ASSERT(ids);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_q8_1_cuda_id_broadcast(
        const float * x, const int32_t * inverse_ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);
    GGML_ASSERT(inverse_ids);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) /
                                (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1_broadcast<MMQ_Q8_1_DS_LAYOUT_D4><<<num_blocks, block_size, 0, stream>>>(
                    x, inverse_ids, vy, ne00, stride_token, ne0, n_tokens, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1_broadcast<MMQ_Q8_1_DS_LAYOUT_DS4><<<num_blocks, block_size, 0, stream>>>(
                    x, inverse_ids, vy, ne00, stride_token, ne0, n_tokens, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1_broadcast<MMQ_Q8_1_DS_LAYOUT_D2S6><<<num_blocks, block_size, 0, stream>>>(
                    x, inverse_ids, vy, ne00, stride_token, ne0, n_tokens, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Single-pass Q8_1 quantization of all n_tokens rows of src1 ONCE into [n_blocks_k, n_tokens].
template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1_tokens_kernel(
        const float * __restrict__ x,
        block_q8_1_mmq * __restrict__ y_tokens,
        int64_t ne00,
        int64_t stride_token,
        int64_t ne0_padded,
        int32_t n_tokens) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0_padded) {
        return;
    }

    const int32_t tok = (int32_t) blockIdx.x;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const float4 xi = (i0 < ne00)
        ? x4[((int64_t) tok * stride_token + i0) / 4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    float d = d_inv > 0.0f ? (1.0f / d_inv) : 0.0f;
    const char4 q = make_char4(
            (int8_t) roundf(xi.x * d_inv), (int8_t) roundf(xi.y * d_inv),
            (int8_t) roundf(xi.z * d_inv), (int8_t) roundf(xi.w * d_inv));

    const int64_t block = i0 / (4 * QK8_1);
    const int64_t iqs   = i0 % (4 * QK8_1);
    const int64_t ib    = block * (int64_t) n_tokens + (int64_t) tok;
    reinterpret_cast<char4 *>(y_tokens[ib].qs)[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y_tokens[ib].d2s6[2 + iqs / 16] = sum;
        }
        if (iqs % 64 == 0) {
            y_tokens[ib].d2s6[iqs / 64] = d;
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            d   = fmaxf(-65504.0f, fminf(65504.0f, d));
            sum = fmaxf(-65504.0f, fminf(65504.0f, sum));
            y_tokens[ib].ds4[iqs / 32] = make_half2(d, sum);
        } else {
            y_tokens[ib].d4[iqs / 32] = d;
        }
    }
}

// Active-only L2-cached warp-per-block 128-bit gather of pre-quantized Q8_1 blocks into expert-compact layout.
// sizeof(block_q8_1_mmq) == 144 bytes == 9 x uint4 (lanes 0..7 transfer 128B + lane 8 transfers 16B).
static __global__ void gather_mmq_q8_1_kernel(
        const block_q8_1_mmq * __restrict__ src_tokens,
        block_q8_1_mmq       * __restrict__ dst_compact,
        const int32_t        * __restrict__ ids_dst,
        const int32_t        * __restrict__ expert_bounds,
        int32_t n_experts,
        int32_t n_expert_used,
        int32_t n_tokens,
        int32_t ne_rows,
        int32_t n_blocks_k) {
    static_assert(sizeof(block_q8_1_mmq) == 9 * sizeof(uint4), "expected 144-byte block_q8_1_mmq");
    const int32_t total_active = expert_bounds[n_experts];
    if (total_active <= 0) {
        return;
    }
    const int32_t lane          = (int32_t) (threadIdx.x % WARP_SIZE);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x / WARP_SIZE);
    const int32_t warps_per_blk = (int32_t) (blockDim.x / WARP_SIZE);
    const int64_t total_warps   = (int64_t) total_active * (int64_t) n_blocks_k;
    const int64_t warp_stride   = (int64_t) gridDim.x * (int64_t) warps_per_blk;

    for (int64_t w = (int64_t) blockIdx.x * (int64_t) warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m = (int32_t) (w / n_blocks_k);
        const int32_t b = (int32_t) (w - (int64_t) m * n_blocks_k);
        int32_t tok = 0;
        if (lane == 0) {
            tok = ids_dst[m] / n_expert_used;
        }
        tok = __shfl_sync(0xFFFFFFFF, tok, 0, WARP_SIZE);
        if (lane < 9) {
            const uint4 * src128 = reinterpret_cast<const uint4 *>(&src_tokens[(size_t) b * (size_t) n_tokens + (size_t) tok]);
            uint4       * dst128 = reinterpret_cast<uint4 *>(&dst_compact[(size_t) b * (size_t) ne_rows + (size_t) m]);
            dst128[lane] = src128[lane];
        }
    }
}

void quantize_mmq_q8_1_cuda_id_1x_gather(
        ggml_cuda_pool & pool,
        const float * x, const int32_t * ids_dst, const int32_t * expert_bounds, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t stride_token, int64_t ne0_padded,
        int64_t n_experts, int64_t n_tokens, int64_t n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(stride_token % 4 == 0);
    GGML_ASSERT(ne0_padded % (4 * QK8_1) == 0);
    GGML_ASSERT(ids_dst != nullptr && expert_bounds != nullptr && vy != nullptr);
    GGML_ASSERT(((reinterpret_cast<uintptr_t>(x) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(vy) & 15u) == 0));

    const int64_t n_blocks_k = ne0_padded / (4 * QK8_1);
    const int64_t ne_rows    = n_tokens * n_expert_used;
    ggml_cuda_pool_alloc<block_q8_1_mmq> tokens_q8(pool, (size_t) n_blocks_k * (size_t) n_tokens);
    GGML_ASSERT((reinterpret_cast<uintptr_t>(tokens_q8.get()) & 15u) == 0);

    const int64_t block_num_y = (ne0_padded + 4 * 256 - 1) / (4 * 256);
    const dim3 qgrid((uint32_t) n_tokens, (uint32_t) block_num_y, 1u);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1_tokens_kernel<MMQ_Q8_1_DS_LAYOUT_D4><<<qgrid, 256, 0, stream>>>(
                    x, tokens_q8.get(), ne00, stride_token, ne0_padded, (int32_t) n_tokens);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1_tokens_kernel<MMQ_Q8_1_DS_LAYOUT_DS4><<<qgrid, 256, 0, stream>>>(
                    x, tokens_q8.get(), ne00, stride_token, ne0_padded, (int32_t) n_tokens);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1_tokens_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6><<<qgrid, 256, 0, stream>>>(
                    x, tokens_q8.get(), ne00, stride_token, ne0_padded, (int32_t) n_tokens);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());

    const int64_t warps_per_blk = 256 / WARP_SIZE;
    const int64_t max_warps     = ne_rows * n_blocks_k;
    const int32_t gather_blks   = (int32_t) std::min<int64_t>(512, std::max<int64_t>(1, (max_warps + warps_per_blk - 1) / warps_per_blk));
    gather_mmq_q8_1_kernel<<<gather_blks, 256, 0, stream>>>(
            tokens_q8.get(), reinterpret_cast<block_q8_1_mmq *>(vy), ids_dst, expert_bounds,
            (int32_t) n_experts, (int32_t) n_expert_used, (int32_t) n_tokens, (int32_t) ne_rows, (int32_t) n_blocks_k);
    CUDA_CHECK(cudaGetLastError());
}

// Fused activation (SILU/GELU/SWIGLU_OAI/RELU_SQR/MUL_RELU) + direct active-only block_q8_1_mmq
// quantization for w_down. Eliminates FP32 intermediate write/read and ids_dst->ids_src1 copy.
// 1 warp (32 lanes x 4 floats = 128 elems) produces 1 exact block_q8_1_mmq.
template <bool TWO_COMP, int UNARY_KIND, mmq_q8_1_ds_layout ds_layout>
static __global__ void fused_mul_unary_to_q8_1_mmq_kernel(
        const float    * __restrict__ src_gate_or_ug,
        const float    * __restrict__ src_up_or_null,
        block_q8_1_mmq * __restrict__ dst_q8_1,
        const int32_t  * __restrict__ ids_dst,
        const int32_t  * __restrict__ expert_bounds,
        int32_t n_experts,
        int32_t n_ff,
        int32_t n_blocks_ff,
        int32_t ne_rows,
        float   limit) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;
    constexpr float GELU_COEF_A    = 0.044715f;
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

    const int32_t total_active = expert_bounds[n_experts];
    if (total_active <= 0) {
        return;
    }

    const bool has_limit = (limit >= 1e-6f);
    const int32_t lane          = (int32_t) (threadIdx.x & 31);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t) (blockDim.x >> 5);
    const int64_t total_warps   = (int64_t) total_active * (int64_t) n_blocks_ff;
    const int64_t warp_stride   = (int64_t) gridDim.x * (int64_t) warps_per_blk;

    auto apply_act = [&](float xg, float xu) -> float {
        if constexpr (UNARY_KIND == 0) { // SILU
            if (has_limit) {
                const float g = fminf(xg / (1.0f + expf(-xg)), limit);
                return fmaxf(-limit, fminf(limit, xu)) * g;
            }
            return xg * xu / (1.0f + expf(-xg));
        } else if constexpr (UNARY_KIND == 1) { // GELU
            return 0.5f * xg * xu * (1.0f + tanhf(SQRT_2_OVER_PI * xg * (1.0f + GELU_COEF_A * xg * xg)));
        } else if constexpr (UNARY_KIND == 2) { // SWIGLU_OAI (alpha=1.702, limit=7.0)
            const float g = fminf(xg, 7.0f);
            const float u = fmaxf(-7.0f, fminf(7.0f, xu));
            return (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
        } else if constexpr (UNARY_KIND == 3) { // Single-matrix RELU_SQR with optional tanh soft-cap
            const float v = has_limit ? (limit * tanhf(xg / limit)) : xg;
            return v > 0.0f ? (v * v) : 0.0f;
        } else { // Two-matrix RELU(gate) * up
            return fmaxf(xg, 0.0f) * xu;
        }
    };

    for (int64_t w = (int64_t) blockIdx.x * (int64_t) warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m   = (int32_t) (w / n_blocks_ff);
        const int32_t b   = (int32_t) (w - (int64_t) m * n_blocks_ff);
        const int32_t row = ids_dst[m];
        const int32_t i0  = b * (4 * QK8_1) + lane * 4;

        float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i0 < n_ff) {
            if constexpr (UNARY_KIND == 3) {
                const float * g_row = src_gate_or_ug + (size_t) row * (size_t) n_ff;
                const float4 g4 = reinterpret_cast<const float4 *>(g_row)[i0 / 4];
                xi.x = apply_act(g4.x, 0.0f);
                xi.y = apply_act(g4.y, 0.0f);
                xi.z = apply_act(g4.z, 0.0f);
                xi.w = apply_act(g4.w, 0.0f);
            } else {
                const float * g_row = TWO_COMP
                    ? (src_gate_or_ug + (size_t) row * (size_t) (2 * n_ff))
                    : (src_gate_or_ug + (size_t) row * (size_t) n_ff);
                const float * u_row = TWO_COMP
                    ? (g_row + n_ff)
                    : (src_up_or_null + (size_t) row * (size_t) n_ff);
                const float4 g4 = reinterpret_cast<const float4 *>(g_row)[i0 / 4];
                const float4 u4 = reinterpret_cast<const float4 *>(u_row)[i0 / 4];
                xi.x = apply_act(g4.x, u4.x);
                xi.y = apply_act(g4.y, u4.y);
                xi.z = apply_act(g4.z, u4.z);
                xi.w = apply_act(g4.w, u4.w);
            }
        }

        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }

        float sum = 0.0f;
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
            }
        }

        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        float d = d_inv > 0.0f ? (1.0f / d_inv) : 0.0f;
        const char4 q = make_char4(
                (int8_t) roundf(xi.x * d_inv), (int8_t) roundf(xi.y * d_inv),
                (int8_t) roundf(xi.z * d_inv), (int8_t) roundf(xi.w * d_inv));

        const int64_t ib  = (int64_t) b * (int64_t) ne_rows + (int64_t) m;
        const int32_t iqs = lane * 4;
        reinterpret_cast<char4 *>(dst_q8_1[ib].qs)[lane] = q;

        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                dst_q8_1[ib].d2s6[2 + iqs / 16] = sum;
            }
            if (iqs % 64 == 0) {
                dst_q8_1[ib].d2s6[iqs / 64] = d;
            }
        } else if (iqs % 32 == 0) {
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                d   = fmaxf(-65504.0f, fminf(65504.0f, d));
                sum = fmaxf(-65504.0f, fminf(65504.0f, sum));
                dst_q8_1[ib].ds4[iqs / 32] = make_half2(d, sum);
            } else {
                dst_q8_1[ib].d4[iqs / 32] = d;
            }
        }
    }
}

void quantize_mmq_q8_1_cuda_fused_mul_unary(
        const float * src_gate_or_ug, const float * src_up_or_null, void * dst_q8_1,
        const int32_t * ids_dst, const int32_t * expert_bounds,
        ggml_type type_down, ggml_unary_op unary_op, bool two_comp,
        int64_t n_experts, int64_t n_ff, int64_t n_ff_padded, int64_t ne_rows,
        float limit, cudaStream_t stream) {
    GGML_ASSERT(n_ff % 4 == 0);
    GGML_ASSERT(n_ff_padded % (4 * QK8_1) == 0);
    GGML_ASSERT(src_gate_or_ug != nullptr && dst_q8_1 != nullptr && ids_dst != nullptr && expert_bounds != nullptr);
    GGML_ASSERT(((reinterpret_cast<uintptr_t>(src_gate_or_ug) & 15u) == 0) &&
                (src_up_or_null == nullptr || (reinterpret_cast<uintptr_t>(src_up_or_null) & 15u) == 0));

    const int64_t n_blocks_ff = n_ff_padded / (4 * QK8_1);
    const int64_t max_warps   = ne_rows * n_blocks_ff;
    const int32_t act_blocks  = (int32_t) std::min<int64_t>(512, std::max<int64_t>(1, (max_warps + 7) / 8));

    auto launch = [&](auto tag_two, auto tag_layout) {
        constexpr bool TC = decltype(tag_two)::value;
        constexpr mmq_q8_1_ds_layout DL = decltype(tag_layout)::value;
        auto * dst_mmq = reinterpret_cast<block_q8_1_mmq *>(dst_q8_1);
        if (unary_op == GGML_UNARY_OP_SILU) {
            fused_mul_unary_to_q8_1_mmq_kernel<TC, 0, DL><<<act_blocks, 256, 0, stream>>>(
                    src_gate_or_ug, src_up_or_null, dst_mmq, ids_dst, expert_bounds,
                    (int32_t) n_experts, (int32_t) n_ff, (int32_t) n_blocks_ff, (int32_t) ne_rows, limit);
        } else if (unary_op == GGML_UNARY_OP_GELU) {
            fused_mul_unary_to_q8_1_mmq_kernel<TC, 1, DL><<<act_blocks, 256, 0, stream>>>(
                    src_gate_or_ug, src_up_or_null, dst_mmq, ids_dst, expert_bounds,
                    (int32_t) n_experts, (int32_t) n_ff, (int32_t) n_blocks_ff, (int32_t) ne_rows, limit);
        } else if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
            fused_mul_unary_to_q8_1_mmq_kernel<TC, 2, DL><<<act_blocks, 256, 0, stream>>>(
                    src_gate_or_ug, src_up_or_null, dst_mmq, ids_dst, expert_bounds,
                    (int32_t) n_experts, (int32_t) n_ff, (int32_t) n_blocks_ff, (int32_t) ne_rows, limit);
        } else if (unary_op == GGML_UNARY_OP_RELU && src_up_or_null == nullptr && !two_comp) {
            fused_mul_unary_to_q8_1_mmq_kernel<false, 3, DL><<<act_blocks, 256, 0, stream>>>(
                    src_gate_or_ug, nullptr, dst_mmq, ids_dst, expert_bounds,
                    (int32_t) n_experts, (int32_t) n_ff, (int32_t) n_blocks_ff, (int32_t) ne_rows, limit);
        } else if (unary_op == GGML_UNARY_OP_RELU) {
            fused_mul_unary_to_q8_1_mmq_kernel<TC, 4, DL><<<act_blocks, 256, 0, stream>>>(
                    src_gate_or_ug, src_up_or_null, dst_mmq, ids_dst, expert_bounds,
                    (int32_t) n_experts, (int32_t) n_ff, (int32_t) n_blocks_ff, (int32_t) ne_rows, limit);
        } else {
            GGML_ABORT("unsupported unary_op in quantize_mmq_q8_1_cuda_fused_mul_unary");
        }
    };

    const auto down_layout = mmq_get_q8_1_ds_layout(type_down);
    if (two_comp) {
        if (down_layout == MMQ_Q8_1_DS_LAYOUT_D4)       launch(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
        else if (down_layout == MMQ_Q8_1_DS_LAYOUT_DS4) launch(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
        else                                            launch(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{});
    } else {
        if (down_layout == MMQ_Q8_1_DS_LAYOUT_D4)       launch(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
        else if (down_layout == MMQ_Q8_1_DS_LAYOUT_DS4) launch(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
        else                                            launch(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{});
    }
    CUDA_CHECK(cudaGetLastError());
}
