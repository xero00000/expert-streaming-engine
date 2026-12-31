//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "fattn-tile-f16.cuh"
#include "fattn-tile-f32.cuh"
#include "fattn-vec-f16-interface.cuh"
#include "fattn-vec-f32-interface.cuh"
#include "fattn-wmma-f16-interface.cuh"
#include "fattn-mma-f16-interface.cuh"
#include "fattn-new-mma.cuh"
#include "fattn.cuh"
#include "dsa_attn.cuh"
#include "turbo-kv.cuh"
#include "ggml-turbo-kv.h"
#include "tmu-kv.cuh"
#include "ggml-tmu-kv.h"

#include <cstdint>
#include <cstdlib>

#define FATTN_KQ_STRIDE 256

static inline bool fattn_is_implicit_causal_mask(const ggml_tensor * mask) {
    return mask != nullptr && mask->type == GGML_TYPE_I32 && mask->ne[0] == 1;
}

static inline bool mma_better_than_turing(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) > CC_TURING;
}

// On GPUs without fp16 MMA (Pascal/sm_60), the MLA absorbed head sizes 576/512 are asymmetric, so the f16
// vector kernel (which requires K==V) rejects them and decode falls back to the CPU. Route MLA decode
// (batch <= 8) to the f32 vector kernel to keep it on the GPU. Single-sourced so the dispatch and the
// is_supported check cannot drift.
static inline bool is_pascal_mla_absorbed_decode(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V) {
    return Q->ne[1] <= 8 && K->ne[0] == 576 && V->ne[0] == 512;
}

static inline bool is_turbo_kv_type(ggml_type type) {
    return type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 ||
           type == GGML_TYPE_TURBO4_0 || type == GGML_TYPE_TURBO8_0 ||
           type == GGML_TYPE_TURBO1_TCQ || type == GGML_TYPE_TURBO2_TCQ ||
           type == GGML_TYPE_TURBO3_TCQ;
}

static inline bool is_tmu_kv_type(ggml_type type) {
    return type == GGML_TYPE_BC5_TMU || type == GGML_TYPE_BC6H;
}

static ggml_tensor turbo_f16_staging_tensor(const ggml_tensor * src, half * data) {
    ggml_tensor result = *src;
    result.type = GGML_TYPE_F16;
    result.data = data;
    result.nb[0] = sizeof(half);
    for (int dimension = 1; dimension < GGML_MAX_DIMS; ++dimension) {
        result.nb[dimension] = result.nb[dimension - 1] * result.ne[dimension - 1];
    }
    return result;
}

static void ggml_cuda_flash_attn_ext_turbo(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    GGML_ASSERT(is_turbo_kv_type(K->type) || is_turbo_kv_type(V->type));

    if (ggml_cuda_turbo_kv_fattn_is_supported(dst)) {
        ggml_cuda_turbo_kv_flash_attn(ctx, dst);
        return;
    }
    GGML_ASSERT(!std::getenv("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN") &&
        "requested native Turbo Flash Attention path is unavailable for this shape");

    static const bool disable_rot_fast = []() {
        const char * e = std::getenv("ESE_TURBO_KV_NO_MMA");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();

    // Fast rotated-domain prefill path: skip 100% of K/V inverse Gaussian/FWHT rotations by
    // rotating Q once (O(n_q)) + raw-unpacking K/V to rotated F16 + running ggml's Tensor-Core
    // fattn-mma-f16 + inverse-rotating O once in-place! Valid whenever Q/dst are F32 and
    // aligned to the 128-dim Turbo block width.
    const bool use_rot_fast = !disable_rot_fast &&
        Q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (Q->ne[0] % 128) == 0 &&
        (!is_turbo_kv_type(K->type) || K->ne[0] == Q->ne[0]) &&
        (!is_turbo_kv_type(V->type) || V->ne[0] == Q->ne[0]);

    ggml_cuda_pool_alloc<float> q_rot_data(ctx.pool());
    ggml_cuda_pool_alloc<half>  k_data(ctx.pool());
    ggml_cuda_pool_alloc<half>  v_data(ctx.pool());
    ggml_tensor local_Q = *Q;
    ggml_tensor local_K = *K;
    ggml_tensor local_V = *V;

    if (use_rot_fast && is_turbo_kv_type(K->type)) {
        q_rot_data.alloc(ggml_nelements(Q));
        ggml_cuda_turbo_kv_rotate_f32(ctx, Q, q_rot_data.get(), K->type, /*inverse=*/false);
        local_Q.data  = q_rot_data.get();
        local_Q.nb[0] = sizeof(float);
        local_Q.nb[1] = local_Q.nb[0] * local_Q.ne[0];
        local_Q.nb[2] = local_Q.nb[1] * local_Q.ne[1];
        local_Q.nb[3] = local_Q.nb[2] * local_Q.ne[2];
    }

    if (is_turbo_kv_type(K->type)) {
        k_data.alloc(ggml_nelements(K));
        if (use_rot_fast) {
            ggml_cuda_turbo_kv_unpack_rotated_f16(ctx, K, k_data.get());
        } else {
            ggml_cuda_turbo_kv_dequantize_f16(ctx, K, k_data.get());
        }
        local_K = turbo_f16_staging_tensor(K, k_data.get());
    }
    if (is_turbo_kv_type(V->type)) {
        v_data.alloc(ggml_nelements(V));
        if (use_rot_fast) {
            ggml_cuda_turbo_kv_unpack_rotated_f16(ctx, V, v_data.get());
        } else {
            ggml_cuda_turbo_kv_dequantize_f16(ctx, V, v_data.get());
        }
        local_V = turbo_f16_staging_tensor(V, v_data.get());
    }

    ggml_tensor local_dst = *dst;
    local_dst.src[0] = &local_Q;
    local_dst.src[1] = &local_K;
    local_dst.src[2] = &local_V;
    ggml_cuda_flash_attn_ext(ctx, &local_dst);

    if (use_rot_fast && is_turbo_kv_type(V->type)) {
        ggml_cuda_turbo_kv_rotate_f32(ctx, dst, static_cast<float *>(dst->data), V->type, /*inverse=*/true);
    }
}

static void ggml_cuda_flash_attn_ext_tmu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    GGML_ASSERT(is_tmu_kv_type(K->type) || is_tmu_kv_type(V->type));

    if (ggml_cuda_tmu_kv_fattn_is_supported(dst)) {
        ggml_cuda_tmu_kv_flash_attn(ctx, dst);
        return;
    }

    // Fast rotated-domain Tensor-Core prefill path for BC5_TMU (skip K/V inverse FWHT-128:
    // rotate Q once -> unpack K/V via hardware TMU tex2D<float2> -> fattn-mma-f16 -> inverse-rotate O once!).
    const bool k_is_bc5 = K->type == GGML_TYPE_BC5_TMU;
    const bool v_is_bc5 = V->type == GGML_TYPE_BC5_TMU;
    const bool use_rot_fast_k = k_is_bc5 && Q->type == GGML_TYPE_F32 && (Q->ne[0] % 128) == 0 && K->ne[0] == Q->ne[0];
    const bool use_rot_fast_v = v_is_bc5 && dst->type == GGML_TYPE_F32 && (V->ne[0] % 128) == 0 && dst->ne[0] == V->ne[0];

    ggml_cuda_pool_alloc<float> q_rot_data(ctx.pool());
    ggml_cuda_pool_alloc<half>  k_data(ctx.pool());
    ggml_cuda_pool_alloc<half>  v_data(ctx.pool());
    ggml_tensor local_Q = *Q;
    ggml_tensor local_K = *K;
    ggml_tensor local_V = *V;

    if (use_rot_fast_k) {
        q_rot_data.alloc(ggml_nelements(Q));
        ggml_cuda_tmu_kv_rotate_f32(ctx, Q, q_rot_data.get(), /*inverse=*/false);
        local_Q.data  = q_rot_data.get();
        local_Q.nb[0] = sizeof(float);
        local_Q.nb[1] = local_Q.nb[0] * local_Q.ne[0];
        local_Q.nb[2] = local_Q.nb[1] * local_Q.ne[1];
        local_Q.nb[3] = local_Q.nb[2] * local_Q.ne[2];
    }

    if (is_tmu_kv_type(K->type)) {
        k_data.alloc(ggml_nelements(K));
        if (use_rot_fast_k || K->type == GGML_TYPE_BC6H) {
            ggml_cuda_tmu_kv_unpack_rotated_f16(ctx, K, k_data.get());
        } else {
            ggml_cuda_tmu_kv_dequantize_f16(ctx, K, k_data.get());
        }
        local_K = turbo_f16_staging_tensor(K, k_data.get());
    }
    if (is_tmu_kv_type(V->type)) {
        v_data.alloc(ggml_nelements(V));
        if (use_rot_fast_v || V->type == GGML_TYPE_BC6H) {
            ggml_cuda_tmu_kv_unpack_rotated_f16(ctx, V, v_data.get());
        } else {
            ggml_cuda_tmu_kv_dequantize_f16(ctx, V, v_data.get());
        }
        local_V = turbo_f16_staging_tensor(V, v_data.get());
    }

    ggml_tensor local_dst = *dst;
    local_dst.src[0] = &local_Q;
    local_dst.src[1] = &local_K;
    local_dst.src[2] = &local_V;
    ggml_cuda_flash_attn_ext(ctx, &local_dst);

    if (use_rot_fast_v) {
        ggml_cuda_tmu_kv_rotate_f32(ctx, dst, static_cast<float *>(dst->data), /*inverse=*/true);
    }
}

// Pascal has no other kernel for head size 512 (the Gemma-4 global layers), in prefill or decode.
static inline bool is_pascal_hs512(const int cc, const ggml_tensor * K, const ggml_tensor * V) {
    return cc >= CC_PASCAL && cc < CC_VOLTA && K->ne[0] == 512 && V->ne[0] == 512;
}

static __global__ void k_index_to_mask(const int * __restrict__ idx, half * __restrict__ mask, const int n_idx, const int s1, const int n_kv) {
    idx  += int64_t(s1)*blockIdx.x;
    mask += int64_t(n_kv)*blockIdx.x;
    for (int j = threadIdx.x; j < n_kv; j += blockDim.x) mask[j] = __float2half(-INFINITY);
    __syncthreads();
    for (int j = threadIdx.x; j < n_idx; j += blockDim.x) {
        if (idx[j] >= 0) mask[idx[j]] = __float2half(0.0f);
    }
}

static __global__ void k_implicit_causal_to_mask(
        const int32_t * __restrict__ valid_end,
        half * __restrict__ mask,
        const int n_kv,
        const int n_rows) {
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const int ve = valid_end[row];
    half * dst_row = mask + int64_t(n_kv) * row;
    const half h_zero = __float2half(0.0f);
    const half h_inf  = __float2half(-INFINITY);
    for (int k = threadIdx.x; k < n_kv; k += blockDim.x) {
        dst_row[k] = (k < ve) ? h_zero : h_inf;
    }
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    ggml_cuda_set_device(ctx.device);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int32_t precision = KQV->op_params[3];
    const int32_t n_swa = KQV->op_params[4];

    ggml_cuda_pool_alloc<half> dense_causal_mask(ctx.pool());
    ggml_tensor dense_causal_dst, dense_causal_M;
    auto materialize_implicit_causal_if_needed = [&]() {
        if (!fattn_is_implicit_causal_mask(dst->src[3])) {
            return;
        }
        const ggml_tensor * m = dst->src[3];
        dense_causal_M = *m;
        dense_causal_M.type  = GGML_TYPE_F16;
        dense_causal_M.ne[0] = dst->src[1]->ne[1];
        dense_causal_M.nb[0] = sizeof(half);
        dense_causal_M.nb[1] = dense_causal_M.ne[0] * dense_causal_M.nb[0];
        dense_causal_M.nb[2] = dense_causal_M.ne[1] * dense_causal_M.nb[1];
        dense_causal_M.nb[3] = dense_causal_M.ne[2] * dense_causal_M.nb[2];
        dense_causal_M.data  = dense_causal_mask.alloc(ggml_nelements(&dense_causal_M));
        k_implicit_causal_to_mask<<<(int) dense_causal_M.ne[1], 256, 0, ctx.stream()>>>(
                (const int32_t *) m->data,
                (half *) dense_causal_M.data,
                (int) dense_causal_M.ne[0],
                (int) dense_causal_M.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        dense_causal_dst = *dst;
        dense_causal_dst.src[3] = &dense_causal_M;
        dst  = &dense_causal_dst;
        mask = &dense_causal_M;
    };

    if (dst->ne[0] == V->ne[0] + 1) {
        materialize_implicit_causal_if_needed();
        GGML_ASSERT(ggml_cuda_tmu_kv_fattn_is_supported(dst));
        ggml_cuda_tmu_kv_flash_attn(ctx, dst);
        return;
    }

    ggml_cuda_pool_alloc<half> idx_mask(ctx.pool());
    ggml_tensor idx_dst, Mi;
    if (dst->src[5]) {
        const bool is_turbo_kv = is_turbo_kv_type(K->type) || is_turbo_kv_type(V->type);
        const bool is_tmu_kv   = is_tmu_kv_type(K->type) || is_tmu_kv_type(V->type);
        if (is_turbo_kv && !mask && ggml_cuda_turbo_kv_fattn_is_supported(dst)) {
            ggml_cuda_turbo_kv_flash_attn(ctx, dst);
            return;
        }
        if (is_tmu_kv && !mask && ggml_cuda_tmu_kv_fattn_is_supported(dst)) {
            ggml_cuda_tmu_kv_flash_attn(ctx, dst);
            return;
        }
        if (!is_turbo_kv && !is_tmu_kv && ggml_cuda_flash_attn_ext_mma_new_sparse(ctx, dst)) {
            return;
        }
        if (!mask) {
            const ggml_tensor * kv_idx = dst->src[5];
            Mi = *kv_idx;
            Mi.type  = GGML_TYPE_F16;
            Mi.ne[0] = K->ne[1];
            Mi.nb[0] = sizeof(half);
            Mi.nb[1] = Mi.ne[0]*Mi.nb[0];
            Mi.nb[2] = Mi.ne[1]*Mi.nb[1];
            Mi.nb[3] = Mi.ne[2]*Mi.nb[2];
            Mi.data  = idx_mask.alloc(ggml_nelements(&Mi));
            k_index_to_mask<<<ggml_nrows(&Mi), 256, 0, ctx.stream()>>>((const int *)kv_idx->data, (half *)Mi.data,
                    kv_idx->ne[0], kv_idx->nb[1]/sizeof(int), Mi.ne[0]);
            CUDA_CHECK(cudaGetLastError());
            idx_dst = *dst;
            idx_dst.src[3] = &Mi;
            dst  = &idx_dst;
            mask = &Mi;
        }
        materialize_implicit_causal_if_needed();
        if (!is_turbo_kv && !is_tmu_kv && ggml_cuda_dsa_attn_ext(ctx, dst)) {
            return;
        }
    }

    ggml_tensor local_dst, Kl, Vl, Ml;
    if (n_swa > 0) {
        materialize_implicit_causal_if_needed();
        int ntokens = std::max(FATTN_KQ_STRIDE, int(Q->ne[1]));
        int nton = FATTN_KQ_STRIDE*((ntokens + n_swa + FATTN_KQ_STRIDE - 1)/FATTN_KQ_STRIDE);
        int first = K->ne[1] - nton;
        local_dst = *dst;
        local_dst.op_params[4] = 0;
        if (first > 0) {
            local_dst = *dst;
            Kl = *K; Kl.ne[1] = nton; Kl.data = (char *)K->data + K->nb[1]*first;
            Vl = *V; Vl.ne[1] = nton; Vl.data = (char *)V->data + V->nb[1]*first;
            Ml = *mask; Ml.ne[0] = nton; Ml.data = (char *)mask->data + mask->nb[0]*first;
            local_dst.src[1] = &Kl;
            local_dst.src[2] = &Vl;
            local_dst.src[3] = &Ml;
            local_dst.op_params[4] = 0;
            dst = &local_dst;
        }
        dst = &local_dst;
    }

    if (is_turbo_kv_type(dst->src[1]->type) || is_turbo_kv_type(dst->src[2]->type)) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_turbo(ctx, dst);
        return;
    }

    if (is_tmu_kv_type(dst->src[1]->type) || is_tmu_kv_type(dst->src[2]->type)) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_tmu(ctx, dst);
        return;
    }

    // Honor explicit FP32 arithmetic for batches as well as decode. Tensor-core
    // paths round queries/accumulation to half, regardless of the output type.
    if (precision == GGML_PREC_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        GGML_ASSERT(ggml_cuda_fattn_vec_f32_is_supported(ctx, dst));
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        return;
    }
    float softcap;
    memcpy(&softcap, &KQV->op_params[2], sizeof(softcap));
    // The half MMA/vector softcap specializations for width 64 are stubs.
    const bool f32_softcap = softcap != 0.f && Q->ne[0] == 64 && V->ne[0] == 64;
    if (f32_softcap && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        ggml_cuda_fattn_vec_f32_is_supported(ctx, dst)) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        return;
    }

    // On AMD the tile kernels perform poorly, use the vec kernel instead:
    if (cc >= CC_OFFSET_AMD) {
        materialize_implicit_causal_if_needed();
        if (precision == GGML_PREC_DEFAULT && fast_fp16_available(cc)) {
            ggml_cuda_flash_attn_ext_vec_f16(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        }
        return;
    }

    if (is_pascal_hs512(cc, K, V)) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_tile_new(ctx, dst);
        return;
    }

    if (!fast_fp16_available(cc)) {
        materialize_implicit_causal_if_needed();
        if (Q->ne[1] <= 8) {
            ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_tile_f32(ctx, dst);
        }
        return;
    }

    if (!fp16_mma_available(cc)) {
        materialize_implicit_causal_if_needed();
        if (is_pascal_mla_absorbed_decode(Q, K, V)) {
            ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
            return;
        }
        // With GQA the vec kernel reads every K/V row once per Q head. The tile kernel packs 4 or 8 Q heads per K/V head.
        if (cc == CC_PASCAL && Q->ne[1] == 1 && (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_Q8_0) && V->type == K->type &&
            ggml_cuda_fattn_tile_new_is_supported(ctx, dst)) {
            ggml_cuda_flash_attn_ext_tile_new(ctx, dst);
            return;
        }
        if (precision == GGML_PREC_DEFAULT) {
            if (Q->ne[1] <= 8) {
                // P100 (sm_60/CC_PASCAL): the fp16 vec kernel accumulates the online-softmax
                // denominator and the P*V product in fp16, flipping ~3-4% of decode top-1 tokens
                // vs fp32 (llama.cpp#25593). Decode is bandwidth-bound on P100 so vec_f32 is free.
                if (cc == CC_PASCAL) {
                    ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_vec_f16(ctx, dst);
                }
            } else if (Q->ne[0] == 256) {
                ggml_cuda_flash_attn_ext_tile_f32(ctx, dst);
            } else if (ctx.fabsum) {
                ggml_cuda_flash_attn_ext_tile_f16_fabsum(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_tile_f16(ctx, dst);
            }
        } else {
            if (Q->ne[1] <= 8) {
                ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_tile_f32(ctx, dst);
            }
        }
        return;
    }

    int gqa_ratio = Q->ne[2] / K->ne[2];

    static const bool disable_vec_qkv_fa = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_VEC_QKV_FA");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();

    const bool has_quant_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool qkv_vec_eligible = !disable_vec_qkv_fa && Q->ne[1] == 1 && !dst->src[5] &&
        has_quant_kv && K->ne[0] == V->ne[0] && ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    if (qkv_vec_eligible && K->ne[0] == 512 &&
            (ggml_nrows(K) < 2048 || !cp_async_available(cc))) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        return;
    }

    if (!ggml_cuda_fattn_stable_batch_enabled() &&
            new_mma_available(cc) && K->ne[0] == 128 && V->ne[0] == 128 && Q->ne[0] == 128 && Q->ne[1] == 1 &&
            (gqa_ratio == 12 || gqa_ratio == 6 || gqa_ratio == 10 || gqa_ratio == 5)) {
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }
    if (new_mma_available(cc) && K->ne[0] == 128 && V->ne[0] == 128 && Q->ne[0] == 128 &&  gqa_ratio == 5) {
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    if (!ggml_cuda_fattn_stable_batch_enabled() &&
            new_mma_available(cc) && K->ne[0] == 256 && V->ne[0] == 256 && Q->ne[0] == 256 && Q->ne[1] == 1 && (gqa_ratio == 6 || gqa_ratio == 12)) {
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    const bool gqa_opt_applies = ((Q->ne[2] / K->ne[2]) % 2 == 0) && mask; // The mma-based kernels have GQA-specific optimizations
    const bool mma_f16_native_qkv = (K->ne[0] == 128 || K->ne[0] == 256) &&
        ggml_nrows(K) >= 512 && K->type == V->type &&
        (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0) &&
        new_mma_available(cc);
    const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies &&
        !(Q->ne[1] == 1 && n_swa > 0 && K->ne[0] == V->ne[0]) &&
        (!has_quant_kv || mma_f16_native_qkv);
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && K->ne[0] == V->ne[0] && Q->ne[0] % (2*WARP_SIZE) == 0;
    if (Q->ne[1] == 1 && can_use_vector_kernel && !mma_faster_for_bs1 &&
            (!has_quant_kv || qkv_vec_eligible)) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        return;
    }

    //
    // It turns out the new MMA implementation is slower than the
    // previous MMA implementation.
    // Hence, we use it only for DeepSeek with MLA enabled, where head sizes are 576, 512,
    // so no other implementation works.
    //

    if (new_mma_available(cc) &&
            ((K->ne[0] == 576 && V->ne[0] == 512) ||
             (K->ne[0] == 320 && V->ne[0] == 256) ||
             (K->ne[0] == 512 && V->ne[0] == 512) ||
             (K->ne[0] == 192 && V->ne[0] == 128 && mma_better_than_turing(cc)))) {
        //printf("Using ggml_cuda_flash_attn_ext_mma_new\n");
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    //
    // We need this because I haven't adapted new MMA kernels to work for different
    // K and V head sizes.
    // We also need it if the new MMA is not available
    //
    if (!new_mma_available(cc) || K->ne[0] != V->ne[0]) {
        materialize_implicit_causal_if_needed();
        ggml_cuda_flash_attn_ext_wmma_f16(ctx, dst);
        return;
    }

    // As mentioned above, the new-new MMA is slower then the new MMA.
    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
    //ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
}

bool ggml_cuda_fattn_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int32_t precision = KQV->op_params[3];
    const int32_t n_swa = KQV->op_params[4];

    if (dst->ne[0] == V->ne[0] + 1) {
        return ggml_cuda_tmu_kv_fattn_is_supported(dst);
    }
    if (is_turbo_kv_type(K->type) || is_turbo_kv_type(V->type)) {
        if ((is_turbo_kv_type(K->type) && K->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS != 0) ||
            (is_turbo_kv_type(V->type) && V->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS != 0)) {
            return false;
        }
        if (ggml_cuda_turbo_kv_fattn_is_supported(dst)) {
            return true;
        }
        if (fattn_is_implicit_causal_mask(mask)) {
            ggml_tensor fake_mask = *mask;
            fake_mask.type  = GGML_TYPE_F16;
            fake_mask.ne[0] = K->ne[1];
            fake_mask.nb[0] = sizeof(half);
            fake_mask.nb[1] = fake_mask.ne[0] * fake_mask.nb[0];
            ggml_tensor local_dst = *dst;
            local_dst.src[3] = &fake_mask;
            if (ggml_cuda_turbo_kv_fattn_is_supported(&local_dst)) {
                return true;
            }
        }
        ggml_tensor local_K = turbo_f16_staging_tensor(K, nullptr);
        ggml_tensor local_V = turbo_f16_staging_tensor(V, nullptr);
        ggml_tensor local_dst = *dst;
        local_dst.src[1] = is_turbo_kv_type(K->type) ? &local_K : dst->src[1];
        local_dst.src[2] = is_turbo_kv_type(V->type) ? &local_V : dst->src[2];
        return ggml_cuda_fattn_is_supported(ctx, &local_dst);
    }
    if (is_tmu_kv_type(K->type) || is_tmu_kv_type(V->type)) {
        if ((is_tmu_kv_type(K->type) && K->ne[0] % ggml_blck_size(K->type) != 0) ||
            (is_tmu_kv_type(V->type) && V->ne[0] % ggml_blck_size(V->type) != 0)) {
            return false;
        }
        if (ggml_cuda_tmu_kv_fattn_is_supported(dst)) {
            return true;
        }
        if (fattn_is_implicit_causal_mask(mask)) {
            ggml_tensor fake_mask = *mask;
            fake_mask.type  = GGML_TYPE_F16;
            fake_mask.ne[0] = K->ne[1];
            fake_mask.nb[0] = sizeof(half);
            fake_mask.nb[1] = fake_mask.ne[0] * fake_mask.nb[0];
            ggml_tensor local_dst = *dst;
            local_dst.src[3] = &fake_mask;
            if (ggml_cuda_tmu_kv_fattn_is_supported(&local_dst)) {
                return true;
            }
        }
        ggml_tensor local_K = turbo_f16_staging_tensor(K, nullptr);
        ggml_tensor local_V = turbo_f16_staging_tensor(V, nullptr);
        ggml_tensor local_dst = *dst;
        local_dst.src[1] = is_tmu_kv_type(K->type) ? &local_K : dst->src[1];
        local_dst.src[2] = is_tmu_kv_type(V->type) ? &local_V : dst->src[2];
        return ggml_cuda_fattn_is_supported(ctx, &local_dst);
    }

    // Do not advertise half MMA as a fallback for an unsupported F32 request.
    // Architecture-private indexed attention has its own dispatch contract.
    if (precision == GGML_PREC_F32 && !dst->src[5] && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16)
        return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    float softcap;
    memcpy(&softcap, &KQV->op_params[2], sizeof(softcap));
    const bool f32_softcap = softcap != 0.f && Q->ne[0] == 64 && V->ne[0] == 64;
    if (f32_softcap && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        ggml_cuda_fattn_vec_f32_is_supported(ctx, dst)) return true;
    if (cc >= CC_OFFSET_AMD) {
        return precision == GGML_PREC_DEFAULT ? ggml_cuda_fattn_vec_f16_is_supported(ctx, dst)
                                              : ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    }

    if (is_pascal_hs512(cc, K, V)) {
        return ggml_cuda_fattn_tile_new_is_supported(ctx, dst);
    }

    if (!fast_fp16_available(cc)) {
        if (Q->ne[1] <= 8) {
            return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
        } else {
            return ggml_cuda_fattn_tile_f32_is_supported(ctx, dst);
        }
    }

    if (!fp16_mma_available(cc)) {
        if (is_pascal_mla_absorbed_decode(Q, K, V)) {
            return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
        }
        if (precision == GGML_PREC_DEFAULT) {
            if (Q->ne[1] <= 8) {
                if (cc == CC_PASCAL) {
                    return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
                }
                return ggml_cuda_fattn_vec_f16_is_supported(ctx, dst);
            } else if (Q->ne[0] == 256) {
                return ggml_cuda_fattn_tile_f32_is_supported(ctx, dst);
            } else {
                return ggml_cuda_fattn_tile_f16_is_supported(ctx, dst);
            }
        } else {
            if (Q->ne[1] <= 8) {
                return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
            } else {
                return ggml_cuda_fattn_tile_f32_is_supported(ctx, dst);
            }
        }
    }

    const bool gqa_opt_applies = ((Q->ne[2] / K->ne[2]) % 2 == 0) && mask; // The mma-based kernels have GQA-specific optimizations
    // So, not sure why in mainline they thought that for CC_ADA_LOVELACE or when KV cache is not f16 the vector kernels are faster.
    // On my GPU (RTX-4080) MMA is definitely faster for GQA, both for f16 and for quantized KV cache.
    //const bool mma_needs_data_conversion = K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16;
    //const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && cc < CC_ADA_LOVELACE && !mma_needs_data_conversion;
    const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && !(Q->ne[1] == 1 && n_swa > 0 && K->ne[0] == V->ne[0]);
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && K->ne[0] == V->ne[0] && Q->ne[0] % (2*WARP_SIZE) == 0;
    if (Q->ne[1] == 1 && can_use_vector_kernel && !mma_faster_for_bs1 && !ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
        return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    }

    if (new_mma_available(cc) &&
            (Q->ne[0] == 576 || Q->ne[0] == 320 || Q->ne[0] == 512 || (K->ne[0] == 192 && V->ne[0] == 128 && mma_better_than_turing(cc)))) {
        if (Q->ne[0] == 576 || Q->ne[0] == 512 || Q->ne[0] == 320) {
            int gqa_ratio = Q->ne[2]/K->ne[2];
            return (gqa_ratio % 4) == 0;
        }
        return true;
    }

    if (!new_mma_available(cc) || K->ne[0] != V->ne[0]) {
        return ggml_cuda_fattn_wmma_f16_is_supported(ctx, dst);
    }

    return ggml_cuda_fattn_mma_f16_is_supported(ctx, dst);
}

// Cascade Attention two-stage log2-LSE merge: combines shared-prefix attention output (O0, LSE0)
// with private-suffix attention output (O1, LSE1) in base-2 log-sum-exp form with exact stability.
static __global__ void k_flash_attn_cascade_merge_f32(
        const float * __restrict__ o0, const float * __restrict__ lse0,
        const float * __restrict__ o1, const float * __restrict__ lse1,
        float * __restrict__ o_out, float * __restrict__ lse_out,
        int64_t n_rows, int32_t head_dim) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const float m0 = lse0[row];
    const float m1 = lse1[row];
    const float m  = fmaxf(m0, m1);
    const float e0 = isfinite(m0) ? exp2f(m0 - m) : 0.0f;
    const float e1 = isfinite(m1) ? exp2f(m1 - m) : 0.0f;
    const float denom = e0 + e1;
    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const float w0 = e0 * inv_d;
    const float w1 = e1 * inv_d;

    if (threadIdx.x == 0 && lse_out != nullptr) {
        lse_out[row] = denom > 0.0f ? (m + log2f(denom)) : -INFINITY;
    }

    const int64_t base = row * head_dim;
    for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_out[base + d] = fmaf(w0, o0[base + d], w1 * o1[base + d]);
    }
}

void ggml_cuda_flash_attn_cascade_merge_f32(
        const float * o0, const float * lse0,
        const float * o1, const float * lse1,
        float * o_out, float * lse_out,
        int64_t n_rows, int32_t head_dim,
        cudaStream_t stream) {
    if (n_rows <= 0 || head_dim <= 0) return;
    const int threads = std::min(256, std::max(32, head_dim));
    k_flash_attn_cascade_merge_f32<<<(unsigned int) n_rows, threads, 0, stream>>>(
            o0, lse0, o1, lse1, o_out, lse_out, n_rows, head_dim);
}
