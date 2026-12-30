//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#pragma once
#include "mmvq.cuh"
#include "iqk_mmvq.cuh"
#include "vecdotq.cuh"
#include "mmvq-args.h"
#include "tq.cuh"

static constexpr __host__ __device__ int mmvq_rows_per_cuda_block(const ggml_type type, const int ncols_y, const int arch) {
    const bool two_rows_n1 = ((arch <= CC_PASCAL || arch == CC_TURING) && type != GGML_TYPE_Q3_K) || type == GGML_TYPE_Q6_K;
    return ncols_y == 1 ? (two_rows_n1 ? 2 : 1) : 2;
}

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0   : return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0   : return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1   : return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0   : return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1   : return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q6_0   : return vec_dot_q6_0_q8_1;
        case GGML_TYPE_Q8_0   : return vec_dot_q8_0_q8_1;
        case GGML_TYPE_TQ2_0  : return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q2_K   : return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K   : return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K   : return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K   : return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K   : return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS : return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S  : return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S  : return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M  : return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL : return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_MXFP4  : return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_IQ4_XS : return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S  : return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_TQ2_T  : return vec_dot_tq_q8_1<GGML_TYPE_TQ2_T>;
        case GGML_TYPE_TQK6   : return vec_dot_tq_q8_1<GGML_TYPE_TQK6>;
        case GGML_TYPE_TQK7   : return vec_dot_tq_q8_1<GGML_TYPE_TQK7>;
        case GGML_TYPE_TQP5   : return vec_dot_tq_q8_1<GGML_TYPE_TQP5>;
        case GGML_TYPE_TQP6   : return vec_dot_tq_q8_1<GGML_TYPE_TQP6>;
        case GGML_TYPE_TQP7   : return vec_dot_tq_q8_1<GGML_TYPE_TQP7>;
        default               : return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0    : return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0    : return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1    : return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0    : return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1    : return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q6_0    : return VDR_Q6_0_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0    : return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0   : return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K    : return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K    : return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K    : return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K    : return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K    : return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS : return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS  : return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S   : return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS : return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S   : return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL  : return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4   : return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS  : return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_T   : return VDR_TQ_Q8_1_MMVQ;
        case GGML_TYPE_TQK6    : return VDR_TQ_Q8_1_MMVQ;
        case GGML_TYPE_TQK7    : return VDR_TQ_Q8_1_MMVQ;
        case GGML_TYPE_TQP5    : return VDR_TQ_Q8_1_MMVQ;
        case GGML_TYPE_TQP6    : return VDR_TQ_Q8_1_MMVQ;
        case GGML_TYPE_TQP7    : return VDR_TQ_Q8_1_MMVQ;
        default                : return 1;
    }
}

// Fast carry-free sign negation in registers for IQ2/IQ3 grid bytes (all grid magnitudes are strictly
// in [1..62], so for every byte v >= 1, (v ^ 0xFF) + 1 = 256 - v <= 255 never carries into the next byte).
// Replaces the 4-instruction __vsub4 expansion with a single IADD3 without adding LDS pressure.
static __device__ __forceinline__ int mmvq_apply_iq_signs_reg(
    const uint32_t grid_word, const uint32_t nibble) {
    const uint32_t bits = ((nibble & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t mask = bits * 0xFFu;
    return (int)((grid_word ^ mask) + bits);
}

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1_smem(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs,
    const uint32_t * __restrict__ s_grid) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = s_grid[q3[l0 + 0]];
        const uint32_t g1 = s_grid[q3[l0 + 1]];
        const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*l0/2)) & 0x7Fu);
        const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
        const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    const float scaled_sum = (2*ls + 1) * 0.25f * sumi;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * scaled_sum;
}

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1_smem(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs,
    const uint32_t * __restrict__ s_grid) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq3->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t g1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const uint32_t sp = signs_packed_8[l0/2];
        const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
        const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

template <bool use_smem>
static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs,
    const uint2 * __restrict__ s_grid2) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const int idx = aux8[k0/2];
        uint2 gp;
        if constexpr (use_smem) {
            gp = s_grid2[idx];
        } else {
            gp = ((const uint2 *) iq2xxs_grid)[idx];
        }
        const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*k0/2)) & 0x7Fu);
        const int grid0 = mmvq_apply_iq_signs_reg(gp.x, sp);
        const int grid1 = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

template <bool use_smem>
static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs,
    const uint2 * __restrict__ s_grid2) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int idx = q2[l0/2] & 0x000001FF;
        uint2 gp;
        if constexpr (use_smem) {
            gp = s_grid2[idx];
        } else {
            gp = ((const uint2 *) iq2xs_grid)[idx];
        }
        const uint32_t sp = ggml_cuda_ksigns_packed(q2[l0/2] >> 9);
        const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
        const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }

    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

template <bool use_smem>
static __device__ __forceinline__ float vec_dot_iq2_s_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs,
    const uint2 * __restrict__ s_grid2) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq2->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int idx = qs[l0/2] | ((qh << (8 - l0)) & 0x300);
        uint2 gp;
        if constexpr (use_smem) {
            gp = s_grid2[idx];
        } else {
            gp = ((const uint2 *) iq2s_grid)[idx];
        }
        const uint32_t sp = signs_packed_8[l0/2];
        const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
        const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }

    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

// Single-unpack multi-column accumulation for hot dense K-quant / IQ4_XS / Q8_0 MMVQ when ncols_y > 1:
// Loads and dequantizes all rows_per_cuda_block weight rows ONCE into registers (preserving cross-row DRAM MLP),
// then streams each y column j = 0..ncols_y-1 ONCE across all rows, cutting weight unpacking ALU by ncols_y
// and y-vector loads by rows_per_cuda_block.
template <ggml_type type, int ncols_y, int rows_per_cuda_block, int nwarps>
static __device__ __forceinline__ void k_mmvq_accum_ncols(
    const void * __restrict__ vx, const block_q8_1 * __restrict__ y,
    const int row0, const int nrows_x, const int blocks_per_row_x, const int blocks_per_col_y,
    const int kbx, const int kby, const int kqs,
    float (&tmp)[ncols_y][rows_per_cuda_block],
    const uint32_t * __restrict__ s_grid = nullptr,
    const uint2 * __restrict__ s_grid2 = nullptr) {

    if constexpr (type == GGML_TYPE_Q6_K && ncols_y > 1) {
        const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/4);
        const int scale_offset = (QI6_K/4) * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift     = 2 * ((kqs % (QI6_K/2)) / (QI6_K/4));
        const int qh_idx       = (QI6_K/4) * (kqs / (QI6_K/2)) + kqs % (QI6_K/4);
        const int q8_iqs       = kqs % QI8_1;

        int   vi0[rows_per_cuda_block], vi1[rows_per_cuda_block];
        float dsc0[rows_per_cuda_block], dsc1[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_q6_K * bq6_K = (const block_q6_K *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            const int vl = get_int_b2(bq6_K->ql, kqs);
            const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;
            const float d = __half2float(bq6_K->d);
            dsc0[i] = d * float(bq6_K->scales[scale_offset + 0]);
            dsc1[i] = d * float(bq6_K->scales[scale_offset + 4]);
            vi0[i]  = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
            vi1[i]  = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + bq8_offset];
            const int u0 = get_int_b4(yj[0].qs, q8_iqs);
            const int u1 = get_int_b4(yj[2].qs, q8_iqs);
            const float d8_0 = __low2float(yj[0].ds);
            const float d8_1 = __low2float(yj[2].ds);
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += dsc0[i] * (d8_0 * ggml_cuda_dp4a(vi0[i], u0, 0))
                           + dsc1[i] * (d8_1 * ggml_cuda_dp4a(vi1[i], u1, 0));
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q5_K && ncols_y > 1) {
        const int bq8_offset = QR5_K * ((kqs/2) / (QI8_1/2));
        const int q_sub = (kqs/2) % 4;
        const int sc_j = bq8_offset / 2;

        int   v00[rows_per_cuda_block], v10[rows_per_cuda_block];
        int   v01[rows_per_cuda_block], v11[rows_per_cuda_block];
        float dsc0[rows_per_cuda_block], dsc1[rows_per_cuda_block];
        float dm0[rows_per_cuda_block],  dm1[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_q5_K * bq5_K = (const block_q5_K *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * q_sub);
            const int * qh = (const int *)(bq5_K->qh + 4 * q_sub);
            const int vl0 = ql[0], vl1 = ql[4];
            const int vh0 = qh[0] >> bq8_offset;
            const int vh1 = qh[4] >> bq8_offset;
            v00[i] = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
            v10[i] = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
            v01[i] = ((vl0 >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
            v11[i] = ((vl1 >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);

            const uint16_t * scales = (const uint16_t *) bq5_K->scales;
            uint16_t aux[2];
            if (sc_j < 2) {
                aux[0] = scales[sc_j + 0] & 0x3f3f;
                aux[1] = scales[sc_j + 2] & 0x3f3f;
            } else {
                aux[0] = ((scales[sc_j + 2] >> 0) & 0x0f0f) | ((scales[sc_j - 2] & 0xc0c0) >> 2);
                aux[1] = ((scales[sc_j + 2] >> 4) & 0x0f0f) | ((scales[sc_j - 0] & 0xc0c0) >> 2);
            }
            const uint8_t * sc = (const uint8_t *) aux;
            const uint8_t * m  = sc + 2;
            const float2 dm5f = __half22float2(bq5_K->dm);
            dsc0[i] = dm5f.x * float(sc[0]);
            dsc1[i] = dm5f.x * float(sc[1]);
            dm0[i]  = dm5f.y * float(m[0]);
            dm1[i]  = dm5f.y * float(m[1]);
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj0 = &y[j*blocks_per_col_y + kby + bq8_offset + 0];
            const block_q8_1 * yj1 = yj0 + 1;
            const int * q8_0 = (const int *) yj0->qs + q_sub;
            const int * q8_1 = (const int *) yj1->qs + q_sub;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const float d8_0 = __low2float(yj0->ds);
            const float d8_1 = __low2float(yj1->ds);
            const float d8_dot2_0 = d8_0 * float(ggml_cuda_dp4a(0x01010101, u00, ggml_cuda_dp4a(0x01010101, u10, 0)));
            const float d8_dot2_1 = d8_1 * float(ggml_cuda_dp4a(0x01010101, u01, ggml_cuda_dp4a(0x01010101, u11, 0)));
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const int dot1_0 = ggml_cuda_dp4a(v00[i], u00, ggml_cuda_dp4a(v10[i], u10, 0));
                const int dot1_1 = ggml_cuda_dp4a(v01[i], u01, ggml_cuda_dp4a(v11[i], u11, 0));
                tmp[j][i] += (d8_0 * (dsc0[i] * float(dot1_0)) - dm0[i] * d8_dot2_0)
                           + (d8_1 * (dsc1[i] * float(dot1_1)) - dm1[i] * d8_dot2_1);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q4_K && ncols_y > 1) {
        const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
        const int q_sub = (kqs/2) % 4;
        const int sc_j = bq8_offset / 2;

        int   v00[rows_per_cuda_block], v10[rows_per_cuda_block];
        int   v01[rows_per_cuda_block], v11[rows_per_cuda_block];
        float dsc0[rows_per_cuda_block], dsc1[rows_per_cuda_block];
        float dm0[rows_per_cuda_block],  dm1[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_q4_K * bq4_K = (const block_q4_K *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * q_sub);
            const int vl0 = q4[0], vl1 = q4[4];
            v00[i] = vl0 & 0x0F0F0F0F;
            v10[i] = vl1 & 0x0F0F0F0F;
            v01[i] = (vl0 >> 4) & 0x0F0F0F0F;
            v11[i] = (vl1 >> 4) & 0x0F0F0F0F;

            const uint16_t * scales = (const uint16_t *) bq4_K->scales;
            uint16_t aux[2];
            if (sc_j < 2) {
                aux[0] = scales[sc_j + 0] & 0x3f3f;
                aux[1] = scales[sc_j + 2] & 0x3f3f;
            } else {
                aux[0] = ((scales[sc_j + 2] >> 0) & 0x0f0f) | ((scales[sc_j - 2] & 0xc0c0) >> 2);
                aux[1] = ((scales[sc_j + 2] >> 4) & 0x0f0f) | ((scales[sc_j - 0] & 0xc0c0) >> 2);
            }
            const uint8_t * sc = (const uint8_t *) aux;
            const uint8_t * m  = sc + 2;
            const float2 dm4f = __half22float2(bq4_K->dm);
            dsc0[i] = dm4f.x * float(sc[0]);
            dsc1[i] = dm4f.x * float(sc[1]);
            dm0[i]  = dm4f.y * float(m[0]);
            dm1[i]  = dm4f.y * float(m[1]);
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj0 = &y[j*blocks_per_col_y + kby + bq8_offset + 0];
            const block_q8_1 * yj1 = yj0 + 1;
            const int * q8_0 = (const int *) yj0->qs + q_sub;
            const int * q8_1 = (const int *) yj1->qs + q_sub;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const float d8_0 = __low2float(yj0->ds);
            const float d8_1 = __low2float(yj1->ds);
            const float d8_dot2_0 = d8_0 * float(ggml_cuda_dp4a(0x01010101, u00, ggml_cuda_dp4a(0x01010101, u10, 0)));
            const float d8_dot2_1 = d8_1 * float(ggml_cuda_dp4a(0x01010101, u01, ggml_cuda_dp4a(0x01010101, u11, 0)));
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const int dot1_0 = ggml_cuda_dp4a(v10[i], u10, ggml_cuda_dp4a(v00[i], u00, 0));
                const int dot1_1 = ggml_cuda_dp4a(v11[i], u11, ggml_cuda_dp4a(v01[i], u01, 0));
                tmp[j][i] += (d8_0 * (dsc0[i] * float(dot1_0)) - dm0[i] * d8_dot2_0)
                           + (d8_1 * (dsc1[i] * float(dot1_1)) - dm1[i] * d8_dot2_1);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ4_XS && ncols_y > 1) {
        const block_iq4_xs * bq4[rows_per_cuda_block];
        float d_row[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            bq4[i] = (const block_iq4_xs *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            const int ls = ((bq4[i]->scales_l[kqs/8] >> (kqs & 0x04)) & 0x0F) | (((bq4[i]->scales_h >> (kqs/2)) & 0x03) << 4);
            d_row[i] = __half2float(bq4[i]->d) * float(ls - 32);
        }
        int sumi[ncols_y][rows_per_cuda_block] = {0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int2 v[rows_per_cuda_block];
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                v[i] = get_int_from_table_16(get_int_b4(bq4[i]->qs, kqs + k));
            }
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + kqs/4];
                const int u0 = get_int_b4(yj->qs, k + 0);
                const int u1 = get_int_b4(yj->qs, k + 4);
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    sumi[j][i] = ggml_cuda_dp4a(v[i].x, u0, sumi[j][i]);
                    sumi[j][i] = ggml_cuda_dp4a(v[i].y, u1, sumi[j][i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const float d8 = __low2float(y[j*blocks_per_col_y + kby + kqs/4].ds);
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += (d_row[i] * d8) * float(sumi[j][i]);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q8_0 && ncols_y > 1 && nwarps == 1) {
        int   v0[rows_per_cuda_block], v1[rows_per_cuda_block];
        float dx[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_q8_0 * bq8 = (const block_q8_0 *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            v0[i] = get_int_b2(bq8->qs, kqs + 0);
            v1[i] = get_int_b2(bq8->qs, kqs + 1);
            dx[i] = __half2float(bq8->d);
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = &y[j*blocks_per_col_y + kby];
            const int u0 = get_int_b4(yj->qs, kqs + 0);
            const int u1 = get_int_b4(yj->qs, kqs + 1);
            const float d8 = __low2float(yj->ds);
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const int sumi = ggml_cuda_dp4a(v1[i], u1, ggml_cuda_dp4a(v0[i], u0, 0));
                tmp[j][i] += (dx[i] * d8) * float(sumi);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        if constexpr (ncols_y == 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[0][i] += vec_dot_iq3_s_q8_1_smem(vx, &y[kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs, s_grid);
            }
        } else {
            const int iq_half = kqs / 2;
            const int sc_idx  = kqs / 4;
            const int sc_shift = (kqs << 1) & 0x04;
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq3_s * bq3 = (const block_iq3_s *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
                const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
                const uint8_t * qs = (const uint8_t *) &qs_packed;
                const int qh = bq3->qh[iq_half];
                const int signs_packed_32 = get_int_b2(bq3->signs, iq_half);
                const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                int sumi[ncols_y] = {0};
#pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint32_t g0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                    const uint32_t g1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                    const uint32_t sp = signs_packed_8[l0 / 2];
                    const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
                    const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + iq_half];
                        const int u0 = get_int_b4(yj->qs, l0 + 0);
                        const int u1 = get_int_b4(yj->qs, l0 + 1);
                        sumi[j] = ggml_cuda_dp4a(grid_l, u0, sumi[j]);
                        sumi[j] = ggml_cuda_dp4a(grid_h, u1, sumi[j]);
                    }
                }
                const int ls = 1 + 2*((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
                const float d_bx = __half2float(bq3->d);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby + iq_half].ds);
                    tmp[j][i] += d * (sumi[j] * ls);
                }
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        if constexpr (ncols_y == 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[0][i] += vec_dot_iq3_xxs_q8_1_smem(vx, &y[kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs, s_grid);
            }
        } else {
            const int iq_half = kqs / 2;
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
                const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
                const uint8_t * q3 = (const uint8_t *) &q3_packed;
                const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iq_half);
                int sumi[ncols_y] = {0};
#pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint32_t g0 = s_grid[q3[l0 + 0]];
                    const uint32_t g1 = s_grid[q3[l0 + 1]];
                    const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*l0/2)) & 0x7Fu);
                    const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
                    const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + iq_half];
                        const int u0 = get_int_b4(yj->qs, l0 + 0);
                        const int u1 = get_int_b4(yj->qs, l0 + 1);
                        sumi[j] = ggml_cuda_dp4a(grid_l, u0, sumi[j]);
                        sumi[j] = ggml_cuda_dp4a(grid_h, u1, sumi[j]);
                    }
                }
                const int ls = aux32 >> 28;
                const float ls_scale = (2*ls + 1) * 0.25f;
                const float d_bx = __half2float(bq3->d);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby + iq_half].ds);
                    tmp[j][i] += d * (ls_scale * sumi[j]);
                }
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        if constexpr (ncols_y == 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[0][i] += vec_dot_iq2_xxs_q8_1_grid<true>(vx, &y[kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs, s_grid2);
            }
        } else {
            const int iq_half = kqs / 2;
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
                const int q2 = get_int_b2(bq2->qs, kqs);
                const uint8_t * aux8 = (const uint8_t *) &q2;
                const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
                int sumi[ncols_y] = {0};
#pragma unroll
                for (int k0 = 0; k0 < 8; k0 += 2) {
                    const uint2 gp = s_grid2[aux8[k0/2]];
                    const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*k0/2)) & 0x7Fu);
                    const int grid0 = mmvq_apply_iq_signs_reg(gp.x, sp);
                    const int grid1 = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + iq_half];
                        const int u0 = get_int_b4(yj->qs, k0 + 0);
                        const int u1 = get_int_b4(yj->qs, k0 + 1);
                        sumi[j] = ggml_cuda_dp4a(grid0, u0, sumi[j]);
                        sumi[j] = ggml_cuda_dp4a(grid1, u1, sumi[j]);
                    }
                }
                const int ls = aux32 >> 28;
                const float d_bx = __half2float(bq2->d);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const int s = (ls*sumi[j] + sumi[j]/2)/4;
                    const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby + iq_half].ds);
                    tmp[j][i] += d * s;
                }
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        if constexpr (ncols_y == 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[0][i] += vec_dot_iq2_xs_q8_1_grid<false>(vx, &y[kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs, nullptr);
            }
        } else {
            const int iq_half = kqs / 2;
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq2_xs * bq2 = (const block_iq2_xs *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
                const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
                const uint16_t * q2 = (const uint16_t *) &q2_packed;
                const int ls0 = bq2->scales[iq_half] & 0x0F;
                const int ls1 = bq2->scales[iq_half] >> 4;
                int sumi0[ncols_y] = {0};
                int sumi1[ncols_y] = {0};
#pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint2 gp = ((const uint2 *) iq2xs_grid)[q2[l0/2] & 0x000001FF];
                    const uint32_t sp = ggml_cuda_ksigns_packed(q2[l0/2] >> 9);
                    const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
                    const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + iq_half];
                        const int u0 = get_int_b4(yj->qs, l0 + 0);
                        const int u1 = get_int_b4(yj->qs, l0 + 1);
                        if (l0 < 4) {
                            sumi0[j] = ggml_cuda_dp4a(grid_l, u0, sumi0[j]);
                            sumi0[j] = ggml_cuda_dp4a(grid_h, u1, sumi0[j]);
                        } else {
                            sumi1[j] = ggml_cuda_dp4a(grid_l, u0, sumi1[j]);
                            sumi1[j] = ggml_cuda_dp4a(grid_h, u1, sumi1[j]);
                        }
                    }
                }
                const float d_bx = __half2float(bq2->d);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const int s = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
                    const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby + iq_half].ds);
                    tmp[j][i] += d * s;
                }
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        if constexpr (ncols_y == 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[0][i] += vec_dot_iq2_s_q8_1_grid<false>(vx, &y[kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs, nullptr);
            }
        } else {
            const int iq_half = kqs / 2;
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq2_s * bq2 = (const block_iq2_s *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
                const int qs_packed = get_int_b2(bq2->qs, iq_half);
                const uint8_t * qs = (const uint8_t *) &qs_packed;
                const int qh = bq2->qh[iq_half];
                const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iq_half);
                const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
                const int ls0 = bq2->scales[iq_half] & 0x0F;
                const int ls1 = bq2->scales[iq_half] >> 4;
                int sumi0[ncols_y] = {0};
                int sumi1[ncols_y] = {0};
#pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint2 gp = ((const uint2 *) iq2s_grid)[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
                    const uint32_t sp = signs_packed_8[l0/2];
                    const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
                    const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const block_q8_1 * yj = &y[j*blocks_per_col_y + kby + iq_half];
                        const int u0 = get_int_b4(yj->qs, l0 + 0);
                        const int u1 = get_int_b4(yj->qs, l0 + 1);
                        if (l0 < 4) {
                            sumi0[j] = ggml_cuda_dp4a(grid_l, u0, sumi0[j]);
                            sumi0[j] = ggml_cuda_dp4a(grid_h, u1, sumi0[j]);
                        } else {
                            sumi1[j] = ggml_cuda_dp4a(grid_l, u0, sumi1[j]);
                            sumi1[j] = ggml_cuda_dp4a(grid_h, u1, sumi1[j]);
                        }
                    }
                }
                const float d_bx = __half2float(bq2->d);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const int s = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
                    const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby + iq_half].ds);
                    tmp[j][i] += d * s;
                }
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ4_NL && ncols_y > 1) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_iq4_nl * bq4 = (const block_iq4_nl *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            int sumi[ncols_y] = {0};
#pragma unroll
            for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
                const int2 v = get_int_from_table_16(get_int_b2(bq4->qs, kqs + l));
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const int * q8 = (const int *) y[j*blocks_per_col_y + kby].qs + kqs;
                    sumi[j] = ggml_cuda_dp4a(v.x, q8[l + 0], sumi[j]);
                    sumi[j] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[j]);
                }
            }
            const float d_bx = __half2float(bq4->d);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby].ds);
                tmp[j][i] += d * sumi[j];
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_MXFP4 && ncols_y > 1) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const block_mxfp4 * bq4 = (const block_mxfp4 *) vx + min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx;
            int sumi[ncols_y] = {0};
#pragma unroll
            for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
                const int2 v = get_int_from_table_16(get_int_b1(bq4->qs, kqs + l), kvalues_mxfp4);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const int * q8 = (const int *) y[j*blocks_per_col_y + kby].qs + kqs;
                    sumi[j] = ggml_cuda_dp4a(v.x, q8[l + 0], sumi[j]);
                    sumi[j] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[j]);
                }
            }
            union { float f; uint32_t u; } helper;
            helper.u = bq4->e ? uint32_t(bq4->e) << 23u : 0x00400000;
            const float d_bx = 0.5f * helper.f;
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const float d = d_bx * __low2float(y[j*blocks_per_col_y + kby].ds);
                tmp[j][i] += d * sumi[j];
            }
        }
        return;
    } else {
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(vx, &y[j*blocks_per_col_y + kby], min(row0 + i, nrows_x - 1)*blocks_per_row_x + kbx, kqs);
            }
        }
    }
}

template <ggml_type type, int ncols_y, int nwarps>
static __device__ void k_mul_mat_vec_q(
    const void * __restrict__ vx, const void * __restrict__ vy,
    const float * bias, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);

    //int64_t rows_per_cuda_block = ggml_cuda_info().devices[id].cc < CC_RDNA2 ?
    //    ncols_y < 4 ? 1 : 2 : 1;

#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && (defined(RDNA2) || defined(RDNA3))
    constexpr int rows_per_cuda_block = 1;
#elif defined(__CUDA_ARCH__) && !defined(GGML_USE_MUSA)
    constexpr int rows_per_cuda_block = mmvq_rows_per_cuda_block(type, ncols_y, __CUDA_ARCH__);
#else
    constexpr int rows_per_cuda_block = ncols_y < 4 ? 1 : 2;
#endif // defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && !defined(RDNA2) && !defined(RDNA3)

    constexpr bool use_smem_u32 = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr bool use_smem_u64 = (type == GGML_TYPE_IQ2_XXS);
    constexpr int smem_u32_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    constexpr int smem_u64_n = type == GGML_TYPE_IQ2_XXS ? 256 : 1;
    __shared__ uint32_t s_grid[smem_u32_n];
    __shared__ uint2    s_grid2[smem_u64_n];
    if constexpr (use_smem_u32 || use_smem_u64) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        if constexpr (use_smem_u32) {
            const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
            for (int idx = flat_tid; idx < smem_u32_n; idx += flat_nth) {
                s_grid[idx] = g_src[idx];
            }
        } else if constexpr (use_smem_u64) {
            const uint2 * g_src = (const uint2 *) iq2xxs_grid;
            for (int idx = flat_tid; idx < smem_u64_n; idx += flat_nth) {
                s_grid2[idx] = g_src[idx];
            }
        }
        __syncthreads();
    }

    const     int tid = nwarps == 1 ? threadIdx.x : WARP_SIZE*threadIdx.y + threadIdx.x;
    const     int row0 = nwarps == 1
        ? rows_per_cuda_block*(blockIdx.x*blockDim.y + threadIdx.y)
        : rows_per_cuda_block*blockIdx.x;
    if constexpr (nwarps == 1) {
        if (row0 >= nrows_x) {
            return;
        }
    }
    const     int blocks_per_row_x = ncols_x / qk;
    const     int blocks_per_col_y = nrows_y / QK8_1;
    constexpr int blocks_per_iter = vdr * nwarps*WARP_SIZE / qi;

// partial sum for each thread
    float tmp[ncols_y][rows_per_cuda_block] = {0.0f};

    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        k_mmvq_accum_ncols<type, ncols_y, rows_per_cuda_block, nwarps>(
            vx, y, row0, nrows_x, blocks_per_row_x, blocks_per_col_y, kbx, kby, kqs, tmp, s_grid, s_grid2);
    }

    float local_bias[rows_per_cuda_block]    = { 0.0f };
    if (bias && (nwarps == 1 || threadIdx.y == 0) && threadIdx.x < rows_per_cuda_block && row0 + threadIdx.x < nrows_dst) {
        local_bias[threadIdx.x] = bias[row0 + threadIdx.x];
    }
    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_y][rows_per_cuda_block][WARP_SIZE];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                }
            }
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[j][i] = warp_reduce_sum(tmp[j][i]);
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || row0 + threadIdx.x < nrows_dst)) {
            float val = tmp[j][0];
#pragma unroll
            for (int i = 1; i < rows_per_cuda_block; ++i) {
                if (threadIdx.x == i) {
                    val = tmp[j][i];
                }
            }
            dst[j*nrows_dst + row0 + threadIdx.x] = val + local_bias[threadIdx.x];
        }
    }
}

template <ggml_type type, int ncols_y, int nwarps>
static __device__ void k_fused_mul_mat_vec_q(
    const void * __restrict__ vup, const void * __restrict__ vgate,
    const float * __restrict__ bias_u, const float * __restrict__ bias_g,
    const void * __restrict__ vy, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst, ggml_unary_op unary_op, float limit) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    //int64_t rows_per_cuda_block = ggml_cuda_info().devices[id].cc < CC_RDNA2 ?
    //    ncols_y < 4 ? 1 : 2 : 1;

#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && (defined(RDNA2) || defined(RDNA3))
    constexpr int rows_per_cuda_block = 1;
#elif defined(__CUDA_ARCH__) && !defined(GGML_USE_MUSA)
    constexpr int rows_per_cuda_block = mmvq_rows_per_cuda_block(type, ncols_y, __CUDA_ARCH__);
#else
    constexpr int rows_per_cuda_block = ncols_y < 4 ? 1 : 2;
#endif // defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && !defined(RDNA2) && !defined(RDNA3)

    constexpr bool use_smem_u32 = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr bool use_smem_u64 = (type == GGML_TYPE_IQ2_XXS);
    constexpr int smem_u32_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    constexpr int smem_u64_n = type == GGML_TYPE_IQ2_XXS ? 256 : 1;
    __shared__ uint32_t s_grid[smem_u32_n];
    __shared__ uint2    s_grid2[smem_u64_n];
    if constexpr (use_smem_u32 || use_smem_u64) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        if constexpr (use_smem_u32) {
            const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
            for (int idx = flat_tid; idx < smem_u32_n; idx += flat_nth) {
                s_grid[idx] = g_src[idx];
            }
        } else if constexpr (use_smem_u64) {
            const uint2 * g_src = (const uint2 *) iq2xxs_grid;
            for (int idx = flat_tid; idx < smem_u64_n; idx += flat_nth) {
                s_grid2[idx] = g_src[idx];
            }
        }
        __syncthreads();
    }

    const     int tid = nwarps == 1 ? threadIdx.x : WARP_SIZE*threadIdx.y + threadIdx.x;
    const     int row0 = nwarps == 1
        ? rows_per_cuda_block*(blockIdx.x*blockDim.y + threadIdx.y)
        : rows_per_cuda_block*blockIdx.x;
    if constexpr (nwarps == 1) {
        if (row0 >= nrows_x) {
            return;
        }
    }
    const     int blocks_per_row_x = ncols_x / qk;
    const     int blocks_per_col_y = nrows_y / QK8_1;
    constexpr int blocks_per_iter = vdr * nwarps*WARP_SIZE / qi;

// partial sum for each thread
    float tmp_u[ncols_y][rows_per_cuda_block] = {0.0f};
    float tmp_g[ncols_y][rows_per_cuda_block] = {0.0f};
    float local_bias_u = 0.0f;
    float local_bias_g = 0.0f;
    if (bias_u && (nwarps == 1 || threadIdx.y == 0) && threadIdx.x < rows_per_cuda_block && row0 + threadIdx.x < nrows_dst) {
        local_bias_u = bias_u[row0 + threadIdx.x];
    }
    if (bias_g && (nwarps == 1 || threadIdx.y == 0) && threadIdx.x < rows_per_cuda_block && row0 + threadIdx.x < nrows_dst) {
        local_bias_g = bias_g[row0 + threadIdx.x];
    }

    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        k_mmvq_accum_ncols<type, ncols_y, rows_per_cuda_block, nwarps>(
            vup,   y, row0, nrows_x, blocks_per_row_x, blocks_per_col_y, kbx, kby, kqs, tmp_u, s_grid, s_grid2);
        k_mmvq_accum_ncols<type, ncols_y, rows_per_cuda_block, nwarps>(
            vgate, y, row0, nrows_x, blocks_per_row_x, blocks_per_col_y, kbx, kby, kqs, tmp_g, s_grid, s_grid2);
    }

    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared_u[nwarps-1 > 0 ? nwarps-1 : 1][ncols_y][rows_per_cuda_block][WARP_SIZE];
        __shared__ float tmp_shared_g[nwarps-1 > 0 ? nwarps-1 : 1][ncols_y][rows_per_cuda_block][WARP_SIZE];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared_u[threadIdx.y-1][j][i][threadIdx.x] = tmp_u[j][i];
                    tmp_shared_g[threadIdx.y-1][j][i][threadIdx.x] = tmp_g[j][i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp_u[j][i] += tmp_shared_u[l][j][i][threadIdx.x];
                    tmp_g[j][i] += tmp_shared_g[l][j][i][threadIdx.x];
                }
            }
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp_u[j][i] = warp_reduce_sum(tmp_u[j][i]);
            tmp_g[j][i] = warp_reduce_sum(tmp_g[j][i]);
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || row0 + threadIdx.x < nrows_dst)) {
            // a select instead of tmp_u[j][threadIdx.x], which would put tmp_u/tmp_g in local memory
            float u = tmp_u[j][0];
            float g = tmp_g[j][0];
#pragma unroll
            for (int i = 1; i < rows_per_cuda_block; ++i) {
                if (threadIdx.x == i) {
                    u = tmp_u[j][i];
                    g = tmp_g[j][i];
                }
            }
            float r;
            if (unary_op == GGML_UNARY_OP_SWIGLU_OAI && !bias_u) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                g = fminf(g, limit);
                u = fmaxf(fminf(u, limit), -limit);
                r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
            } else {
            switch (unary_op) {
                case GGML_UNARY_OP_SILU:
                    {
                        g = g/(1 + expf(-g));
                        g = min(g, limit);
                        r = max(-limit, min(limit, u))*g;
                    }break;
                case GGML_UNARY_OP_RELU: r = fmaxf(g, 0.0f) * u; break;
                case GGML_UNARY_OP_GELU: {
                    constexpr float GELU_COEF_A    = 0.044715f;
                    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                    r = 0.5f*g*u*(1.0f + tanhf(SQRT_2_OVER_PI*g*(1.0f + GELU_COEF_A*g*g)));
                } break;
                // we assume that the supported ops have been checked by the caller
                default: {
                  constexpr float alpha = 1.702f;
                  constexpr float limit = 7.0f;
                  g += local_bias_g;
                  u += local_bias_u;
                  g = fminf(g, limit);
                  u = fmaxf(fminf(u, limit), -limit);
                  r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
                } break;
            }
            }
            dst[j*nrows_dst + row0 + threadIdx.x] = r;
        }
    }
}

// Target SM occupancy blocks/SM for dense MMVQ kernels (sm_75/sm_86 have 65,536 regs/SM).
// Only enable caps verified via per-GPU nsys profiling to win with zero local spills:
// - Q6_K nwarps=4 (<=64 regs), Q8_0 nwarps=1 (<=64 regs), Q4_K nwarps=2 (<=64 regs), IQ4_XS nwarps=2 (<=80 regs).
static constexpr int mmvq_min_blocks(ggml_type type, int ncols_y, int nwarps) {
    if (ncols_y < 2 || ncols_y > 4) {
        return 1;
    }
    if (type == GGML_TYPE_Q6_K && nwarps == 4) {
        return 8; // 128 th/blk -> <=64 regs (32 vs 24 warps/SM)
    }
    if (type == GGML_TYPE_Q8_0 && nwarps == 1) {
        return 8; // 128 th/blk -> <=64 regs (32 vs 24 warps/SM)
    }
    if (type == GGML_TYPE_Q4_K && nwarps == 2) {
        return 16; // 64 th/blk -> <=64 regs (32 vs 24 warps/SM)
    }
    if (type == GGML_TYPE_IQ4_XS && nwarps == 2) {
        return 12; // 64 th/blk -> <=80 regs (24 vs 20 warps/SM)
    }
    return 1;
}

template <ggml_type type, int ncols_y, int nwarps>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__((nwarps == 1 ? 4 : nwarps)*WARP_SIZE, mmvq_min_blocks(type, ncols_y, nwarps))
#endif // !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
static __global__ void mul_mat_vec_q(
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
    const char * __restrict__ ids_data, const void * __restrict__ bias,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0, const int64_t bias_nb1) {

#if __CUDA_ARCH__ != CC_PASCAL
    // more than MMVQ_MAX_BATCH_SIZE columns is only used on sm_60, see ggml_cuda_mmvq_max_batch_size()
    if constexpr (ncols_y > MMVQ_MAX_BATCH_SIZE) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ != CC_PASCAL

    int i2 = blockIdx.y;
    char * cdst = (char *)dst + i2*nb2;
    int i02 = ids_data ? *(const int *)(ids_data + i2*ids_nb0) : i2;
    if (i02 < 0) {
        return;
    }
    const char * cx = (const char *)vx + i02*nb02;
    const char * cy = (const char *)vy + i2*nb12;
    const float * b = (const float *)(bias ? ids_data ? (const char *)bias + i02*bias_nb1 : bias : nullptr);
    k_mul_mat_vec_q<type, ncols_y, nwarps>(cx, cy, b, (float *)cdst, ncols_x, nrows_x, nrows_y, nrows_dst);
}

template <ggml_type type, int ncols_y, int nwarps>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__((nwarps == 1 ? 4 : nwarps)*WARP_SIZE, 1)
#endif // !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
static __global__ void fused_mul_mat_vec_q(
    const void * __restrict__ vup, const void * __restrict__ vgate,
    const void * __restrict__ vy, float * __restrict__ dst, const char * __restrict__ ids_data,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0, ggml_unary_op unary_op, float limit) {

    int i2 = blockIdx.y;
    char * cdst = (char *)dst + i2*nb2;
    int i02 = ids_data ? *(const int *)(ids_data + i2*ids_nb0) : i2;
    if (i02 < 0) {
        return;
    }
    const char * cx_u = (const char *)vup   + i02*nb02;
    const char * cx_g = (const char *)vgate + i02*nb02;
    const float * cx_u_b = bias_u ? (const float *)((const char *)bias_u + i02*bias_nb1) : nullptr;
    const float * cx_g_b = bias_g ? (const float *)((const char *)bias_g + i02*bias_nb1) : nullptr;
    const char * cy = (const char *)vy + i2*nb12;
    k_fused_mul_mat_vec_q<type, ncols_y, nwarps>(cx_u, cx_g, cx_u_b, cx_g_b, cy, (float *)cdst, ncols_x, nrows_x, nrows_y, nrows_dst,
            unary_op, limit);
}

// Targeted P0 sm_86 ptxas occupancy win: IQ4_XS ncols_y==1, nwarps in {2, 4} drops 71 -> 64 regs (+14.3% occ).
template <ggml_type type, int ncols_y, int nwarps>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__((nwarps == 1 ? 4 : nwarps)*WARP_SIZE, 1)
#endif
static __global__ void fused_mul_mat_vec_q_cutlass(
    const void * __restrict__ vup, const void * __restrict__ vgate,
    const void * __restrict__ vy, float * __restrict__ dst, const char * __restrict__ ids_data,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0, ggml_unary_op unary_op, float limit) {

    int i2 = blockIdx.y;
    char * cdst = (char *)dst + i2*nb2;
    int i02 = ids_data ? *(const int *)(ids_data + i2*ids_nb0) : i2;
    if (i02 < 0) {
        return;
    }
    const char * cx_u = (const char *)vup   + i02*nb02;
    const char * cx_g = (const char *)vgate + i02*nb02;
    const float * cx_u_b = bias_u ? (const float *)((const char *)bias_u + i02*bias_nb1) : nullptr;
    const float * cx_g_b = bias_g ? (const float *)((const char *)bias_g + i02*bias_nb1) : nullptr;
    const char * cy = (const char *)vy + i2*nb12;
    k_fused_mul_mat_vec_q<type, ncols_y, nwarps>(cx_u, cx_g, cx_u_b, cx_g_b, cy, (float *)cdst, ncols_x, nrows_x, nrows_y, nrows_dst,
            unary_op, limit);
}

// Single-launch multi-token MoE MMVQ:
// Grid: (ceil(nrows_x / c_rows_per_block), n_ids, 1)
// Block: (WARP_SIZE, n_tokens_moe, 1) - each warp independently computes one token,
// eliminating inter-warp shared memory + __syncthreads() and sharing weights in L1/L2.
template <ggml_type type, int c_rows_per_block, bool packed_rows = false>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * WARP_SIZE, 1)
#endif
static __global__ void mul_mat_vec_q_moe(
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
    const char * __restrict__ ids_data, const void * __restrict__ bias,
    const int ncols_x, const int nrows_x, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
    const int64_t ids_nb0, const int64_t bias_nb1,
    const int n_tokens_moe, const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1) {

    const int token_idx = packed_rows
        ? (n_tokens_moe == 1 ? 0 : (threadIdx.y & 1))
        : (int) threadIdx.y;
    constexpr bool use_smem_grid = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr int smem_grid_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    __shared__ uint32_t s_grid[smem_grid_n];
    if constexpr (use_smem_grid) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
        for (int idx = flat_tid; idx < smem_grid_n; idx += flat_nth) {
            s_grid[idx] = g_src[idx];
        }
        __syncthreads();
    }
    if constexpr (!packed_rows) {
        if (token_idx >= n_tokens_moe) {
            return;
        }
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    const int row0 = packed_rows
        ? c_rows_per_block * (blockIdx.x * (n_tokens_moe == 1 ? blockDim.y : (blockDim.y >> 1))
                              + (n_tokens_moe == 1 ? threadIdx.y : (threadIdx.y >> 1)))
        : c_rows_per_block * blockIdx.x;
    if constexpr (packed_rows) {
        if (row0 >= nrows_x) {
            return;
        }
    }
    const int ie   = blockIdx.y;
    const int blocks_per_row_x = ncols_x / qk;

    float * cdst = (float *)((char *)dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 == -2) {
        return; // ESE 2-pass miss replay: preserve Pass-1 hit output without overwriting
    }
    if (i02 < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0 + threadIdx.x < nrows_dst)) {
            cdst[row0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    const char * cx = (const char *)vx + i02 * nb02;
    const block_q8_1 * y = (const block_q8_1 *)((const char *)vy + token_idx * nb1_tok + ie * nb12);
    const float * b = bias ? (const float *)((const char *)bias + i02 * bias_nb1) : nullptr;

    float tmp[c_rows_per_block] = {0.0f};
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const int blk_idx = min(row0 + i, nrows_x - 1) * blocks_per_row_x + kbx;
            if constexpr (type == GGML_TYPE_IQ3_XXS) {
                tmp[i] += vec_dot_iq3_xxs_q8_1_smem(cx, &y[kby], blk_idx, kqs, s_grid);
            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                tmp[i] += vec_dot_iq3_s_q8_1_smem(cx, &y[kby], blk_idx, kqs, s_grid);
            } else {
                tmp[i] += vec_dot_q_cuda(cx, &y[kby], blk_idx, kqs);
            }
        }
    }

    float local_bias = 0.0f;
    if (b && threadIdx.x < c_rows_per_block && row0 + threadIdx.x < nrows_dst) {
        local_bias = b[row0 + threadIdx.x];
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum(tmp[i]);
    }

    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0 + threadIdx.x < nrows_dst)) {
        float val = tmp[0];
#pragma unroll
        for (int i = 1; i < c_rows_per_block; ++i) {
            if (threadIdx.x == i) {
                val = tmp[i];
            }
        }
        cdst[row0 + threadIdx.x] = val + local_bias;
    }
}

// Subwarp MoE MMVQ for short-K projections (e.g., K=512 ffn_down_exps where 1 superblock uses 4 or 8 lanes):
// Splits each 32-lane warp into (32 / SUBWARP_SIZE) independent rows so all 32 lanes stay active
// and register pressure drops by computing 1 row per thread instead of looping over multiple rows.
template <ggml_type type, int SUBWARP_SIZE, bool packed_rows = false>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * WARP_SIZE, 1)
#endif
static __global__ void mul_mat_vec_q_moe_subwarp(
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
    const char * __restrict__ ids_data, const void * __restrict__ bias,
    const int ncols_x, const int nrows_x, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
    const int64_t ids_nb0, const int64_t bias_nb1,
    const int n_tokens_moe, const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1) {

    const int token_idx = packed_rows
        ? (n_tokens_moe == 1 ? 0 : (threadIdx.y & 1))
        : (int) threadIdx.y;
    // Subwarp runs short-K (K=512 = 2 superblocks): only cache small 1-2 KB IQ3 tables in smem.
    // IQ2 tables (2-8 KB) cannot be amortized over 2 superblocks; read them via L1/L2 with fast register signs.
    constexpr bool use_smem_grid = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr int smem_grid_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    __shared__ uint32_t s_grid[smem_grid_n];
    if constexpr (use_smem_grid) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
        for (int idx = flat_tid; idx < smem_grid_n; idx += flat_nth) {
            s_grid[idx] = g_src[idx];
        }
        __syncthreads();
    }
    if constexpr (!packed_rows) {
        if (token_idx >= n_tokens_moe) {
            return;
        }
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int rows_per_warp = WARP_SIZE / SUBWARP_SIZE;
    constexpr int threads_per_block_x = qi / vdr;

    const int warp_row0  = packed_rows
        ? rows_per_warp * (blockIdx.x * (n_tokens_moe == 1 ? blockDim.y : (blockDim.y >> 1))
                           + (n_tokens_moe == 1 ? threadIdx.y : (threadIdx.y >> 1)))
        : rows_per_warp * blockIdx.x;
    if constexpr (packed_rows) {
        if (warp_row0 >= nrows_x) {
            return;
        }
    }
    const int subwarp_id = threadIdx.x / SUBWARP_SIZE;
    const int sub_lane   = threadIdx.x % SUBWARP_SIZE;
    const int row        = warp_row0 + subwarp_id;
    const int ie         = blockIdx.y;
    const int blocks_per_row_x = ncols_x / qk;

    float * cdst = (float *)((char *)dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 == -2) {
        return; // ESE 2-pass miss replay: preserve Pass-1 hit output without overwriting
    }
    if (i02 < 0) {
        if (sub_lane == 0 && row < nrows_dst) {
            cdst[row] = 0.0f;
        }
        return;
    }

    const char * cx = (const char *)vx + i02 * nb02;
    const block_q8_1 * y = (const block_q8_1 *)((const char *)vy + token_idx * nb1_tok + ie * nb12);
    const float * b = bias ? (const float *)((const char *)bias + i02 * bias_nb1) : nullptr;

    const int row_clamped = min(row, nrows_x - 1);
    float tmp = 0.0f;
    // Host subwarp dispatch guarantees blocks_per_row_x * threads_per_block_x <= SUBWARP_SIZE
    // (blocks_per_row_x <= blocks_per_subwarp), so each thread performs at most one K iteration
    // (upstream ggml-org/llama.cpp#36163 single-iter small-K optimization).
    const int kbx = sub_lane / threads_per_block_x;
    if (kbx < blocks_per_row_x) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (sub_lane % threads_per_block_x);
        const int row_kbx = row_clamped * blocks_per_row_x + kbx;
        if constexpr (type == GGML_TYPE_IQ3_XXS) {
            tmp = vec_dot_iq3_xxs_q8_1_smem(cx, &y[kby], row_kbx, kqs, s_grid);
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
            tmp = vec_dot_iq3_s_q8_1_smem(cx, &y[kby], row_kbx, kqs, s_grid);
        } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
            tmp = vec_dot_iq2_xxs_q8_1_grid<false>(cx, &y[kby], row_kbx, kqs, nullptr);
        } else if constexpr (type == GGML_TYPE_IQ2_XS) {
            tmp = vec_dot_iq2_xs_q8_1_grid<false>(cx, &y[kby], row_kbx, kqs, nullptr);
        } else if constexpr (type == GGML_TYPE_IQ2_S) {
            tmp = vec_dot_iq2_s_q8_1_grid<false>(cx, &y[kby], row_kbx, kqs, nullptr);
        } else {
            tmp = vec_dot_q_cuda(cx, &y[kby], row_kbx, kqs);
        }
    }

#pragma unroll
    for (int mask = SUBWARP_SIZE / 2; mask >= 1; mask >>= 1) {
        tmp += __shfl_xor_sync(0xffffffff, tmp, mask, SUBWARP_SIZE);
    }

    if (sub_lane == 0 && row < nrows_dst) {
        cdst[row] = tmp + (b ? b[row] : 0.0f);
    }
}

template <ggml_type type, int c_rows_per_block, bool packed_rows = false>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * WARP_SIZE, 1)
#endif
static __global__ void fused_mul_mat_vec_q_moe(
    const void * __restrict__ vup, const void * __restrict__ vgate,
    const void * __restrict__ vy, float * __restrict__ dst, const char * __restrict__ ids_data,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0,
    const int n_tokens_moe, const uint64_t nb1_tok, const uint64_t nb2_tok, const uint64_t ids_nb1,
    ggml_unary_op unary_op, float limit) {

    const int token_idx = packed_rows
        ? (n_tokens_moe == 1 ? 0 : (threadIdx.y & 1))
        : (int) threadIdx.y;
    // Cache 1-2 KB IQ3/IQ2_XXS tables in shared memory on all architectures.
    // Larger 4-8 KB IQ2_XS/IQ2_S tables help Turing (sm_75, smaller L1) while Ampere+
    // (sm_86+, larger L1) is faster reading them directly through L1 without the 8 KB preload.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ <= 750
    constexpr bool use_smem_large_iq2 = (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S);
#else
    constexpr bool use_smem_large_iq2 = false;
#endif
    constexpr bool use_smem_u32 = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr bool use_smem_u64 = (type == GGML_TYPE_IQ2_XXS) || use_smem_large_iq2;
    constexpr int smem_u32_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    constexpr int smem_u64_n = type == GGML_TYPE_IQ2_XXS ? 256 : (use_smem_large_iq2 ? (type == GGML_TYPE_IQ2_XS ? 512 : 1024) : 1);
    __shared__ uint32_t s_grid[smem_u32_n];
    __shared__ uint2    s_grid2[smem_u64_n];
    if constexpr (use_smem_u32 || use_smem_u64) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        if constexpr (use_smem_u32) {
            const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
            for (int idx = flat_tid; idx < smem_u32_n; idx += flat_nth) {
                s_grid[idx] = g_src[idx];
            }
        } else if constexpr (use_smem_u64) {
            const uint2 * g_src = (const uint2 *)(type == GGML_TYPE_IQ2_XXS ? iq2xxs_grid
                                                : (type == GGML_TYPE_IQ2_XS ? iq2xs_grid : iq2s_grid));
            for (int idx = flat_tid; idx < smem_u64_n; idx += flat_nth) {
                s_grid2[idx] = g_src[idx];
            }
        }
        __syncthreads();
    }
    if constexpr (!packed_rows) {
        if (token_idx >= n_tokens_moe) {
            return;
        }
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    const int row0 = packed_rows
        ? c_rows_per_block * (blockIdx.x * (n_tokens_moe == 1 ? blockDim.y : (blockDim.y >> 1))
                              + (n_tokens_moe == 1 ? threadIdx.y : (threadIdx.y >> 1)))
        : c_rows_per_block * blockIdx.x;
    if constexpr (packed_rows) {
        if (row0 >= nrows_x) {
            return;
        }
    }
    const int ie   = blockIdx.y;
    const int blocks_per_row_x = ncols_x / qk;

    float * cdst = (float *)((char *)dst + token_idx * nb2_tok + ie * nb2);
    const int i02 = *(const int *)(ids_data + token_idx * ids_nb1 + ie * ids_nb0);
    if (i02 == -2) {
        return; // ESE 2-pass miss replay: preserve Pass-1 hit output without overwriting
    }
    if (i02 < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0 + threadIdx.x < nrows_dst)) {
            cdst[row0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    const char * cx_u = (const char *)vup   + i02 * nb02;
    const char * cx_g = (const char *)vgate + i02 * nb02;
    const block_q8_1 * y = (const block_q8_1 *)((const char *)vy + token_idx * nb1_tok + ie * nb12);
    const float * cx_u_b = bias_u ? (const float *)((const char *)bias_u + i02 * bias_nb1) : nullptr;
    const float * cx_g_b = bias_g ? (const float *)((const char *)bias_g + i02 * bias_nb1) : nullptr;

    float tmp_u[c_rows_per_block] = {0.0f};
    float tmp_g[c_rows_per_block] = {0.0f};
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const int row = min(row0 + i, nrows_x - 1) * blocks_per_row_x + kbx;
            if constexpr (type == GGML_TYPE_IQ3_XXS) {
                tmp_u[i] += vec_dot_iq3_xxs_q8_1_smem(cx_u, &y[kby], row, kqs, s_grid);
                tmp_g[i] += vec_dot_iq3_xxs_q8_1_smem(cx_g, &y[kby], row, kqs, s_grid);
            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                tmp_u[i] += vec_dot_iq3_s_q8_1_smem(cx_u, &y[kby], row, kqs, s_grid);
                tmp_g[i] += vec_dot_iq3_s_q8_1_smem(cx_g, &y[kby], row, kqs, s_grid);
            } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                tmp_u[i] += vec_dot_iq2_xxs_q8_1_grid<true>(cx_u, &y[kby], row, kqs, s_grid2);
                tmp_g[i] += vec_dot_iq2_xxs_q8_1_grid<true>(cx_g, &y[kby], row, kqs, s_grid2);
            } else if constexpr (type == GGML_TYPE_IQ2_XS) {
                tmp_u[i] += vec_dot_iq2_xs_q8_1_grid<use_smem_large_iq2>(cx_u, &y[kby], row, kqs, s_grid2);
                tmp_g[i] += vec_dot_iq2_xs_q8_1_grid<use_smem_large_iq2>(cx_g, &y[kby], row, kqs, s_grid2);
            } else if constexpr (type == GGML_TYPE_IQ2_S) {
                tmp_u[i] += vec_dot_iq2_s_q8_1_grid<use_smem_large_iq2>(cx_u, &y[kby], row, kqs, s_grid2);
                tmp_g[i] += vec_dot_iq2_s_q8_1_grid<use_smem_large_iq2>(cx_g, &y[kby], row, kqs, s_grid2);
            } else {
                tmp_u[i] += vec_dot_q_cuda(cx_u, &y[kby], row, kqs);
                tmp_g[i] += vec_dot_q_cuda(cx_g, &y[kby], row, kqs);
            }
        }
    }

    float local_bias_u = 0.0f;
    float local_bias_g = 0.0f;
    if (cx_u_b && threadIdx.x < c_rows_per_block && row0 + threadIdx.x < nrows_dst) {
        local_bias_u = cx_u_b[row0 + threadIdx.x];
    }
    if (cx_g_b && threadIdx.x < c_rows_per_block && row0 + threadIdx.x < nrows_dst) {
        local_bias_g = cx_g_b[row0 + threadIdx.x];
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp_u[i] = warp_reduce_sum(tmp_u[i]);
        tmp_g[i] = warp_reduce_sum(tmp_g[i]);
    }

    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0 + threadIdx.x < nrows_dst)) {
        float u = tmp_u[0];
        float g = tmp_g[0];
#pragma unroll
        for (int i = 1; i < c_rows_per_block; ++i) {
            if (threadIdx.x == i) {
                u = tmp_u[i];
                g = tmp_g[i];
            }
        }
        float r;
        if (unary_op == GGML_UNARY_OP_SWIGLU_OAI && !cx_u_b) {
            constexpr float alpha = 1.702f;
            constexpr float oai_limit = 7.0f;
            g = fminf(g, oai_limit);
            u = fmaxf(fminf(u, oai_limit), -oai_limit);
            r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
        } else {
            switch (unary_op) {
                case GGML_UNARY_OP_SILU: {
                    g = g / (1.0f + expf(-g));
                    g = min(g, limit);
                    r = max(-limit, min(limit, u)) * g;
                } break;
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
                    g += local_bias_g;
                    u += local_bias_u;
                    g = fminf(g, oai_limit);
                    u = fmaxf(fminf(u, oai_limit), -oai_limit);
                    r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
                } break;
            }
        }
        cdst[row0 + threadIdx.x] = r;
    }
}

// =============================================================================
// Wave-3 Expert-Grouped Multi-Col MoE MMVQ (T = 2..8):
// Loads each unique active expert's weight row ONCE into registers and dots
// against 1..4 tokens simultaneously (looping in 4-col chunks for count = 5..8),
// cutting DRAM expert weight reads from T * top_k down to U(T) (1.5x-2.0x+ fewer!).
// 100% CUDA-Graph-capture safe, zero host sync, preserves ESE -2 miss sentinel.
// =============================================================================

template <ggml_type type, int ncols_y>
static __device__ __forceinline__ void k_mmvq_accum_ptrs(
    const void * __restrict__ vx,
    const block_q8_1 * const (&y_cols)[ncols_y],
    const int row_idx, const int blocks_per_row_x,
    const int kbx, const int kby, const int kqs,
    float (&tmp)[ncols_y],
    const uint32_t * __restrict__ s_grid = nullptr,
    const uint2 * __restrict__ s_grid2 = nullptr) {

    const int blk_idx = row_idx * blocks_per_row_x + kbx;

    if constexpr (type == GGML_TYPE_IQ4_XS && ncols_y > 1) {
        const block_iq4_xs * bq4 = (const block_iq4_xs *) vx + blk_idx;
        const int ls = ((bq4->scales_l[kqs/8] >> (kqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (kqs/2)) & 0x03) << 4);
        const int ls_signed = ls - 32;
        const float d_bx = __half2float(bq4->d);
        int sumi[ncols_y] = {0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16(get_int_b4(bq4->qs, kqs + k));
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const block_q8_1 * yj = y_cols[j] + kby + kqs/4;
                const int u0 = get_int_b4(yj->qs, k + 0);
                const int u1 = get_int_b4(yj->qs, k + 4);
                sumi[j] = ggml_cuda_dp4a(v.x, u0, sumi[j]);
                sumi[j] = ggml_cuda_dp4a(v.y, u1, sumi[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const float d = d_bx * __low2float((y_cols[j] + kby + kqs/4)->ds);
            tmp[j] += d * (sumi[j] * ls_signed);
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q4_K && ncols_y > 1) {
        const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
        const int q_sub = (kqs/2) % 4;
        const int sc_j = bq8_offset / 2;
        const block_q4_K * bq4_K = (const block_q4_K *) vx + blk_idx;
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * q_sub);
        const int vl0 = q4[0], vl1 = q4[4];
        const int v00 = vl0 & 0x0F0F0F0F;
        const int v10 = vl1 & 0x0F0F0F0F;
        const int v01 = (vl0 >> 4) & 0x0F0F0F0F;
        const int v11 = (vl1 >> 4) & 0x0F0F0F0F;

        const uint16_t * scales = (const uint16_t *) bq4_K->scales;
        uint16_t aux[2];
        if (sc_j < 2) {
            aux[0] = scales[sc_j + 0] & 0x3f3f;
            aux[1] = scales[sc_j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[sc_j + 2] >> 0) & 0x0f0f) | ((scales[sc_j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[sc_j + 2] >> 4) & 0x0f0f) | ((scales[sc_j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const float2 dm4f = __half22float2(bq4_K->dm);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj0 = y_cols[j] + kby + bq8_offset + 0;
            const block_q8_1 * yj1 = yj0 + 1;
            const int * q8_0 = (const int *) yj0->qs + q_sub;
            const int * q8_1 = (const int *) yj1->qs + q_sub;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const float d8_0 = __low2float(yj0->ds);
            const float d8_1 = __low2float(yj1->ds);
            const int dot1_0 = ggml_cuda_dp4a(v10, u10, ggml_cuda_dp4a(v00, u00, 0));
            const int dot2_0 = ggml_cuda_dp4a(0x01010101, u10, ggml_cuda_dp4a(0x01010101, u00, 0));
            const int dot1_1 = ggml_cuda_dp4a(v11, u11, ggml_cuda_dp4a(v01, u01, 0));
            const int dot2_1 = ggml_cuda_dp4a(0x01010101, u11, ggml_cuda_dp4a(0x01010101, u01, 0));
            const float sumf_d = d8_0 * (dot1_0 * sc[0]) + d8_1 * (dot1_1 * sc[1]);
            const float sumf_m = d8_0 * (dot2_0 * m[0])  + d8_1 * (dot2_1 * m[1]);
            tmp[j] += dm4f.x * sumf_d - dm4f.y * sumf_m;
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q5_K && ncols_y > 1) {
        const int bq8_offset = QR5_K * ((kqs/2) / (QI8_1/2));
        const int q_sub = (kqs/2) % 4;
        const int sc_j = bq8_offset / 2;
        const block_q5_K * bq5_K = (const block_q5_K *) vx + blk_idx;
        const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * q_sub);
        const int * qh = (const int *)(bq5_K->qh + 4 * q_sub);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;
        const int v00 = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        const int v10 = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        const int v01 = ((vl0 >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
        const int v11 = ((vl1 >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);

        const uint16_t * scales = (const uint16_t *) bq5_K->scales;
        uint16_t aux[2];
        if (sc_j < 2) {
            aux[0] = scales[sc_j + 0] & 0x3f3f;
            aux[1] = scales[sc_j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[sc_j + 2] >> 0) & 0x0f0f) | ((scales[sc_j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[sc_j + 2] >> 4) & 0x0f0f) | ((scales[sc_j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const float2 dm5f = __half22float2(bq5_K->dm);
        const float dsc0 = dm5f.x * float(sc[0]);
        const float dsc1 = dm5f.x * float(sc[1]);
        const float dm0  = dm5f.y * float(m[0]);
        const float dm1  = dm5f.y * float(m[1]);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj0 = y_cols[j] + kby + bq8_offset + 0;
            const block_q8_1 * yj1 = yj0 + 1;
            const int * q8_0 = (const int *) yj0->qs + q_sub;
            const int * q8_1 = (const int *) yj1->qs + q_sub;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const float d8_0 = __low2float(yj0->ds);
            const float d8_1 = __low2float(yj1->ds);
            const float d8_dot2_0 = d8_0 * float(ggml_cuda_dp4a(0x01010101, u00, ggml_cuda_dp4a(0x01010101, u10, 0)));
            const float d8_dot2_1 = d8_1 * float(ggml_cuda_dp4a(0x01010101, u01, ggml_cuda_dp4a(0x01010101, u11, 0)));
            const int dot1_0 = ggml_cuda_dp4a(v00, u00, ggml_cuda_dp4a(v10, u10, 0));
            const int dot1_1 = ggml_cuda_dp4a(v01, u01, ggml_cuda_dp4a(v11, u11, 0));
            tmp[j] += (d8_0 * (dsc0 * float(dot1_0)) - dm0 * d8_dot2_0)
                    + (d8_1 * (dsc1 * float(dot1_1)) - dm1 * d8_dot2_1);
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q6_K && ncols_y > 1) {
        const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/4);
        const int scale_offset = (QI6_K/4) * (kqs / (QI6_K/2)) + (kqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift     = 2 * ((kqs % (QI6_K/2)) / (QI6_K/4));
        const int qh_idx       = (QI6_K/4) * (kqs / (QI6_K/2)) + kqs % (QI6_K/4);
        const int q8_iqs       = kqs % QI8_1;
        const block_q6_K * bq6_K = (const block_q6_K *) vx + blk_idx;
        const int vl = get_int_b2(bq6_K->ql, kqs);
        const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;
        const float d = __half2float(bq6_K->d);
        const float dsc0 = d * float(bq6_K->scales[scale_offset + 0]);
        const float dsc1 = d * float(bq6_K->scales[scale_offset + 4]);
        const int vi0 = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
        const int vi1 = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = y_cols[j] + kby + bq8_offset;
            const int u0 = get_int_b4(yj[0].qs, q8_iqs);
            const int u1 = get_int_b4(yj[2].qs, q8_iqs);
            const float d8_0 = __low2float(yj[0].ds);
            const float d8_1 = __low2float(yj[2].ds);
            tmp[j] += dsc0 * (d8_0 * ggml_cuda_dp4a(vi0, u0, 0))
                    + dsc1 * (d8_1 * ggml_cuda_dp4a(vi1, u1, 0));
        }
        return;
    } else if constexpr (type == GGML_TYPE_Q8_0 && ncols_y > 1) {
        const block_q8_0 * bq8 = (const block_q8_0 *) vx + blk_idx;
        const int v0 = get_int_b2(bq8->qs, kqs + 0);
        const int v1 = get_int_b2(bq8->qs, kqs + 1);
        const float dx = __half2float(bq8->d);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const block_q8_1 * yj = y_cols[j] + kby;
            const int u0 = get_int_b4(yj->qs, kqs + 0);
            const int u1 = get_int_b4(yj->qs, kqs + 1);
            const float d8 = __low2float(yj->ds);
            const int sumi = ggml_cuda_dp4a(v1, u1, ggml_cuda_dp4a(v0, u0, 0));
            tmp[j] += (dx * d8) * float(sumi);
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ4_NL && ncols_y > 1) {
        const block_iq4_nl * bq4 = (const block_iq4_nl *) vx + blk_idx;
        int sumi[ncols_y] = {0};
#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b2(bq4->qs, kqs + l));
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const int * q8 = (const int *) (y_cols[j] + kby)->qs + kqs;
                sumi[j] = ggml_cuda_dp4a(v.x, q8[l + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[j]);
            }
        }
        const float d_bx = __half2float(bq4->d);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const float d = d_bx * __low2float((y_cols[j] + kby)->ds);
            tmp[j] += d * sumi[j];
        }
        return;
    } else if constexpr (type == GGML_TYPE_MXFP4 && ncols_y > 1) {
        const block_mxfp4 * bq4 = (const block_mxfp4 *) vx + blk_idx;
        int sumi[ncols_y] = {0};
#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b1(bq4->qs, kqs + l), kvalues_mxfp4);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const int * q8 = (const int *) (y_cols[j] + kby)->qs + kqs;
                sumi[j] = ggml_cuda_dp4a(v.x, q8[l + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[j]);
            }
        }
        union { float f; uint32_t u; } helper;
        helper.u = bq4->e ? uint32_t(bq4->e) << 23u : 0x00400000;
        const float d_bx = 0.5f * helper.f;
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const float d = d_bx * __low2float((y_cols[j] + kby)->ds);
            tmp[j] += d * sumi[j];
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        if constexpr (ncols_y == 1) {
            tmp[0] += vec_dot_iq3_s_q8_1_smem(vx, y_cols[0] + kby, blk_idx, kqs, s_grid);
        } else {
            const int iq_half = kqs / 2;
            const int sc_idx  = kqs / 4;
            const int sc_shift = (kqs << 1) & 0x04;
            const block_iq3_s * bq3 = (const block_iq3_s *) vx + blk_idx;
            const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
            const uint8_t * qs = (const uint8_t *) &qs_packed;
            const int qh = bq3->qh[iq_half];
            const int signs_packed_32 = get_int_b2(bq3->signs, iq_half);
            const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
            int sumi[ncols_y] = {0};
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const uint32_t g0 = s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                const uint32_t g1 = s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                const uint32_t sp = signs_packed_8[l0 / 2];
                const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
                const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const block_q8_1 * yj = y_cols[j] + kby + iq_half;
                    const int u0 = get_int_b4(yj->qs, l0 + 0);
                    const int u1 = get_int_b4(yj->qs, l0 + 1);
                    sumi[j] = ggml_cuda_dp4a(grid_l, u0, sumi[j]);
                    sumi[j] = ggml_cuda_dp4a(grid_h, u1, sumi[j]);
                }
            }
            const int ls = 1 + 2*((bq3->scales[sc_idx] >> sc_shift) & 0x0F);
            const float d_bx = __half2float(bq3->d);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const float d = d_bx * __low2float((y_cols[j] + kby + iq_half)->ds);
                tmp[j] += d * (sumi[j] * ls);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        if constexpr (ncols_y == 1) {
            tmp[0] += vec_dot_iq3_xxs_q8_1_smem(vx, y_cols[0] + kby, blk_idx, kqs, s_grid);
        } else {
            const int iq_half = kqs / 2;
            const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vx + blk_idx;
            const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
            const uint8_t * q3 = (const uint8_t *) &q3_packed;
            const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iq_half);
            int sumi[ncols_y] = {0};
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const uint32_t g0 = s_grid[q3[l0 + 0]];
                const uint32_t g1 = s_grid[q3[l0 + 1]];
                const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*l0/2)) & 0x7Fu);
                const int grid_l = mmvq_apply_iq_signs_reg(g0, sp);
                const int grid_h = mmvq_apply_iq_signs_reg(g1, sp >> 4);
#pragma unroll
                for (int j = 0; j < ncols_y; ++j) {
                    const block_q8_1 * yj = y_cols[j] + kby + iq_half;
                    const int u0 = get_int_b4(yj->qs, l0 + 0);
                    const int u1 = get_int_b4(yj->qs, l0 + 1);
                    sumi[j] = ggml_cuda_dp4a(grid_l, u0, sumi[j]);
                    sumi[j] = ggml_cuda_dp4a(grid_h, u1, sumi[j]);
                }
            }
            const int ls = aux32 >> 28;
            const float ls_scale = (2*ls + 1) * 0.25f;
            const float d_bx = __half2float(bq3->d);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const float d = d_bx * __low2float((y_cols[j] + kby + iq_half)->ds);
                tmp[j] += d * (ls_scale * sumi[j]);
            }
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS && ncols_y > 1) {
        const int iq_half = kqs / 2;
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vx + blk_idx;
        const int q2 = get_int_b2(bq2->qs, kqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
        int sumi[ncols_y] = {0};
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 gp = s_grid2 ? s_grid2[aux8[k0/2]] : ((const uint2 *) iq2xxs_grid)[aux8[k0/2]];
            const uint32_t sp = ggml_cuda_ksigns_packed((aux32 >> (7*k0/2)) & 0x7Fu);
            const int grid0 = mmvq_apply_iq_signs_reg(gp.x, sp);
            const int grid1 = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const block_q8_1 * yj = y_cols[j] + kby + iq_half;
                const int u0 = get_int_b4(yj->qs, k0 + 0);
                const int u1 = get_int_b4(yj->qs, k0 + 1);
                sumi[j] = ggml_cuda_dp4a(grid0, u0, sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid1, u1, sumi[j]);
            }
        }
        const int ls = aux32 >> 28;
        const float d_bx = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const int s = (ls*sumi[j] + sumi[j]/2)/4;
            const float d = d_bx * __low2float((y_cols[j] + kby + iq_half)->ds);
            tmp[j] += d * s;
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_XS && ncols_y > 1) {
        const int iq_half = kqs / 2;
        const block_iq2_xs * bq2 = (const block_iq2_xs *) vx + blk_idx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
        const uint16_t * q2 = (const uint16_t *) &q2_packed;
        const int ls0 = bq2->scales[iq_half] & 0x0F;
        const int ls1 = bq2->scales[iq_half] >> 4;
        int sumi0[ncols_y] = {0};
        int sumi1[ncols_y] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = ((const uint2 *) iq2xs_grid)[q2[l0/2] & 0x000001FF];
            const uint32_t sp = ggml_cuda_ksigns_packed(q2[l0/2] >> 9);
            const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
            const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const block_q8_1 * yj = y_cols[j] + kby + iq_half;
                const int u0 = get_int_b4(yj->qs, l0 + 0);
                const int u1 = get_int_b4(yj->qs, l0 + 1);
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, u0, sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, u1, sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, u0, sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, u1, sumi1[j]);
                }
            }
        }
        const float d_bx = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const int s = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            const float d = d_bx * __low2float((y_cols[j] + kby + iq_half)->ds);
            tmp[j] += d * s;
        }
        return;
    } else if constexpr (type == GGML_TYPE_IQ2_S && ncols_y > 1) {
        const int iq_half = kqs / 2;
        const block_iq2_s * bq2 = (const block_iq2_s *) vx + blk_idx;
        const int qs_packed = get_int_b2(bq2->qs, iq_half);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq2->qh[iq_half];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iq_half);
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
        const int ls0 = bq2->scales[iq_half] & 0x0F;
        const int ls1 = bq2->scales[iq_half] >> 4;
        int sumi0[ncols_y] = {0};
        int sumi1[ncols_y] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = ((const uint2 *) iq2s_grid)[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
            const uint32_t sp = signs_packed_8[l0/2];
            const int grid_l = mmvq_apply_iq_signs_reg(gp.x, sp);
            const int grid_h = mmvq_apply_iq_signs_reg(gp.y, sp >> 4);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                const block_q8_1 * yj = y_cols[j] + kby + iq_half;
                const int u0 = get_int_b4(yj->qs, l0 + 0);
                const int u1 = get_int_b4(yj->qs, l0 + 1);
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, u0, sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, u1, sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, u0, sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, u1, sumi1[j]);
                }
            }
        }
        const float d_bx = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            const int s = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            const float d = d_bx * __low2float((y_cols[j] + kby + iq_half)->ds);
            tmp[j] += d * s;
        }
        return;
    } else {
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
            tmp[j] += vec_dot_q_cuda(vx, y_cols[j] + kby, blk_idx, kqs);
        }
    }
}

template <ggml_type type, int COLS>
static __device__ __forceinline__ void k_fused_moe_grouped_cols4(
    const char * __restrict__ cx_u, const char * __restrict__ cx_g,
    const void * __restrict__ vy, float * __restrict__ dst,
    const float local_bias_u, const float local_bias_g, const bool has_bias_u,
    const uint32_t slots_w0, const uint32_t slots_w1,
    const int row, const int nrows_dst, const int blocks_per_row_x,
    const uint64_t nb12, const uint64_t nb2, const uint64_t nb1_tok, const uint64_t nb2_tok,
    const ggml_unary_op unary_op, const float limit,
    const uint32_t * __restrict__ s_grid, const uint2 * __restrict__ s_grid2) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    const block_q8_1 * y_cols[COLS];
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const uint32_t sp = (((j < 2) ? slots_w0 : slots_w1) >> ((j & 1) * 16)) & 0xFFFFu;
        y_cols[j] = (const block_q8_1 *)((const char *)vy + (sp >> 4) * nb1_tok + (sp & 0x0Fu) * nb12);
    }

    float tmp_u[COLS] = {0.0f};
    float tmp_g[COLS] = {0.0f};
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        k_mmvq_accum_ptrs<type, COLS>(cx_u, y_cols, row, blocks_per_row_x, kbx, kby, kqs, tmp_u, s_grid, s_grid2);
        k_mmvq_accum_ptrs<type, COLS>(cx_g, y_cols, row, blocks_per_row_x, kbx, kby, kqs, tmp_g, s_grid, s_grid2);
    }

#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const float u0 = warp_reduce_sum(tmp_u[j]);
        const float g0 = warp_reduce_sum(tmp_g[j]);
        if (threadIdx.x == 0 && row < nrows_dst) {
            float u = u0;
            float g = g0;
            float r;
            if (unary_op == GGML_UNARY_OP_SWIGLU_OAI && !has_bias_u) {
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
                        g += local_bias_g;
                        u += local_bias_u;
                        g = fminf(g, oai_limit);
                        u = fmaxf(fminf(u, oai_limit), -oai_limit);
                        r = g / (1.0f + expf(-g * alpha)) * (1.0f + u);
                    } break;
                }
            }
            const uint32_t sp = (((j < 2) ? slots_w0 : slots_w1) >> ((j & 1) * 16)) & 0xFFFFu;
            float * cdst = (float *)((char *)dst + (sp >> 4) * nb2_tok + (sp & 0x0Fu) * nb2);
            cdst[row] = r;
        }
    }
}

template <ggml_type type>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(4 * WARP_SIZE, 1)
#endif
static __global__ void fused_mul_mat_vec_q_moe_grouped(
    const void * __restrict__ vup, const void * __restrict__ vgate,
    const void * __restrict__ vy, float * __restrict__ dst,
    const mmvq_moe_group * __restrict__ moe_groups, const int moe_n_groups_max,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2,
    const uint64_t nb1_tok, const uint64_t nb2_tok,
    ggml_unary_op unary_op, float limit) {

    const int n_groups = *reinterpret_cast<const int32_t *>(moe_groups + moe_n_groups_max);
    if ((int)blockIdx.y >= n_groups) {
        return;
    }

    const int row = blockIdx.x * blockDim.y + threadIdx.y;

    constexpr bool use_smem_u32 = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr bool use_smem_u64 = (type == GGML_TYPE_IQ2_XXS);
    constexpr int smem_u32_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    constexpr int smem_u64_n = type == GGML_TYPE_IQ2_XXS ? 256 : 1;
    __shared__ uint32_t s_grid[smem_u32_n];
    __shared__ uint2    s_grid2[smem_u64_n];
    if constexpr (use_smem_u32 || use_smem_u64) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        if constexpr (use_smem_u32) {
            const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
            for (int idx = flat_tid; idx < smem_u32_n; idx += flat_nth) {
                s_grid[idx] = g_src[idx];
            }
        } else if constexpr (use_smem_u64) {
            const uint2 * g_src = (const uint2 *) iq2xxs_grid;
            for (int idx = flat_tid; idx < smem_u64_n; idx += flat_nth) {
                s_grid2[idx] = g_src[idx];
            }
        }
        __syncthreads();
    }

    if (row >= nrows_x) {
        return;
    }

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row_x = ncols_x / qk;

    for (int g_idx = blockIdx.y; g_idx < n_groups; g_idx += gridDim.y) {
        const uint4 g4 = *(const uint4 *)(moe_groups + g_idx);
        const int i02       = (int)g4.x;
        const int grp_count = (int)g4.y;
        if (i02 == -3) {
            if (threadIdx.x == 0 && row < nrows_dst) {
                const uint32_t sp = g4.z & 0xFFFFu;
                float * cdst = (float *)((char *)dst + (sp >> 4) * nb2_tok + (sp & 0x0Fu) * nb2);
                cdst[row] = 0.0f;
            }
            continue;
        }
        const char * cx_u = (const char *)vup   + i02 * nb02;
        const char * cx_g = (const char *)vgate + i02 * nb02;
        const float * cx_u_b = bias_u ? (const float *)((const char *)bias_u + i02 * bias_nb1) : nullptr;
        const float * cx_g_b = bias_g ? (const float *)((const char *)bias_g + i02 * bias_nb1) : nullptr;
        const float local_bias_u = (cx_u_b && threadIdx.x == 0 && row < nrows_dst) ? cx_u_b[row] : 0.0f;
        const float local_bias_g = (cx_g_b && threadIdx.x == 0 && row < nrows_dst) ? cx_g_b[row] : 0.0f;

        // Process up to 4 uint16_t columns per group in a single pass (g4.z = slots[0..1], g4.w = slots[2..3]):
        // zero stack spills + single weight dequantization across up to 4 tokens sharing this expert!
        if (grp_count >= 4) {
            k_fused_moe_grouped_cols4<type, 4>(cx_u, cx_g, vy, dst, local_bias_u, local_bias_g, cx_u_b != nullptr,
                g4.z, g4.w, row, nrows_dst, blocks_per_row_x, nb12, nb2, nb1_tok, nb2_tok, unary_op, limit, s_grid, s_grid2);
        } else if (grp_count == 3) {
            k_fused_moe_grouped_cols4<type, 3>(cx_u, cx_g, vy, dst, local_bias_u, local_bias_g, cx_u_b != nullptr,
                g4.z, g4.w, row, nrows_dst, blocks_per_row_x, nb12, nb2, nb1_tok, nb2_tok, unary_op, limit, s_grid, s_grid2);
        } else if (grp_count == 2) {
            k_fused_moe_grouped_cols4<type, 2>(cx_u, cx_g, vy, dst, local_bias_u, local_bias_g, cx_u_b != nullptr,
                g4.z, g4.w, row, nrows_dst, blocks_per_row_x, nb12, nb2, nb1_tok, nb2_tok, unary_op, limit, s_grid, s_grid2);
        } else if (grp_count == 1) {
            k_fused_moe_grouped_cols4<type, 1>(cx_u, cx_g, vy, dst, local_bias_u, local_bias_g, cx_u_b != nullptr,
                g4.z, g4.w, row, nrows_dst, blocks_per_row_x, nb12, nb2, nb1_tok, nb2_tok, unary_op, limit, s_grid, s_grid2);
        }
    }
}

template <ggml_type type, int SUBWARP_SIZE, int ROWS_PER_LANE_GROUP, int COLS>
static __device__ __forceinline__ void k_moe_grouped_cols2(
    const char * __restrict__ cx,
    const void * __restrict__ vy, float * __restrict__ dst,
    const float (&local_bias)[ROWS_PER_LANE_GROUP],
    const uint32_t s0, const uint32_t s1,
    const int row0, const int nrows_x, const int nrows_dst, const int blocks_per_row_x,
    const int sub_lane,
    const uint64_t nb12, const uint64_t nb2, const uint64_t nb1_tok, const uint64_t nb2_tok,
    const uint32_t * __restrict__ s_grid, const uint2 * __restrict__ s_grid2) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int threads_per_block_x = qi / vdr;
    constexpr int blocks_per_subwarp  = SUBWARP_SIZE / threads_per_block_x;

    const block_q8_1 * y_cols[COLS];
    y_cols[0] = (const block_q8_1 *)((const char *)vy + (s0 >> 4) * nb1_tok + (s0 & 0x0Fu) * nb12);
    if constexpr (COLS == 2) {
        y_cols[1] = (const block_q8_1 *)((const char *)vy + (s1 >> 4) * nb1_tok + (s1 & 0x0Fu) * nb12);
    }

    float tmp[ROWS_PER_LANE_GROUP][COLS];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            tmp[r][j] = 0.0f;
        }
    }

    for (int kbx = sub_lane / threads_per_block_x; kbx < blocks_per_row_x; kbx += blocks_per_subwarp) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (sub_lane % threads_per_block_x);
        if constexpr (type == GGML_TYPE_Q4_K && ROWS_PER_LANE_GROUP > 1) {
            // Hoist Q8_1 loads and dot2(0x01010101, u) ONCE across all ROWS_PER_LANE_GROUP rows,
            // and reuse Q4_K weights across COLS tokens -> 4x fewer y reads & 1.5-1.9x fewer x reads!
            const int bq8_offset = QR4_K * ((kqs/2) / (QI8_1/2));
            const int q_sub = (kqs/2) % 4;
            const int sc_j  = bq8_offset / 2;
            int   u00[COLS], u10[COLS], u01[COLS], u11[COLS];
            float d8_0[COLS], d8_1[COLS];
            int   dot2_0[COLS], dot2_1[COLS];
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                const block_q8_1 * yj0 = y_cols[j] + kby + bq8_offset + 0;
                const block_q8_1 * yj1 = yj0 + 1;
                const int * q8_0 = (const int *) yj0->qs + q_sub;
                const int * q8_1 = (const int *) yj1->qs + q_sub;
                u00[j] = q8_0[0]; u10[j] = q8_0[4];
                u01[j] = q8_1[0]; u11[j] = q8_1[4];
                d8_0[j] = __low2float(yj0->ds);
                d8_1[j] = __low2float(yj1->ds);
                dot2_0[j] = ggml_cuda_dp4a(0x01010101, u10[j], ggml_cuda_dp4a(0x01010101, u00[j], 0));
                dot2_1[j] = ggml_cuda_dp4a(0x01010101, u11[j], ggml_cuda_dp4a(0x01010101, u01[j], 0));
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
                const int rr = min(row0 + r, nrows_x - 1);
                const block_q4_K * bq4_K = (const block_q4_K *) cx + rr * blocks_per_row_x + kbx;
                const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * q_sub);
                const int vl0 = q4[0], vl1 = q4[4];
                const int v00 = vl0 & 0x0F0F0F0F;
                const int v10 = vl1 & 0x0F0F0F0F;
                const int v01 = (vl0 >> 4) & 0x0F0F0F0F;
                const int v11 = (vl1 >> 4) & 0x0F0F0F0F;
                const uint16_t * scales = (const uint16_t *) bq4_K->scales;
                uint16_t aux[2];
                if (sc_j < 2) {
                    aux[0] = scales[sc_j + 0] & 0x3f3f;
                    aux[1] = scales[sc_j + 2] & 0x3f3f;
                } else {
                    aux[0] = ((scales[sc_j + 2] >> 0) & 0x0f0f) | ((scales[sc_j - 2] & 0xc0c0) >> 2);
                    aux[1] = ((scales[sc_j + 2] >> 4) & 0x0f0f) | ((scales[sc_j - 0] & 0xc0c0) >> 2);
                }
                const uint8_t * sc = (const uint8_t *) aux;
                const uint8_t * m  = sc + 2;
                const float2 dm4f = __half22float2(bq4_K->dm);
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    const int dot1_0 = ggml_cuda_dp4a(v10, u10[j], ggml_cuda_dp4a(v00, u00[j], 0));
                    const int dot1_1 = ggml_cuda_dp4a(v11, u11[j], ggml_cuda_dp4a(v01, u01[j], 0));
                    const float sumf_d = d8_0[j] * (dot1_0 * sc[0]) + d8_1[j] * (dot1_1 * sc[1]);
                    const float sumf_m = d8_0[j] * (dot2_0[j] * m[0]) + d8_1[j] * (dot2_1[j] * m[1]);
                    tmp[r][j] += dm4f.x * sumf_d - dm4f.y * sumf_m;
                }
            }
        } else if constexpr (type == GGML_TYPE_Q8_0 && ROWS_PER_LANE_GROUP > 1) {
            int u0[COLS], u1[COLS];
            float d8[COLS];
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                const block_q8_1 * yj = y_cols[j] + kby;
                u0[j] = get_int_b4(yj->qs, kqs + 0);
                u1[j] = get_int_b4(yj->qs, kqs + 1);
                d8[j] = __low2float(yj->ds);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
                const int rr = min(row0 + r, nrows_x - 1);
                const block_q8_0 * bq8 = (const block_q8_0 *) cx + rr * blocks_per_row_x + kbx;
                const int v0 = get_int_b2(bq8->qs, kqs + 0);
                const int v1 = get_int_b2(bq8->qs, kqs + 1);
                const float dx = __half2float(bq8->d);
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    const int sumi = ggml_cuda_dp4a(v1, u1[j], ggml_cuda_dp4a(v0, u0[j], 0));
                    tmp[r][j] += (dx * d8[j]) * float(sumi);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
                const int rr = min(row0 + r, nrows_x - 1);
                k_mmvq_accum_ptrs<type, COLS>(cx, y_cols, rr, blocks_per_row_x, kbx, kby, kqs, tmp[r], s_grid, s_grid2);
            }
        }
        // Host subwarp dispatch guarantees blocks_per_row_x <= blocks_per_subwarp when SUBWARP_SIZE < WARP_SIZE
        // (upstream ggml-org/llama.cpp#36163 single-iter small-K optimization).
        if constexpr (SUBWARP_SIZE < WARP_SIZE) {
            break;
        }
    }

#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const uint32_t sp = (j == 0) ? s0 : s1;
        float * cdst = (sub_lane == 0)
            ? (float *)((char *)dst + (sp >> 4) * nb2_tok + (sp & 0x0Fu) * nb2)
            : nullptr;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
            float val = tmp[r][j];
#pragma unroll
            for (int mask = SUBWARP_SIZE / 2; mask >= 1; mask >>= 1) {
                val += __shfl_xor_sync(0xffffffff, val, mask, SUBWARP_SIZE);
            }
            if (sub_lane == 0 && row0 + r < nrows_dst) {
                cdst[row0 + r] = val + local_bias[r];
            }
        }
    }
}

template <ggml_type type, int SUBWARP_SIZE, int ROWS_PER_LANE_GROUP>
#if !(defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__))
__launch_bounds__(8 * WARP_SIZE, 1)
#endif
static __global__ void mul_mat_vec_q_moe_grouped(
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
    const mmvq_moe_group * __restrict__ moe_groups, const int moe_n_groups_max, const void * __restrict__ bias,
    const int ncols_x, const int nrows_x, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const uint64_t bias_nb1,
    const uint64_t nb1_tok, const uint64_t nb2_tok) {

    const int n_groups = *reinterpret_cast<const int32_t *>(moe_groups + moe_n_groups_max);
    if ((int)blockIdx.y >= n_groups) {
        return;
    }

    constexpr int subwarps_per_warp = WARP_SIZE / SUBWARP_SIZE;
    const int subwarp_id = threadIdx.x / SUBWARP_SIZE;
    const int sub_lane   = threadIdx.x % SUBWARP_SIZE;
    const int row0       = ((blockIdx.x * blockDim.y + threadIdx.y) * subwarps_per_warp + subwarp_id) * ROWS_PER_LANE_GROUP;

    constexpr bool use_smem_u32 = (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S);
    constexpr bool use_smem_u64 = (type == GGML_TYPE_IQ2_XXS && SUBWARP_SIZE == WARP_SIZE);
    constexpr int smem_u32_n = type == GGML_TYPE_IQ3_XXS ? 256 : (type == GGML_TYPE_IQ3_S ? 512 : 1);
    constexpr int smem_u64_n = use_smem_u64 ? 256 : 1;
    __shared__ uint32_t s_grid[smem_u32_n];
    __shared__ uint2    s_grid2[smem_u64_n];
    if constexpr (use_smem_u32 || use_smem_u64) {
        const int flat_tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        const int flat_nth = blockDim.y * WARP_SIZE;
        if constexpr (use_smem_u32) {
            const uint32_t * g_src = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
            for (int idx = flat_tid; idx < smem_u32_n; idx += flat_nth) {
                s_grid[idx] = g_src[idx];
            }
        } else if constexpr (use_smem_u64) {
            const uint2 * g_src = (const uint2 *) iq2xxs_grid;
            for (int idx = flat_tid; idx < smem_u64_n; idx += flat_nth) {
                s_grid2[idx] = g_src[idx];
            }
        }
        __syncthreads();
    }

    if (row0 >= nrows_x) {
        return;
    }

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row_x = ncols_x / qk;
    const uint2 * grid2_ptr = use_smem_u64 ? s_grid2 : nullptr;

    for (int g_idx = blockIdx.y; g_idx < n_groups; g_idx += gridDim.y) {
        const uint4 g4 = *(const uint4 *)(moe_groups + g_idx);
        const int i02       = (int)g4.x;
        const int grp_count = (int)g4.y;
        if (i02 == -3) {
            if (sub_lane == 0) {
                const uint32_t sp = g4.z & 0xFFFFu;
                float * cdst = (float *)((char *)dst + (sp >> 4) * nb2_tok + (sp & 0x0Fu) * nb2);
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
                    if (row0 + r < nrows_dst) {
                        cdst[row0 + r] = 0.0f;
                    }
                }
            }
            continue;
        }
        const char * cx = (const char *)vx + i02 * nb02;
        const float * b = bias ? (const float *)((const char *)bias + i02 * bias_nb1) : nullptr;
        float local_bias[ROWS_PER_LANE_GROUP];
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE_GROUP; ++r) {
            local_bias[r] = (b && sub_lane == 0 && row0 + r < nrows_dst) ? b[row0 + r] : 0.0f;
        }

        // Process 2 columns at a time with ROWS_PER_LANE_GROUP rows sharing loaded Q8_1 activations:
        // keeps registers <= 64 (full occupancy) while 4 rows (~1 KiB) stay 100% L1-hot across c0 += 2.
        for (int c0 = 0; c0 < grp_count; c0 += 2) {
            const uint32_t sw = (c0 == 0) ? g4.z : g4.w;
            const uint32_t s0 = sw & 0xFFFFu;
            if (c0 + 1 < grp_count) {
                const uint32_t s1 = sw >> 16;
                k_moe_grouped_cols2<type, SUBWARP_SIZE, ROWS_PER_LANE_GROUP, 2>(cx, vy, dst, local_bias,
                    s0, s1, row0, nrows_x, nrows_dst, blocks_per_row_x, sub_lane, nb12, nb2, nb1_tok, nb2_tok, s_grid, grid2_ptr);
            } else {
                k_moe_grouped_cols2<type, SUBWARP_SIZE, ROWS_PER_LANE_GROUP, 1>(cx, vy, dst, local_bias,
                    s0, 0u, row0, nrows_x, nrows_dst, blocks_per_row_x, sub_lane, nb12, nb2, nb1_tok, nb2_tok, s_grid, grid2_ptr);
            }
        }
    }
}

template <ggml_type type, int nwarps>
static void mul_mat_vec_q_cuda_T(const mmvq_args & args, cudaStream_t stream) {

    GGML_ASSERT(args.ncols_x % ggml_blck_size(type) == 0);
    constexpr int k_max_cols = ggml_cuda_has_arch(CC_PASCAL) ? MMVQ_MAX_NCOLS_PASCAL : MMVQ_MAX_BATCH_SIZE;
    GGML_ASSERT(args.ncols_y <= k_max_cols);

#ifdef GGML_USE_MUSA
    int64_t rows_per_cuda_block = args.ncols_y < 4 ? 1 : 2;
#else
    int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    int64_t rows_per_cuda_block = cc < CC_RDNA2 ? mmvq_rows_per_cuda_block(type, args.ncols_y, ggml_cuda_highest_compiled_arch(cc)) : 1;
#endif

    const int64_t nblocks = (args.nrows_x + rows_per_cuda_block - 1) / rows_per_cuda_block;
    const bool is_fused = args.vx_u && args.vx_g && args.unary_op != GGML_UNARY_OP_COUNT;
    int warps_per_block = nwarps;
    int64_t grid_x = nblocks;
    if constexpr (nwarps == 1) {
        warps_per_block = nblocks >= 256 ? 4 : (nblocks >= 64 ? 2 : 1);
        grid_x = (nblocks + warps_per_block - 1) / warps_per_block;
    }
    const dim3 block_nums(grid_x, args.ne2, 1);
    const dim3 block_dims(WARP_SIZE, warps_per_block, 1);

    if (is_fused) {
    switch (args.ncols_y) {
        case 1:
            if constexpr (type == GGML_TYPE_IQ4_XS && (nwarps == 2 || nwarps == 4)) {
                fused_mul_mat_vec_q_cutlass<type, 1, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                        args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                        args.unary_op, args.limit);
            } else {
                fused_mul_mat_vec_q<type, 1, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                        args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                        args.unary_op, args.limit);
            }
            break;
        case 2:
            fused_mul_mat_vec_q<type, 2, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 3:
            fused_mul_mat_vec_q<type, 3, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 4:
            fused_mul_mat_vec_q<type, 4, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 5:
            fused_mul_mat_vec_q<type, 5, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 6:
            fused_mul_mat_vec_q<type, 6, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 7:
            fused_mul_mat_vec_q<type, 7, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        case 8:
            fused_mul_mat_vec_q<type, 8, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vx_g, args.vy,
                    args.dst, args.ids_data, args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.unary_op, args.limit);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
    } else {
    switch (args.ncols_y) {
        case 1:
            mul_mat_vec_q<type, 1, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 2:
            mul_mat_vec_q<type, 2, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 3:
            mul_mat_vec_q<type, 3, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 4:
            mul_mat_vec_q<type, 4, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 5:
            mul_mat_vec_q<type, 5, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 6:
            mul_mat_vec_q<type, 6, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 7:
            mul_mat_vec_q<type, 7, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        case 8:
            mul_mat_vec_q<type, 8, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            break;
        // 9-12 columns are only used on sm_60, so instantiate these kernels only when it is a compiled arch
        case 9:
            if constexpr (ggml_cuda_has_arch(CC_PASCAL)) {
                mul_mat_vec_q<type, 9, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            }
            break;
        case 10:
            if constexpr (ggml_cuda_has_arch(CC_PASCAL)) {
                mul_mat_vec_q<type, 10, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            }
            break;
        case 11:
            if constexpr (ggml_cuda_has_arch(CC_PASCAL)) {
                mul_mat_vec_q<type, 11, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            }
            break;
        case 12:
            if constexpr (ggml_cuda_has_arch(CC_PASCAL)) {
                mul_mat_vec_q<type, 12, nwarps><<<block_nums, block_dims, 0, stream>>>(args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_y, args.nrows_dst, args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1);
            }
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_cuda(const mmvq_args & args, cudaStream_t stream) {
    if (args.n_tokens_moe > 0 && args.ids_data != nullptr) {
        GGML_ASSERT(args.ncols_x % ggml_blck_size(type) == 0);
        GGML_ASSERT(args.n_tokens_moe <= (args.moe_groups ? 64 : MMVQ_MAX_BATCH_SIZE));

        // Wave-3 Expert-Grouped Multi-Col MoE MMVQ for T = 2..8:
        // Reads each unique active expert ONCE across up to 4 tokens in registers (1.5x-2.0x+ fewer DRAM reads).
        if (args.n_tokens_moe >= 2 && args.moe_groups != nullptr && args.moe_n_groups_max > 0) {
            // Grid y matches typical unique-expert count (~5/8 of S) to avoid empty CTAs while
            // looping strided over n_groups when unique experts exceed grid_y (100% CUDA-Graph safe).
            const int gy = std::min(args.moe_n_groups_max, std::max(16, (args.moe_n_groups_max * 5 + 7) / 8));
            if (args.vx_u && args.vx_g && args.unary_op != GGML_UNARY_OP_COUNT) {
                constexpr int nwarps_cta = 4;
                const dim3 block_dims(WARP_SIZE, nwarps_cta, 1);
                const int64_t gx = (args.nrows_x + nwarps_cta - 1) / nwarps_cta;
                const dim3 block_nums(gx, gy, 1);
                fused_mul_mat_vec_q_moe_grouped<type><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vx_g, args.vy, args.dst, args.moe_groups, args.moe_n_groups_max,
                    args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.nb1_tok, args.nb2_tok,
                    args.unary_op, args.limit);
                return;
            }
            constexpr int nwarps_cta = 8;
            const dim3 block_dims(WARP_SIZE, nwarps_cta, 1);
            constexpr int qk = ggml_cuda_type_traits<type>::qk;
            constexpr int qi = ggml_cuda_type_traits<type>::qi;
            constexpr int vdr = get_vdr_mmvq(type);
            constexpr int threads_per_block_x = qi / vdr;
            const int blocks_per_row_x = args.ncols_x / qk;
            if constexpr (threads_per_block_x > 0 && threads_per_block_x <= 8 && (8 % threads_per_block_x) == 0) {
                if (blocks_per_row_x * threads_per_block_x <= 8) {
                    constexpr int rows_per_cta = (WARP_SIZE / 8) * nwarps_cta;
                    const int64_t gx = (args.nrows_x + rows_per_cta - 1) / rows_per_cta;
                    const dim3 block_nums(gx, gy, 1);
                    mul_mat_vec_q_moe_grouped<type, 8, 1><<<block_nums, block_dims, 0, stream>>>(
                        args.vx_u, args.vy, args.dst, args.moe_groups, args.moe_n_groups_max, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_dst,
                        args.nb02, args.nb12, args.nb2, args.bias_nb1, args.nb1_tok, args.nb2_tok);
                    return;
                }
            }
            if constexpr (threads_per_block_x > 0 && threads_per_block_x <= 16 && (16 % threads_per_block_x) == 0) {
                if (blocks_per_row_x * threads_per_block_x <= 16) {
                    constexpr int rows_per_cta = (WARP_SIZE / 16) * nwarps_cta;
                    const int64_t gx = (args.nrows_x + rows_per_cta - 1) / rows_per_cta;
                    const dim3 block_nums(gx, gy, 1);
                    mul_mat_vec_q_moe_grouped<type, 16, 1><<<block_nums, block_dims, 0, stream>>>(
                        args.vx_u, args.vy, args.dst, args.moe_groups, args.moe_n_groups_max, args.bias_u,
                        args.ncols_x, args.nrows_x, args.nrows_dst,
                        args.nb02, args.nb12, args.nb2, args.bias_nb1, args.nb1_tok, args.nb2_tok);
                    return;
                }
            }
            constexpr int rows_per_cta = 4 * nwarps_cta;
            const int64_t gx = (args.nrows_x + rows_per_cta - 1) / rows_per_cta;
            const dim3 block_nums(gx, gy, 1);
            mul_mat_vec_q_moe_grouped<type, WARP_SIZE, 4><<<block_nums, block_dims, 0, stream>>>(
                args.vx_u, args.vy, args.dst, args.moe_groups, args.moe_n_groups_max, args.bias_u,
                args.ncols_x, args.nrows_x, args.nrows_dst,
                args.nb02, args.nb12, args.nb2, args.bias_nb1, args.nb1_tok, args.nb2_tok);
            return;
        }
        // Pack 4 warps/block when n_tokens_moe == 1 (or 2 row-groups x 2 tokens when n_tokens_moe == 2)
        // so Turing/Ampere (max 16 blocks/SM) reach 100% warp occupancy instead of 33-50%.
        // Use a dedicated packed_rows template so n_tokens_moe >= 3 keeps zero division/register overhead.
        const int target_row_warps = (args.n_tokens_moe == 1) ? 4 : ((args.n_tokens_moe == 2) ? 2 : 1);
        auto make_moe_launch = [&](int64_t nblocks, bool & packed) {
            const int rw = (target_row_warps > 1 && nblocks >= (int64_t)target_row_warps * 8) ? target_row_warps : 1;
            packed = rw > 1;
            const int64_t gx = (nblocks + rw - 1) / rw;
            return std::pair<dim3, dim3>(dim3(gx, args.ne2, 1), dim3(WARP_SIZE, args.n_tokens_moe * rw, 1));
        };
        if (args.vx_u && args.vx_g && args.unary_op != GGML_UNARY_OP_COUNT) {
            // 1 row/block keeps register pressure low (~72-89 regs vs 117-128 for 2 rows)
            // so Turing (sm_75) and Ampere (sm_86) sustain high warp occupancy for fused up+gate.
            constexpr int rows_per_block = 1;
            const int64_t nblocks = (args.nrows_x + rows_per_block - 1) / rows_per_block;
            bool packed = false;
            const auto [block_nums, block_dims] = make_moe_launch(nblocks, packed);
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
            if constexpr (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS) {
                static bool carved[GGML_CUDA_MAX_DEVICES] = {};
                const int dev = ggml_cuda_get_device();
                if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && !carved[dev]) {
                    carved[dev] = true;
                    const int cc = ggml_cuda_info().devices[dev].cc;
                    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc <= CC_TURING) {
                        cudaFuncSetAttribute(fused_mul_mat_vec_q_moe<type, rows_per_block, false>,
                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        cudaFuncSetAttribute(fused_mul_mat_vec_q_moe<type, rows_per_block, true>,
                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    }
                }
            }
#endif
            if (packed) {
                fused_mul_mat_vec_q_moe<type, rows_per_block, true><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                    args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1,
                    args.unary_op, args.limit);
            } else {
                fused_mul_mat_vec_q_moe<type, rows_per_block, false><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vx_g, args.vy, args.dst, args.ids_data,
                    args.bias_u, args.bias_g, args.bias_nb1,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0,
                    args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1,
                    args.unary_op, args.limit);
            }
        } else {
            constexpr int qk = ggml_cuda_type_traits<type>::qk;
            constexpr int qi = ggml_cuda_type_traits<type>::qi;
            constexpr int vdr = get_vdr_mmvq(type);
            constexpr int threads_per_block_x = qi / vdr;
            const int blocks_per_row_x = args.ncols_x / qk;
            if constexpr (threads_per_block_x > 0 && threads_per_block_x <= 8 && (8 % threads_per_block_x) == 0) {
                if (blocks_per_row_x * threads_per_block_x <= 8) {
                    constexpr int rows_per_block = WARP_SIZE / 8;
                    const int64_t nblocks = (args.nrows_x + rows_per_block - 1) / rows_per_block;
                    bool packed = false;
                    const auto [block_nums, block_dims] = make_moe_launch(nblocks, packed);
                    if (packed) {
                        mul_mat_vec_q_moe_subwarp<type, 8, true><<<block_nums, block_dims, 0, stream>>>(
                            args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                            args.ncols_x, args.nrows_x, args.nrows_dst,
                            args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                            args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
                    } else {
                        mul_mat_vec_q_moe_subwarp<type, 8, false><<<block_nums, block_dims, 0, stream>>>(
                            args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                            args.ncols_x, args.nrows_x, args.nrows_dst,
                            args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                            args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
                    }
                    return;
                }
            }
            if constexpr (threads_per_block_x > 0 && threads_per_block_x <= 16 && (16 % threads_per_block_x) == 0) {
                if (blocks_per_row_x * threads_per_block_x <= 16) {
                    constexpr int rows_per_block = WARP_SIZE / 16;
                    const int64_t nblocks = (args.nrows_x + rows_per_block - 1) / rows_per_block;
                    bool packed = false;
                    const auto [block_nums, block_dims] = make_moe_launch(nblocks, packed);
                    if (packed) {
                        mul_mat_vec_q_moe_subwarp<type, 16, true><<<block_nums, block_dims, 0, stream>>>(
                            args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                            args.ncols_x, args.nrows_x, args.nrows_dst,
                            args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                            args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
                    } else {
                        mul_mat_vec_q_moe_subwarp<type, 16, false><<<block_nums, block_dims, 0, stream>>>(
                            args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                            args.ncols_x, args.nrows_x, args.nrows_dst,
                            args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                            args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
                    }
                    return;
                }
            }
            constexpr int rows_per_block = 2;
            const int64_t nblocks = (args.nrows_x + rows_per_block - 1) / rows_per_block;
            bool packed = false;
            const auto [block_nums, block_dims] = make_moe_launch(nblocks, packed);
            if (packed) {
                mul_mat_vec_q_moe<type, rows_per_block, true><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                    args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
            } else {
                mul_mat_vec_q_moe<type, rows_per_block, false><<<block_nums, block_dims, 0, stream>>>(
                    args.vx_u, args.vy, args.dst, args.ids_data, args.bias_u,
                    args.ncols_x, args.nrows_x, args.nrows_dst,
                    args.nb02, args.nb12, args.nb2, args.ids_nb0, args.bias_nb1,
                    args.n_tokens_moe, args.nb1_tok, args.nb2_tok, args.ids_nb1);
            }
        }
        return;
    }
    int nwarps = 1;
    int id = ggml_cuda_get_device();
    // Broadcast-weight fused vectors represent independent dense tokens, not
    // expert channels. Preserve the scalar decode reduction for every token.
    const bool scalar_fused_batch = args.ne2 > 1 && args.nb02 == 0 &&
            !args.ids_data && args.vx_g && args.ncols_y == 1 &&
            args.unary_op != GGML_UNARY_OP_COUNT;
    const int cc = ggml_cuda_info().devices[id].cc;
    if ((args.ne2 < 2 || scalar_fused_batch) && cc < CC_RDNA2) { // NVIDIA and AMD older than RDNA2
        nwarps = args.ncols_y <= 4 ? 4 : 2;
        if (args.ncols_y == 1 && ((type == GGML_TYPE_Q2_K && cc < CC_TURING) || (type == GGML_TYPE_Q3_K && cc < CC_AMPERE))) {
            nwarps = 2;
        }
        // High-register K-quants (Q4_K/Q5_K) at ncols_y=2..4 on large row counts benefit from 2 warps/block
        // (half shared mem, 2x finer SM scheduling, less __syncthreads() contention).
        if ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && args.ncols_y >= 2 && args.nrows_x >= 1024 && nwarps == 4) {
            nwarps = 2;
        }
        // Avoid launching idle warps when K fits in 1 or 2 warps (e.g. Q8_0 K=256/512).
        constexpr int qk = ggml_cuda_type_traits<type>::qk;
        constexpr int qi = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr = get_vdr_mmvq(type);
        constexpr int blocks_per_iter_1warp = vdr * WARP_SIZE / qi;
        if constexpr (blocks_per_iter_1warp > 0) {
            const int blocks_per_row_x = args.ncols_x / qk;
            if (blocks_per_row_x <= blocks_per_iter_1warp) {
                nwarps = 1;
            } else if (nwarps > 2 && blocks_per_row_x <= 2 * blocks_per_iter_1warp) {
                nwarps = 2;
            }
        }
    }
    switch (nwarps) {
        case 1:
            mul_mat_vec_q_cuda_T<type, 1>(args, stream);
            break;
        case 2:
            mul_mat_vec_q_cuda_T<type, 2>(args, stream);
            break;
        default:
            mul_mat_vec_q_cuda_T<type, 4>(args, stream);
    }
}

extern void mul_mat_vec_q2_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q4_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q4_1_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q5_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q5_1_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q6_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q8_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tq2_0_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q2_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q3_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q4_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q5_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_q6_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq2_xxs_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq2_xs_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq2_s_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq3_xxs_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq1_s_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq1_m_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq4_nl_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_mxfp4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq4_xs_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_iq3_s_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tq2_t_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tqk6_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tqk7_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tqp5_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tqp6_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
extern void mul_mat_vec_tqp7_q8_1_cuda(const mmvq_args & args, cudaStream_t stream);
