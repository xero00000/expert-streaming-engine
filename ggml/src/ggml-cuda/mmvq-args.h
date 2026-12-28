#pragma once

#include "common.cuh"

// Device-built unique-expert group descriptor for Expert-Grouped Multi-Col MoE MMVQ (T = 2..64, S <= 512).
// 16-byte aligned for single-instruction uint4 load/store with zero local stack spills.
struct alignas(16) mmvq_moe_group {
    int32_t  expert_id; // >= 0: active unique expert; -1: unused CTA slot; -3: negative-id zeroing slot
    int32_t  count;     // 1..4 slots sharing this expert
    uint16_t slots[4];  // packed (tok << 4) | (ie & 0x0F), supports tok <= 4095, ie <= 15
};
static_assert(sizeof(mmvq_moe_group) == 16, "unexpected mmvq_moe_group size");

struct mmvq_args {
    const void * vx_u;
    const void * vx_g;
    const void * bias_u;
    const void * bias_g;
    const void * vy;
    float      * dst;
    const char * ids_data;
    const int    ncols_x;
    const int    nrows_x;
    const int    nrows_y;
    const int    ncols_y;
    const int    nrows_dst;
    const int    ne2;
    const uint64_t nb02;
    const uint64_t nb12;
    const uint64_t nb2;
    const uint64_t ids_nb0;
    const uint64_t bias_nb1;
    ggml_unary_op  unary_op;
    float          limit;
    int            n_tokens_moe;
    uint64_t       nb1_tok;
    uint64_t       nb2_tok;
    uint64_t       ids_nb1;
    const mmvq_moe_group * moe_groups;
    int            moe_n_groups_max;
};

