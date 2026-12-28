// SPDX-License-Identifier: MIT
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_TMU_BC5_BLOCK_ELEMENTS   128u
#define GGML_TMU_BC5_BLOCK_BYTES      66u
#define GGML_TMU_BC6H_BLOCK_ELEMENTS  48u
#define GGML_TMU_BC6H_BLOCK_BYTES     16u

/*
 * Hardware TMU block-compressed KV cache formats:
 *
 *   1. GGML_TYPE_BC5_TMU (4.125 bits/elem, 3.88x vs FP16):
 *      128-element FWHT-rotated block stored as one FP16 max-abs scale (2 B)
 *      plus 4 hardware BC5_SNORM 16-byte blocks (64 B = 8 independent 16-elem
 *      BC4_SNORM channels). Zero padding on head_dim = 128/256/512.
 *
 *   2. GGML_TYPE_BC6H (2.667 bits/elem raw, 3.00 b/e padded on head_dim 128/256):
 *      48-element signed FP16 HDR Mode-11 BC6H_SF16 block (16 B, zero external
 *      scales; 16 RGB texels x 3 channels).
 */
struct ggml_bc5_tmu_block {
    uint16_t scale;   /* IEEE-754 FP16 block scale */
    uint8_t  bc5[64]; /* 4 x 16-byte BC5_SNORM hardware texture blocks */
};

struct ggml_bc6h_block {
    uint32_t data[4]; /* 16-byte BC6H_SF16 hardware texture block */
};

void   ggml_bc5_tmu_to_float(const void * src, float * dst, int64_t value_count);
void   ggml_bc5_tmu_from_float(const float * src, void * dst, int64_t value_count);
size_t ggml_bc5_tmu_quantize_rows(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
void   ggml_bc5_tmu_vec_dot_f32(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

/* Decode BC5_TMU blocks into rotated-domain values (before inverse FWHT-128), bit-exact with GPU TMU * scale. */
void   ggml_bc5_tmu_unpack_rotated(const void * src, float * dst, int64_t value_count);

void   ggml_bc6h_to_float(const void * src, float * dst, int64_t value_count);
void   ggml_bc6h_from_float(const float * src, void * dst, int64_t value_count);
size_t ggml_bc6h_quantize_rows(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
void   ggml_bc6h_vec_dot_f32(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
