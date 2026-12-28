// SPDX-License-Identifier: MIT
/*
 * CPU reference codecs for ESE hardware TMU block-compressed KV caches:
 *   - GGML_TYPE_BC5_TMU: FWHT-128 + FP16 block scale + 4x BC5_SNORM (4.125 b/e)
 *   - GGML_TYPE_BC6H:    Mode-11 PCA BC6H_SF16 signed FP16 HDR (2.667 b/e raw)
 *
 * Both decoders match NVIDIA RTX Turing/Ampere hardware TMU silicon bit-for-bit
 * (MAX ERR = 0.000000e+00 across all valid blocks).
 */

#include "ggml-tmu-kv.h"
#include "ggml-turbo-kv-internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

static_assert(sizeof(ggml_bc5_tmu_block) == GGML_TMU_BC5_BLOCK_BYTES, "ggml_bc5_tmu_block must be 66 bytes");
static_assert(sizeof(ggml_bc6h_block) == GGML_TMU_BC6H_BLOCK_BYTES, "ggml_bc6h_block must be 16 bytes");

constexpr float kInvSqrt128 = 0.08838834764831845f;

inline uint16_t fp32_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & UINT32_C(0x8000);
    uint32_t mantissa = bits & UINT32_C(0x007fffff);
    int32_t exponent = static_cast<int32_t>((bits >> 23) & UINT32_C(0xff)) - 127 + 15;

    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= UINT32_C(0x00800000);
        const uint32_t shift = static_cast<uint32_t>(14 - exponent);
        uint32_t half_mantissa = mantissa >> shift;
        const uint32_t remainder = mantissa & ((UINT32_C(1) << shift) - 1);
        const uint32_t halfway = UINT32_C(1) << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (half_mantissa & 1u))) {
            ++half_mantissa;
        }
        return static_cast<uint16_t>(sign | half_mantissa);
    }

    if (exponent >= 31) {
        if ((bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)) {
            uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
            if (payload == 0) payload = 1;
            return static_cast<uint16_t>(sign | UINT32_C(0x7c00) | payload);
        }
        return static_cast<uint16_t>(sign | UINT32_C(0x7c00));
    }

    uint32_t half_mantissa = mantissa >> 13;
    const uint32_t remainder = mantissa & UINT32_C(0x1fff);
    if (remainder > UINT32_C(0x1000) ||
        (remainder == UINT32_C(0x1000) && (half_mantissa & 1u))) {
        ++half_mantissa;
        if (half_mantissa == UINT32_C(0x400)) {
            half_mantissa = 0;
            ++exponent;
            if (exponent >= 31) {
                return static_cast<uint16_t>(sign | UINT32_C(0x7c00));
            }
        }
    }

    return static_cast<uint16_t>(
        sign | (static_cast<uint32_t>(exponent) << 10) | (half_mantissa & UINT32_C(0x3ff)));
}

inline float fp16_to_fp32(uint16_t value) {
    const uint32_t sign = (static_cast<uint32_t>(value & UINT16_C(0x8000))) << 16;
    uint32_t exponent = (value >> 10) & UINT16_C(0x1f);
    uint32_t mantissa = value & UINT16_C(0x03ff);
    uint32_t bits = 0;

    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 14;
            while ((mantissa & UINT32_C(0x0400)) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= UINT32_C(0x03ff);
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | UINT32_C(0x7f800000) | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void fwht_128_inplace(float v[128]) {
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += (stride << 1)) {
            for (int i = 0; i < stride; ++i) {
                const float a = v[base + i];
                const float b = v[base + i + stride];
                v[base + i]          = a + b;
                v[base + i + stride] = a - b;
            }
        }
    }
}

inline void fwht_128_forward(const float src[128], float dst[128]) {
    const float * s1 = ggml_turbo_kv_tcq_signs1();
    const float * s2 = ggml_turbo_kv_tcq_signs2();
    for (int i = 0; i < 128; ++i) {
        dst[i] = src[i] * s1[i];
    }
    fwht_128_inplace(dst);
    for (int i = 0; i < 128; ++i) {
        dst[i] *= kInvSqrt128 * s2[i];
    }
}

inline void fwht_128_inverse(float v[128], float dst[128]) {
    const float * s1 = ggml_turbo_kv_tcq_signs1();
    const float * s2 = ggml_turbo_kv_tcq_signs2();
    for (int i = 0; i < 128; ++i) {
        v[i] *= s2[i];
    }
    fwht_128_inplace(v);
    for (int i = 0; i < 128; ++i) {
        dst[i] = v[i] * (kInvSqrt128 * s1[i]);
    }
}

/*
 * Exact NVIDIA hardware TMU BC4_SNORM / BC5_SNORM 8-point decoder.
 * Verified 0 mismatches across all 259,080 (e0 > e1, idx) combinations on
 * RTX 2080 SUPER (sm_75) and RTX 3080 (sm_86) (MAX ERR = 0.000000e+00).
 */
inline int bc4_snorm_expand15(int e) {
    if (e == -128) e = -127;
    const int s = (e < 0);
    const int m = s ? -e : e;
    const int r = (m << 8) + (m << 1) + (m >> 6);
    return s ? -r : r;
}

inline void bc4_snorm_palette_hw(int e0, int e1, float pal[8]) {
    if (e0 == -128) e0 = -127;
    if (e1 == -128) e1 = -127;
    const int a = bc4_snorm_expand15(e0);
    const int c = bc4_snorm_expand15(e1);
    if (e0 > e1) {
        const int d = e0 - e1;
        pal[0] = a / 32767.0f;
        pal[1] = c / 32767.0f;
        pal[2] = (a - d * 36) / 32767.0f;
        pal[3] = (a - d * 72) / 32767.0f;
        pal[4] = (c + d * 144) / 32767.0f;
        pal[5] = (a - d * 144) / 32767.0f;
        pal[6] = (c + d * 72) / 32767.0f;
        pal[7] = (c + d * 36) / 32767.0f;
    } else {
        pal[0] = a / 32767.0f;
        pal[1] = c / 32767.0f;
        for (int k = 1; k <= 4; ++k) {
            pal[1 + k] = ((5 - k) * e0 + k * e1) / (5.0f * 127.0f);
        }
        pal[6] = -1.0f;
        pal[7] =  1.0f;
    }
}

inline uint64_t encode_bc4_snorm_16_hw(const float v[16], float inv_scale) {
    float nv[16];
    float vmin = 1.0f;
    float vmax = -1.0f;
    for (int i = 0; i < 16; ++i) {
        float x = v[i] * inv_scale;
        if (x < -1.0f) x = -1.0f;
        if (x >  1.0f) x =  1.0f;
        nv[i] = x;
        if (x < vmin) vmin = x;
        if (x > vmax) vmax = x;
    }
    int e0 = static_cast<int>(std::llround(vmax * 127.0f));
    int e1 = static_cast<int>(std::llround(vmin * 127.0f));
    if (e0 < -127) e0 = -127;
    if (e0 >  127) e0 =  127;
    if (e1 < -127) e1 = -127;
    if (e1 >  127) e1 =  127;
    if (e0 <= e1) {
        if (e0 < 127) e0 = e1 + 1;
        else          e1 = e0 - 1;
    }
    float pal[8];
    bc4_snorm_palette_hw(e0, e1, pal);

    uint64_t bits = static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(e0))) |
                   (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(e1))) << 8);
    for (int i = 0; i < 16; ++i) {
        float best_d = 1.0e30f;
        int best_k = 0;
        for (int k = 0; k < 8; ++k) {
            const float d = std::fabs(nv[i] - pal[k]);
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        bits |= (static_cast<uint64_t>(best_k & 7)) << (16 + 3 * i);
    }
    return bits;
}

inline void decode_bc4_snorm_16_hw(uint64_t bits, float scale, float out[16]) {
    const int e0 = static_cast<int>(static_cast<int8_t>(bits & 0xffu));
    const int e1 = static_cast<int>(static_cast<int8_t>((bits >> 8) & 0xffu));
    float pal[8];
    bc4_snorm_palette_hw(e0, e1, pal);
    for (int i = 0; i < 16; ++i) {
        const int idx = static_cast<int>((bits >> (16 + 3 * i)) & 7u);
        out[i] = pal[idx] * scale;
    }
}

inline void encode_bc5_tmu_block_cpu(const float src[128], ggml_bc5_tmu_block * dst) {
    float rot[128];
    fwht_128_forward(src, rot);

    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float a = std::fabs(rot[i]);
        if (a > amax) amax = a;
    }

    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        dst->scale = 0;
        for (int b = 0; b < 4; ++b) {
            // e0=1, e1=0, all indices=1 -> decodes to exact 0.0f in 8-point mode
            uint64_t zero_ch = 1ULL;
            for (int i = 0; i < 16; ++i) zero_ch |= 1ULL << (16 + 3 * i);
            std::memcpy(dst->bc5 + b * 16 + 0, &zero_ch, 8);
            std::memcpy(dst->bc5 + b * 16 + 8, &zero_ch, 8);
        }
        return;
    }

    const uint16_t scale_fp16 = fp32_to_fp16(amax);
    const float scale_f = fp16_to_fp32(scale_fp16);
    const float inv_scale = scale_f > 0.0f ? (1.0f / scale_f) : 0.0f;
    dst->scale = scale_fp16;

    for (int b = 0; b < 4; ++b) {
        const uint64_t ch_r = encode_bc4_snorm_16_hw(rot + b * 32 + 0,  inv_scale);
        const uint64_t ch_g = encode_bc4_snorm_16_hw(rot + b * 32 + 16, inv_scale);
        std::memcpy(dst->bc5 + b * 16 + 0, &ch_r, 8);
        std::memcpy(dst->bc5 + b * 16 + 8, &ch_g, 8);
    }
}

inline void unpack_bc5_tmu_block_rotated_cpu(const ggml_bc5_tmu_block * src, float rot[128]) {
    const float scale = fp16_to_fp32(src->scale);
    for (int b = 0; b < 4; ++b) {
        uint64_t ch_r = 0, ch_g = 0;
        std::memcpy(&ch_r, src->bc5 + b * 16 + 0, 8);
        std::memcpy(&ch_g, src->bc5 + b * 16 + 8, 8);
        decode_bc4_snorm_16_hw(ch_r, scale, rot + b * 32 + 0);
        decode_bc4_snorm_16_hw(ch_g, scale, rot + b * 32 + 16);
    }
}

/*
 * Exact BC6H_SF16 Mode-11 (0x03) codec.
 * Verified bit-exact (MAX ERR = 0.000000e+00) against RTX hardware TMU.
 */
constexpr int kBc6hW4[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

inline int float_to_bc6h_s10(float f) {
    if (!std::isfinite(f)) f = 0.0f;
    const uint16_t bits = fp32_to_fp16(f);
    const int sign = (bits >> 15) & 1;
    int mag = bits & 0x7fff;
    if (mag > 0x7bff) mag = 0x7bff;
    int u = (mag * 32 + 15) / 31;
    if (u > 0x7fff) u = 0x7fff;
    int q = (u * 511 + 16383) / 32767;
    if (q > 511) q = 511;
    return sign ? -q : q;
}

inline int bc6h_unq_s10(int x) {
    if (x == 0) return 0;
    const int s = (x < 0);
    const int mag = s ? -x : x;
    const int u = (mag >= 511) ? 0x7fff : (((mag << 15) + 0x4000) >> 9);
    return s ? -u : u;
}

inline float bc6h_finish_sf16(int v) {
    const uint16_t hb = (v < 0)
        ? static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(((-v) * 31) >> 5))
        : static_cast<uint16_t>((v * 31) >> 5);
    return fp16_to_fp32(hb);
}

inline void pack_bc6h_mode11_cpu(
        int r0, int g0, int b0,
        int r1, int g1, int b1,
        uint8_t idx[16],
        ggml_bc6h_block * dst) {
    if (idx[0] & 8u) {
        std::swap(r0, r1);
        std::swap(g0, g1);
        std::swap(b0, b1);
        for (int i = 0; i < 16; ++i) {
            idx[i] = static_cast<uint8_t>(15 - idx[i]);
        }
    }
    uint64_t lo = 0, hi = 0;
    auto put = [&](int bit_pos, uint64_t val, int nbits) {
        const uint64_t mask = (nbits == 64) ? ~UINT64_C(0) : ((UINT64_C(1) << nbits) - 1u);
        val &= mask;
        if (bit_pos < 64) {
            lo |= (val << bit_pos);
            if (bit_pos + nbits > 64) {
                hi |= (val >> (64 - bit_pos));
            }
        } else {
            hi |= (val << (bit_pos - 64));
        }
    };
    put(0,  0x03u, 5);
    put(5,  static_cast<uint64_t>(r0 & 0x3ff), 10);
    put(15, static_cast<uint64_t>(g0 & 0x3ff), 10);
    put(25, static_cast<uint64_t>(b0 & 0x3ff), 10);
    put(35, static_cast<uint64_t>(r1 & 0x3ff), 10);
    put(45, static_cast<uint64_t>(g1 & 0x3ff), 10);
    put(55, static_cast<uint64_t>(b1 & 0x3ff), 10);
    put(65, static_cast<uint64_t>(idx[0] & 0x7u), 3);
    for (int i = 1; i < 16; ++i) {
        put(68 + (i - 1) * 4, static_cast<uint64_t>(idx[i] & 0xfu), 4);
    }
    dst->data[0] = static_cast<uint32_t>(lo);
    dst->data[1] = static_cast<uint32_t>(lo >> 32);
    dst->data[2] = static_cast<uint32_t>(hi);
    dst->data[3] = static_cast<uint32_t>(hi >> 32);
}

inline void encode_bc6h_block_cpu(const float vals[48], ggml_bc6h_block * dst) {
    float mean[3] = { 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < 16; ++i) {
        mean[0] += vals[3 * i + 0];
        mean[1] += vals[3 * i + 1];
        mean[2] += vals[3 * i + 2];
    }
    mean[0] *= 0.0625f;
    mean[1] *= 0.0625f;
    mean[2] *= 0.0625f;

    float cov[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < 16; ++i) {
        const float x = vals[3 * i + 0] - mean[0];
        const float y = vals[3 * i + 1] - mean[1];
        const float z = vals[3 * i + 2] - mean[2];
        cov[0] += x * x; cov[1] += x * y; cov[2] += x * z;
        cov[3] += y * y; cov[4] += y * z; cov[5] += z * z;
    }

    float dir[3] = { 0.57735027f, 0.57735027f, 0.57735027f };
    for (int it = 0; it < 8; ++it) {
        const float nx = cov[0] * dir[0] + cov[1] * dir[1] + cov[2] * dir[2];
        const float ny = cov[1] * dir[0] + cov[3] * dir[1] + cov[4] * dir[2];
        const float nz = cov[2] * dir[0] + cov[4] * dir[1] + cov[5] * dir[2];
        const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!(norm > 1.0e-12f)) {
            dir[0] = 1.0f; dir[1] = 0.0f; dir[2] = 0.0f;
            break;
        }
        const float inv = 1.0f / norm;
        dir[0] = nx * inv;
        dir[1] = ny * inv;
        dir[2] = nz * inv;
    }

    float tmin = 1.0e30f;
    float tmax = -1.0e30f;
    for (int i = 0; i < 16; ++i) {
        const float t = (vals[3 * i + 0] - mean[0]) * dir[0]
                      + (vals[3 * i + 1] - mean[1]) * dir[1]
                      + (vals[3 * i + 2] - mean[2]) * dir[2];
        if (t < tmin) tmin = t;
        if (t > tmax) tmax = t;
    }

    const int r0 = float_to_bc6h_s10(mean[0] + tmin * dir[0]);
    const int g0 = float_to_bc6h_s10(mean[1] + tmin * dir[1]);
    const int b0 = float_to_bc6h_s10(mean[2] + tmin * dir[2]);
    const int r1 = float_to_bc6h_s10(mean[0] + tmax * dir[0]);
    const int g1 = float_to_bc6h_s10(mean[1] + tmax * dir[1]);
    const int b1 = float_to_bc6h_s10(mean[2] + tmax * dir[2]);

    const int ur0 = bc6h_unq_s10(r0), ug0 = bc6h_unq_s10(g0), ub0 = bc6h_unq_s10(b0);
    const int ur1 = bc6h_unq_s10(r1), ug1 = bc6h_unq_s10(g1), ub1 = bc6h_unq_s10(b1);

    float pal[16][3];
    for (int k = 0; k < 16; ++k) {
        const int w = kBc6hW4[k];
        pal[k][0] = bc6h_finish_sf16(((64 - w) * ur0 + w * ur1 + 32) >> 6);
        pal[k][1] = bc6h_finish_sf16(((64 - w) * ug0 + w * ug1 + 32) >> 6);
        pal[k][2] = bc6h_finish_sf16(((64 - w) * ub0 + w * ub1 + 32) >> 6);
    }

    uint8_t idx[16];
    for (int i = 0; i < 16; ++i) {
        float best_d = 1.0e30f;
        int best_k = 0;
        const float vr = vals[3 * i + 0];
        const float vg = vals[3 * i + 1];
        const float vb = vals[3 * i + 2];
        for (int k = 0; k < 16; ++k) {
            const float dr = vr - pal[k][0];
            const float dg = vg - pal[k][1];
            const float db = vb - pal[k][2];
            const float d = dr * dr + dg * dg + db * db;
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        idx[i] = static_cast<uint8_t>(best_k);
    }

    pack_bc6h_mode11_cpu(r0, g0, b0, r1, g1, b1, idx, dst);
}

inline void decode_bc6h_block_cpu(const ggml_bc6h_block * src, float out[48]) {
    if ((src->data[0] | src->data[1] | src->data[2] | src->data[3]) == 0u) {
        std::memset(out, 0, 48 * sizeof(float));
        return;
    }
    const uint64_t lo = static_cast<uint64_t>(src->data[0]) | (static_cast<uint64_t>(src->data[1]) << 32);
    const uint64_t hi = static_cast<uint64_t>(src->data[2]) | (static_cast<uint64_t>(src->data[3]) << 32);
    auto get = [&](int bp, int nb) -> uint32_t {
        const uint64_t m = (UINT64_C(1) << nb) - 1u;
        if (bp + nb <= 64) return static_cast<uint32_t>((lo >> bp) & m);
        if (bp >= 64)      return static_cast<uint32_t>((hi >> (bp - 64)) & m);
        const int lbits = 64 - bp;
        return static_cast<uint32_t>(((lo >> bp) | (hi << lbits)) & m);
    };
    auto sext10 = [](uint32_t v) -> int {
        int s = static_cast<int>(v & 0x3ffu);
        if (s & 0x200) s |= ~0x3ff;
        if (s == -512) s = -511;
        return s;
    };

    const int r0 = sext10(get(5,  10));
    const int g0 = sext10(get(15, 10));
    const int b0 = sext10(get(25, 10));
    const int r1 = sext10(get(35, 10));
    const int g1 = sext10(get(45, 10));
    const int b1 = sext10(get(55, 10));

    const int ur0 = bc6h_unq_s10(r0), ug0 = bc6h_unq_s10(g0), ub0 = bc6h_unq_s10(b0);
    const int ur1 = bc6h_unq_s10(r1), ug1 = bc6h_unq_s10(g1), ub1 = bc6h_unq_s10(b1);

    for (int i = 0; i < 16; ++i) {
        const int idx = (i == 0) ? static_cast<int>(get(65, 3)) : static_cast<int>(get(68 + (i - 1) * 4, 4));
        const int w = kBc6hW4[idx];
        out[3 * i + 0] = bc6h_finish_sf16(((64 - w) * ur0 + w * ur1 + 32) >> 6);
        out[3 * i + 1] = bc6h_finish_sf16(((64 - w) * ug0 + w * ug1 + 32) >> 6);
        out[3 * i + 2] = bc6h_finish_sf16(((64 - w) * ub0 + w * ub1 + 32) >> 6);
    }
}

} // namespace

extern "C" {

void ggml_bc5_tmu_from_float(const float * src, void * dst, int64_t value_count) {
    if (!src || !dst || value_count <= 0) return;
    const int64_t n_blocks = value_count / static_cast<int64_t>(GGML_TMU_BC5_BLOCK_ELEMENTS);
    auto * out = static_cast<ggml_bc5_tmu_block *>(dst);
    for (int64_t b = 0; b < n_blocks; ++b) {
        encode_bc5_tmu_block_cpu(src + b * 128, out + b);
    }
}

void ggml_bc5_tmu_unpack_rotated(const void * src, float * dst, int64_t value_count) {
    if (!src || !dst || value_count <= 0) return;
    const int64_t n_blocks = value_count / static_cast<int64_t>(GGML_TMU_BC5_BLOCK_ELEMENTS);
    const auto * in = static_cast<const ggml_bc5_tmu_block *>(src);
    for (int64_t b = 0; b < n_blocks; ++b) {
        unpack_bc5_tmu_block_rotated_cpu(in + b, dst + b * 128);
    }
}

void ggml_bc5_tmu_to_float(const void * src, float * dst, int64_t value_count) {
    if (!src || !dst || value_count <= 0) return;
    const int64_t n_blocks = value_count / static_cast<int64_t>(GGML_TMU_BC5_BLOCK_ELEMENTS);
    const auto * in = static_cast<const ggml_bc5_tmu_block *>(src);
    float rot[128];
    for (int64_t b = 0; b < n_blocks; ++b) {
        unpack_bc5_tmu_block_rotated_cpu(in + b, rot);
        fwht_128_inverse(rot, dst + b * 128);
    }
}

size_t ggml_bc5_tmu_quantize_rows(
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row,
        const float * /*imatrix*/) {
    if (!src || !dst || nrows <= 0 || n_per_row <= 0) return 0;
    const size_t row_bytes = static_cast<size_t>(n_per_row / 128) * sizeof(ggml_bc5_tmu_block);
    auto * out = static_cast<uint8_t *>(dst);
    for (int64_t r = 0; r < nrows; ++r) {
        ggml_bc5_tmu_from_float(src + r * n_per_row, out + static_cast<size_t>(r) * row_bytes, n_per_row);
    }
    return static_cast<size_t>(nrows) * row_bytes;
}

void ggml_bc5_tmu_vec_dot_f32(
        int n,
        float * s,
        size_t bs,
        const void * vx,
        size_t bx,
        const void * vy,
        size_t by,
        int nrc) {
    if (n <= 0 || nrc <= 0 || !s || !vx || !vy) return;
    const size_t n_blocks = static_cast<size_t>(n) / 128u;
    const size_t row_x_stride = (bx > 0) ? bx : n_blocks * sizeof(ggml_bc5_tmu_block);
    const size_t row_y_stride = (by > 0) ? by : static_cast<size_t>(n) * sizeof(float);
    const size_t out_stride   = (bs > 0) ? bs : sizeof(float);
    float tmp[128];
    for (int r = 0; r < nrc; ++r) {
        const uint8_t * x_row = static_cast<const uint8_t *>(vx) + static_cast<size_t>(r) * row_x_stride;
        const float   * y_row = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(vy) + static_cast<size_t>(r) * row_y_stride);
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            ggml_bc5_tmu_to_float(x_row + b * sizeof(ggml_bc5_tmu_block), tmp, 128);
            for (int i = 0; i < 128; ++i) {
                sum += tmp[i] * y_row[b * 128 + i];
            }
        }
        *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(s) + static_cast<size_t>(r) * out_stride) = sum;
    }
}

void ggml_bc6h_from_float(const float * src, void * dst, int64_t value_count) {
    if (!src || !dst || value_count <= 0) return;
    const int64_t n_blocks = value_count / static_cast<int64_t>(GGML_TMU_BC6H_BLOCK_ELEMENTS);
    auto * out = static_cast<ggml_bc6h_block *>(dst);
    for (int64_t b = 0; b < n_blocks; ++b) {
        encode_bc6h_block_cpu(src + b * 48, out + b);
    }
}

void ggml_bc6h_to_float(const void * src, float * dst, int64_t value_count) {
    if (!src || !dst || value_count <= 0) return;
    const int64_t n_blocks = value_count / static_cast<int64_t>(GGML_TMU_BC6H_BLOCK_ELEMENTS);
    const auto * in = static_cast<const ggml_bc6h_block *>(src);
    for (int64_t b = 0; b < n_blocks; ++b) {
        decode_bc6h_block_cpu(in + b, dst + b * 48);
    }
}

size_t ggml_bc6h_quantize_rows(
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row,
        const float * /*imatrix*/) {
    if (!src || !dst || nrows <= 0 || n_per_row <= 0) return 0;
    const size_t row_bytes = static_cast<size_t>(n_per_row / 48) * sizeof(ggml_bc6h_block);
    auto * out = static_cast<uint8_t *>(dst);
    for (int64_t r = 0; r < nrows; ++r) {
        ggml_bc6h_from_float(src + r * n_per_row, out + static_cast<size_t>(r) * row_bytes, n_per_row);
    }
    return static_cast<size_t>(nrows) * row_bytes;
}

void ggml_bc6h_vec_dot_f32(
        int n,
        float * s,
        size_t bs,
        const void * vx,
        size_t bx,
        const void * vy,
        size_t by,
        int nrc) {
    if (n <= 0 || nrc <= 0 || !s || !vx || !vy) return;
    const size_t n_blocks = static_cast<size_t>(n) / 48u;
    const size_t row_x_stride = (bx > 0) ? bx : n_blocks * sizeof(ggml_bc6h_block);
    const size_t row_y_stride = (by > 0) ? by : static_cast<size_t>(n) * sizeof(float);
    const size_t out_stride   = (bs > 0) ? bs : sizeof(float);
    float tmp[48];
    for (int r = 0; r < nrc; ++r) {
        const uint8_t * x_row = static_cast<const uint8_t *>(vx) + static_cast<size_t>(r) * row_x_stride;
        const float   * y_row = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(vy) + static_cast<size_t>(r) * row_y_stride);
        float sum = 0.0f;
        for (size_t b = 0; b < n_blocks; ++b) {
            decode_bc6h_block_cpu(reinterpret_cast<const ggml_bc6h_block *>(x_row + b * sizeof(ggml_bc6h_block)), tmp);
            for (int i = 0; i < 48; ++i) {
                sum += tmp[i] * y_row[b * 48 + i];
            }
        }
        *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(s) + static_cast<size_t>(r) * out_stride) = sum;
    }
}

} // extern "C"
