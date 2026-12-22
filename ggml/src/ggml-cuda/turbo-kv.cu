// SPDX-License-Identifier: MIT
/*
 * Native CUDA row codecs and direct Flash Attention kernels for ESE TurboKV
 * (Turbo2/3/4/8 Gaussian-rotated + Turbo1/2/3 TCQ Walsh-Hadamard formats).
 *
 * Uses the exact accepted Gaussian rotation, TCQ sign/codebook, and centroid
 * tables from the CPU/GGUF reference so CUDA storage and reconstruction remain
 * bit-exact with CPU Phase 1 contracts while achieving full GPU throughput via:
 *   - Coalesced transposed rotation tables (eliminating 32x stride misses)
 *   - 128-thread parallel block quantization and multi-block tiled dequant
 *   - O(D log D) shared-memory FWHT for TCQ formats
 *   - Zero-barrier warp-parallel, GQA-shared, FlashDecoding split-K direct
 *     Flash Attention supporting D = 128, 256, 384, and 512.
 */

#include "turbo-kv.cuh"
#include "mma_new.cuh"

#include "ggml-turbo-kv.h"
#include "../ggml-turbo-kv-internal.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define ESE_TURBO_KV_HAS_WMMA 1
#else
#define ESE_TURBO_KV_HAS_WMMA 0
#endif

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

static __device__ float d_turbo_rotation_forward_T[GGML_TURBO_KV_BLOCK_ELEMENTS * GGML_TURBO_KV_BLOCK_ELEMENTS];
static __device__ float d_turbo_rotation_inverse_T[GGML_TURBO_KV_BLOCK_ELEMENTS * GGML_TURBO_KV_BLOCK_ELEMENTS];
static __constant__ float d_turbo_centroids2[4];
static __constant__ float d_turbo_centroids3[8];
static __constant__ float d_turbo_centroids4[16];
static __constant__ float d_turbo_centroids8[256];
static __constant__ float d_turbo_tcq_signs1[128];
static __constant__ float d_turbo_tcq_signs2[128];
static __constant__ float d_turbo_tcq_codebook1[256];
static __constant__ float d_turbo_tcq_codebook2[256];
static __constant__ float d_turbo_tcq_codebook3[512];

static void ggml_cuda_turbo_kv_ensure_tables() {
    static std::mutex mutex;
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};

    const int device = ggml_cuda_get_device();
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);

    std::lock_guard<std::mutex> lock(mutex);
    if (initialized[device]) {
        return;
    }

    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    constexpr size_t matrix_bytes = qk * qk * sizeof(float);
    const float * fwd = ggml_turbo_kv_rotation_forward();
    const float * inv = ggml_turbo_kv_rotation_inverse();

    std::vector<float> fwd_T(qk * qk);
    std::vector<float> inv_T(qk * qk);
    for (int r = 0; r < qk; ++r) {
        for (int c = 0; c < qk; ++c) {
            fwd_T[c * qk + r] = fwd[r * qk + c];
            inv_T[c * qk + r] = inv[r * qk + c];
        }
    }

    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_rotation_forward_T, fwd_T.data(), matrix_bytes));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_rotation_inverse_T, inv_T.data(), matrix_bytes));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_centroids2, ggml_turbo_kv_centroids2(), 4 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_centroids3, ggml_turbo_kv_centroids3(), 8 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_centroids4, ggml_turbo_kv_centroids4(), 16 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_centroids8, ggml_turbo_kv_centroids8(), 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_tcq_signs1, ggml_turbo_kv_tcq_signs1(), 128 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_tcq_signs2, ggml_turbo_kv_tcq_signs2(), 128 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_tcq_codebook1, ggml_turbo_kv_tcq_codebook1(), 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_tcq_codebook2, ggml_turbo_kv_tcq_codebook2(), 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_turbo_tcq_codebook3, ggml_turbo_kv_tcq_codebook3(), 512 * sizeof(float)));
    initialized[device] = true;
}

template<int format>
static __device__ __forceinline__ float turbo_centroid(int index);

template<> __device__ __forceinline__ float turbo_centroid<2>(int index)  { return d_turbo_centroids2[index]; }
template<> __device__ __forceinline__ float turbo_centroid<3>(int index)  { return d_turbo_centroids3[index]; }
template<> __device__ __forceinline__ float turbo_centroid<4>(int index)  { return d_turbo_centroids4[index]; }
template<> __device__ __forceinline__ float turbo_centroid<8>(int index)  { return d_turbo_centroids8[index]; }
template<> __device__ __forceinline__ float turbo_centroid<11>(int index) { return d_turbo_tcq_codebook1[index]; }
template<> __device__ __forceinline__ float turbo_centroid<12>(int index) { return d_turbo_tcq_codebook2[index]; }
template<> __device__ __forceinline__ float turbo_centroid<13>(int index) { return d_turbo_tcq_codebook3[index]; }

template<int K, int L>
static __device__ __forceinline__ int turbo_tcq_state(const uint8_t * bits, int element) {
    const int bit_position = element * K;
    const int byte = bit_position >> 3;
    const int offset = bit_position & 7;
    const uint16_t window = static_cast<uint16_t>(bits[byte]) |
        (static_cast<uint16_t>(bits[byte + 1]) << 8);
    return (window >> offset) & ((1 << L) - 1);
}

template<int format>
static __device__ __forceinline__ int turbo_index(const void * block, int element);

template<>
__device__ __forceinline__ int turbo_index<2>(const void * block, int element) {
    const auto * value = static_cast<const ggml_turbo2_block *>(block);
    const auto & subblock = value->subblocks[element >> 5];
    const int local = element & 31;
    return (subblock.qs[local >> 2] >> ((local & 3) * 2)) & 0x03;
}

template<>
__device__ __forceinline__ int turbo_index<3>(const void * block, int element) {
    const auto * value = static_cast<const ggml_turbo3_block *>(block);
    const auto & subblock = value->subblocks[element >> 5];
    const int local = element & 31;
    const int low = (subblock.qs[local >> 2] >> ((local & 3) * 2)) & 0x03;
    const int high = (subblock.high[local >> 3] >> (local & 7)) & 0x01;
    return low | (high << 2);
}

template<>
__device__ __forceinline__ int turbo_index<4>(const void * block, int element) {
    const auto * value = static_cast<const ggml_turbo4_block *>(block);
    const uint8_t packed = value->qs[element >> 1];
    return (element & 1) ? (packed >> 4) : (packed & 0x0f);
}

template<>
__device__ __forceinline__ int turbo_index<8>(const void * block, int element) {
    return static_cast<const ggml_turbo8_block *>(block)->qs[element];
}

template<>
__device__ __forceinline__ int turbo_index<11>(const void * block, int element) {
    return turbo_tcq_state<1, 8>(static_cast<const ggml_turbo1_tcq_block *>(block)->qs, element);
}

template<>
__device__ __forceinline__ int turbo_index<12>(const void * block, int element) {
    return turbo_tcq_state<2, 8>(static_cast<const ggml_turbo2_tcq_block *>(block)->qs, element);
}

template<>
__device__ __forceinline__ int turbo_index<13>(const void * block, int element) {
    return turbo_tcq_state<3, 9>(static_cast<const ggml_turbo3_tcq_block *>(block)->qs, element);
}

template<int format>
static __device__ __forceinline__ float turbo_scale(const void * block);

template<> __device__ __forceinline__ float turbo_scale<2>(const void * block)  { return __half2float(__ushort_as_half(static_cast<const ggml_turbo2_block *>(block)->subblocks[0].scale)); }
template<> __device__ __forceinline__ float turbo_scale<3>(const void * block)  { return __half2float(__ushort_as_half(static_cast<const ggml_turbo3_block *>(block)->subblocks[0].scale)); }
template<> __device__ __forceinline__ float turbo_scale<4>(const void * block)  { return __half2float(__ushort_as_half(static_cast<const ggml_turbo4_block *>(block)->scale)); }
template<> __device__ __forceinline__ float turbo_scale<8>(const void * block)  { return __half2float(__ushort_as_half(static_cast<const ggml_turbo8_block *>(block)->scale)); }
template<> __device__ __forceinline__ float turbo_scale<11>(const void * block) { return __half2float(__ushort_as_half(static_cast<const ggml_turbo1_tcq_block *>(block)->scale)); }
template<> __device__ __forceinline__ float turbo_scale<12>(const void * block) { return __half2float(__ushort_as_half(static_cast<const ggml_turbo2_tcq_block *>(block)->scale)); }
template<> __device__ __forceinline__ float turbo_scale<13>(const void * block) { return __half2float(__ushort_as_half(static_cast<const ggml_turbo3_tcq_block *>(block)->scale)); }

template<int format>
static __device__ __forceinline__ constexpr int turbo_codebook_size();

template<> __device__ __forceinline__ constexpr int turbo_codebook_size<0>()  { return 512; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<2>()  { return 4; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<3>()  { return 8; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<4>()  { return 16; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<8>()  { return 256; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<11>() { return 256; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<12>() { return 256; }
template<> __device__ __forceinline__ constexpr int turbo_codebook_size<13>() { return 512; }

static __device__ __forceinline__ int turbo_codebook_size_rt(int format) {
    switch (format) {
        case 2:  return 4;
        case 3:  return 8;
        case 4:  return 16;
        case 8:  return 256;
        case 11: return 256;
        case 12: return 256;
        default: return 512;
    }
}

static __device__ __forceinline__ float turbo_centroid_rt(int format, int index) {
    switch (format) {
        case 2:  return d_turbo_centroids2[index];
        case 3:  return d_turbo_centroids3[index];
        case 4:  return d_turbo_centroids4[index];
        case 8:  return d_turbo_centroids8[index];
        case 11: return d_turbo_tcq_codebook1[index];
        case 12: return d_turbo_tcq_codebook2[index];
        default: return d_turbo_tcq_codebook3[index];
    }
}

// Cooperatively stage codebook from __constant__ into __shared__ once per CTA so divergent
// per-lane index lookups hit 32-bank shared memory instead of serializing on the constant cache.
template<int format>
static __device__ __forceinline__ void turbo_load_codebook(float * __restrict__ s_cb, int tid, int n_threads) {
    constexpr int sz = turbo_codebook_size<format>();
    for (int i = tid; i < sz; i += n_threads) {
        s_cb[i] = turbo_centroid<format>(i);
    }
}

static __device__ __forceinline__ void turbo_load_codebook_rt(int format, float * __restrict__ s_cb, int tid, int n_threads) {
    const int sz = turbo_codebook_size_rt(format);
    for (int i = tid; i < sz; i += n_threads) {
        s_cb[i] = turbo_centroid_rt(format, i);
    }
}

template<int format>
static __device__ __forceinline__ size_t turbo_block_bytes();

template<> __device__ __forceinline__ size_t turbo_block_bytes<0>()  { return 0; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<2>()  { return GGML_TURBO2_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<3>()  { return GGML_TURBO3_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<4>()  { return GGML_TURBO4_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<8>()  { return GGML_TURBO8_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<11>() { return GGML_TURBO1_TCQ_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<12>() { return GGML_TURBO2_TCQ_BLOCK_BYTES; }
template<> __device__ __forceinline__ size_t turbo_block_bytes<13>() { return GGML_TURBO3_TCQ_BLOCK_BYTES; }

// Unpack 4 consecutive rotated elements [lane*4 .. lane*4+3] from a 128-element Turbo block.
// - Fixed-rate Turbo2/3/4 use warp register shuffle (__shfl_sync) for zero shared-memory bank conflicts.
// - TCQ formats (11/12/13) pack all 4 overlapping sliding-window states into 1 minimal 2- or 3-byte read
//   (instead of 8 unaligned byte loads) and look up the shared-memory codebook `s_cb`.
template<int format>
static __device__ __forceinline__ void turbo_unpack_4_cb_fast(
        const void * block, int lane, float cb_reg, const float * __restrict__ s_cb, float out[4]) {
    const float sc = turbo_scale<format>(block);
    if constexpr (format == 4) {
        const auto * b = static_cast<const ggml_turbo4_block *>(block);
        const uint8_t p0 = b->qs[lane * 2 + 0];
        const uint8_t p1 = b->qs[lane * 2 + 1];
        out[0] = __shfl_sync(0xffffffffu, cb_reg, p0 & 0x0f) * sc;
        out[1] = __shfl_sync(0xffffffffu, cb_reg, p0 >> 4)   * sc;
        out[2] = __shfl_sync(0xffffffffu, cb_reg, p1 & 0x0f) * sc;
        out[3] = __shfl_sync(0xffffffffu, cb_reg, p1 >> 4)   * sc;
    } else if constexpr (format == 8) {
        const auto * b = static_cast<const ggml_turbo8_block *>(block);
        const uint8_t * q = b->qs + lane * 4;
        out[0] = s_cb[q[0]] * sc;
        out[1] = s_cb[q[1]] * sc;
        out[2] = s_cb[q[2]] * sc;
        out[3] = s_cb[q[3]] * sc;
    } else if constexpr (format == 2) {
        const auto * b = static_cast<const ggml_turbo2_block *>(block);
        const auto & sub = b->subblocks[lane >> 3];
        const uint8_t p = sub.qs[lane & 7];
        out[0] = __shfl_sync(0xffffffffu, cb_reg, (p >> 0) & 3) * sc;
        out[1] = __shfl_sync(0xffffffffu, cb_reg, (p >> 2) & 3) * sc;
        out[2] = __shfl_sync(0xffffffffu, cb_reg, (p >> 4) & 3) * sc;
        out[3] = __shfl_sync(0xffffffffu, cb_reg, (p >> 6) & 3) * sc;
    } else if constexpr (format == 3) {
        const auto * b = static_cast<const ggml_turbo3_block *>(block);
        const auto & sub = b->subblocks[lane >> 3];
        const int local4 = lane & 7;
        const uint8_t lo = sub.qs[local4];
        const uint8_t hi = (sub.high[local4 >> 1] >> ((local4 & 1) * 4)) & 0x0f;
        out[0] = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 0) & 3) | (((hi >> 0) & 1) << 2)) * sc;
        out[1] = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 2) & 3) | (((hi >> 1) & 1) << 2)) * sc;
        out[2] = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 4) & 3) | (((hi >> 2) & 1) << 2)) * sc;
        out[3] = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 6) & 3) | (((hi >> 3) & 1) << 2)) * sc;
    } else if constexpr (format == 13) {
        // K=3, L=9: 4 consecutive states span 18 bits starting at bit (lane * 12), shift in {0, 4} -> 3 bytes.
        const uint8_t * qs = static_cast<const ggml_turbo3_tcq_block *>(block)->qs;
        const int b0 = (lane * 12) >> 3;
        const int sh = (lane * 12) & 7;
        const uint32_t w = (uint32_t(qs[b0]) | (uint32_t(qs[b0 + 1]) << 8) | (uint32_t(qs[b0 + 2]) << 16)) >> sh;
        out[0] = s_cb[(w     ) & 0x1ffu] * sc;
        out[1] = s_cb[(w >> 3) & 0x1ffu] * sc;
        out[2] = s_cb[(w >> 6) & 0x1ffu] * sc;
        out[3] = s_cb[(w >> 9) & 0x1ffu] * sc;
    } else if constexpr (format == 12) {
        // K=2, L=8: 4 consecutive states span 14 bits starting at byte `lane`, shift=0 -> 2 bytes.
        const uint8_t * qs = static_cast<const ggml_turbo2_tcq_block *>(block)->qs;
        const uint32_t w = uint32_t(qs[lane]) | (uint32_t(qs[lane + 1]) << 8);
        out[0] = s_cb[(w     ) & 0xffu] * sc;
        out[1] = s_cb[(w >> 2) & 0xffu] * sc;
        out[2] = s_cb[(w >> 4) & 0xffu] * sc;
        out[3] = s_cb[(w >> 6) & 0xffu] * sc;
    } else {
        // format == 11 (K=1, L=8): 4 consecutive states span 11 bits at bit (lane * 4), shift in {0, 4} -> 2 bytes.
        const uint8_t * qs = static_cast<const ggml_turbo1_tcq_block *>(block)->qs;
        const int b0 = lane >> 1;
        const int sh = (lane & 1) << 2;
        const uint32_t w = (uint32_t(qs[b0]) | (uint32_t(qs[b0 + 1]) << 8)) >> sh;
        out[0] = s_cb[(w     ) & 0xffu] * sc;
        out[1] = s_cb[(w >> 1) & 0xffu] * sc;
        out[2] = s_cb[(w >> 2) & 0xffu] * sc;
        out[3] = s_cb[(w >> 3) & 0xffu] * sc;
    }
}

template<int format>
static __device__ __forceinline__ void turbo_unpack_4_cb(const void * block, int lane, const float * __restrict__ s_cb, float out[4]) {
    float cb_reg = 0.0f;
    if constexpr (format == 2 || format == 3 || format == 4) {
        cb_reg = s_cb[lane & (turbo_codebook_size<format>() - 1)];
    }
    turbo_unpack_4_cb_fast<format>(block, lane, cb_reg, s_cb, out);
}

static __device__ __forceinline__ void turbo_unpack_4_rt_cb(int format, const void * block, int lane, const float * __restrict__ s_cb, float out[4]) {
    switch (format) {
        case 2:  turbo_unpack_4_cb<2>(block, lane, s_cb, out);  break;
        case 3:  turbo_unpack_4_cb<3>(block, lane, s_cb, out);  break;
        case 4:  turbo_unpack_4_cb<4>(block, lane, s_cb, out);  break;
        case 8:  turbo_unpack_4_cb<8>(block, lane, s_cb, out);  break;
        case 11: turbo_unpack_4_cb<11>(block, lane, s_cb, out); break;
        case 12: turbo_unpack_4_cb<12>(block, lane, s_cb, out); break;
        default: turbo_unpack_4_cb<13>(block, lane, s_cb, out); break;
    }
}

template<int format>
static __device__ __forceinline__ void turbo_unpack_4_h2(
        const void * block, int lane, half cb_reg, const float * __restrict__ s_cb, half2 out_h2[2]) {
    if constexpr (format == 4) {
        const auto * b = static_cast<const ggml_turbo4_block *>(block);
        const half2 h_sc2 = __float2half2_rn(turbo_scale<4>(block));
        const uint8_t p0 = b->qs[lane * 2 + 0];
        const uint8_t p1 = b->qs[lane * 2 + 1];
        const half c0 = __shfl_sync(0xffffffffu, cb_reg, p0 & 0x0f);
        const half c1 = __shfl_sync(0xffffffffu, cb_reg, p0 >> 4);
        const half c2 = __shfl_sync(0xffffffffu, cb_reg, p1 & 0x0f);
        const half c3 = __shfl_sync(0xffffffffu, cb_reg, p1 >> 4);
        out_h2[0] = __hmul2(__halves2half2(c0, c1), h_sc2);
        out_h2[1] = __hmul2(__halves2half2(c2, c3), h_sc2);
    } else if constexpr (format == 2) {
        const auto * b = static_cast<const ggml_turbo2_block *>(block);
        const half2 h_sc2 = __float2half2_rn(turbo_scale<2>(block));
        const auto & sub = b->subblocks[lane >> 3];
        const uint8_t p = sub.qs[lane & 7];
        const half c0 = __shfl_sync(0xffffffffu, cb_reg, (p >> 0) & 3);
        const half c1 = __shfl_sync(0xffffffffu, cb_reg, (p >> 2) & 3);
        const half c2 = __shfl_sync(0xffffffffu, cb_reg, (p >> 4) & 3);
        const half c3 = __shfl_sync(0xffffffffu, cb_reg, (p >> 6) & 3);
        out_h2[0] = __hmul2(__halves2half2(c0, c1), h_sc2);
        out_h2[1] = __hmul2(__halves2half2(c2, c3), h_sc2);
    } else if constexpr (format == 3) {
        const auto * b = static_cast<const ggml_turbo3_block *>(block);
        const half2 h_sc2 = __float2half2_rn(turbo_scale<3>(block));
        const auto & sub = b->subblocks[lane >> 3];
        const int local4 = lane & 7;
        const uint8_t lo = sub.qs[local4];
        const uint8_t hi = (sub.high[local4 >> 1] >> ((local4 & 1) * 4)) & 0x0f;
        const half c0 = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 0) & 3) | (((hi >> 0) & 1) << 2));
        const half c1 = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 2) & 3) | (((hi >> 1) & 1) << 2));
        const half c2 = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 4) & 3) | (((hi >> 2) & 1) << 2));
        const half c3 = __shfl_sync(0xffffffffu, cb_reg, ((lo >> 6) & 3) | (((hi >> 3) & 1) << 2));
        out_h2[0] = __hmul2(__halves2half2(c0, c1), h_sc2);
        out_h2[1] = __hmul2(__halves2half2(c2, c3), h_sc2);
    } else {
        float tmp[4];
        turbo_unpack_4_cb<format>(block, lane, s_cb, tmp);
        out_h2[0] = __floats2half2_rn(tmp[0], tmp[1]);
        out_h2[1] = __floats2half2_rn(tmp[2], tmp[3]);
    }
}

// Runtime-format variant for rare mixed D > 128 K/V pairs.
static __device__ __forceinline__ size_t turbo_block_bytes_rt(int format) {
    switch (format) {
        case 2:  return GGML_TURBO2_BLOCK_BYTES;
        case 3:  return GGML_TURBO3_BLOCK_BYTES;
        case 4:  return GGML_TURBO4_BLOCK_BYTES;
        case 8:  return GGML_TURBO8_BLOCK_BYTES;
        case 11: return GGML_TURBO1_TCQ_BLOCK_BYTES;
        case 12: return GGML_TURBO2_TCQ_BLOCK_BYTES;
        default: return GGML_TURBO3_TCQ_BLOCK_BYTES;
    }
}

// ESE v3.0 R6a: Warp-Shuffle In-Register 128-element Fast Walsh-Hadamard Transform.
// Cuts 7 CTA __syncthreads() barriers + 28 SMEM accesses down to 2 barriers + 4 SMEM accesses
// by running stages 1, 2, 4, 8, 16 (and stage 64 for 64-thread TCQ) 100% in registers via
// __shfl_xor_sync with 100% thread utilization and bit-exact butterfly order!
template<int N_THREADS = GGML_TURBO_KV_BLOCK_ELEMENTS>
static __device__ __forceinline__ void turbo_fwht_128(float * s, int tid) {
    static_assert(N_THREADS == 128 || N_THREADS == 64, "turbo_fwht_128 supports 64 or 128 threads");
    const int lane = tid & 31;
    if constexpr (N_THREADS == 128) {
        float v = s[tid];
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float partner = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (partner - v) : (v + partner);
        }
        s[tid] = v;
        __syncthreads();

        const float v0 = s[lane];
        const float v1 = s[32 + lane];
        const float v2 = s[64 + lane];
        const float v3 = s[96 + lane];
        __syncthreads();
        const float a0 = v0 + v1;
        const float a1 = v0 - v1;
        const float a2 = v2 + v3;
        const float a3 = v2 - v3;
        const int w = tid >> 5;
        float out = a0 + a2;
        if (w == 1)      out = a1 + a3;
        else if (w == 2) out = a0 - a2;
        else if (w == 3) out = a1 - a3;
        s[tid] = out;
        __syncthreads();
    } else {
        // 64 threads: each thread holds pair (tid, tid + 64) in registers!
        float v0 = s[tid];
        float v1 = s[tid + 64];
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            const bool hi = (lane & mask) != 0;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
        }
        // Stage 64 executes directly in registers (H_128 = H_2 (x) H_2 (x) H_32).
        const float t0 = v0 + v1;
        const float t1 = v0 - v1;
        s[tid]      = t0;
        s[tid + 64] = t1;
        __syncthreads();

        // Final stage 32 across the two 64-element halves.
        const int base = (tid & 32) ? 64 : 0;
        const float x0 = s[base + lane];
        const float x1 = s[base + 32 + lane];
        s[base + lane]      = x0 + x1;
        s[base + 32 + lane] = x0 - x1;
        __syncthreads();
    }
}

// 128-thread cooperative forward rotation: dst_s[tid] = (W_fwd * src_s)[tid] (or TCQ FWHT).
// Input `src_s` must already be populated and synchronized; writes result to `dst_s` and syncs.
template<bool is_tcq>
static __device__ __forceinline__ void turbo_rotate_forward_128(
        const float * src_s,
        float * dst_s,
        int tid) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    if constexpr (is_tcq) {
        dst_s[tid] = src_s[tid] * d_turbo_tcq_signs1[tid];
        __syncthreads();
        turbo_fwht_128(dst_s, tid);
        dst_s[tid] *= 0.08838834764831845f * d_turbo_tcq_signs2[tid];
        __syncthreads();
    } else {
        float acc = 0.0f;
#pragma unroll 8
        for (int col = 0; col < qk; ++col) {
            acc = fmaf(d_turbo_rotation_forward_T[col * qk + tid], src_s[col], acc);
        }
        dst_s[tid] = acc;
        __syncthreads();
    }
}

// 128-thread cooperative inverse rotation: returns element `tid` of (W_inv * src_s) (or TCQ inv FWHT).
// Note: for is_tcq, modifies `src_s` in place!
template<bool is_tcq>
static __device__ __forceinline__ float turbo_rotate_inverse_128(
        float * src_s,
        int tid) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    if constexpr (is_tcq) {
        src_s[tid] *= d_turbo_tcq_signs2[tid];
        __syncthreads();
        turbo_fwht_128(src_s, tid);
        return src_s[tid] * (0.08838834764831845f * d_turbo_tcq_signs1[tid]);
    } else {
        float acc = 0.0f;
#pragma unroll 8
        for (int col = 0; col < qk; ++col) {
            acc = fmaf(d_turbo_rotation_inverse_T[col * qk + tid], src_s[col], acc);
        }
        return acc;
    }
}

template<int format>
static __device__ __forceinline__ int turbo_nearest(float value);

template<>
__device__ __forceinline__ int turbo_nearest<2>(float value) {
    int lo = 0, hi = 3;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (value < 0.5f * (d_turbo_centroids2[mid] + d_turbo_centroids2[mid + 1])) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

template<>
__device__ __forceinline__ int turbo_nearest<3>(float value) {
    int lo = 0, hi = 7;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (value < 0.5f * (d_turbo_centroids3[mid] + d_turbo_centroids3[mid + 1])) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

template<>
__device__ __forceinline__ int turbo_nearest<4>(float value) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (value < 0.5f * (d_turbo_centroids4[mid] + d_turbo_centroids4[mid + 1])) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

template<>
__device__ __forceinline__ int turbo_nearest<8>(float value) {
    int lo = 0, hi = 255;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (value < 0.5f * (d_turbo_centroids8[mid] + d_turbo_centroids8[mid + 1])) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

// 128-thread block-parallel quantization for fixed-rate Turbo2/3/4/8:
// 1 CTA (128 threads) quantizes 1 128-element block with coalesced transposed rotation reads.
template<int format, typename index_t>
static __global__ void k_turbo_set_rows(
        const float * __restrict__ src0,
        const index_t * __restrict__ src1,
        void * __restrict__ dst,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne11, int64_t ne12,
        int64_t s01, int64_t s02, int64_t s03,
        int64_t s10, int64_t s11, int64_t s12,
        int64_t nb1, int64_t nb2, int64_t nb3,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int64_t block_index = blockIdx.x;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (block_index >= total_blocks) return;

    const int64_t base = block_index * qk;
    const int64_t i03 = base / (ne00 * ne01 * ne02);
    const int64_t i02 = (base / (ne00 * ne01)) % ne02;
    const int64_t i01 = (base / ne00) % ne01;
    const int64_t i00 = base % ne00;
    const int64_t dst_row = src1 ? src1[i01 * s10 + (i02 % ne11) * s11 + (i03 % ne12) * s12] : i01;
    if (dst_row < 0) return;

    char * dst_base = (cdst_indirect != nullptr && graph_cpynode_index >= 0)
        ? cdst_indirect[graph_cpynode_index]
        : static_cast<char *>(dst);
    const float * src_block = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    char * dst_row_ptr = dst_base + dst_row * nb1 + i02 * nb2 + i03 * nb3;
    void * dst_block = dst_row_ptr + (i00 / qk) * turbo_block_bytes<format>();

    const int tid = threadIdx.x; // 0..127
    __shared__ float s_norm[qk];
    __shared__ float s_warp[4];
    __shared__ uint8_t s_idx[qk];
    __shared__ float s_norm_val;

    const float x = src_block[tid];
    const float w_sq = warp_reduce_sum(x * x);
    if ((tid & 31) == 0) s_warp[tid >> 5] = w_sq;
    __syncthreads();

    float norm = 0.0f;
    if (tid == 0) {
        const float nsq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        s_norm_val = sqrtf(nsq);
    }
    __syncthreads();
    norm = s_norm_val;
    const float inv_norm = norm > 1.0e-10f ? 1.0f / norm : 0.0f;
    s_norm[tid] = x * inv_norm;
    __syncthreads();

    // Coalesced rotation: consecutive threads read consecutive floats in d_turbo_rotation_forward_T!
    float rotated = 0.0f;
#pragma unroll 8
    for (int col = 0; col < qk; ++col) {
        rotated += d_turbo_rotation_forward_T[col * qk + tid] * s_norm[col];
    }

    const int qidx = turbo_nearest<format>(rotated);
    s_idx[tid] = static_cast<uint8_t>(qidx);
    const float rec = turbo_centroid<format>(qidx);
    const float r_sq = warp_reduce_sum(rec * rec);
    if ((tid & 31) == 0) s_warp[tid >> 5] = r_sq;
    __syncthreads();

    uint16_t scale_fp16 = 0;
    if (tid == 0) {
        const float rnsq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        const float rnorm = sqrtf(rnsq);
        const float scale = rnorm > 1.0e-10f ? norm / rnorm : norm;
        s_norm_val = scale;
    }
    __syncthreads();
    scale_fp16 = __half_as_ushort(__float2half_rn(s_norm_val));

    if constexpr (format == 2) {
        auto * output = static_cast<ggml_turbo2_block *>(dst_block);
        if (tid < 4) {
            output->subblocks[tid].scale = scale_fp16;
        }
        if (tid < 32) {
            const int sub = tid >> 3;
            const int bi = tid & 7;
            const int off = sub * 32 + bi * 4;
            output->subblocks[sub].qs[bi] = s_idx[off] |
                (s_idx[off + 1] << 2) | (s_idx[off + 2] << 4) | (s_idx[off + 3] << 6);
        }
    } else if constexpr (format == 3) {
        auto * output = static_cast<ggml_turbo3_block *>(dst_block);
        if (tid < 4) {
            output->subblocks[tid].scale = scale_fp16;
        }
        if (tid < 32) {
            const int sub = tid >> 3;
            const int bi = tid & 7;
            const int off = sub * 32 + bi * 4;
            output->subblocks[sub].qs[bi] = (s_idx[off] & 3) |
                ((s_idx[off + 1] & 3) << 2) | ((s_idx[off + 2] & 3) << 4) | ((s_idx[off + 3] & 3) << 6);
        }
        if (tid < 16) {
            const int sub = tid >> 2;
            const int hi_b = tid & 3;
            const int off = sub * 32 + hi_b * 8;
            uint8_t h = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                h |= ((s_idx[off + k] >> 2) & 1) << k;
            }
            output->subblocks[sub].high[hi_b] = h;
        }
    } else if constexpr (format == 4) {
        auto * output = static_cast<ggml_turbo4_block *>(dst_block);
        if (tid == 0) output->scale = scale_fp16;
        if (tid < 64) {
            output->qs[tid] = s_idx[tid * 2] | (s_idx[tid * 2 + 1] << 4);
        }
    } else {
        auto * output = static_cast<ggml_turbo8_block *>(dst_block);
        if (tid == 0) output->scale = scale_fp16;
        output->qs[tid] = s_idx[tid];
    }
}

// High-throughput low_states-thread TCQ quantizer:
//   - Launches ONLY `low_states = 1 << (L - K)` threads (64 for Turbo2/3 TCQ, 128 for Turbo1 TCQ),
//     eliminating 8x redundant Viterbi min-reductions and reducing barrier synchronization from 16 warps to 2 warps.
//   - Parallel final argmin (exact deterministic tie-break), parallel byte-per-thread bitstream packing,
//     and parallel reconstructed norm computation (zero serial 512/384/128 loops on thread 0!).
template<int format, int K, int L, typename Block, typename index_t>
static __global__ void __launch_bounds__(1 << (L - K))
k_turbo_tcq_set_rows(
        const float * __restrict__ src0,
        const index_t * __restrict__ src1,
        void * __restrict__ dst,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne11, int64_t ne12,
        int64_t s01, int64_t s02, int64_t s03,
        int64_t s10, int64_t s11, int64_t s12,
        int64_t nb1, int64_t nb2, int64_t nb3,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    constexpr int qk         = GGML_TURBO_KV_BLOCK_ELEMENTS;
    constexpr int states     = 1 << L;
    constexpr int low_states = 1 << (L - K);
    constexpr int outputs    = 1 << K;
    constexpr int low_mask   = low_states - 1;
    constexpr int n_warps    = low_states / 32;

    const int64_t block_index  = blockIdx.x;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (block_index >= total_blocks) return;

    const int64_t base = block_index * qk;
    const int64_t i03 = base / (ne00 * ne01 * ne02);
    const int64_t i02 = (base / (ne00 * ne01)) % ne02;
    const int64_t i01 = (base / ne00) % ne01;
    const int64_t i00 = base % ne00;
    const int64_t dst_row = src1 ? src1[i01 * s10 + (i02 % ne11) * s11 + (i03 % ne12) * s12] : i01;
    if (dst_row < 0) return;

    char * dst_base = (cdst_indirect != nullptr && graph_cpynode_index >= 0)
        ? cdst_indirect[graph_cpynode_index]
        : static_cast<char *>(dst);
    const float * src_block = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    char * dst_row_ptr = dst_base + dst_row * nb1 + i02 * nb2 + i03 * nb3;
    auto * dst_block = reinterpret_cast<Block *>(
        dst_row_ptr + (i00 / qk) * turbo_block_bytes<format>());

    __shared__ float    values[qk];
    __shared__ float    cost_buf[2][states];
    __shared__ uint8_t  predecessor[qk * low_states];
    __shared__ uint8_t  symbols[qk];
    __shared__ uint16_t state_seq[qk];
    __shared__ float    warp_red[n_warps];
    __shared__ int      warp_idx[n_warps];
    __shared__ float    source_norm;
    __shared__ int      s_init_state;

    const int tid     = threadIdx.x; // 0..low_states-1 (64 or 128)
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    float sq = 0.0f;
#pragma unroll
    for (int i = tid; i < qk; i += low_states) {
        const float v = src_block[i] * d_turbo_tcq_signs1[i];
        values[i] = v;
        sq = fmaf(v, v, sq);
    }
    const float wsq = warp_reduce_sum(sq);
    if (lane == 0) warp_red[warp_id] = wsq;
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) total_sq += warp_red[w];
        source_norm = sqrtf(total_sq);
    }
    __syncthreads();

    const float inv_norm = source_norm > 1.0e-10f ? (1.0f / source_norm) : 0.0f;
#pragma unroll
    for (int i = tid; i < qk; i += low_states) {
        values[i] *= inv_norm;
    }
    __syncthreads();

    // ESE v3.0 R6a: 2-barrier warp-shuffle in-register FWHT (100% thread utilization!).
    turbo_fwht_128<low_states>(values, tid);
#pragma unroll
    for (int i = tid; i < qk; i += low_states) {
        values[i] *= 0.08838834764831845f * d_turbo_tcq_signs2[i];
    }

    // Preload this thread's `outputs` centroids into registers and zero cost_buf[0].
    float my_cb[outputs];
#pragma unroll
    for (int out = 0; out < outputs; ++out) {
        const int st = (out << (L - K)) | tid;
        my_cb[out] = turbo_centroid<format>(st);
        cost_buf[0][st] = 0.0f;
    }
    __syncthreads();

    // Ping-pong Viterbi DP: each `low` group computes its min ONCE and updates all `outputs` next states.
    const int pred_base = tid << K;
    for (int t = 0; t < qk; ++t) {
        const float * cur_c = cost_buf[t & 1];
        float * nxt_c = cost_buf[(t & 1) ^ 1];
        float best = cur_c[pred_base];
        uint8_t best_output = 0;
#pragma unroll
        for (int cand = 1; cand < outputs; ++cand) {
            const float cc = cur_c[pred_base | cand];
            if (cc < best) {
                best = cc;
                best_output = static_cast<uint8_t>(cand);
            }
        }
        predecessor[t * low_states + tid] = best_output;
        const float vt = values[t];
#pragma unroll
        for (int out = 0; out < outputs; ++out) {
            const float d = vt - my_cb[out];
            nxt_c[(out << (L - K)) | tid] = fmaf(d, d, best);
        }
        __syncthreads();
    }

    // Parallel deterministic argmin across all `states` (exact tie-break: smallest state index wins).
    const float * final_cost = cost_buf[qk & 1];
    float local_best = final_cost[tid];
    int   local_st   = tid;
#pragma unroll
    for (int out = 1; out < outputs; ++out) {
        const int   st = (out << (L - K)) | tid;
        const float c  = final_cost[st];
        if (c < local_best || (c == local_best && st < local_st)) {
            local_best = c;
            local_st   = st;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xffffffffu, local_best, off);
        const int   os = __shfl_xor_sync(0xffffffffu, local_st,   off);
        if (oc < local_best || (oc == local_best && os < local_st)) {
            local_best = oc;
            local_st   = os;
        }
    }
    if (lane == 0) {
        warp_red[warp_id] = local_best;
        warp_idx[warp_id] = local_st;
    }
    __syncthreads();

    if (tid == 0) {
        float best_c = warp_red[0];
        int   state  = warp_idx[0];
#pragma unroll
        for (int w = 1; w < n_warps; ++w) {
            if (warp_red[w] < best_c || (warp_red[w] == best_c && warp_idx[w] < state)) {
                best_c = warp_red[w];
                state  = warp_idx[w];
            }
        }
        for (int t = qk - 1; t >= 0; --t) {
            state_seq[t] = static_cast<uint16_t>(state);
            symbols[t]   = static_cast<uint8_t>(state >> (L - K));
            const int low = state & low_mask;
            state = (low << K) | predecessor[t * low_states + low];
        }
        s_init_state = state;
        dst_block->padding = 0;
    }
    __syncthreads();

    // Parallel byte-per-thread bitstream packing (17, 33, or 49 bytes — all <= low_states!).
    constexpr int prefix_bits = L - K;
    constexpr int total_bits  = prefix_bits + qk * K;
    if (tid < static_cast<int>(sizeof(dst_block->qs))) {
        const uint32_t init_prefix = static_cast<uint32_t>(s_init_state >> K);
        uint8_t byte_val = 0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int p = tid * 8 + b;
            uint32_t bit = 0;
            if (p < prefix_bits) {
                bit = (init_prefix >> p) & 1u;
            } else if (p < total_bits) {
                const int rel = p - prefix_bits;
                const int sym = rel / K;
                const int sb  = rel - sym * K;
                bit = (static_cast<uint32_t>(symbols[sym]) >> sb) & 1u;
            }
            byte_val |= static_cast<uint8_t>(bit << b);
        }
        dst_block->qs[tid] = byte_val;
    }

    // Parallel reconstructed norm calculation directly from `state_seq[t]`.
    float rsq = 0.0f;
#pragma unroll
    for (int t = tid; t < qk; t += low_states) {
        const float rv = turbo_centroid<format>(state_seq[t]);
        rsq = fmaf(rv, rv, rsq);
    }
    const float wrsq = warp_reduce_sum(rsq);
    if (lane == 0) warp_red[warp_id] = wrsq;
    __syncthreads();

    if (tid == 0) {
        float total_rsq = 0.0f;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) total_rsq += warp_red[w];
        const float rnorm = sqrtf(total_rsq);
        const float scale = rnorm > 1.0e-10f ? (source_norm / rnorm) : source_norm;
        dst_block->scale = __half_as_ushort(__float2half_rn(scale));
    }
}

// 128-thread block-parallel GET_ROWS: unpacks each block once, then uses coalesced
// inverse rotation (or O(D log D) FWHT for TCQ).
template<int format>
static __global__ void k_turbo_get_rows(
        const void * __restrict__ src0,
        const int32_t * __restrict__ src1,
        float * __restrict__ dst,
        int64_t ne00, int64_t ne01, int64_t ne10, int64_t ne11, int64_t ne12,
        size_t nb01, size_t nb02, size_t nb03,
        size_t s1, size_t s2, size_t s3,
        size_t s10, size_t s11, size_t s12) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int64_t blk = blockIdx.x;
    const int64_t i10 = blockIdx.y;
    const int64_t flat = blockIdx.z;
    const int64_t i11 = flat / ne12;
    const int64_t i12 = flat % ne12;
    const int tid = threadIdx.x; // 0..127
    const int64_t i00 = blk * qk + tid;
    if (i00 >= ne00 || i10 >= ne10 || i11 >= ne11) return;

    const int32_t i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];
    float * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;
    if (i01 < 0 || i01 >= ne01) {
        dst_row[i00] = 0.0f;
        return;
    }

    const char * src_row = static_cast<const char *>(src0) + i01 * nb01 + i11 * nb02 + i12 * nb03;
    const void * block = src_row + blk * turbo_block_bytes<format>();

    __shared__ float s_rot[qk];
    s_rot[tid] = turbo_centroid<format>(turbo_index<format>(block, tid)) * turbo_scale<format>(block);
    __syncthreads();

    dst_row[i00] = turbo_rotate_inverse_128<(format > 8)>(s_rot, tid);
}

// Multi-block tiled FP16 dequantization:
//   - For fixed-rate Gaussian formats (format <= 8): 1 CTA processes B_TILE=4 blocks simultaneously,
//     reusing each coalesced d_turbo_rotation_inverse_T[col*128 + tid] load across 4 blocks!
//   - For TCQ formats (format > 8): 1 CTA processes 1 block using 7-step O(D log D) shared-memory FWHT.
template<int format>
static __global__ void k_turbo_dequantize_f16(
        const void * __restrict__ src,
        half * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int tid = threadIdx.x; // 0..127
    const int64_t blocks_per_row = ne0 / qk;
    const int64_t total_blocks = blocks_per_row * ne1 * ne2 * ne3;

    if constexpr (format <= 8) {
        constexpr int B_TILE = 4;
        const int64_t blk0 = int64_t(blockIdx.x) * B_TILE;
        if (blk0 >= total_blocks) return;
        const int n_b = min(B_TILE, int(total_blocks - blk0));

        __shared__ float s_rot[B_TILE][qk];
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < n_b) {
                const int64_t bi = blk0 + b;
                const int64_t b0 = bi % blocks_per_row;
                const int64_t r  = bi / blocks_per_row;
                const int64_t i1 = r % ne1;
                const int64_t i2 = (r / ne1) % ne2;
                const int64_t i3 = r / (ne1 * ne2);
                const char * row = static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3;
                const void * block = row + b0 * turbo_block_bytes<format>();
                s_rot[b][tid] = turbo_centroid<format>(turbo_index<format>(block, tid)) * turbo_scale<format>(block);
            }
        }
        __syncthreads();

        float acc[B_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 8
        for (int col = 0; col < qk; ++col) {
            const float w = d_turbo_rotation_inverse_T[col * qk + tid];
#pragma unroll
            for (int b = 0; b < B_TILE; ++b) {
                acc[b] = fmaf(w, s_rot[b][col], acc[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < n_b) {
                dst[(blk0 + b) * qk + tid] = __float2half(acc[b]);
            }
        }
    } else {
        const int64_t bi = blockIdx.x;
        if (bi >= total_blocks) return;
        const int64_t b0 = bi % blocks_per_row;
        const int64_t r  = bi / blocks_per_row;
        const int64_t i1 = r % ne1;
        const int64_t i2 = (r / ne1) % ne2;
        const int64_t i3 = r / (ne1 * ne2);
        const char * row = static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3;
        const void * block = row + b0 * turbo_block_bytes<format>();

        __shared__ float s_rot[qk];
        s_rot[tid] = turbo_centroid<format>(turbo_index<format>(block, tid)) * turbo_scale<format>(block);
        __syncthreads();

        const float val = turbo_rotate_inverse_128<true>(s_rot, tid);
        dst[bi * qk + tid] = __float2half(val);
    }
}

template<int format, typename index_t>
static void launch_set_rows(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (total_blocks == 0) return;

    k_turbo_set_rows<format, index_t><<<static_cast<int>(total_blocks), qk, 0, stream>>>(
        static_cast<const float *>(src0->data), static_cast<const index_t *>(src1->data), dst->data,
        ne00, ne01, ne02, ne03, ne11, ne12,
        nb01 / sizeof(float), nb02 / sizeof(float), nb03 / sizeof(float),
        nb10 / sizeof(index_t), nb11 / sizeof(index_t), nb12 / sizeof(index_t),
        nb1, nb2, nb3, nullptr, -1);
}

template<int format, int K, int L, typename Block, typename index_t>
static void launch_tcq_set_rows(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    constexpr int low_states = 1 << (L - K);
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (total_blocks == 0) return;
    k_turbo_tcq_set_rows<format, K, L, Block, index_t><<<static_cast<int>(total_blocks), low_states, 0, stream>>>(
        static_cast<const float *>(src0->data), static_cast<const index_t *>(src1->data), dst->data,
        ne00, ne01, ne02, ne03, ne11, ne12,
        nb01 / sizeof(float), nb02 / sizeof(float), nb03 / sizeof(float),
        nb10 / sizeof(index_t), nb11 / sizeof(index_t), nb12 / sizeof(index_t),
        nb1, nb2, nb3, nullptr, -1);
}

static int turbo_format_for_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_TURBO2_0: return 2;
        case GGML_TYPE_TURBO3_0: return 3;
        case GGML_TYPE_TURBO4_0: return 4;
        case GGML_TYPE_TURBO8_0: return 8;
        case GGML_TYPE_TURBO1_TCQ: return 11;
        case GGML_TYPE_TURBO2_TCQ: return 12;
        case GGML_TYPE_TURBO3_TCQ: return 13;
        default: return 0;
    }
}

void ggml_cuda_turbo_kv_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    ggml_cuda_turbo_kv_ensure_tables();
    const int format = turbo_format_for_type(dst->type);
    GGML_ASSERT(format != 0);

    if (src1->type == GGML_TYPE_I64) {
        if (format == 11) launch_tcq_set_rows<11, 1, 8, ggml_turbo1_tcq_block, int64_t>(src0, src1, dst, ctx.stream());
        else if (format == 12) launch_tcq_set_rows<12, 2, 8, ggml_turbo2_tcq_block, int64_t>(src0, src1, dst, ctx.stream());
        else if (format == 13) launch_tcq_set_rows<13, 3, 9, ggml_turbo3_tcq_block, int64_t>(src0, src1, dst, ctx.stream());
        else if (format == 2) launch_set_rows<2, int64_t>(src0, src1, dst, ctx.stream());
        else if (format == 3) launch_set_rows<3, int64_t>(src0, src1, dst, ctx.stream());
        else if (format == 4) launch_set_rows<4, int64_t>(src0, src1, dst, ctx.stream());
        else launch_set_rows<8, int64_t>(src0, src1, dst, ctx.stream());
    } else {
        if (format == 11) launch_tcq_set_rows<11, 1, 8, ggml_turbo1_tcq_block, int32_t>(src0, src1, dst, ctx.stream());
        else if (format == 12) launch_tcq_set_rows<12, 2, 8, ggml_turbo2_tcq_block, int32_t>(src0, src1, dst, ctx.stream());
        else if (format == 13) launch_tcq_set_rows<13, 3, 9, ggml_turbo3_tcq_block, int32_t>(src0, src1, dst, ctx.stream());
        else if (format == 2) launch_set_rows<2, int32_t>(src0, src1, dst, ctx.stream());
        else if (format == 3) launch_set_rows<3, int32_t>(src0, src1, dst, ctx.stream());
        else if (format == 4) launch_set_rows<4, int32_t>(src0, src1, dst, ctx.stream());
        else launch_set_rows<8, int32_t>(src0, src1, dst, ctx.stream());
    }
}

template<int format>
static void launch_quantize(
        const ggml_tensor * src,
        ggml_tensor * dst,
        cudaStream_t stream,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    GGML_ASSERT(src->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS == 0);
    GGML_ASSERT(src->nb[0] == sizeof(float));

    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int64_t total_blocks = ggml_nelements(src) / qk;
    if (total_blocks == 0) return;

    if constexpr (format <= 8) {
        k_turbo_set_rows<format, int32_t><<<static_cast<int>(total_blocks), qk, 0, stream>>>(
            static_cast<const float *>(src->data), nullptr, dst->data,
            src->ne[0], src->ne[1], src->ne[2], src->ne[3], 1, 1,
            src->nb[1] / sizeof(float), src->nb[2] / sizeof(float), src->nb[3] / sizeof(float),
            0, 0, 0, dst->nb[1], dst->nb[2], dst->nb[3],
            cdst_indirect, graph_cpynode_index);
    } else if constexpr (format == 11) {
        k_turbo_tcq_set_rows<11, 1, 8, ggml_turbo1_tcq_block, int32_t>
            <<<static_cast<int>(total_blocks), 1 << (8 - 1), 0, stream>>>(
                static_cast<const float *>(src->data), nullptr, dst->data,
                src->ne[0], src->ne[1], src->ne[2], src->ne[3], 1, 1,
                src->nb[1] / sizeof(float), src->nb[2] / sizeof(float), src->nb[3] / sizeof(float),
                0, 0, 0, dst->nb[1], dst->nb[2], dst->nb[3],
                cdst_indirect, graph_cpynode_index);
    } else if constexpr (format == 12) {
        k_turbo_tcq_set_rows<12, 2, 8, ggml_turbo2_tcq_block, int32_t>
            <<<static_cast<int>(total_blocks), 1 << (8 - 2), 0, stream>>>(
                static_cast<const float *>(src->data), nullptr, dst->data,
                src->ne[0], src->ne[1], src->ne[2], src->ne[3], 1, 1,
                src->nb[1] / sizeof(float), src->nb[2] / sizeof(float), src->nb[3] / sizeof(float),
                0, 0, 0, dst->nb[1], dst->nb[2], dst->nb[3],
                cdst_indirect, graph_cpynode_index);
    } else {
        k_turbo_tcq_set_rows<13, 3, 9, ggml_turbo3_tcq_block, int32_t>
            <<<static_cast<int>(total_blocks), 1 << (9 - 3), 0, stream>>>(
                static_cast<const float *>(src->data), nullptr, dst->data,
                src->ne[0], src->ne[1], src->ne[2], src->ne[3], 1, 1,
                src->nb[1] / sizeof(float), src->nb[2] / sizeof(float), src->nb[3] / sizeof(float),
                0, 0, 0, dst->nb[1], dst->nb[2], dst->nb[3],
                cdst_indirect, graph_cpynode_index);
    }
}

void * ggml_cuda_turbo_kv_quantize_fn(ggml_type dst_type) {
    // Ensure constant rotation/codebook tables are uploaded BEFORE CUDA Graph capture begins.
    ggml_cuda_turbo_kv_ensure_tables();
    switch (turbo_format_for_type(dst_type)) {
        case 2:  return (void *) k_turbo_set_rows<2, int32_t>;
        case 3:  return (void *) k_turbo_set_rows<3, int32_t>;
        case 4:  return (void *) k_turbo_set_rows<4, int32_t>;
        case 8:  return (void *) k_turbo_set_rows<8, int32_t>;
        case 11: return (void *) k_turbo_tcq_set_rows<11, 1, 8, ggml_turbo1_tcq_block, int32_t>;
        case 12: return (void *) k_turbo_tcq_set_rows<12, 2, 8, ggml_turbo2_tcq_block, int32_t>;
        case 13: return (void *) k_turbo_tcq_set_rows<13, 3, 9, ggml_turbo3_tcq_block, int32_t>;
        default: return nullptr;
    }
}

void ggml_cuda_turbo_kv_quantize(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * dst,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    ggml_cuda_turbo_kv_ensure_tables();
    switch (turbo_format_for_type(dst->type)) {
        case 2:  launch_quantize<2>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 3:  launch_quantize<3>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 4:  launch_quantize<4>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 8:  launch_quantize<8>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 11: launch_quantize<11>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 12: launch_quantize<12>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        case 13: launch_quantize<13>(src, dst, ctx.stream(), cdst_indirect, graph_cpynode_index); break;
        default: GGML_ABORT("%s: unsupported destination type %s\n", __func__, ggml_type_name(dst->type));
    }
}

template<int format>
static void launch_get_rows(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const dim3 blocks(int(ne00 / qk), int(ne10), int(ne11 * ne12));
    if (blocks.x == 0 || blocks.y == 0 || blocks.z == 0) return;
    k_turbo_get_rows<format><<<blocks, qk, 0, stream>>>(
        src0->data, static_cast<const int32_t *>(src1->data), static_cast<float *>(dst->data),
        ne00, ne01, ne10, ne11, ne12, nb01, nb02, nb03,
        nb1 / sizeof(float), nb2 / sizeof(float), nb3 / sizeof(float),
        nb10 / sizeof(int32_t), nb11 / sizeof(int32_t), nb12 / sizeof(int32_t));
}

void ggml_cuda_turbo_kv_get_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    ggml_cuda_turbo_kv_ensure_tables();
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    const int format = turbo_format_for_type(src0->type);
    GGML_ASSERT(format != 0);
    if (format == 2) launch_get_rows<2>(src0, src1, dst, ctx.stream());
    else if (format == 3) launch_get_rows<3>(src0, src1, dst, ctx.stream());
    else if (format == 4) launch_get_rows<4>(src0, src1, dst, ctx.stream());
    else if (format == 8) launch_get_rows<8>(src0, src1, dst, ctx.stream());
    else if (format == 11) launch_get_rows<11>(src0, src1, dst, ctx.stream());
    else if (format == 12) launch_get_rows<12>(src0, src1, dst, ctx.stream());
    else launch_get_rows<13>(src0, src1, dst, ctx.stream());
}

template<int format>
static void launch_dequantize_f16(
        const ggml_tensor * src,
        void * dst,
        cudaStream_t stream) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int64_t total_blocks = ggml_nelements(src) / qk;
    if (total_blocks == 0) return;
    const int grid = (format <= 8) ? int((total_blocks + 3) / 4) : int(total_blocks);
    k_turbo_dequantize_f16<format><<<grid, qk, 0, stream>>>(
        src->data, static_cast<half *>(dst),
        src->ne[0], src->ne[1], src->ne[2], src->ne[3],
        src->nb[1], src->nb[2], src->nb[3]);
}

void ggml_cuda_turbo_kv_dequantize_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst) {
    ggml_cuda_turbo_kv_ensure_tables();
    const int format = turbo_format_for_type(src->type);
    GGML_ASSERT(format != 0);
    GGML_ASSERT(src->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS == 0);

    switch (format) {
        case 2:  launch_dequantize_f16<2>(src, dst, ctx.stream());  break;
        case 3:  launch_dequantize_f16<3>(src, dst, ctx.stream());  break;
        case 4:  launch_dequantize_f16<4>(src, dst, ctx.stream());  break;
        case 8:  launch_dequantize_f16<8>(src, dst, ctx.stream());  break;
        case 11: launch_dequantize_f16<11>(src, dst, ctx.stream()); break;
        case 12: launch_dequantize_f16<12>(src, dst, ctx.stream()); break;
        case 13: launch_dequantize_f16<13>(src, dst, ctx.stream()); break;
        default: GGML_ABORT("unsupported turbo type");
    }
}

// Fast zero-rotation FP16 unpack: unpacks TurboKV blocks directly in rotated space
// (no Gaussian GEMV or FWHT!), saturating GDDR6X bandwidth at 5-10x faster than dequantize_f16.
template<int format>
static __global__ void __launch_bounds__(128)
k_turbo_unpack_rotated_f16(
        const void * __restrict__ src,
        half2 * __restrict__ dst_h2,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    constexpr int sz = turbo_codebook_size<format>();
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31
    const int64_t blocks_per_row = ne0 / qk;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;
    const int64_t bi             = int64_t(blockIdx.x) * 4 + warp_id;

    __shared__ float s_cb[sz];
    half cb_reg = __float2half(0.0f);
    if constexpr (format == 2 || format == 3 || format == 4) {
        cb_reg = __float2half_rn(turbo_centroid<format>(lane & (sz - 1)));
    } else {
        turbo_load_codebook<format>(s_cb, tid, 128);
        __syncthreads();
    }

    if (bi >= total_blocks) return;

    const int64_t b0 = bi % blocks_per_row;
    const int64_t r  = bi / blocks_per_row;
    const int64_t i1 = r % ne1;
    const int64_t i2 = (r / ne1) % ne2;
    const int64_t i3 = r / (ne1 * ne2);
    const char * row   = static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3;
    const void * block = row + b0 * turbo_block_bytes<format>();

    half2 out_h2[2];
    turbo_unpack_4_h2<format>(block, lane, cb_reg, s_cb, out_h2);
    dst_h2[bi * 64 + lane * 2 + 0] = out_h2[0];
    dst_h2[bi * 64 + lane * 2 + 1] = out_h2[1];
}

template<int format>
static void launch_unpack_rotated_f16(const ggml_tensor * src, void * dst, cudaStream_t stream) {
    const int64_t total_blocks = (src->ne[0] / GGML_TURBO_KV_BLOCK_ELEMENTS) * src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t n_ctas = (total_blocks + 3) / 4;
    if (n_ctas <= 0) return;
    k_turbo_unpack_rotated_f16<format><<<int(n_ctas), 128, 0, stream>>>(
        src->data,
        static_cast<half2 *>(dst),
        src->ne[0], src->ne[1], src->ne[2], src->ne[3],
        src->nb[1], src->nb[2], src->nb[3]);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_turbo_kv_unpack_rotated_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst) {
    ggml_cuda_turbo_kv_ensure_tables();
    const int format = turbo_format_for_type(src->type);
    switch (format) {
        case 2:  launch_unpack_rotated_f16<2>(src, dst, ctx.stream());  break;
        case 3:  launch_unpack_rotated_f16<3>(src, dst, ctx.stream());  break;
        case 4:  launch_unpack_rotated_f16<4>(src, dst, ctx.stream());  break;
        case 8:  launch_unpack_rotated_f16<8>(src, dst, ctx.stream());  break;
        case 11: launch_unpack_rotated_f16<11>(src, dst, ctx.stream()); break;
        case 12: launch_unpack_rotated_f16<12>(src, dst, ctx.stream()); break;
        case 13: launch_unpack_rotated_f16<13>(src, dst, ctx.stream()); break;
        default: GGML_ABORT("unsupported turbo type");
    }
}

template<bool is_tcq, bool is_inverse>
static __global__ void __launch_bounds__(128)
k_turbo_rotate_f32(
        const void * __restrict__ src,
        float * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int tid = threadIdx.x;
    const int64_t blocks_per_row = ne0 / qk;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;

    if constexpr (!is_tcq) {
        constexpr int B_TILE = 4;
        const int64_t blk0 = int64_t(blockIdx.x) * B_TILE;
        if (blk0 >= total_blocks) return;
        const int n_b = min(B_TILE, int(total_blocks - blk0));

        __shared__ float s_in[B_TILE][qk];
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < n_b) {
                const int64_t bi = blk0 + b;
                const int64_t b0 = bi % blocks_per_row;
                const int64_t r  = bi / blocks_per_row;
                const int64_t i1 = r % ne1;
                const int64_t i2 = (r / ne1) % ne2;
                const int64_t i3 = r / (ne1 * ne2);
                const float * rp = reinterpret_cast<const float *>(
                    static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3);
                s_in[b][tid] = rp[b0 * qk + tid];
            }
        }
        __syncthreads();

        float acc[B_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const float * mat_T = is_inverse ? d_turbo_rotation_inverse_T : d_turbo_rotation_forward_T;
#pragma unroll 8
        for (int col = 0; col < qk; ++col) {
            const float w = mat_T[col * qk + tid];
#pragma unroll
            for (int b = 0; b < B_TILE; ++b) {
                acc[b] = fmaf(w, s_in[b][col], acc[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B_TILE; ++b) {
            if (b < n_b) {
                dst[(blk0 + b) * qk + tid] = acc[b];
            }
        }
    } else {
        const int64_t bi = blockIdx.x;
        if (bi >= total_blocks) return;
        const int64_t b0 = bi % blocks_per_row;
        const int64_t r  = bi / blocks_per_row;
        const int64_t i1 = r % ne1;
        const int64_t i2 = (r / ne1) % ne2;
        const int64_t i3 = r / (ne1 * ne2);
        const float * rp = reinterpret_cast<const float *>(
            static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3);

        __shared__ float s_buf[qk];
        __shared__ float s_out[qk];
        s_buf[tid] = rp[b0 * qk + tid];
        __syncthreads();

        if constexpr (is_inverse) {
            dst[bi * qk + tid] = turbo_rotate_inverse_128<true>(s_buf, tid);
        } else {
            turbo_rotate_forward_128<true>(s_buf, s_out, tid);
            dst[bi * qk + tid] = s_out[tid];
        }
    }
}

void ggml_cuda_turbo_kv_rotate_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        float * dst,
        ggml_type kv_type,
        bool inverse) {
    ggml_cuda_turbo_kv_ensure_tables();
    const int format = turbo_format_for_type(kv_type);
    const bool is_tcq = (format > 8);
    const int64_t total_blocks = (src->ne[0] / GGML_TURBO_KV_BLOCK_ELEMENTS) * src->ne[1] * src->ne[2] * src->ne[3];
    if (total_blocks <= 0) return;

    if (is_tcq) {
        if (inverse) {
            k_turbo_rotate_f32<true, true><<<int(total_blocks), 128, 0, ctx.stream()>>>(
                src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3]);
        } else {
            k_turbo_rotate_f32<true, false><<<int(total_blocks), 128, 0, ctx.stream()>>>(
                src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3]);
        }
    } else {
        const int64_t n_ctas = (total_blocks + 3) / 4;
        if (inverse) {
            k_turbo_rotate_f32<false, true><<<int(n_ctas), 128, 0, ctx.stream()>>>(
                src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3]);
        } else {
            k_turbo_rotate_f32<false, false><<<int(n_ctas), 128, 0, ctx.stream()>>>(
                src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3]);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Direct Rotated-Domain TurboKV Flash Attention (Zero-Barrier Warp-Parallel +
// GQA Head Sharing + FlashDecoding Split-K, D = 128, 256, 384, 512)
// ============================================================================

static __device__ __forceinline__ float turbo_alibi_slope(uint32_t h, float max_bias, float m0, float m1, uint32_t n_head_log2) {
    if (max_bias <= 0.0f) return 1.0f;
    return powf(h < n_head_log2 ? m0 : m1, static_cast<float>(h < n_head_log2 ? h + 1 : 2 * (h - n_head_log2) + 1));
}

// Fast specialized D = 128 kernel with GQA head sharing (G_MAX=4 or G_MAX=8 for GQA>=8,
// halving KV HBM reads on Qwen4/Qwen3/Llama-3!) + deferred-exp online softmax + FlashDecoding Split-K.
template<int format_k, int format_v, int G_MAX = 4>
static __global__ void __launch_bounds__(128)
k_turbo_flash_attn_d128(
        const char * __restrict__ q_data,
        const char * __restrict__ k_data,
        const char * __restrict__ v_data,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        float * __restrict__ dst,
        float * __restrict__ partial_v,   // [n_q_heads_total * n_splits * 128] when n_splits > 1
        float2 * __restrict__ partial_ml, // [n_q_heads_total * n_splits] (m, l) when n_splits > 1
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap,
        int32_t ne01,
        int32_t ne02,
        int32_t ne03,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        int32_t ne11,
        int32_t ne12,
        size_t nb11,
        size_t nb12,
        size_t nb13,
        size_t nb21,
        size_t nb22,
        size_t nb23,
        int32_t ne33,
        size_t nb31,
        size_t nb33,
        int32_t n_idx,
        int32_t idx_ne2,
        int32_t idx_ne3,
        size_t idx_nb1,
        size_t idx_nb2,
        size_t idx_nb3,
        int32_t n_splits) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS; // 128
    constexpr int N_WARPS = 4;

    const int tid      = threadIdx.x; // 0..127
    const int warp_id  = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    const int query    = blockIdx.x;
    const int gqa_ratio = ne02 / ne12;
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_per_seq  = ne12 * n_groups_per_kv;
    const int sequence   = blockIdx.y / groups_per_seq;
    const int group_flat = blockIdx.y % groups_per_seq;
    const int kv_head    = group_flat / n_groups_per_kv;
    const int local_g    = group_flat % n_groups_per_kv;
    const int h0         = kv_head * gqa_ratio + local_g * G_MAX;
    const int g_cnt      = min(G_MAX, (kv_head + 1) * gqa_ratio - h0);
    const int split_idx  = blockIdx.z;

    if (query >= ne01 || sequence >= ne03 || g_cnt <= 0) return;

    __shared__ float s_buf[qk];
    __shared__ float s_q[G_MAX][qk];
    __shared__ float s_wm[N_WARPS];
    __shared__ float s_wl[N_WARPS];
    __shared__ float s_wv[N_WARPS][qk];
    __shared__ float s_cb_k[turbo_codebook_size<format_k>()];
    __shared__ float s_cb_v[turbo_codebook_size<format_v>()];

    turbo_load_codebook<format_k>(s_cb_k, tid, qk);
    turbo_load_codebook<format_v>(s_cb_v, tid, qk);

    // Step 1: Cooperatively pre-rotate Q for all g_cnt query heads ONCE and fold scale into q_reg.
    float q_reg[G_MAX][4];
    float slope[G_MAX];
    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        const float * q_ptr = reinterpret_cast<const float *>(
            q_data + sequence * nb03 + head * nb02 + query * nb01);
        s_buf[tid] = q_ptr[tid];
        __syncthreads();
        turbo_rotate_forward_128<(format_k > 8)>(s_buf, s_q[g], tid);
        q_reg[g][0] = s_q[g][lane * 4 + 0] * scale;
        q_reg[g][1] = s_q[g][lane * 4 + 1] * scale;
        q_reg[g][2] = s_q[g][lane * 4 + 2] * scale;
        q_reg[g][3] = s_q[g][lane * 4 + 3] * scale;
        slope[g]    = turbo_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);
    }

    float cb_k_reg = 0.0f;
    float cb_v_reg = 0.0f;
    if constexpr (format_k == 2 || format_k == 3 || format_k == 4) {
        cb_k_reg = s_cb_k[lane & (turbo_codebook_size<format_k>() - 1)];
    }
    if constexpr (format_v == 2 || format_v == 3 || format_v == 4) {
        cb_v_reg = s_cb_v[lane & (turbo_codebook_size<format_v>() - 1)];
    }

    const char * k_head = k_data + sequence * nb13 + kv_head * nb12;
    const char * v_head = v_data + sequence * nb23 + kv_head * nb22;
    const half * mask   = mask_data ? reinterpret_cast<const half *>(
        mask_data + (sequence % ne33) * nb33 + query * nb31) : nullptr;
    const int32_t * idx_row = kv_idx_data ? reinterpret_cast<const int32_t *>(
        kv_idx_data + (sequence % idx_ne3) * idx_nb3 + (kv_head % idx_ne2) * idx_nb2 + query * idx_nb1) : nullptr;

    const int n_total_keys   = idx_row ? n_idx : ne11;
    const int keys_per_split = (n_total_keys + n_splits - 1) / n_splits;
    const int k_begin = split_idx * keys_per_split;
    const int k_end   = min(n_total_keys, k_begin + keys_per_split);

    float m[G_MAX], l[G_MAX], v_acc[G_MAX][4];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
        v_acc[g][0] = 0.0f; v_acc[g][1] = 0.0f; v_acc[g][2] = 0.0f; v_acc[g][3] = 0.0f;
    }

    // Step 2: Zero-barrier warp-independent KV scan (4 keys in flight simultaneously).
    for (int iter = k_begin + warp_id; iter < k_end; iter += N_WARPS) {
        const int key = idx_row ? idx_row[iter] : iter;
        if (key < 0 || key >= ne11) {
            continue;
        }
        const float m_raw = mask ? __half2float(mask[key]) : 0.0f;
        if (mask && isinf(m_raw) && m_raw < 0.0f) {
            continue; // warp-uniform instant skip for masked/padded keys!
        }

        float kv[4], vv[4];
        turbo_unpack_4_cb_fast<format_k>(k_head + key * nb11, lane, cb_k_reg, s_cb_k, kv);
        turbo_unpack_4_cb_fast<format_v>(v_head + key * nb21, lane, cb_v_reg, s_cb_v, vv);

        for (int g = 0; g < g_cnt; ++g) {
            float dot = fmaf(q_reg[g][0], kv[0],
                        fmaf(q_reg[g][1], kv[1],
                        fmaf(q_reg[g][2], kv[2], q_reg[g][3] * kv[3])));
            float score = warp_reduce_sum(dot);
            if (logit_softcap != 0.0f) {
                score = logit_softcap * tanhf(score / logit_softcap);
            }
            if (mask) {
                score += slope[g] * m_raw;
            }

            // Deferred-exp online softmax: skips rescale __expf and 4x v_acc*=rescale on 95%+ of keys!
            if (score > m[g]) {
                const float rescale = (l[g] > 0.0f) ? __expf(m[g] - score) : 0.0f;
                m[g] = score;
                l[g] = fmaf(l[g], rescale, 1.0f);
                v_acc[g][0] = fmaf(v_acc[g][0], rescale, vv[0]);
                v_acc[g][1] = fmaf(v_acc[g][1], rescale, vv[1]);
                v_acc[g][2] = fmaf(v_acc[g][2], rescale, vv[2]);
                v_acc[g][3] = fmaf(v_acc[g][3], rescale, vv[3]);
            } else {
                const float weight = __expf(score - m[g]);
                l[g] += weight;
                v_acc[g][0] = fmaf(vv[0], weight, v_acc[g][0]);
                v_acc[g][1] = fmaf(vv[1], weight, v_acc[g][1]);
                v_acc[g][2] = fmaf(vv[2], weight, v_acc[g][2]);
                v_acc[g][3] = fmaf(vv[3], weight, v_acc[g][3]);
            }
        }
    }

    // Step 3: Cross-warp online-softmax merge per head, then either write split partial or finish output.
    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        if (lane == 0) {
            s_wm[warp_id] = m[g];
            s_wl[warp_id] = l[g];
        }
        s_wv[warp_id][lane * 4 + 0] = v_acc[g][0];
        s_wv[warp_id][lane * 4 + 1] = v_acc[g][1];
        s_wv[warp_id][lane * 4 + 2] = v_acc[g][2];
        s_wv[warp_id][lane * 4 + 3] = v_acc[g][3];
        __syncthreads();

        float m_all = -FLT_MAX * 0.5f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_wl[w] > 0.0f) m_all = fmaxf(m_all, s_wm[w]);
        }
        float l_all = 0.0f;
        float v_all = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_wl[w] > 0.0f) {
                const float ws = expf(s_wm[w] - m_all);
                l_all = fmaf(s_wl[w], ws, l_all);
                v_all = fmaf(s_wv[w][tid], ws, v_all);
            }
        }

        const int64_t qh_idx = (int64_t(sequence) * ne01 + query) * ne02 + head;
        if (n_splits > 1) {
            const int64_t p_idx = qh_idx * n_splits + split_idx;
            partial_v[p_idx * qk + tid] = v_all;
            if (tid == 0) {
                partial_ml[p_idx] = make_float2(m_all, l_all);
            }
        } else {
            if (sinks) {
                const float sink_v = sinks[head];
                const float new_max = (l_all > 0.0f) ? fmaxf(m_all, sink_v) : sink_v;
                const float rescale = (l_all > 0.0f) ? expf(m_all - new_max) : 0.0f;
                const float sw = expf(sink_v - new_max);
                l_all = fmaf(l_all, rescale, sw);
                v_all *= rescale;
            }
            s_buf[tid] = l_all > 0.0f ? (v_all / l_all) : 0.0f;
            __syncthreads();
            const float out_val = turbo_rotate_inverse_128<(format_v > 8)>(s_buf, tid);
            dst[qh_idx * qk + tid] = out_val;
        }
        __syncthreads();
    }
}

// Multi-block head-dimension kernel for D = 256 (N_BLK=2, G_MAX=4) and D = 384/512 (N_BLK=4, G_MAX=4).
// Uses compact half2 Q registers for N_BLK=4 so G_MAX=4 fits cleanly in registers (4x fewer KV loads
// on Gemma-4 D=512 global layers and 2x fewer on Qwen4-35B/Gemma-4 D=256 layers!) with direct sparse kv_idx.
template<int format_k_t, int format_v_t, int N_BLK_MAX, int G_MAX>
static __global__ void __launch_bounds__(128)
k_turbo_flash_attn_multi(
        const char * __restrict__ q_data,
        const char * __restrict__ k_data,
        const char * __restrict__ v_data,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        float * __restrict__ dst,
        float * __restrict__ partial_v,
        float2 * __restrict__ partial_ml,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap,
        int32_t n_blk_k_rt,
        int32_t n_blk_v_rt,
        int32_t format_k_rt,
        int32_t format_v_rt,
        int32_t ne01,
        int32_t ne02,
        int32_t ne03,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        int32_t ne11,
        int32_t ne12,
        size_t nb11,
        size_t nb12,
        size_t nb13,
        size_t nb21,
        size_t nb22,
        size_t nb23,
        int32_t ne33,
        size_t nb31,
        size_t nb33,
        int32_t n_idx,
        int32_t idx_ne2,
        int32_t idx_ne3,
        size_t idx_nb1,
        size_t idx_nb2,
        size_t idx_nb3,
        int32_t n_splits) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS; // 128
    constexpr int N_WARPS = 4;
    const int n_blk_k = n_blk_k_rt;
    const int n_blk_v = n_blk_v_rt;

    const int tid       = threadIdx.x; // 0..127
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int query     = blockIdx.x;
    const int gqa_ratio = ne02 / ne12;
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_per_seq  = ne12 * n_groups_per_kv;
    const int sequence   = blockIdx.y / groups_per_seq;
    const int group_flat = blockIdx.y % groups_per_seq;
    const int kv_head    = group_flat / n_groups_per_kv;
    const int local_g    = group_flat % n_groups_per_kv;
    const int h0         = kv_head * gqa_ratio + local_g * G_MAX;
    const int g_cnt      = min(G_MAX, (kv_head + 1) * gqa_ratio - h0);
    const int split_idx  = blockIdx.z;
    if (query >= ne01 || sequence >= ne03 || g_cnt <= 0) return;

    const int fk        = format_k_t != 0 ? format_k_t : format_k_rt;
    const int fv        = format_v_t != 0 ? format_v_t : format_v_rt;
    const bool is_tcq_k = fk > 8;
    const bool is_tcq_v = fv > 8;
    size_t k_blk_bytes;
    size_t v_blk_bytes;
    if constexpr (format_k_t != 0) k_blk_bytes = turbo_block_bytes<format_k_t>();
    else                           k_blk_bytes = turbo_block_bytes_rt(fk);
    if constexpr (format_v_t != 0) v_blk_bytes = turbo_block_bytes<format_v_t>();
    else                           v_blk_bytes = turbo_block_bytes_rt(fv);
    const int DV = n_blk_v * qk;

    __shared__ float s_buf[qk];
    __shared__ float s_rot[qk];
    __shared__ float s_wm[N_WARPS];
    __shared__ float s_wl[N_WARPS];
    __shared__ float s_wv[N_WARPS][qk];
    __shared__ float s_cb_k[turbo_codebook_size<format_k_t>()];
    __shared__ float s_cb_v[turbo_codebook_size<format_v_t>()];

    if constexpr (format_k_t != 0) turbo_load_codebook<format_k_t>(s_cb_k, tid, qk);
    else                           turbo_load_codebook_rt(fk, s_cb_k, tid, qk);
    if constexpr (format_v_t != 0) turbo_load_codebook<format_v_t>(s_cb_v, tid, qk);
    else                           turbo_load_codebook_rt(fv, s_cb_v, tid, qk);

    // Step 1: Pre-rotate Q sub-block by sub-block for g_cnt query heads and cache in registers.
    // Pack into half2 for N_BLK_MAX > 2 so G_MAX=4 fits in registers with zero spills.
    constexpr bool pack_q_h2 = (N_BLK_MAX > 2);
    half2 q_reg_h2[G_MAX][pack_q_h2 ? (N_BLK_MAX * 2) : 1];
    float q_reg_f[G_MAX][pack_q_h2 ? 1 : (N_BLK_MAX * 4)];
    float slope[G_MAX];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g < g_cnt) {
            const int head = h0 + g;
            const float * q_ptr = reinterpret_cast<const float *>(
                q_data + sequence * nb03 + head * nb02 + query * nb01);
#pragma unroll
            for (int b = 0; b < N_BLK_MAX; ++b) {
                if (b < n_blk_k) {
                    s_buf[tid] = q_ptr[b * qk + tid];
                    __syncthreads();
                    if (is_tcq_k) turbo_rotate_forward_128<true>(s_buf, s_rot, tid);
                    else          turbo_rotate_forward_128<false>(s_buf, s_rot, tid);
                    if constexpr (pack_q_h2) {
                        q_reg_h2[g][b * 2 + 0] = __floats2half2_rn(s_rot[lane * 4 + 0], s_rot[lane * 4 + 1]);
                        q_reg_h2[g][b * 2 + 1] = __floats2half2_rn(s_rot[lane * 4 + 2], s_rot[lane * 4 + 3]);
                    } else {
                        q_reg_f[g][b * 4 + 0] = s_rot[lane * 4 + 0];
                        q_reg_f[g][b * 4 + 1] = s_rot[lane * 4 + 1];
                        q_reg_f[g][b * 4 + 2] = s_rot[lane * 4 + 2];
                        q_reg_f[g][b * 4 + 3] = s_rot[lane * 4 + 3];
                    }
                    __syncthreads();
                }
            }
            slope[g] = turbo_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);
        }
    }

    float cb_k_reg = 0.0f;
    float cb_v_reg = 0.0f;
    if constexpr (format_k_t == 2 || format_k_t == 3 || format_k_t == 4) {
        cb_k_reg = s_cb_k[lane & (turbo_codebook_size<format_k_t>() - 1)];
    }
    if constexpr (format_v_t == 2 || format_v_t == 3 || format_v_t == 4) {
        cb_v_reg = s_cb_v[lane & (turbo_codebook_size<format_v_t>() - 1)];
    }

    const char * k_head = k_data + sequence * nb13 + kv_head * nb12;
    const char * v_head = v_data + sequence * nb23 + kv_head * nb22;
    const half * mask   = mask_data ? reinterpret_cast<const half *>(
        mask_data + (sequence % ne33) * nb33 + query * nb31) : nullptr;
    const int32_t * idx_row = kv_idx_data ? reinterpret_cast<const int32_t *>(
        kv_idx_data + (sequence % idx_ne3) * idx_nb3 + (kv_head % idx_ne2) * idx_nb2 + query * idx_nb1) : nullptr;

    const int n_total_keys   = idx_row ? n_idx : ne11;
    const int keys_per_split = (n_total_keys + n_splits - 1) / n_splits;
    const int k_begin = split_idx * keys_per_split;
    const int k_end   = min(n_total_keys, k_begin + keys_per_split);

    float m[G_MAX], l[G_MAX], v_acc[G_MAX][N_BLK_MAX * 4];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < N_BLK_MAX * 4; ++i) v_acc[g][i] = 0.0f;
    }

    // Step 2: Zero-barrier warp-independent KV scan sharing every K/V unpack across g_cnt heads.
    for (int iter = k_begin + warp_id; iter < k_end; iter += N_WARPS) {
        const int key = idx_row ? idx_row[iter] : iter;
        if (key < 0 || key >= ne11) continue;
        const float m_raw = mask ? __half2float(mask[key]) : 0.0f;
        if (mask && isinf(m_raw) && m_raw < 0.0f) continue;

        const char * k_row = k_head + key * nb11;
        float dot[G_MAX];
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) dot[g] = 0.0f;

#pragma unroll
        for (int b = 0; b < N_BLK_MAX; ++b) {
            if (b < n_blk_k) {
                float kv[4];
                if constexpr (format_k_t != 0) turbo_unpack_4_cb_fast<format_k_t>(k_row + b * k_blk_bytes, lane, cb_k_reg, s_cb_k, kv);
                else                           turbo_unpack_4_rt_cb(fk, k_row + b * k_blk_bytes, lane, s_cb_k, kv);
#pragma unroll
                for (int g = 0; g < G_MAX; ++g) {
                    if (g < g_cnt) {
                        if constexpr (pack_q_h2) {
                            const float2 q01 = __half22float2(q_reg_h2[g][b * 2 + 0]);
                            const float2 q23 = __half22float2(q_reg_h2[g][b * 2 + 1]);
                            dot[g] = fmaf(q01.x, kv[0],
                                     fmaf(q01.y, kv[1],
                                     fmaf(q23.x, kv[2],
                                     fmaf(q23.y, kv[3], dot[g]))));
                        } else {
                            dot[g] = fmaf(q_reg_f[g][b * 4 + 0], kv[0],
                                     fmaf(q_reg_f[g][b * 4 + 1], kv[1],
                                     fmaf(q_reg_f[g][b * 4 + 2], kv[2],
                                     fmaf(q_reg_f[g][b * 4 + 3], kv[3], dot[g]))));
                        }
                    }
                }
            }
        }

        float rescale[G_MAX], weight[G_MAX];
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g < g_cnt) {
                float score = warp_reduce_sum(dot[g]) * scale;
                if (logit_softcap != 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
                if (mask) score += slope[g] * m_raw;

                if (score > m[g]) {
                    rescale[g] = (l[g] > 0.0f) ? __expf(m[g] - score) : 0.0f;
                    weight[g]  = 1.0f;
                    m[g] = score;
                    l[g] = fmaf(l[g], rescale[g], 1.0f);
                } else {
                    rescale[g] = 1.0f;
                    weight[g]  = __expf(score - m[g]);
                    l[g] += weight[g];
                }
            }
        }

        const char * v_row = v_head + key * nb21;
#pragma unroll
        for (int b = 0; b < N_BLK_MAX; ++b) {
            if (b < n_blk_v) {
                float vv[4];
                if constexpr (format_v_t != 0) turbo_unpack_4_cb_fast<format_v_t>(v_row + b * v_blk_bytes, lane, cb_v_reg, s_cb_v, vv);
                else                           turbo_unpack_4_rt_cb(fv, v_row + b * v_blk_bytes, lane, s_cb_v, vv);
#pragma unroll
                for (int g = 0; g < G_MAX; ++g) {
                    if (g < g_cnt) {
                        v_acc[g][b * 4 + 0] = fmaf(v_acc[g][b * 4 + 0], rescale[g], vv[0] * weight[g]);
                        v_acc[g][b * 4 + 1] = fmaf(v_acc[g][b * 4 + 1], rescale[g], vv[1] * weight[g]);
                        v_acc[g][b * 4 + 2] = fmaf(v_acc[g][b * 4 + 2], rescale[g], vv[2] * weight[g]);
                        v_acc[g][b * 4 + 3] = fmaf(v_acc[g][b * 4 + 3], rescale[g], vv[3] * weight[g]);
                    }
                }
            }
        }
    }

    // Step 3: Cross-warp merge per head, sub-block by sub-block.
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        if (g >= g_cnt) break;
        const int head = h0 + g;
        if (lane == 0) {
            s_wm[warp_id] = m[g];
            s_wl[warp_id] = l[g];
        }
        __syncthreads();

        float m_all = -FLT_MAX * 0.5f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_wl[w] > 0.0f) m_all = fmaxf(m_all, s_wm[w]);
        }
        float w_scale[N_WARPS];
        float l_all = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            w_scale[w] = s_wl[w] > 0.0f ? expf(s_wm[w] - m_all) : 0.0f;
            l_all = fmaf(s_wl[w], w_scale[w], l_all);
        }

        float sink_rescale = 1.0f;
        float l_final = l_all;
        if (n_splits == 1 && sinks) {
            const float sink_v = sinks[head];
            const float new_max = (l_all > 0.0f) ? fmaxf(m_all, sink_v) : sink_v;
            sink_rescale = (l_all > 0.0f) ? expf(m_all - new_max) : 0.0f;
            l_final = fmaf(l_all, sink_rescale, expf(sink_v - new_max));
        }

        const int64_t qh_idx = (int64_t(sequence) * ne01 + query) * ne02 + head;
        if (n_splits > 1 && tid == 0) {
            partial_ml[qh_idx * n_splits + split_idx] = make_float2(m_all, l_all);
        }

#pragma unroll
        for (int b = 0; b < N_BLK_MAX; ++b) {
            if (b >= n_blk_v) break;
            s_wv[warp_id][lane * 4 + 0] = v_acc[g][b * 4 + 0];
            s_wv[warp_id][lane * 4 + 1] = v_acc[g][b * 4 + 1];
            s_wv[warp_id][lane * 4 + 2] = v_acc[g][b * 4 + 2];
            s_wv[warp_id][lane * 4 + 3] = v_acc[g][b * 4 + 3];
            __syncthreads();

            float v_all = 0.0f;
#pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                v_all = fmaf(s_wv[w][tid], w_scale[w], v_all);
            }

            if (n_splits > 1) {
                partial_v[(qh_idx * n_splits + split_idx) * DV + b * qk + tid] = v_all;
            } else {
                s_buf[tid] = l_final > 0.0f ? (v_all * sink_rescale / l_final) : 0.0f;
                __syncthreads();
                float out_val;
                if (is_tcq_v) out_val = turbo_rotate_inverse_128<true>(s_buf, tid);
                else          out_val = turbo_rotate_inverse_128<false>(s_buf, tid);
                dst[qh_idx * DV + b * qk + tid] = out_val;
            }
            __syncthreads();
        }
    }
}

// FlashDecoding Split-K final reducer: merges partial (m, l, v_rot) across n_splits,
// applies optional attention sinks, normalizes, and performs the inverse rotation ONCE per 128-element sub-block.
template<bool is_tcq_v>
static __global__ void __launch_bounds__(128)
k_turbo_flash_attn_reduce(
        const float * __restrict__ partial_v,
        const float2 * __restrict__ partial_ml,
        const float * __restrict__ sinks,
        float * __restrict__ dst,
        int32_t ne01,
        int32_t ne02,
        int32_t ne03,
        int32_t n_blk,
        int32_t n_splits) {
    constexpr int qk = GGML_TURBO_KV_BLOCK_ELEMENTS;
    const int tid      = threadIdx.x; // 0..127
    const int query    = blockIdx.x;
    const int sequence = blockIdx.y / ne02;
    const int head     = blockIdx.y % ne02;
    const int blk      = blockIdx.z;
    if (query >= ne01 || sequence >= ne03 || blk >= n_blk) return;

    const int D = n_blk * qk;
    const int64_t qh_idx = (int64_t(sequence) * ne01 + query) * ne02 + head;
    const float2 * ml_base = partial_ml + qh_idx * n_splits;
    const float *  v_base  = partial_v  + qh_idx * n_splits * D + blk * qk;

    float m_all = -FLT_MAX * 0.5f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ml_base[s];
        if (ml.y > 0.0f) m_all = fmaxf(m_all, ml.x);
    }
    float l_all = 0.0f;
    float v_all = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ml_base[s];
        if (ml.y > 0.0f) {
            const float ws = expf(ml.x - m_all);
            l_all = fmaf(ml.y, ws, l_all);
            v_all = fmaf(v_base[int64_t(s) * D + tid], ws, v_all);
        }
    }

    if (sinks) {
        const float sink_v = sinks[head];
        const float new_max = (l_all > 0.0f) ? fmaxf(m_all, sink_v) : sink_v;
        const float rescale = (l_all > 0.0f) ? expf(m_all - new_max) : 0.0f;
        l_all = fmaf(l_all, rescale, expf(sink_v - new_max));
        v_all *= rescale;
    }

    __shared__ float s_buf[qk];
    s_buf[tid] = l_all > 0.0f ? (v_all / l_all) : 0.0f;
    __syncthreads();

    dst[qh_idx * D + blk * qk + tid] = turbo_rotate_inverse_128<is_tcq_v>(s_buf, tid);
}

#if ESE_TURBO_KV_HAS_WMMA
// Native zero-scratch PTX mma.sync Tensor-Core FlashAttention prefill kernel for D = 128 and D = 256.
// Operates 100% natively in rotated space with ZERO full-context F16 VRAM scratch, ZERO K/V inverse
// rotations, GQA KV-head sharing (up to 4x fewer K/V unpacks & global loads), and zero-spill in-register
// softmax + FP16 m16n8k16 accumulation (matching ggml's fattn-mma-f16 Tensor Core pipeline).
template<int format_k_t, int format_v_t, int D>
static __global__ void __launch_bounds__(128, 2)
k_turbo_flash_attn_mma_prefill(
        const char * __restrict__ q_data,
        const char * __restrict__ k_data,
        const char * __restrict__ v_data,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        float * __restrict__ dst,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap,
        int32_t format_k_rt,
        int32_t format_v_rt,
        int32_t ne01,
        int32_t ne02,
        int32_t ne03,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        int32_t ne11,
        int32_t ne12,
        size_t nb11,
        size_t nb12,
        size_t nb13,
        size_t nb21,
        size_t nb22,
        size_t nb23,
        int32_t ne33,
        size_t nb31,
        size_t nb33,
        int32_t G_heads) {
#if defined(INT8_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int qk     = GGML_TURBO_KV_BLOCK_ELEMENTS; // 128
    constexpr int N_BLK  = D / qk;                       // 1 (D=128) or 2 (D=256)
    constexpr int D2     = D / 2;                        // 64 or 128 (in half2)
    constexpr int D2_PAD = D2 + 4;                       // 68 or 132 (16B-aligned, bank-conflict free)
    constexpr int BN     = 32;                           // 32 keys per tile (2 x 16)

    const int lane    = threadIdx.x;           // 0..31 (required by ggml_cuda_mma!)
    const int warp_id = threadIdx.y;           // 0..3
    const int tid     = warp_id * 32 + lane;   // 0..127

    const int q_warps    = 4 / G_heads;        // 1 (G=4), 2 (G=2), 4 (G=1)
    const int BM         = 16 * q_warps;       // 16, 32, or 64 queries per CTA
    const int n_h_groups = ne02 / G_heads;

    const int q0       = blockIdx.x * BM;
    const int sequence = blockIdx.y / n_h_groups;
    const int h_group  = blockIdx.y % n_h_groups;
    const int h_base   = h_group * G_heads;
    const int gqa      = ne02 / ne12;
    const int kv_head  = h_base / gqa;

    if (q0 >= ne01 || sequence >= ne03) return;
    const int n_q_tile = min(BM, ne01 - q0);

    const int qw   = warp_id / G_heads;
    const int hw   = warp_id % G_heads;
    const int q_w0 = q0 + qw * 16;
    const int head = h_base + hw;

    extern __shared__ char smem_raw[];
    constexpr int CB_K_SZ = (format_k_t != 0) ? turbo_codebook_size<format_k_t>() : 512;
    constexpr int CB_V_SZ = (format_v_t != 0) ? turbo_codebook_size<format_v_t>() : 512;
    half2 * s_q       = reinterpret_cast<half2 *>(smem_raw);
    half2 * s_kv      = s_q + 64 * D2_PAD;
    float * s_cb_k    = reinterpret_cast<float *>(s_kv + BN * D2_PAD);
    float * s_cb_v    = s_cb_k + CB_K_SZ;
    float * s_rot_in  = s_cb_v + CB_V_SZ;
    float * s_rot_out = s_rot_in + qk;

    if constexpr (format_k_t != 0) turbo_load_codebook<format_k_t>(s_cb_k, tid, 128);
    else                           turbo_load_codebook_rt(format_k_rt, s_cb_k, tid, 128);
    if constexpr (format_v_t != 0) turbo_load_codebook<format_v_t>(s_cb_v, tid, 128);
    else                           turbo_load_codebook_rt(format_v_rt, s_cb_v, tid, 128);
    __syncthreads();

    const half cb_k_reg = (format_k_t == 2 || format_k_t == 3 || format_k_t == 4)
        ? __float2half_rn(s_cb_k[lane & (CB_K_SZ - 1)]) : __float2half(0.0f);
    const half cb_v_reg = (format_v_t == 2 || format_v_t == 3 || format_v_t == 4)
        ? __float2half_rn(s_cb_v[lane & (CB_V_SZ - 1)]) : __float2half(0.0f);

    const bool is_tcq_k = (format_k_t != 0) ? (format_k_t > 8) : (format_k_rt > 8);
    const bool is_tcq_v = (format_v_t != 0) ? (format_v_t > 8) : (format_v_rt > 8);

    // Step 1: Pre-rotate all 64 (warp_id, row) Q vectors ONCE into FP16 half2 s_q.
    for (int row = 0; row < 64; ++row) {
        const int rw    = row >> 4;
        const int rr    = row & 15;
        const int r_q   = q0 + (rw / G_heads) * 16 + rr;
        const int r_h   = h_base + (rw % G_heads);
        half2 * dst_row = s_q + row * D2_PAD;
        if (r_q < ne01) {
            const char * q_ptr = q_data + sequence * nb03 + r_h * nb02 + r_q * nb01;
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                s_rot_in[tid] = reinterpret_cast<const float *>(q_ptr)[blk * qk + tid];
                __syncthreads();
                if (is_tcq_k) turbo_rotate_forward_128<true>(s_rot_in, s_rot_out, tid);
                else          turbo_rotate_forward_128<false>(s_rot_in, s_rot_out, tid);
                __syncthreads();
                if (tid < 64) {
                    dst_row[blk * 64 + tid] = __floats2half2_rn(s_rot_out[2 * tid], s_rot_out[2 * tid + 1]);
                }
                __syncthreads();
            }
        } else {
            if (tid < D2) {
                dst_row[tid] = make_half2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const char * k_head   = k_data + sequence * nb13 + kv_head * nb12;
    const char * v_head   = v_data + sequence * nb23 + kv_head * nb22;
    const char * mask_seq = mask_data ? (mask_data + (sequence % ne33) * nb33) : nullptr;
    const float  slope    = turbo_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);

    const size_t k_blk_bytes = (format_k_t != 0) ? turbo_block_bytes<format_k_t>() : turbo_block_bytes_rt(format_k_rt);
    const size_t v_blk_bytes = (format_v_t != 0) ? turbo_block_bytes<format_v_t>() : turbo_block_bytes_rt(format_v_rt);

    float m_row[2] = { -FLT_MAX * 0.5f, -FLT_MAX * 0.5f };
    float l_row[2] = { 0.0f, 0.0f };
    tile<16, 8, half2> o_acc[D / 16]; // 32 regs (D=128) or 64 regs (D=256) — ZERO spill!

    const half2 * q_warp = s_q + (warp_id * 16) * D2_PAD;
    const int r_local[2] = { lane >> 2, 8 + (lane >> 2) };
    const int q_abs_r[2] = { q_w0 + r_local[0], q_w0 + r_local[1] };

    // Step 2: Stream KV in BN = 32 key tiles (shared across all G_heads Q-heads!).
    for (int k0 = 0; k0 < ne11; k0 += BN) {
        const int n_k_tile = min(BN, ne11 - k0);
        bool tile_has_mask = false;

        if (mask_seq != nullptr) {
            int any_valid   = 0;
            int any_nonzero = 0;
            const int total_pairs = n_q_tile * n_k_tile;
            for (int idx = tid; idx < total_pairs; idx += 128) {
                const int ql = idx / n_k_tile;
                const int kl = idx % n_k_tile;
                const half mv = reinterpret_cast<const half *>(mask_seq + (q0 + ql) * nb31)[k0 + kl];
                const float mf = __half2float(mv);
                if (mf != 0.0f) {
                    any_nonzero = 1;
                }
                if (!(isinf(mf) && mf < 0.0f)) {
                    any_valid = 1;
                }
            }
            if (!__syncthreads_or(any_valid)) {
                continue;
            }
            tile_has_mask = (__syncthreads_or(any_nonzero) != 0);
        }

        // 2A: Cooperatively unpack 32 K rows (8 keys per warp) directly to half2 s_kv.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kl = warp_id * 8 + j;
            half2 * dst_k = s_kv + kl * D2_PAD;
            if (kl < n_k_tile) {
                const char * kptr = k_head + (k0 + kl) * nb11;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    if constexpr (format_k_t != 0) {
                        half2 kh[2];
                        turbo_unpack_4_h2<format_k_t>(kptr + blk * k_blk_bytes, lane, cb_k_reg, s_cb_k, kh);
                        dst_k[blk * 64 + lane * 2 + 0] = kh[0];
                        dst_k[blk * 64 + lane * 2 + 1] = kh[1];
                    } else {
                        float kv[4];
                        turbo_unpack_4_rt_cb(format_k_rt, kptr + blk * k_blk_bytes, lane, s_cb_k, kv);
                        dst_k[blk * 64 + lane * 2 + 0] = __floats2half2_rn(kv[0], kv[1]);
                        dst_k[blk * 64 + lane * 2 + 1] = __floats2half2_rn(kv[2], kv[3]);
                    }
                }
            } else {
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    dst_k[blk * 64 + lane * 2 + 0] = make_half2(0.0f, 0.0f);
                    dst_k[blk * 64 + lane * 2 + 1] = make_half2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        // 2B: PTX Tensor-Core S = Q_rot @ K_rot^T ([16 x D] x [D x 32] -> 2 x tile<16, 16, float> in registers!).
        tile<16, 16, float> s_c[2];
#pragma unroll
        for (int d2 = 0; d2 < D2; d2 += 8) {
            tile<16, 8, half2> q_a;
            load_ldmatrix(q_a, q_warp + d2, D2_PAD);
            tile<16, 8, half2> k_b0, k_b1;
            load_ldmatrix(k_b0, s_kv +  0 * D2_PAD + d2, D2_PAD);
            mma(s_c[0], q_a, k_b0);
            load_ldmatrix(k_b1, s_kv + 16 * D2_PAD + d2, D2_PAD);
            mma(s_c[1], q_a, k_b1);
        }

        // 2C: Zero-smem in-register online softmax (4-thread quad shuffle reduce!).
        float tile_max[2] = { -FLT_MAX * 0.5f, -FLT_MAX * 0.5f };
        const bool fast_unmasked = (!tile_has_mask) && (q_w0 + 15 < ne01) && (k0 + BN <= ne11);
        if (fast_unmasked) {
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int ri = (l >> 1) & 1;
                    float sc = s_c[kt].x[l] * scale;
                    if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(sc / logit_softcap);
                    tile_max[ri] = fmaxf(tile_max[ri], sc);
                    s_c[kt].x[l] = sc;
                }
            }
        } else {
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int ri    = (l >> 1) & 1;
                    const int q_abs = q_abs_r[ri];
                    const int k_abs = k0 + kt * 16 + ((l >> 2) << 3) + ((lane & 3) << 1) + (l & 1);
                    bool valid = (q_abs < ne01) && (k_abs < ne11);
                    float m_raw = 0.0f;
                    if (valid && tile_has_mask) {
                        const half mv = reinterpret_cast<const half *>(mask_seq + q_abs * nb31)[k_abs];
                        m_raw = __half2float(mv);
                        if (isinf(m_raw) && m_raw < 0.0f) valid = false;
                    }
                    float sc = -FLT_MAX * 0.5f;
                    if (valid) {
                        sc = s_c[kt].x[l] * scale;
                        if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(sc / logit_softcap);
                        if (tile_has_mask) sc += slope * m_raw;
                        tile_max[ri] = fmaxf(tile_max[ri], sc);
                    }
                    s_c[kt].x[l] = sc;
                }
            }
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            tile_max[ri] = fmaxf(tile_max[ri], __shfl_xor_sync(0xffffffffu, tile_max[ri], 1));
            tile_max[ri] = fmaxf(tile_max[ri], __shfl_xor_sync(0xffffffffu, tile_max[ri], 2));
        }

        float rescale[2] = { 1.0f, 1.0f };
        float p_sum[2]   = { 0.0f, 0.0f };
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            if (tile_max[ri] > -FLT_MAX * 0.25f) {
                const float new_max = fmaxf(m_row[ri], tile_max[ri]);
                rescale[ri] = (l_row[ri] > 0.0f) ? expf(m_row[ri] - new_max) : 0.0f;
                m_row[ri]   = new_max;
            }
        }

        tile<16, 8, half2> p_a[2];
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int ri = (l >> 1) & 1;
                float pv = 0.0f;
                if (tile_max[ri] > -FLT_MAX * 0.25f && s_c[kt].x[l] > -FLT_MAX * 0.25f) {
                    pv = expf(s_c[kt].x[l] - m_row[ri]);
                    p_sum[ri] += pv;
                }
                s_c[kt].x[l] = pv;
            }
            p_a[kt] = get_half2(s_c[kt]);
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            // Unconditional warp shuffles (rows within a warp may differ in tile_max validity!)
            p_sum[ri] += __shfl_xor_sync(0xffffffffu, p_sum[ri], 1);
            p_sum[ri] += __shfl_xor_sync(0xffffffffu, p_sum[ri], 2);
            if (tile_max[ri] > -FLT_MAX * 0.25f) {
                l_row[ri] = fmaf(l_row[ri], rescale[ri], p_sum[ri]);
            }
        }

        // Rescale o_acc directly in registers (ZERO smem, ZERO syncs!).
        const half2 sc0 = __float2half2_rn(rescale[0]);
        const half2 sc1 = __float2half2_rn(rescale[1]);
#pragma unroll
        for (int db = 0; db < D / 16; ++db) {
            o_acc[db].x[0] = __hmul2(o_acc[db].x[0], sc0);
            o_acc[db].x[1] = __hmul2(o_acc[db].x[1], sc1);
            o_acc[db].x[2] = __hmul2(o_acc[db].x[2], sc0);
            o_acc[db].x[3] = __hmul2(o_acc[db].x[3], sc1);
        }

        __syncthreads();

        // 2D: Cooperatively unpack 32 V rows (8 keys per warp) directly to half2 s_kv.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kl = warp_id * 8 + j;
            half2 * dst_v = s_kv + kl * D2_PAD;
            if (kl < n_k_tile) {
                const char * vptr = v_head + (k0 + kl) * nb21;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    if constexpr (format_v_t != 0) {
                        half2 vh[2];
                        turbo_unpack_4_h2<format_v_t>(vptr + blk * v_blk_bytes, lane, cb_v_reg, s_cb_v, vh);
                        dst_v[blk * 64 + lane * 2 + 0] = vh[0];
                        dst_v[blk * 64 + lane * 2 + 1] = vh[1];
                    } else {
                        float vv[4];
                        turbo_unpack_4_rt_cb(format_v_rt, vptr + blk * v_blk_bytes, lane, s_cb_v, vv);
                        dst_v[blk * 64 + lane * 2 + 0] = __floats2half2_rn(vv[0], vv[1]);
                        dst_v[blk * 64 + lane * 2 + 1] = __floats2half2_rn(vv[2], vv[3]);
                    }
                }
            } else {
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    dst_v[blk * 64 + lane * 2 + 0] = make_half2(0.0f, 0.0f);
                    dst_v[blk * 64 + lane * 2 + 1] = make_half2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        // 2E: PTX Tensor-Core O_rot += P @ V_rot directly into FP16 register accumulators!
#pragma unroll
        for (int db = 0; db < D / 16; ++db) {
            tile<16, 8, half2> v_b0, v_b1;
            load_ldmatrix_trans(v_b0, s_kv +  0 * D2_PAD + db * 8, D2_PAD);
            mma(o_acc[db], p_a[0], v_b0);
            load_ldmatrix_trans(v_b1, s_kv + 16 * D2_PAD + db * 8, D2_PAD);
            mma(o_acc[db], p_a[1], v_b1);
        }
        __syncthreads();
    }

    // Step 3: Normalize O_rot (applying optional attention sinks), stage into reused s_q,
    // then cooperatively inverse-rotate O ONCE and write dst.
    const float sink_v = sinks ? sinks[head] : 0.0f;
    float inv_l[2];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        float l_fin   = l_row[ri];
        float o_scale = 1.0f;
        if (sinks != nullptr) {
            const float new_max = (l_fin > 0.0f) ? fmaxf(m_row[ri], sink_v) : sink_v;
            const float rescale = (l_fin > 0.0f) ? expf(m_row[ri] - new_max) : 0.0f;
            l_fin   = fmaf(l_fin, rescale, expf(sink_v - new_max));
            o_scale = rescale;
        }
        inv_l[ri] = (l_fin > 0.0f) ? (o_scale / l_fin) : 0.0f;
    }

    half2 * s_o_w = s_q + (warp_id * 16) * D2_PAD;
    const int c4  = lane & 3;
#pragma unroll
    for (int db = 0; db < D / 16; ++db) {
        const float2 f0 = __half22float2(o_acc[db].x[0]);
        const float2 f1 = __half22float2(o_acc[db].x[1]);
        const float2 f2 = __half22float2(o_acc[db].x[2]);
        const float2 f3 = __half22float2(o_acc[db].x[3]);
        s_o_w[r_local[0] * D2_PAD + db * 8 + 0 + c4] = __floats2half2_rn(f0.x * inv_l[0], f0.y * inv_l[0]);
        s_o_w[r_local[1] * D2_PAD + db * 8 + 0 + c4] = __floats2half2_rn(f1.x * inv_l[1], f1.y * inv_l[1]);
        s_o_w[r_local[0] * D2_PAD + db * 8 + 4 + c4] = __floats2half2_rn(f2.x * inv_l[0], f2.y * inv_l[0]);
        s_o_w[r_local[1] * D2_PAD + db * 8 + 4 + c4] = __floats2half2_rn(f3.x * inv_l[1], f3.y * inv_l[1]);
    }
    __syncthreads();

    for (int row = 0; row < 64; ++row) {
        const int rw    = row >> 4;
        const int rr    = row & 15;
        const int r_q   = q0 + (rw / G_heads) * 16 + rr;
        const int r_h   = h_base + (rw % G_heads);
        if (r_q >= ne01) continue;
        const half2 * src_row = s_q + row * D2_PAD;
        const int64_t qh_idx  = (int64_t(sequence) * ne01 + r_q) * ne02 + r_h;
#pragma unroll
        for (int blk = 0; blk < N_BLK; ++blk) {
            const half2 h = src_row[blk * 64 + (tid >> 1)];
            s_rot_in[tid] = (tid & 1) ? __high2float(h) : __low2float(h);
            __syncthreads();
            const float out_val = is_tcq_v
                ? turbo_rotate_inverse_128<true>(s_rot_in, tid)
                : turbo_rotate_inverse_128<false>(s_rot_in, tid);
            dst[qh_idx * D + blk * qk + tid] = out_val;
            __syncthreads();
        }
    }
#else
    (void) q_data; (void) k_data; (void) v_data; (void) mask_data; (void) sinks; (void) dst;
    (void) scale; (void) max_bias; (void) m0; (void) m1; (void) n_head_log2; (void) logit_softcap;
    (void) format_k_rt; (void) format_v_rt; (void) ne01; (void) ne02; (void) ne03;
    (void) nb01; (void) nb02; (void) nb03; (void) ne11; (void) ne12;
    (void) nb11; (void) nb12; (void) nb13; (void) nb21; (void) nb22; (void) nb23;
    (void) ne33; (void) nb31; (void) nb33; (void) G_heads;
#endif
}

template<int format_k_t, int format_v_t>
static void launch_turbo_flash_attn_mma_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        int format_k_rt,
        int format_v_rt,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t gqa     = int32_t(q->ne[2] / k->ne[2]);
    const int32_t G_heads = (gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
    const int32_t BM      = 16 * (4 / G_heads);
    const int32_t n_hg    = int32_t(q->ne[2]) / G_heads;
    const dim3 blocks(int((q->ne[1] + BM - 1) / BM), int(n_hg * q->ne[3]), 1);
    const dim3 threads(32, 4, 1);

    constexpr size_t cb_k_sz = (format_k_t != 0) ? (size_t) turbo_codebook_size<format_k_t>() : 512u;
    constexpr size_t cb_v_sz = (format_v_t != 0) ? (size_t) turbo_codebook_size<format_v_t>() : 512u;
    constexpr size_t extra_f = (cb_k_sz + cb_v_sz + 256u) * sizeof(float);

    if (q->ne[0] == 128) {
        constexpr size_t smem_bytes = (64 + 32) * (64 + 4) * sizeof(half2) + extra_f;
        k_turbo_flash_attn_mma_prefill<format_k_t, format_v_t, 128><<<blocks, threads, smem_bytes, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            static_cast<float *>(dst->data),
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            format_k_rt, format_v_rt,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            G_heads);
    } else {
        constexpr size_t smem_bytes = (64 + 32) * (128 + 4) * sizeof(half2) + extra_f;
        CUDA_CHECK(cudaFuncSetAttribute(
            k_turbo_flash_attn_mma_prefill<format_k_t, format_v_t, 256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(smem_bytes)));
        k_turbo_flash_attn_mma_prefill<format_k_t, format_v_t, 256><<<blocks, threads, smem_bytes, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            static_cast<float *>(dst->data),
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            format_k_rt, format_v_rt,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            G_heads);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

static bool turbo_mma_prefill_supported(const ggml_tensor * dst) {
#if ESE_TURBO_KV_HAS_WMMA
    static const bool disable_mma = []() {
        const char * e = std::getenv("ESE_TURBO_KV_NO_MMA");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (disable_mma) return false;
    const int32_t precision = dst->op_params[3];
    if (precision == GGML_PREC_F32) return false;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < CC_TURING) return false;
    const ggml_tensor * q = dst->src[0];
    if (dst->src[5] != nullptr) return false; // sparse kv_idx uses direct O(n_idx) kernel (zero full-context scan!)
    if ((q->ne[0] != 128 && q->ne[0] != 256) || dst->src[2]->ne[0] != q->ne[0] || q->ne[1] <= 16) return false;

    // If native zero-scratch FA is explicitly required (e.g. unit tests or ESE_TURBO_KV_ZERO_SCRATCH=1)
    // OR if full-context F16 scratch would exceed our VRAM cap (min(128 MiB, free_vram/8) -> prevents
    // OOM on 8 GB cards during long-context TurboKV prefill!), dispatch the zero-scratch PTX mma.sync kernel.
    if (std::getenv("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN") != nullptr ||
        (std::getenv("ESE_TURBO_KV_ZERO_SCRATCH") != nullptr &&
         std::strcmp(std::getenv("ESE_TURBO_KV_ZERO_SCRATCH"), "1") == 0)) {
        return true;
    }
    static const size_t scratch_limit_bytes = []() -> size_t {
        const char * e = std::getenv("ESE_TURBO_KV_SCRATCH_LIMIT_MIB");
        if (e != nullptr) {
            const long mib = std::atol(e);
            if (mib >= 0) return (size_t) mib * 1024ULL * 1024ULL;
        }
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
            return std::min<size_t>(128ULL * 1024ULL * 1024ULL, free_vram / 8ULL);
        }
        return 128ULL * 1024ULL * 1024ULL;
    }();
    const size_t f16_scratch_bytes =
        ((size_t) ggml_nelements(dst->src[1]) + (size_t) ggml_nelements(dst->src[2])) * sizeof(half);
    return f16_scratch_bytes > scratch_limit_bytes;
#else
    (void) dst;
    return false;
#endif
}

bool ggml_cuda_turbo_kv_fattn_is_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * kv_idx = dst->src[5];
    const bool kv_idx_ok = (!kv_idx) || (kv_idx->type == GGML_TYPE_I32 && kv_idx->ne[1] >= q->ne[1]);
    const bool sparse_direct = (kv_idx != nullptr) && (mask == nullptr);
    const bool batch_ok = (q->ne[1] <= 16) || sparse_direct || turbo_mma_prefill_supported(dst);
    return q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        q->ne[0] >= GGML_TURBO_KV_BLOCK_ELEMENTS &&
        q->ne[0] <= 4 * GGML_TURBO_KV_BLOCK_ELEMENTS &&
        q->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS == 0 &&
        v->ne[0] >= GGML_TURBO_KV_BLOCK_ELEMENTS &&
        v->ne[0] <= 4 * GGML_TURBO_KV_BLOCK_ELEMENTS &&
        v->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS == 0 &&
        dst->ne[0] == v->ne[0] &&
        batch_ok && kv_idx_ok &&
        k->ne[0] == q->ne[0] &&
        turbo_format_for_type(k->type) != 0 && turbo_format_for_type(v->type) != 0 &&
        k->ne[1] == v->ne[1] && k->ne[2] == v->ne[2] && k->ne[3] == v->ne[3] &&
        q->ne[2] % k->ne[2] == 0 &&
        (!mask || (mask->type == GGML_TYPE_F16 &&
            mask->ne[0] >= k->ne[1] && mask->ne[1] >= q->ne[1]));
}

static int turbo_choose_splits(int n_base_ctas, int ne11, int nsm) {
    const int target_ctas = std::max(128, nsm * 4);
    if (ne11 < 512 || n_base_ctas >= target_ctas) return 1;
    int splits = (target_ctas + n_base_ctas - 1) / n_base_ctas;
    const int max_by_kv = std::max(1, ne11 / 256);
    splits = std::min(splits, std::min(64, max_by_kv));
    return std::max(1, splits);
}

template<int format_k, int format_v>
static void launch_turbo_flash_attn_d128(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_idx = dst->src[5];

    const int gqa_ratio = int(q->ne[2] / k->ne[2]);
    const bool use_g8 = (gqa_ratio >= 8);
    const int g_max = use_g8 ? 8 : 4;
    const int n_groups_per_kv = (gqa_ratio + g_max - 1) / g_max;
    const int groups_y = int(k->ne[2] * n_groups_per_kv * q->ne[3]);
    const int n_base_ctas = int(q->ne[1]) * groups_y;
    const int n_iter_keys = kv_idx ? int(kv_idx->ne[0]) : int(k->ne[1]);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits = turbo_choose_splits(n_base_ctas, n_iter_keys, nsm);

    ggml_cuda_pool_alloc<float>  partial_v(ctx.pool());
    ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
    if (n_splits > 1) {
        const size_t total_qh = size_t(q->ne[1]) * size_t(q->ne[2]) * size_t(q->ne[3]);
        partial_v.alloc(total_qh * size_t(n_splits) * GGML_TURBO_KV_BLOCK_ELEMENTS);
        partial_ml.alloc(total_qh * size_t(n_splits));
    }

    const dim3 blocks(int(q->ne[1]), groups_y, n_splits);
    if (use_g8) {
        k_turbo_flash_attn_d128<format_k, format_v, 8><<<blocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            kv_idx ? static_cast<const char *>(kv_idx->data) : nullptr,
            static_cast<float *>(dst->data),
            n_splits > 1 ? partial_v.get() : nullptr,
            n_splits > 1 ? partial_ml.get() : nullptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            kv_idx ? int32_t(kv_idx->ne[0]) : 0,
            kv_idx ? int32_t(kv_idx->ne[2]) : 1,
            kv_idx ? int32_t(kv_idx->ne[3]) : 1,
            kv_idx ? kv_idx->nb[1] : 0,
            kv_idx ? kv_idx->nb[2] : 0,
            kv_idx ? kv_idx->nb[3] : 0,
            n_splits);
    } else {
        k_turbo_flash_attn_d128<format_k, format_v, 4><<<blocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            kv_idx ? static_cast<const char *>(kv_idx->data) : nullptr,
            static_cast<float *>(dst->data),
            n_splits > 1 ? partial_v.get() : nullptr,
            n_splits > 1 ? partial_ml.get() : nullptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            kv_idx ? int32_t(kv_idx->ne[0]) : 0,
            kv_idx ? int32_t(kv_idx->ne[2]) : 1,
            kv_idx ? int32_t(kv_idx->ne[3]) : 1,
            kv_idx ? kv_idx->nb[1] : 0,
            kv_idx ? kv_idx->nb[2] : 0,
            kv_idx ? kv_idx->nb[3] : 0,
            n_splits);
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 rblocks(int(q->ne[1]), int(q->ne[2] * q->ne[3]), 1);
        k_turbo_flash_attn_reduce<(format_v > 8)><<<rblocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
            partial_v.get(), partial_ml.get(),
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            static_cast<float *>(dst->data),
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), 1, n_splits);
        CUDA_CHECK(cudaGetLastError());
    }
}

template<int format_k>
static void launch_turbo_flash_attn_d128_for_v(
        int format_v,
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap) {
    if (format_v == 2) launch_turbo_flash_attn_d128<format_k, 2>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (format_v == 3) launch_turbo_flash_attn_d128<format_k, 3>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (format_v == 4) launch_turbo_flash_attn_d128<format_k, 4>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (format_v == 8) launch_turbo_flash_attn_d128<format_k, 8>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (format_v == 11) launch_turbo_flash_attn_d128<format_k, 11>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (format_v == 12) launch_turbo_flash_attn_d128<format_k, 12>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else launch_turbo_flash_attn_d128<format_k, 13>(ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
}

template<int format_k_t, int format_v_t>
static void launch_turbo_flash_attn_multi_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        int format_k_rt,
        int format_v_rt,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_idx = dst->src[5];

    const int n_blk_k = int(q->ne[0] / GGML_TURBO_KV_BLOCK_ELEMENTS);
    const int n_blk_v = int(v->ne[0] / GGML_TURBO_KV_BLOCK_ELEMENTS);
    const int n_blk_max = std::max(n_blk_k, n_blk_v);
    const int gqa_ratio = int(q->ne[2] / k->ne[2]);
    const int g_max = 4;
    const int n_groups_per_kv = (gqa_ratio + g_max - 1) / g_max;
    const int groups_y = int(k->ne[2] * n_groups_per_kv * q->ne[3]);
    const int n_base_ctas = int(q->ne[1]) * groups_y;
    const int n_iter_keys = kv_idx ? int(kv_idx->ne[0]) : int(k->ne[1]);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits = turbo_choose_splits(n_base_ctas, n_iter_keys, nsm);

    ggml_cuda_pool_alloc<float>  partial_v(ctx.pool());
    ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
    if (n_splits > 1) {
        const size_t total_qh = size_t(q->ne[1]) * size_t(q->ne[2]) * size_t(q->ne[3]);
        partial_v.alloc(total_qh * size_t(n_splits) * size_t(v->ne[0]));
        partial_ml.alloc(total_qh * size_t(n_splits));
    }

    const dim3 blocks(int(q->ne[1]), groups_y, n_splits);
    if (n_blk_max <= 2) {
        k_turbo_flash_attn_multi<format_k_t, format_v_t, 2, 4><<<blocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            kv_idx ? static_cast<const char *>(kv_idx->data) : nullptr,
            static_cast<float *>(dst->data),
            n_splits > 1 ? partial_v.get() : nullptr,
            n_splits > 1 ? partial_ml.get() : nullptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            n_blk_k, n_blk_v, format_k_rt, format_v_rt,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            kv_idx ? int32_t(kv_idx->ne[0]) : 0,
            kv_idx ? int32_t(kv_idx->ne[2]) : 1,
            kv_idx ? int32_t(kv_idx->ne[3]) : 1,
            kv_idx ? kv_idx->nb[1] : 0,
            kv_idx ? kv_idx->nb[2] : 0,
            kv_idx ? kv_idx->nb[3] : 0,
            n_splits);
    } else {
        k_turbo_flash_attn_multi<format_k_t, format_v_t, 4, 4><<<blocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            kv_idx ? static_cast<const char *>(kv_idx->data) : nullptr,
            static_cast<float *>(dst->data),
            n_splits > 1 ? partial_v.get() : nullptr,
            n_splits > 1 ? partial_ml.get() : nullptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            n_blk_k, n_blk_v, format_k_rt, format_v_rt,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            kv_idx ? int32_t(kv_idx->ne[0]) : 0,
            kv_idx ? int32_t(kv_idx->ne[2]) : 1,
            kv_idx ? int32_t(kv_idx->ne[3]) : 1,
            kv_idx ? kv_idx->nb[1] : 0,
            kv_idx ? kv_idx->nb[2] : 0,
            kv_idx ? kv_idx->nb[3] : 0,
            n_splits);
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 rblocks(int(q->ne[1]), int(q->ne[2] * q->ne[3]), n_blk_v);
        const bool is_tcq_v = (format_v_t != 0 ? format_v_t : format_v_rt) > 8;
        if (is_tcq_v) {
            k_turbo_flash_attn_reduce<true><<<rblocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
                partial_v.get(), partial_ml.get(),
                sinks ? static_cast<const float *>(sinks->data) : nullptr,
                static_cast<float *>(dst->data),
                int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), n_blk_v, n_splits);
        } else {
            k_turbo_flash_attn_reduce<false><<<rblocks, GGML_TURBO_KV_BLOCK_ELEMENTS, 0, ctx.stream()>>>(
                partial_v.get(), partial_ml.get(),
                sinks ? static_cast<const float *>(sinks->data) : nullptr,
                static_cast<float *>(dst->data),
                int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), n_blk_v, n_splits);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_turbo_kv_flash_attn(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_turbo_kv_fattn_is_supported(dst));
    ggml_cuda_turbo_kv_ensure_tables();

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const uint32_t n_head = dst->src[0]->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));
    const float m0 = powf(2.0f, -max_bias / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const int format_k = turbo_format_for_type(dst->src[1]->type);
    const int format_v = turbo_format_for_type(dst->src[2]->type);

#if ESE_TURBO_KV_HAS_WMMA
    if (turbo_mma_prefill_supported(dst)) {
        if (format_k == format_v) {
            if (format_k == 2)       launch_turbo_flash_attn_mma_prefill<2, 2>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else if (format_k == 3)  launch_turbo_flash_attn_mma_prefill<3, 3>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else if (format_k == 4)  launch_turbo_flash_attn_mma_prefill<4, 4>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else if (format_k == 8)  launch_turbo_flash_attn_mma_prefill<8, 8>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else if (format_k == 11) launch_turbo_flash_attn_mma_prefill<11, 11>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else if (format_k == 12) launch_turbo_flash_attn_mma_prefill<12, 12>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else                     launch_turbo_flash_attn_mma_prefill<13, 13>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        } else {
            launch_turbo_flash_attn_mma_prefill<0, 0>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        }
        return;
    }
#endif

    if (dst->src[0]->ne[0] == GGML_TURBO_KV_BLOCK_ELEMENTS &&
        dst->src[2]->ne[0] == GGML_TURBO_KV_BLOCK_ELEMENTS) {
        if (format_k == 2) launch_turbo_flash_attn_d128_for_v<2>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 3) launch_turbo_flash_attn_d128_for_v<3>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 4) launch_turbo_flash_attn_d128_for_v<4>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 8) launch_turbo_flash_attn_d128_for_v<8>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 11) launch_turbo_flash_attn_d128_for_v<11>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 12) launch_turbo_flash_attn_d128_for_v<12>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else launch_turbo_flash_attn_d128_for_v<13>(format_v, ctx, dst, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        return;
    }

    // Multi-block head dimensions (D = 256, 384, 512): specialized matched pairs + generic mixed fallback.
    if (format_k == format_v) {
        if (format_k == 2)       launch_turbo_flash_attn_multi_impl<2, 2>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 3)  launch_turbo_flash_attn_multi_impl<3, 3>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 4)  launch_turbo_flash_attn_multi_impl<4, 4>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 8)  launch_turbo_flash_attn_multi_impl<8, 8>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 11) launch_turbo_flash_attn_multi_impl<11, 11>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (format_k == 12) launch_turbo_flash_attn_multi_impl<12, 12>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else                     launch_turbo_flash_attn_multi_impl<13, 13>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    } else {
        launch_turbo_flash_attn_multi_impl<0, 0>(ctx, dst, format_k, format_v, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    }
}
