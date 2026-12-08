#include "hadamard.cuh"
#include "dequantize.cuh"

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#include <intrin.h>
#include <ammintrin.h>
#include <nmmintrin.h>
#include <immintrin.h>
#include <stdlib.h>
static inline int popcount(uint32_t x) { return __popcnt(x); }
#else
static inline int popcount(uint32_t x) { return __builtin_popcount(x); }
#endif

#if !defined(GGML_USE_HIP)
template <int nh>
static __device__ __forceinline__ void hadamard_warp_butterfly_pair(float & a, float & b, int lane) {
    // Stage h = 1 (pair within thread):
    {
        const float u = a, v = b;
        a = u + v;
        b = u - v;
    }
    // Stages h = 2, 4, 8, 16, 32 (entirely within a 32-lane warp for nh >= 64):
    constexpr int max_mask = (nh >= 64 ? 16 : (nh / 4));
#pragma unroll
    for (int mask = 1; mask <= max_mask; mask <<= 1) {
        const float ap = __shfl_xor_sync(0xffffffff, a, mask, 32);
        const float bp = __shfl_xor_sync(0xffffffff, b, mask, 32);
        const bool hi  = (lane & mask) != 0;
        a = hi ? (ap - a) : (a + ap);
        b = hi ? (bp - b) : (b + bp);
    }
}
#endif

template <int nh, int h_start = 2>
static __device__ __forceinline__ void hadamard_butterfly(float * ys, int tid, float & scale) {
    constexpr float ksqrt2 = 0.707106781f;
    #pragma unroll
    for (int h = h_start; h < nh; h <<= 1) {
        __syncthreads();
        const int ii = tid/h, jj = tid%h;
        const int j  = 2*h*ii + jj;
        const float u = ys[j], v = ys[j+h];
        ys[j+0] = u + v;
        ys[j+h] = u - v;
        scale *= ksqrt2;
    }
}

static __device__ __forceinline__ void hadamard_quantize_q8_1_warp(
        float v, block_q8_1 * __restrict__ yq, int64_t ib, int lane) {
    float amax = fabsf(v);
    float sum  = v;
    amax = warp_reduce_max(amax);
    sum  = warp_reduce_sum(sum);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    yq[ib].qs[lane] = q;
    if (lane == 0) {
        reinterpret_cast<half &>(yq[ib].ds.x) = d;
        reinterpret_cast<half &>(yq[ib].ds.y) = sum;
    }
}

template <int nh>
static __global__ void hadamard_f32(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const float * x = (const float *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
          float * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    __shared__ float ys[nh];
    ys[2*tid+0] = x[2*tid+0] + x[2*tid+1];
    ys[2*tid+1] = x[2*tid+0] - x[2*tid+1];
    float scale = ksqrt2;

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    y[2*tid+0] = ys[2*tid+0] * scale;
    y[2*tid+1] = ys[2*tid+1] * scale;
}

template <int nh, bool before, bool emit_q8_1 = false, bool write_f32 = true>
static __global__ void hadamard_f32_signed(const float * __restrict__ x, float * __restrict__ y,
        const float * __restrict__ s, int nsigns, block_q8_1 * __restrict__ yq = nullptr) {

    const int i0  = blockIdx.x * nh;
    const int j0  = i0 % nsigns;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    x += i0;
    if constexpr (write_f32) {
        y += i0;
    }
    s += j0;

    float a, b;
    if constexpr (before) {
        a = x[2*tid + 0] * s[2*tid + 0];
        b = x[2*tid + 1] * s[2*tid + 1];
    } else {
        a = x[2*tid + 0];
        b = x[2*tid + 1];
    }

    float scale = 1.0f / sqrtf((float) nh);

#if !defined(GGML_USE_HIP)
    if constexpr (WARP_SIZE == 32 && nh >= 64) {
        hadamard_warp_butterfly_pair<nh>(a, b, lane);
        __shared__ float ys[nh];
        if constexpr (nh > 64) {
            ys[2*tid + 0] = a;
            ys[2*tid + 1] = b;
            float dummy_scale = 1.0f;
            hadamard_butterfly<nh, 64>(ys, tid, dummy_scale);
            __syncthreads();
            if constexpr (emit_q8_1) {
                const int warp_id = tid >> 5;
                const int64_t ib0 = (int64_t) blockIdx.x * (nh / QK8_1) + 2 * warp_id;
                const int idx0 = 2 * warp_id * 32 + lane;
                const int idx1 = idx0 + 32;
                float v0 = ys[idx0] * scale;
                float v1 = ys[idx1] * scale;
                if constexpr (!before) {
                    v0 *= s[idx0];
                    v1 *= s[idx1];
                }
                if constexpr (write_f32) {
                    y[idx0] = v0;
                    y[idx1] = v1;
                }
                hadamard_quantize_q8_1_warp(v0, yq, ib0 + 0, lane);
                hadamard_quantize_q8_1_warp(v1, yq, ib0 + 1, lane);
            } else {
                if constexpr (before) {
                    y[2*tid + 0] = ys[2*tid + 0] * scale;
                    y[2*tid + 1] = ys[2*tid + 1] * scale;
                } else {
                    y[2*tid + 0] = ys[2*tid + 0] * scale * s[2*tid + 0];
                    y[2*tid + 1] = ys[2*tid + 1] * scale * s[2*tid + 1];
                }
            }
        } else {
            // nh == 64: entire transform fits in 1 warp!
            if constexpr (emit_q8_1) {
                ys[2*tid + 0] = a;
                ys[2*tid + 1] = b;
                __syncwarp();
                const int64_t ib0 = (int64_t) blockIdx.x * 2;
                float v0 = ys[lane] * scale;
                float v1 = ys[32 + lane] * scale;
                if constexpr (!before) {
                    v0 *= s[lane];
                    v1 *= s[32 + lane];
                }
                if constexpr (write_f32) {
                    y[lane]      = v0;
                    y[32 + lane] = v1;
                }
                hadamard_quantize_q8_1_warp(v0, yq, ib0 + 0, lane);
                hadamard_quantize_q8_1_warp(v1, yq, ib0 + 1, lane);
            } else {
                if constexpr (before) {
                    y[2*tid + 0] = a * scale;
                    y[2*tid + 1] = b * scale;
                } else {
                    y[2*tid + 0] = a * scale * s[2*tid + 0];
                    y[2*tid + 1] = b * scale * s[2*tid + 1];
                }
            }
        }
        return;
    }
#endif
    {
        __shared__ float ys[nh];
        ys[2*tid + 0] = a + b;
        ys[2*tid + 1] = a - b;
        float sc = 0.707106781f;
        hadamard_butterfly<nh>(ys, tid, sc);
        __syncthreads();
        if constexpr (emit_q8_1) {
            const int warp_id = tid / WARP_SIZE;
            const int wlane   = tid % WARP_SIZE;
            if constexpr (WARP_SIZE == 32) {
                const int64_t ib0 = (int64_t) blockIdx.x * (nh / QK8_1) + 2 * warp_id;
                const int idx0 = 2 * warp_id * 32 + wlane;
                const int idx1 = idx0 + 32;
                float v0 = ys[idx0] * sc;
                float v1 = ys[idx1] * sc;
                if constexpr (!before) {
                    v0 *= s[idx0];
                    v1 *= s[idx1];
                }
                if constexpr (write_f32) {
                    y[idx0] = v0;
                    y[idx1] = v1;
                }
                hadamard_quantize_q8_1_warp(v0, yq, ib0 + 0, wlane);
                hadamard_quantize_q8_1_warp(v1, yq, ib0 + 1, wlane);
            }
        } else {
            if constexpr (before) {
                y[2*tid + 0] = ys[2*tid + 0] * sc;
                y[2*tid + 1] = ys[2*tid + 1] * sc;
            } else {
                y[2*tid + 0] = ys[2*tid + 0] * sc * s[2*tid + 0];
                y[2*tid + 1] = ys[2*tid + 1] * sc * s[2*tid + 1];
            }
        }
    }
}

template <int nh, bool before, bool emit_q8_1 = false, bool write_f32 = true>
static __global__ void hadamard_f32_loop_signed(const float * __restrict__ x, float * __restrict__ y,
        const float * __restrict__ s, int nsigns, block_q8_1 * __restrict__ yq = nullptr) {

    constexpr float ksqrt2 = 0.707106781f;

    const int i0  = blockIdx.x * nh;
    const int j0  = i0 % nsigns;
    const int tid = threadIdx.x;

    x += i0;
    if constexpr (write_f32) {
        y += i0;
    }
    s += j0;

    __shared__ float ys[nh];
    if constexpr (before) {
        for (int i = tid; i < nh/2; i += blockDim.x) {
            float u = x[2*i+0]*s[2*i+0], v = x[2*i+1]*s[2*i+1];
            ys[2*i+0] = u + v;
            ys[2*i+1] = u - v;
        }
    } else {
        for (int i = tid; i < nh/2; i += blockDim.x) {
            ys[2*i+0] = x[2*i+0] + x[2*i+1];
            ys[2*i+1] = x[2*i+0] - x[2*i+1];
        }
    }
    float scale = ksqrt2;
    for (int h = 2; h < nh; h <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
            const int ii = i/h, jj = i%h;
            const int j  = 2*h*ii + jj;
            const float u = ys[j], v = ys[j+h];
            ys[j+0] = u + v;
            ys[j+h] = u - v;
        }
        scale *= ksqrt2;
    }
    __syncthreads();

    if constexpr (emit_q8_1 && WARP_SIZE == 32) {
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int nwarps  = blockDim.x >> 5;
        for (int b = warp_id; b < nh / QK8_1; b += nwarps) {
            const int idx = b * QK8_1 + lane;
            float v = ys[idx] * scale;
            if constexpr (!before) {
                v *= s[idx];
            }
            if constexpr (write_f32) {
                y[idx] = v;
            }
            hadamard_quantize_q8_1_warp(v, yq, (int64_t) blockIdx.x * (nh / QK8_1) + b, lane);
        }
    } else if constexpr (before) {
        for (int i = tid; i < nh/2; i += blockDim.x) {
            y[2*i+0] = ys[2*i+0] * scale;
            y[2*i+1] = ys[2*i+1] * scale;
        }
    } else {
        for (int i = tid; i < nh/2; i += blockDim.x) {
            y[2*i+0] = ys[2*i+0] * scale * s[2*i+0];
            y[2*i+1] = ys[2*i+1] * scale * s[2*i+1];
        }
    }
}

template <int nh>
static __global__ void hadamard_f16(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const half * x = (const half *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
    float      * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    __shared__ float ys[nh];
    const float a = __half2float(x[2*tid + 0]);
    const float b = __half2float(x[2*tid + 1]);
    ys[2*tid + 0] = a + b;
    ys[2*tid + 1] = a - b;
    float scale = ksqrt2;

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    y[2*tid + 0] = ys[2*tid + 0] * scale;
    y[2*tid + 1] = ys[2*tid + 1] * scale;
}

template <int nh, int qk, void (*dequant)(const void *, int64_t, int, dfloat2&), bool qr2>
static __global__ void hadamard_quant(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const void * row_src = (const char *)src + i1*nb01 + i2*nb02 + i3*nb03;
    float * y = (float *)((const char *)dst + i1*nb1 + i2*nb2 + i3*nb3) + ic*nh;

    __shared__ float ys[nh];
    float scale = ksqrt2;

    if (!qr2) {
        const int abs_off = ic*nh + 2*tid;
        const int ib      = abs_off / qk;
        const int iqs     = abs_off % qk;
        dfloat2 v;
        dequant(row_src, ib, iqs, v);
        ys[2*tid + 0] = (float)v.x + (float)v.y;
        ys[2*tid + 1] = (float)v.x - (float)v.y;
    } else {
        constexpr int qk_half = qk/2;
        const int b     = tid / qk_half;
        const int iqs   = tid % qk_half;
        const int ib    = ic*(nh/qk) + b;
        dfloat2 v;
        dequant(row_src, ib, iqs, v);
        ys[b*qk + iqs + 0      ] = (float)v.x;
        ys[b*qk + iqs + qk_half] = (float)v.y;
        __syncthreads();
        const float a = ys[2*tid + 0];
        const float c = ys[2*tid + 1];
        __syncthreads();
        ys[2*tid + 0] = a + c;
        ys[2*tid + 1] = a - c;
    }

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    y[2*tid + 0] = ys[2*tid + 0] * scale;
    y[2*tid + 1] = ys[2*tid + 1] * scale;
}

// loop-based variant for block sizes whose pair count exceeds the per-block thread limit
// (e.g. the 4096 block size used by prism.hadamard folded models)
template <int nh>
static __global__ void hadamard_f32_loop(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;

    const float * x = (const float *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
          float * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    __shared__ float ys[nh];
    for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
        ys[2*i+0] = x[2*i+0] + x[2*i+1];
        ys[2*i+1] = x[2*i+0] - x[2*i+1];
    }
    float scale = ksqrt2;
    for (int h = 2; h < nh; h <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
            const int ii = i/h, jj = i%h;
            const int j  = 2*h*ii + jj;
            const float u = ys[j], v = ys[j+h];
            ys[j+0] = u + v;
            ys[j+h] = u - v;
        }
        scale *= ksqrt2;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
        y[2*i+0] = ys[2*i+0] * scale;
        y[2*i+1] = ys[2*i+1] * scale;
    }
}

static void hadamard_f32_cuda(int nh, const char * x, char * y, int ne0, int ne1, int ne2, int ne3,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    int nc = ne0/nh;
    int nrows = nc*ne1;
    dim3 num_blocks = dim3(nrows, ne2, ne3);
    switch (nh) {
        case   64: hadamard_f32<  64><<<num_blocks,   32, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case  128: hadamard_f32< 128><<<num_blocks,   64, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case  256: hadamard_f32< 256><<<num_blocks,  128, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case  512: hadamard_f32< 512><<<num_blocks,  256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case 1024: hadamard_f32< 1024><<<num_blocks, 512, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case 2048: hadamard_f32_loop<2048><<<num_blocks, 256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case 4096: hadamard_f32_loop<4096><<<num_blocks, 256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        default: GGML_ABORT("Unsupported Hadamard block size");
    }
}

template <bool emit_q8_1, bool write_f32>
static void hadamard_f32_signed_cuda_impl(int64_t nelem, int nh, int nsigns, bool before,
        const float * x, float * y, const float * s, block_q8_1 * yq, cudaStream_t stream) {
    GGML_ASSERT(nelem  % nh == 0);
    GGML_ASSERT(nsigns % nh == 0);
    dim3 num_blocks = dim3(nelem/nh, 1, 1);
    if (before) {
        switch (nh) {
            case   64: hadamard_f32_signed<  64, true, emit_q8_1, write_f32><<<num_blocks,  32, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  128: hadamard_f32_signed< 128, true, emit_q8_1, write_f32><<<num_blocks,  64, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  256: hadamard_f32_signed< 256, true, emit_q8_1, write_f32><<<num_blocks, 128, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  512: hadamard_f32_signed< 512, true, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 1024: hadamard_f32_signed<1024, true, emit_q8_1, write_f32><<<num_blocks, 512, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 2048: hadamard_f32_loop_signed<2048, true, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 4096: hadamard_f32_loop_signed<4096, true, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            default: GGML_ABORT("Unsupported Hadamard block size");
        }
    } else {
        switch (nh) {
            case   64: hadamard_f32_signed<  64, false, emit_q8_1, write_f32><<<num_blocks,  32, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  128: hadamard_f32_signed< 128, false, emit_q8_1, write_f32><<<num_blocks,  64, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  256: hadamard_f32_signed< 256, false, emit_q8_1, write_f32><<<num_blocks, 128, 0, stream>>>(x, y, s, nsigns, yq); break;
            case  512: hadamard_f32_signed< 512, false, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 1024: hadamard_f32_signed<1024, false, emit_q8_1, write_f32><<<num_blocks, 512, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 2048: hadamard_f32_loop_signed<2048, false, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            case 4096: hadamard_f32_loop_signed<4096, false, emit_q8_1, write_f32><<<num_blocks, 256, 0, stream>>>(x, y, s, nsigns, yq); break;
            default: GGML_ABORT("Unsupported Hadamard block size");
        }
    }
}

static void hadamard_f32_signed_cuda(int64_t nelem, int nh, int nsigns, bool before, const float * x, float * y, const float * s,
        cudaStream_t stream) {
    hadamard_f32_signed_cuda_impl<false, true>(nelem, nh, nsigns, before, x, y, s, nullptr, stream);
}

#define LAUNCH_HADAMARD_F16(NH) \
    hadamard_f16<NH><<<num_blocks, NH/2, 0, stream>>>( \
            (const char *)src->data, (char *)dst->data, src->ne[0], \
            src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3])

#define DISPATCH_HADAMARD_F16_NH \
    switch (nh) { \
        case  64: LAUNCH_HADAMARD_F16( 64); break; \
        case 128: LAUNCH_HADAMARD_F16(128); break; \
        case 256: LAUNCH_HADAMARD_F16(256); break; \
        case 512: LAUNCH_HADAMARD_F16(512); break; \
        default: GGML_ABORT("Unsupported Hadamard block size"); \
    }

#define LAUNCH_HADAMARD_QUANT(NH, DEQUANT, QK, QR2) \
    hadamard_quant<NH, QK, DEQUANT, QR2><<<num_blocks, NH/2, 0, stream>>>( \
            (const char *)src->data, (char *)dst->data, src->ne[0], \
            src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3])

#define DISPATCH_HADAMARD_QUANT_NH(DEQUANT, QK, QR2) \
    switch (nh) { \
        case  64: LAUNCH_HADAMARD_QUANT( 64, DEQUANT, QK, QR2); break; \
        case 128: LAUNCH_HADAMARD_QUANT(128, DEQUANT, QK, QR2); break; \
        case 256: LAUNCH_HADAMARD_QUANT(256, DEQUANT, QK, QR2); break; \
        case 512: LAUNCH_HADAMARD_QUANT(512, DEQUANT, QK, QR2); break; \
        default: GGML_ABORT("Unsupported Hadamard block size"); \
    }

void ggml_cuda_op_hadamard(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src, dst));

    const int nh = dst->op_params[0];
    GGML_ASSERT(dst->ne[0]%nh == 0);
    GGML_ASSERT(nh > 1 && popcount(nh) == 1);

    cudaStream_t stream = ctx.stream();

    if (dst->src[1]) {
        auto signs = dst->src[1];
        GGML_ASSERT(src->type == GGML_TYPE_F32);
        GGML_ASSERT(signs->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(signs) && ggml_is_contiguous(dst));
        GGML_ASSERT(src->ne[0] == signs->ne[0]);
        GGML_ASSERT(ggml_nrows(signs) == 1);
        bool before = dst->op_params[1];
        hadamard_f32_signed_cuda(ggml_nelements(src), nh, signs->ne[0], before,
                (const float *)src->data, (float *)dst->data, (const float *)signs->data, stream);
        return;
    }

    if (src->type == GGML_TYPE_F32) {
        hadamard_f32_cuda(nh, (const char *)src->data, (char *)dst->data,
                src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3], stream);
        return;
    }

    dim3 num_blocks((src->ne[0]/nh) * src->ne[1], src->ne[2], src->ne[3]);

    switch (src->type) {
        case GGML_TYPE_F16:    DISPATCH_HADAMARD_F16_NH;                                   break;
        case GGML_TYPE_Q8_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q8_0,   QK8_0,  false); break;
        case GGML_TYPE_Q4_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q4_0,   QK4_0,  true);  break;
        case GGML_TYPE_Q4_1:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q4_1,   QK4_1,  true);  break;
        case GGML_TYPE_Q5_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q5_0,   QK5_0,  true);  break;
        case GGML_TYPE_Q5_1:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q5_1,   QK5_1,  true);  break;
        case GGML_TYPE_Q6_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q6_0,   QK6_0,  true);  break;
        case GGML_TYPE_IQ4_NL: DISPATCH_HADAMARD_QUANT_NH(dequantize_iq4_nl, QK4_NL, true);  break;
        default:
            GGML_ABORT("hadamard: unsupported source type");
    }
}

bool ggml_cuda_op_hadamard_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_out, bool write_f32) {
    if (!q8_1_out || !dst || !dst->src[0] || !dst->src[1]) return false;
#if defined(GGML_USE_HIP)
    return false;
#else
    if (WARP_SIZE != 32) return false;
    const ggml_tensor * src   = dst->src[0];
    const ggml_tensor * signs = dst->src[1];
    if (dst->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || signs->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(src, dst)) return false;
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(signs) || !ggml_is_contiguous(dst)) return false;
    if (src->ne[0] != signs->ne[0] || ggml_nrows(signs) != 1) return false;
    const int nh = dst->op_params[0];
    if (nh < 64 || nh > 4096 || popcount(nh) != 1 || (dst->ne[0] % nh) != 0) return false;
    if ((dst->ne[0] % MATRIX_ROW_PADDING) != 0) return false;

    const bool before = dst->op_params[1] != 0;
    cudaStream_t stream = ctx.stream();
    if (write_f32) {
        hadamard_f32_signed_cuda_impl<true, true>(ggml_nelements(src), nh, signs->ne[0], before,
                (const float *) src->data, (float *) dst->data, (const float *) signs->data,
                (block_q8_1 *) q8_1_out, stream);
    } else {
        hadamard_f32_signed_cuda_impl<true, false>(ggml_nelements(src), nh, signs->ne[0], before,
                (const float *) src->data, (float *) dst->data, (const float *) signs->data,
                (block_q8_1 *) q8_1_out, stream);
    }
    return true;
#endif
}
