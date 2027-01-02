// SPDX-License-Identifier: MIT
/*
 * Hardware Texture Mapping Unit (TMU) Block-Compressed KV Cache for ESE CUDA:
 *   - GGML_TYPE_BC5_TMU: FWHT-128 + FP16 block scale + 4x BC5_SNORM (66 B / 128 elems, 4.125 b/e, 3.88x)
 *   - GGML_TYPE_BC6H:    Mode-11 PCA BC6H_SF16 signed FP16 HDR (16 B / 48 elems, 2.67 b/e raw / 3.00 b/e padded, 5.33x)
 *
 * Key hardware properties (verified on RTX 2080 SUPER sm_75, RTX 3060 Ti sm_86, RTX 3080 sm_86):
 *   - Uses cudaArray (cudaArraySurfaceLoadStore) + cudaSurfaceObject_t (surf2Dwrite<uint4>) +
 *     cudaTextureObject_t (cudaResViewFormatSignedBlockCompressed5 / 6H, cudaFilterModePoint,
 *     cudaReadModeElementType) for BIT-EXACT (0.000000e+00) zero-ALU hardware TMU decoding.
 *   - NEVER uses Pitch2D linear memory for BC5/BC6H (Pitch2D ignores cudaResourceViewDesc).
 *   - True single-copy VRAM via cuMemAddressReserve virtual address spans (0 duplicate linear DRAM!).
 *   - 100% CUDA Graph safe (persistent per-layer cudaArray/surf/tex + cdst_indirect offset resolution).
 */

#include "tmu-kv.cuh"
#include "mma_new.cuh"
#include "ggml-tmu-kv.h"
#include "../ggml-turbo-kv-internal.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define ESE_TMU_KV_HAS_MMA 1
#else
#define ESE_TMU_KV_HAS_MMA 0
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

// ============================================================================
// Constant Tables (shared deterministic FWHT-128 orthogonal sign vectors)
// ============================================================================

static __constant__ float d_tmu_signs1[128];
static __constant__ float d_tmu_signs2[128];
static __constant__ int   d_bc6h_w4[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

static void ggml_cuda_tmu_kv_ensure_tables(int device) {
    static std::mutex mutex;
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};

    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    std::lock_guard<std::mutex> lock(mutex);
    if (initialized[device]) {
        return;
    }

    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaMemcpyToSymbol(d_tmu_signs1, ggml_turbo_kv_tcq_signs1(), 128 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_tmu_signs2, ggml_turbo_kv_tcq_signs2(), 128 * sizeof(float)));
    initialized[device] = true;
}

static inline bool tmu_kv_mirror_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("ESE_TMU_KV_MIRROR");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

// ============================================================================
// RoPE-Safe Low-Frequency Bounding-Box + Participation-Ratio Sparse KV Config
// ============================================================================

static constexpr int     TMU_SPARSE_BLOCK_SIZE = 64;
static constexpr int     TMU_SPARSE_MAX_BLOCKS = 4096; // up to 256K tokens in shared memory
static constexpr int32_t TMU_BBOX_INIT_MIN_I   =  2139095039; // sortable-i32(+FLT_MAX)
static constexpr int32_t TMU_BBOX_INIT_MAX_I   = -2139095040; // sortable-i32(-FLT_MAX)

struct tmu_sparse_kv_cfg {
    bool  enabled       = false;
    bool  rope_filter   = true;
    bool  stats         = false;
    int   min_kv        = 1024;
    int   sink_blocks   = 2;
    int   recent_blocks = 4;
    int   k_min         = 16;
    int   k_max         = 64;
    float gamma         = 2.0f;
    float tau           = 0.5f;
    float beta          = 1.0f;
};

struct tmu_rope_mask_512 {
    uint64_t w[8];
};

struct tmu_sparse_dev_stats {
    unsigned long long calls;
    unsigned long long total_valid_blocks;
    unsigned long long kept_total_blocks;
    unsigned long long total_mid_blocks;
    unsigned long long kept_mid_blocks;
    unsigned long long sum_pr_x1000;
    unsigned long long max_pr_x1000;
    unsigned long long min_pr_x1000;
};

static tmu_sparse_dev_stats * g_tmu_sparse_stats[GGML_CUDA_MAX_DEVICES] = {};

static inline tmu_sparse_kv_cfg tmu_sparse_kv_get_cfg() {
    tmu_sparse_kv_cfg c;
    const char * en = std::getenv("ESE_TMU_SPARSE_KV");
    c.enabled = (en != nullptr && en[0] != '\0' && std::strcmp(en, "0") != 0);
    if (!c.enabled) return c;

    auto env_int = [](const char * k, int def) -> int {
        const char * v = std::getenv(k);
        return (v && v[0]) ? std::atoi(v) : def;
    };
    auto env_flt = [](const char * k, float def) -> float {
        const char * v = std::getenv(k);
        return (v && v[0]) ? static_cast<float>(std::atof(v)) : def;
    };
    c.rope_filter   = env_int("ESE_TMU_SPARSE_ROPE_FILTER", 1) != 0;
    c.stats         = env_int("ESE_TMU_SPARSE_STATS", 0) != 0;
    c.min_kv        = std::max(256, env_int("ESE_TMU_SPARSE_MIN_KV", 1024));
    c.sink_blocks   = std::max(1,   env_int("ESE_TMU_SPARSE_SINK", 2));
    c.recent_blocks = std::max(1,   env_int("ESE_TMU_SPARSE_RECENT", 4));
    c.k_min         = std::max(1,   env_int("ESE_TMU_SPARSE_KMIN", 16));
    c.k_max         = std::max(c.k_min, env_int("ESE_TMU_SPARSE_KMAX", 64));
    c.gamma         = std::max(0.1f, env_flt("ESE_TMU_SPARSE_GAMMA", 2.0f));
    c.tau           = std::max(0.05f, env_flt("ESE_TMU_SPARSE_TAU", 0.5f));
    c.beta          = std::max(0.0f, std::min(1.0f, env_flt("ESE_TMU_SPARSE_BETA", 1.0f)));
    return c;
}

static __device__ __forceinline__ int32_t tmu_f2si(float x) {
    if (!isfinite(x)) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? static_cast<int32_t>(u ^ 0x7fffffffu) : static_cast<int32_t>(u);
}

static __device__ __forceinline__ float tmu_si2f(int32_t s) {
    uint32_t u = static_cast<uint32_t>(s);
    u = (u & 0x80000000u) ? (u ^ 0x7fffffffu) : u;
    return __uint_as_float(u);
}

static __global__ void k_tmu_bbox_fill_init(
        int32_t * __restrict__ d_min_i,
        int32_t * __restrict__ d_max_i,
        int64_t n_elem) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elem) {
        d_min_i[i] = TMU_BBOX_INIT_MIN_I;
        d_max_i[i] = TMU_BBOX_INIT_MAX_I;
    }
}

static void tmu_sparse_maybe_report_stats(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    tmu_sparse_dev_stats * d_st = g_tmu_sparse_stats[device];
    if (!d_st) return;
    tmu_sparse_dev_stats h = {};
    ggml_cuda_set_device(device);
    if (cudaMemcpy(&h, d_st, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h.calls > 0) {
        const double inv_calls = 1.0 / static_cast<double>(h.calls);
        const double avg_valid = h.total_valid_blocks * inv_calls;
        const double avg_kept  = h.kept_total_blocks * inv_calls;
        const double avg_mid_t = h.total_mid_blocks * inv_calls;
        const double avg_mid_k = h.kept_mid_blocks * inv_calls;
        const double avg_pr    = (h.sum_pr_x1000 * inv_calls) / 1000.0;
        const double min_pr    = (h.min_pr_x1000 < 1000000000ULL) ? (h.min_pr_x1000 / 1000.0) : 0.0;
        const double max_pr    = h.max_pr_x1000 / 1000.0;
        const double pct       = (h.total_valid_blocks > 0)
            ? (100.0 * static_cast<double>(h.kept_total_blocks) / static_cast<double>(h.total_valid_blocks))
            : 100.0;
        fprintf(stderr,
            "TMU-SPARSE[dev=%d]: calls=%llu avg_kept_blocks=%.1f/%.1f (%.1f%%) avg_mid=%.1f/%.1f PR(avg=%.2f min=%.2f max=%.2f)\n",
            device, h.calls, avg_kept, avg_valid, pct, avg_mid_k, avg_mid_t, avg_pr, min_pr, max_pr);
        tmu_sparse_dev_stats z = {};
        z.min_pr_x1000 = ~0ULL;
        (void) cudaMemcpy(d_st, &z, sizeof(z), cudaMemcpyHostToDevice);
    }
}

// ============================================================================
// Persistent Per-Device cudaArray + Surface + Texture + Scale Registry
// ============================================================================

struct ggml_cuda_tmu_entry {
    int                 device            = -1;
    ggml_type           type              = GGML_TYPE_COUNT;
    uintptr_t           base_addr         = 0;
    size_t              nbytes            = 0;
    size_t              max_nbytes        = 0; // reserved virtual span for elastic growth (>= nbytes)
    int64_t             n_blocks          = 0; // BC5_TMU: 128-elem blocks; BC6H: 48-elem blocks
    int64_t             n_u4              = 0; // BC5_TMU: n_blocks * 4; BC6H: n_blocks
    uint32_t            width_u4          = 0; // power of 2 in [64 .. 8192]
    uint32_t            height_u4         = 0;
    uint32_t            width_shift       = 0;
    uint32_t            width_mask        = 0;
    cudaArray_t         arr               = nullptr;
    cudaSurfaceObject_t surf              = 0;
    cudaTextureObject_t tex               = 0;
    half *              d_scales          = nullptr; // BC5_TMU only (n_blocks halves)
    bool                is_virtual        = false;   // true = zero linear DRAM backing!
    bool                dirty_from_linear = false;   // non-virtual: host wrote linear memory
    size_t              array_bytes       = 0;
    size_t              scale_bytes       = 0;
    // RoPE-safe low-frequency bounding-box index (B=64 tokens/page) for adaptive sparse K decode:
    int32_t *           d_bbox_min_i      = nullptr; // [bbox_n_pages, bbox_n_head_kv, bbox_head_dim]
    int32_t *           d_bbox_max_i      = nullptr; // [bbox_n_pages, bbox_n_head_kv, bbox_head_dim]
    tmu_rope_mask_512   rope_safe_mask    = {};
    int32_t             bbox_head_dim     = 0;
    int32_t             bbox_n_head_kv    = 0;
    int32_t             bbox_n_rows       = 0;
    int32_t             bbox_n_pages      = 0;
    int32_t             rope_safe_dims    = 0;
    bool                bbox_valid        = false;
};

static std::mutex g_tmu_mutex;
static std::vector<ggml_cuda_tmu_entry *> g_tmu_entries[GGML_CUDA_MAX_DEVICES];

static void tmu_choose_grid_u4(
        int64_t n_u4,
        uint32_t & width_u4,
        uint32_t & height_u4,
        uint32_t & width_shift,
        uint32_t & width_mask) {
    const int64_t n = std::max<int64_t>(1, n_u4);
    uint32_t shift = 6; // 64
    if (n > 8388608LL) {
        shift = 13; // 8192 -> up to 8192 * 16384 * 16 = 2 GiB per single tensor
    } else if (n > 1048576LL) {
        shift = 12; // 4096 -> up to 1 GiB
    } else if (n > 65536LL) {
        shift = 10; // 1024 -> up to 256 MiB
    } else if (n > 1024LL) {
        shift = 8;  // 256
    }
    while (shift < 14 && ((n + (1LL << shift) - 1LL) >> shift) > 16384LL) {
        ++shift;
    }
    width_shift = shift;
    width_u4    = 1u << shift;
    width_mask  = width_u4 - 1u;
    height_u4   = static_cast<uint32_t>((n + width_u4 - 1) / width_u4);
    if (height_u4 == 0) height_u4 = 1;
}

static __global__ void k_tmu_fill_surface(
        cudaSurfaceObject_t surf,
        uint32_t width_u4,
        uint32_t height_u4,
        uint4 fill_val) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width_u4 && y < height_u4) {
        surf2Dwrite(fill_val, surf, static_cast<int>(x * sizeof(uint4)), static_cast<int>(y));
    }
}

static __global__ void k_tmu_linear_to_array_bc5(
        const uint8_t * __restrict__ src_linear,
        cudaSurfaceObject_t surf,
        half * __restrict__ d_scales,
        int64_t blk_start,
        int64_t n_blocks,
        uint32_t width_shift,
        uint32_t width_mask) {
    const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= n_blocks) return;

    const uint8_t * p = src_linear + bi * GGML_TMU_BC5_BLOCK_BYTES;
    const uint16_t sc_bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    const int64_t dst_blk = blk_start + bi;
    d_scales[dst_blk] = __ushort_as_half(sc_bits);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint8_t * bp = p + 2 + sub * 16;
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, bp +  0, 4);
        memcpy(&w1, bp +  4, 4);
        memcpy(&w2, bp +  8, 4);
        memcpy(&w3, bp + 12, 4);
        const int64_t u4_idx = dst_blk * 4 + sub;
        const int bx = static_cast<int>(u4_idx & width_mask);
        const int by = static_cast<int>(u4_idx >> width_shift);
        surf2Dwrite(make_uint4(w0, w1, w2, w3), surf, bx * static_cast<int>(sizeof(uint4)), by);
    }
}

static __global__ void k_tmu_array_to_linear_bc5(
        cudaSurfaceObject_t surf,
        const half * __restrict__ d_scales,
        uint8_t * __restrict__ dst_linear,
        int64_t blk_start,
        int64_t n_blocks,
        uint32_t width_shift,
        uint32_t width_mask) {
    const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= n_blocks) return;

    const int64_t src_blk = blk_start + bi;
    uint8_t * p = dst_linear + bi * GGML_TMU_BC5_BLOCK_BYTES;
    const uint16_t sc_bits = __half_as_ushort(d_scales[src_blk]);
    p[0] = static_cast<uint8_t>(sc_bits & 0xffu);
    p[1] = static_cast<uint8_t>(sc_bits >> 8);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int64_t u4_idx = src_blk * 4 + sub;
        const int bx = static_cast<int>(u4_idx & width_mask);
        const int by = static_cast<int>(u4_idx >> width_shift);
        uint4 v = surf2Dread<uint4>(surf, bx * static_cast<int>(sizeof(uint4)), by);
        uint8_t * bp = p + 2 + sub * 16;
        memcpy(bp +  0, &v.x, 4);
        memcpy(bp +  4, &v.y, 4);
        memcpy(bp +  8, &v.z, 4);
        memcpy(bp + 12, &v.w, 4);
    }
}

static __global__ void k_tmu_linear_to_array_bc6h(
        const uint4 * __restrict__ src_linear,
        cudaSurfaceObject_t surf,
        int64_t blk_start,
        int64_t n_blocks,
        uint32_t width_shift,
        uint32_t width_mask) {
    const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= n_blocks) return;

    const int64_t u4_idx = blk_start + bi;
    const int bx = static_cast<int>(u4_idx & width_mask);
    const int by = static_cast<int>(u4_idx >> width_shift);
    surf2Dwrite(src_linear[bi], surf, bx * static_cast<int>(sizeof(uint4)), by);
}

static __global__ void k_tmu_array_to_linear_bc6h(
        cudaSurfaceObject_t surf,
        uint4 * __restrict__ dst_linear,
        int64_t blk_start,
        int64_t n_blocks,
        uint32_t width_shift,
        uint32_t width_mask) {
    const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= n_blocks) return;

    const int64_t u4_idx = blk_start + bi;
    const int bx = static_cast<int>(u4_idx & width_mask);
    const int by = static_cast<int>(u4_idx >> width_shift);
    dst_linear[bi] = surf2Dread<uint4>(surf, bx * static_cast<int>(sizeof(uint4)), by);
}

static void tmu_zero_entry_on_stream(ggml_cuda_tmu_entry * e, cudaStream_t stream) {
    // BC5 zero block: e0=1, e1=0, all 16 3-bit indices = 1 -> decodes to exact 0.0f
    const uint4 fill_u4 = (e->type == GGML_TYPE_BC5_TMU)
        ? make_uint4(0x92490001u, 0x24924924u, 0x92490001u, 0x24924924u)
        : make_uint4(0u, 0u, 0u, 0u);
    const dim3 block(16, 16);
    const dim3 grid((e->width_u4 + 15u) / 16u, (e->height_u4 + 15u) / 16u);
    k_tmu_fill_surface<<<grid, block, 0, stream>>>(e->surf, e->width_u4, e->height_u4, fill_u4);
    if (e->d_scales != nullptr && e->scale_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(e->d_scales, 0, e->scale_bytes, stream));
    }
    if (e->d_bbox_min_i != nullptr && e->d_bbox_max_i != nullptr) {
        const int64_t n_elem = static_cast<int64_t>(e->bbox_n_pages) * e->bbox_n_head_kv * e->bbox_head_dim;
        if (n_elem > 0) {
            const int nblk = static_cast<int>((n_elem + 255) / 256);
            k_tmu_bbox_fill_init<<<nblk, 256, 0, stream>>>(e->d_bbox_min_i, e->d_bbox_max_i, n_elem);
        }
        e->bbox_valid = true;
    }
}

static void tmu_destroy_entry(ggml_cuda_tmu_entry * e) {
    if (!e) return;
    if (e->d_bbox_min_i != nullptr) {
        tmu_sparse_maybe_report_stats(e->device);
    }
    ggml_cuda_set_device(e->device);
    if (e->tex != 0)      CUDA_CHECK(cudaDestroyTextureObject(e->tex));
    if (e->surf != 0)     CUDA_CHECK(cudaDestroySurfaceObject(e->surf));
    if (e->arr != nullptr) CUDA_CHECK(cudaFreeArray(e->arr));
    if (e->d_scales != nullptr) CUDA_CHECK(cudaFree(e->d_scales));
    if (e->d_bbox_min_i != nullptr) CUDA_CHECK(cudaFree(e->d_bbox_min_i));
    if (e->d_bbox_max_i != nullptr) CUDA_CHECK(cudaFree(e->d_bbox_max_i));
    delete e;
}

static ggml_cuda_tmu_entry * tmu_create_entry_locked(
        int device,
        ggml_type type,
        void * base_ptr,
        size_t nbytes,
        bool is_virtual,
        size_t max_nbytes = 0) {
    GGML_ASSERT(ggml_cuda_tmu_kv_type_supported(type));
    const size_t type_size = (type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const size_t eff_max   = std::max(nbytes, max_nbytes);
    const int64_t n_blocks = std::max<int64_t>(1, static_cast<int64_t>(nbytes / type_size));
    const int64_t n_u4     = (type == GGML_TYPE_BC5_TMU) ? (n_blocks * 4) : n_blocks;
    const int64_t max_blks = std::max<int64_t>(n_blocks, static_cast<int64_t>(eff_max / type_size));
    const int64_t max_u4   = (type == GGML_TYPE_BC5_TMU) ? (max_blks * 4) : max_blks;

    uint32_t w = 0, h = 0, wshift = 0, wmask = 0;
    if (eff_max > nbytes) {
        uint32_t max_h = 0;
        tmu_choose_grid_u4(max_u4, w, max_h, wshift, wmask);
        h = std::max<uint32_t>(1u, static_cast<uint32_t>((n_u4 + w - 1) / w));
    } else {
        tmu_choose_grid_u4(n_u4, w, h, wshift, wmask);
    }

    ggml_cuda_set_device(device);

    cudaChannelFormatDesc ch_u4 = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
    cudaArray_t arr = nullptr;
    cudaError_t err = cudaMallocArray(&arr, &ch_u4, w, h, cudaArraySurfaceLoadStore);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        fprintf(stderr, "TMU-KV: cudaMallocArray(%u x %u uint4 = %.2f MiB) failed on GPU %d: %s\n",
                w, h, (double)w * h * 16.0 / (1024.0 * 1024.0), device, cudaGetErrorString(err));
        return nullptr;
    }

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;

    cudaSurfaceObject_t surf = 0;
    err = cudaCreateSurfaceObject(&surf, &res);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeArray(arr);
        return nullptr;
    }

    cudaTextureDesc tdesc = {};
    tdesc.addressMode[0]   = cudaAddressModeClamp;
    tdesc.addressMode[1]   = cudaAddressModeClamp;
    tdesc.filterMode       = cudaFilterModePoint;
    tdesc.readMode         = cudaReadModeElementType;
    tdesc.normalizedCoords = 0;

    cudaResourceViewDesc vdesc = {};
    vdesc.format = (type == GGML_TYPE_BC5_TMU)
        ? cudaResViewFormatSignedBlockCompressed5
        : cudaResViewFormatSignedBlockCompressed6H;
    vdesc.width  = static_cast<size_t>(w) * 4u;
    vdesc.height = static_cast<size_t>(h) * 4u;

    cudaTextureObject_t tex = 0;
    err = cudaCreateTextureObject(&tex, &res, &tdesc, &vdesc);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        cudaDestroySurfaceObject(surf);
        cudaFreeArray(arr);
        return nullptr;
    }

    half * d_scales = nullptr;
    size_t scale_bytes = 0;
    if (type == GGML_TYPE_BC5_TMU) {
        scale_bytes = static_cast<size_t>(n_blocks) * sizeof(half);
        err = cudaMalloc(&d_scales, scale_bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            cudaDestroyTextureObject(tex);
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(arr);
            return nullptr;
        }
    }

    auto * e = new ggml_cuda_tmu_entry();
    e->device            = device;
    e->type              = type;
    e->base_addr         = reinterpret_cast<uintptr_t>(base_ptr);
    e->nbytes            = nbytes;
    e->max_nbytes        = eff_max;
    e->n_blocks          = n_blocks;
    e->n_u4              = n_u4;
    e->width_u4          = w;
    e->height_u4         = h;
    e->width_shift       = wshift;
    e->width_mask        = wmask;
    e->arr               = arr;
    e->surf              = surf;
    e->tex               = tex;
    e->d_scales          = d_scales;
    e->is_virtual        = is_virtual;
    e->dirty_from_linear = false;
    e->array_bytes       = static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(uint4);
    e->scale_bytes       = scale_bytes;

    auto & vec = g_tmu_entries[device];
    vec.push_back(e);
    std::sort(vec.begin(), vec.end(), [](const ggml_cuda_tmu_entry * a, const ggml_cuda_tmu_entry * b) {
        return a->base_addr < b->base_addr;
    });
    return e;
}

static ggml_cuda_tmu_entry * tmu_find_entry_locked(int device, const void * ptr) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ptr == nullptr) return nullptr;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const auto & vec = g_tmu_entries[device];
    for (ggml_cuda_tmu_entry * e : vec) {
        const size_t span = std::max(e->nbytes, e->max_nbytes);
        if (addr >= e->base_addr && addr < e->base_addr + span) {
            return e;
        }
    }
    return nullptr;
}

static ggml_cuda_tmu_entry * tmu_ensure_entry(
        int device,
        const ggml_tensor * tensor,
        bool need_linear_sync,
        cudaStream_t stream) {
    GGML_ASSERT(tensor != nullptr && ggml_cuda_tmu_kv_type_supported(tensor->type));
    const ggml_tensor * root = tensor;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }

    ggml_cuda_tmu_entry * e = nullptr;
    bool do_sync = false;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        e = tmu_find_entry_locked(device, tensor->data);
        if (e == nullptr) {
            // Non-virtual linear CUDA buffer (e.g. unit tests): allocate a persistent shadow cudaArray
            // covering the full root tensor. Automatically freed when the CUDA buffer is destroyed.
            e = tmu_create_entry_locked(device, root->type, root->data, ggml_nbytes(root), /*is_virtual=*/false);
            GGML_ASSERT(e != nullptr);
            do_sync = need_linear_sync;
        } else if (!e->is_virtual && e->dirty_from_linear && need_linear_sync) {
            do_sync = true;
            e->dirty_from_linear = false;
        }
    }

    if (do_sync) {
        const int blocks = static_cast<int>((e->n_blocks + 255) / 256);
        if (e->type == GGML_TYPE_BC5_TMU) {
            k_tmu_linear_to_array_bc5<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(e->base_addr),
                e->surf, e->d_scales, 0, e->n_blocks, e->width_shift, e->width_mask);
        } else {
            k_tmu_linear_to_array_bc6h<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4 *>(e->base_addr),
                e->surf, 0, e->n_blocks, e->width_shift, e->width_mask);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return e;
}

bool ggml_cuda_tmu_kv_register_virtual(
        int device,
        ggml_type type,
        void * base_ptr,
        size_t nbytes,
        size_t * out_array_bytes,
        size_t * out_scale_bytes) {
    return ggml_cuda_tmu_kv_register_virtual_elastic(
        device, type, base_ptr, nbytes, nbytes, out_array_bytes, out_scale_bytes);
}

bool ggml_cuda_tmu_kv_register_virtual_elastic(
        int device,
        ggml_type type,
        void * base_ptr,
        size_t init_nbytes,
        size_t max_nbytes,
        size_t * out_array_bytes,
        size_t * out_scale_bytes) {
    ggml_cuda_tmu_kv_ensure_tables(device);
    std::lock_guard<std::mutex> lock(g_tmu_mutex);
    ggml_cuda_tmu_entry * e = tmu_create_entry_locked(
        device, type, base_ptr, init_nbytes, /*is_virtual=*/true, std::max(init_nbytes, max_nbytes));
    if (!e) return false;
    tmu_zero_entry_on_stream(e, cudaStreamPerThread);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (out_array_bytes) *out_array_bytes = e->array_bytes;
    if (out_scale_bytes) *out_scale_bytes = e->scale_bytes;
    return true;
}

extern "C" GGML_CALL bool ggml_cuda_tmu_kv_resize_virtual(
        int device,
        void * base_ptr,
        size_t new_nbytes,
        int32_t new_n_rows,
        size_t * out_array_bytes,
        size_t * out_scale_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || base_ptr == nullptr || new_nbytes == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_tmu_mutex);
    ggml_cuda_tmu_entry * e = tmu_find_entry_locked(device, base_ptr);
    if (!e || !e->is_virtual || new_nbytes > e->max_nbytes) {
        return false;
    }
    if (new_nbytes <= e->nbytes) {
        if (out_array_bytes) *out_array_bytes = e->array_bytes;
        if (out_scale_bytes) *out_scale_bytes = e->scale_bytes;
        return true;
    }

    const size_t  type_size    = (e->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const int64_t new_n_blocks = std::max<int64_t>(1, static_cast<int64_t>(new_nbytes / type_size));
    const int64_t new_n_u4     = (e->type == GGML_TYPE_BC5_TMU) ? (new_n_blocks * 4) : new_n_blocks;
    const uint32_t w           = e->width_u4;
    const uint32_t new_h       = std::max<uint32_t>(e->height_u4, static_cast<uint32_t>((new_n_u4 + w - 1) / w));

    ggml_cuda_set_device(device);

    cudaChannelFormatDesc ch_u4 = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
    cudaArray_t new_arr = nullptr;
    cudaError_t err = cudaMallocArray(&new_arr, &ch_u4, w, new_h, cudaArraySurfaceLoadStore);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = new_arr;

    cudaSurfaceObject_t new_surf = 0;
    err = cudaCreateSurfaceObject(&new_surf, &res);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeArray(new_arr);
        return false;
    }

    cudaTextureDesc tdesc = {};
    tdesc.addressMode[0]   = cudaAddressModeClamp;
    tdesc.addressMode[1]   = cudaAddressModeClamp;
    tdesc.filterMode       = cudaFilterModePoint;
    tdesc.readMode         = cudaReadModeElementType;
    tdesc.normalizedCoords = 0;

    cudaResourceViewDesc vdesc = {};
    vdesc.format = (e->type == GGML_TYPE_BC5_TMU)
        ? cudaResViewFormatSignedBlockCompressed5
        : cudaResViewFormatSignedBlockCompressed6H;
    vdesc.width  = static_cast<size_t>(w) * 4u;
    vdesc.height = static_cast<size_t>(new_h) * 4u;

    cudaTextureObject_t new_tex = 0;
    err = cudaCreateTextureObject(&new_tex, &res, &tdesc, &vdesc);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        cudaDestroySurfaceObject(new_surf);
        cudaFreeArray(new_arr);
        return false;
    }

    half * new_d_scales = nullptr;
    size_t new_scale_bytes = 0;
    if (e->type == GGML_TYPE_BC5_TMU) {
        new_scale_bytes = static_cast<size_t>(new_n_blocks) * sizeof(half);
        err = cudaMalloc(&new_d_scales, new_scale_bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            cudaDestroyTextureObject(new_tex);
            cudaDestroySurfaceObject(new_surf);
            cudaFreeArray(new_arr);
            return false;
        }
    }

    // Optional RoPE-safe sparse bounding-box resize (atomic: rollback on OOM)
    int32_t * new_d_min = nullptr;
    int32_t * new_d_max = nullptr;
    int32_t new_n_pages = e->bbox_n_pages;
    const bool resize_bbox = (e->d_bbox_min_i != nullptr && new_n_rows > e->bbox_n_rows &&
                              e->bbox_n_head_kv > 0 && e->bbox_head_dim > 0);
    if (resize_bbox) {
        new_n_pages = (new_n_rows + TMU_SPARSE_BLOCK_SIZE - 1) / TMU_SPARSE_BLOCK_SIZE;
        if (new_n_pages > TMU_SPARSE_MAX_BLOCKS) {
            new_n_pages = e->bbox_n_pages;
        } else if (new_n_pages > e->bbox_n_pages) {
            const size_t new_bbox_bytes = static_cast<size_t>(new_n_pages) * e->bbox_n_head_kv * e->bbox_head_dim * sizeof(int32_t);
            if (cudaMalloc(&new_d_min, new_bbox_bytes) != cudaSuccess ||
                cudaMalloc(&new_d_max, new_bbox_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                if (new_d_min) (void) cudaFree(new_d_min);
                if (new_d_max) (void) cudaFree(new_d_max);
                if (new_d_scales) (void) cudaFree(new_d_scales);
                cudaDestroyTextureObject(new_tex);
                cudaDestroySurfaceObject(new_surf);
                cudaFreeArray(new_arr);
                return false;
            }
        }
    }

    // Zero new array, then GPU-direct copy [0 .. old_h) bit-exact (width_u4 unchanged!)
    const dim3 blk(16, 16);
    const dim3 grd((w + 15u) / 16u, (new_h + 15u) / 16u);
    k_tmu_fill_surface<<<grd, blk, 0, cudaStreamPerThread>>>(new_surf, w, new_h, make_uint4(0u, 0u, 0u, 0u));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaMemcpy2DArrayToArray(
        new_arr, 0, 0,
        e->arr,  0, 0,
        static_cast<size_t>(w) * sizeof(uint4),
        e->height_u4,
        cudaMemcpyDeviceToDevice));

    if (new_d_scales != nullptr) {
        if (e->d_scales != nullptr && e->scale_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(new_d_scales, e->d_scales, e->scale_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        }
        if (new_scale_bytes > e->scale_bytes) {
            CUDA_CHECK(cudaMemsetAsync(
                reinterpret_cast<uint8_t *>(new_d_scales) + e->scale_bytes,
                0, new_scale_bytes - e->scale_bytes, cudaStreamPerThread));
        }
    }

    if (new_d_min != nullptr && new_d_max != nullptr) {
        const int64_t new_elems = static_cast<int64_t>(new_n_pages) * e->bbox_n_head_kv * e->bbox_head_dim;
        const int64_t old_elems = static_cast<int64_t>(e->bbox_n_pages) * e->bbox_n_head_kv * e->bbox_head_dim;
        const int nblk = static_cast<int>((new_elems + 255) / 256);
        k_tmu_bbox_fill_init<<<nblk, 256, 0, cudaStreamPerThread>>>(new_d_min, new_d_max, new_elems);
        if (old_elems > 0) {
            CUDA_CHECK(cudaMemcpyAsync(new_d_min, e->d_bbox_min_i, static_cast<size_t>(old_elems) * sizeof(int32_t), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            CUDA_CHECK(cudaMemcpyAsync(new_d_max, e->d_bbox_max_i, static_cast<size_t>(old_elems) * sizeof(int32_t), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));

    // Commit new handles & free old backing
    if (e->tex != 0) CUDA_CHECK(cudaDestroyTextureObject(e->tex));
    if (e->surf != 0) CUDA_CHECK(cudaDestroySurfaceObject(e->surf));
    if (e->arr != nullptr) CUDA_CHECK(cudaFreeArray(e->arr));
    if (e->d_scales != nullptr) CUDA_CHECK(cudaFree(e->d_scales));
    if (new_d_min != nullptr && new_d_max != nullptr) {
        CUDA_CHECK(cudaFree(e->d_bbox_min_i));
        CUDA_CHECK(cudaFree(e->d_bbox_max_i));
        e->d_bbox_min_i = new_d_min;
        e->d_bbox_max_i = new_d_max;
        e->bbox_n_pages = new_n_pages;
        e->bbox_n_rows  = new_n_rows;
    } else if (resize_bbox && new_n_rows > e->bbox_n_rows && new_n_pages == e->bbox_n_pages) {
        // Exceeded TMU_SPARSE_MAX_BLOCKS -> gracefully fall back to exact dense for this layer
        e->bbox_valid = false;
    }

    e->arr         = new_arr;
    e->surf        = new_surf;
    e->tex         = new_tex;
    e->d_scales    = new_d_scales;
    e->nbytes      = new_nbytes;
    e->n_blocks    = new_n_blocks;
    e->n_u4        = new_n_u4;
    e->height_u4   = new_h;
    e->array_bytes = static_cast<size_t>(w) * static_cast<size_t>(new_h) * sizeof(uint4);
    e->scale_bytes = new_scale_bytes;

    if (out_array_bytes) *out_array_bytes = e->array_bytes;
    if (out_scale_bytes) *out_scale_bytes = e->scale_bytes;
    return true;
}

void ggml_cuda_tmu_kv_unregister_range(int device, void * range_start, size_t range_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || range_start == nullptr || range_bytes == 0) {
        return;
    }
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(range_start);
    const uintptr_t r1 = r0 + range_bytes;
    std::vector<ggml_cuda_tmu_entry *> to_free;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        auto & vec = g_tmu_entries[device];
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](ggml_cuda_tmu_entry * e) {
            if (e->base_addr >= r0 && e->base_addr < r1) {
                to_free.push_back(e);
                return true;
            }
            return false;
        }), vec.end());
    }
    for (ggml_cuda_tmu_entry * e : to_free) {
        tmu_destroy_entry(e);
    }
}

void ggml_cuda_tmu_kv_clear_range(int device, void * range_start, size_t range_bytes, uint8_t value) {
    GGML_UNUSED(value);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || range_start == nullptr || range_bytes == 0) {
        return;
    }
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(range_start);
    const uintptr_t r1 = r0 + range_bytes;
    ggml_cuda_set_device(device);
    std::vector<ggml_cuda_tmu_entry *> hits;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        for (ggml_cuda_tmu_entry * e : g_tmu_entries[device]) {
            if (e->base_addr >= r0 && e->base_addr < r1) {
                hits.push_back(e);
            }
        }
    }
    for (ggml_cuda_tmu_entry * e : hits) {
        tmu_zero_entry_on_stream(e, cudaStreamPerThread);
    }
    if (!hits.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

void ggml_cuda_tmu_kv_memset_tensor(
        int device,
        ggml_tensor * tensor,
        uint8_t value,
        size_t offset,
        size_t size) {
    GGML_UNUSED(value);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
    if (!tensor) return;
    ggml_cuda_set_device(device);
    ggml_cuda_tmu_entry * e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        e = tmu_find_entry_locked(device, tensor->data);
    }
    if (e != nullptr) {
        tmu_zero_entry_on_stream(e, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

void ggml_cuda_tmu_kv_set_tensor(
        int device,
        ggml_tensor * tensor,
        const void * host_data,
        size_t offset,
        size_t size) {
    if (!tensor || !host_data || size == 0) return;
    ggml_cuda_set_device(device);
    ggml_cuda_tmu_entry * e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        e = tmu_find_entry_locked(device, tensor->data);
    }
    GGML_ASSERT(e != nullptr);

    const size_t type_size = (e->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const size_t base_off  = (reinterpret_cast<uintptr_t>(tensor->data) - e->base_addr) + offset;
    GGML_ASSERT(base_off % type_size == 0 && size % type_size == 0);
    const int64_t blk_start = static_cast<int64_t>(base_off / type_size);
    const int64_t n_blocks  = static_cast<int64_t>(size / type_size);

    void * d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, size));
    CUDA_CHECK(cudaMemcpyAsync(d_tmp, host_data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    const int blocks = static_cast<int>((n_blocks + 255) / 256);
    if (e->type == GGML_TYPE_BC5_TMU) {
        k_tmu_linear_to_array_bc5<<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint8_t *>(d_tmp), e->surf, e->d_scales,
            blk_start, n_blocks, e->width_shift, e->width_mask);
    } else {
        k_tmu_linear_to_array_bc6h<<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(d_tmp), e->surf,
            blk_start, n_blocks, e->width_shift, e->width_mask);
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaFree(d_tmp));
    if (e->d_bbox_min_i != nullptr) {
        // Raw host tensor upload bypassed k_tmu_bc5_write; fall back to exact dense until cache reset.
        e->bbox_valid = false;
    }
}

extern "C" GGML_CALL bool ggml_cuda_tmu_kv_configure_sparse_k(
        int device,
        void * base_ptr,
        int32_t head_dim,
        int32_t n_head_kv,
        int32_t n_rows,
        int32_t rope_dim,
        float rope_freq_base,
        float rope_freq_scale,
        bool is_neox_rope) {
    const tmu_sparse_kv_cfg cfg = tmu_sparse_kv_get_cfg();
    if (!cfg.enabled) return false;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || base_ptr == nullptr) return false;
    if (!(head_dim == 128 || head_dim == 256 || head_dim == 512) || n_head_kv <= 0 || n_rows <= 0) return false;

    const int32_t n_pages = (n_rows + TMU_SPARSE_BLOCK_SIZE - 1) / TMU_SPARSE_BLOCK_SIZE;
    if (n_pages <= 0 || n_pages > TMU_SPARSE_MAX_BLOCKS) return false;

    ggml_cuda_tmu_entry * e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        e = tmu_find_entry_locked(device, base_ptr);
    }
    if (!e || e->type != GGML_TYPE_BC5_TMU) return false;

    // Exact RoPE-safe low-frequency + NoPE subspace mask M:
    // I = {0 <= j < d_rope/2 : theta_j * freq_scale * (B - 1) < pi / 2}, M = RoPE(I) U [d_rope, head_dim)
    tmu_rope_mask_512 rmask = {};
    auto set_bit = [&](int d) {
        if (d >= 0 && d < head_dim && d < 512) {
            rmask.w[d >> 6] |= (1ULL << (d & 63));
        }
    };
    int32_t safe_cnt = 0;
    if (!cfg.rope_filter || rope_dim <= 0 || rope_freq_base <= 0.0f) {
        for (int d = 0; d < head_dim; ++d) {
            set_bit(d);
            ++safe_cnt;
        }
    } else {
        const double half_pi = 1.57079632679489661923;
        const double span    = static_cast<double>(TMU_SPARSE_BLOCK_SIZE - 1);
        const double fscale  = (rope_freq_scale > 0.0f) ? static_cast<double>(rope_freq_scale) : 1.0;
        const int    rdim    = std::min<int>(rope_dim, head_dim);
        const int    n_pairs = rdim / 2;
        for (int j = 0; j < n_pairs; ++j) {
            const double theta_j = std::pow(static_cast<double>(rope_freq_base), -2.0 * static_cast<double>(j) / static_cast<double>(rdim));
            if (theta_j * fscale * span < half_pi) {
                if (is_neox_rope) {
                    set_bit(j);
                    set_bit(j + n_pairs);
                } else {
                    set_bit(2 * j);
                    set_bit(2 * j + 1);
                }
                safe_cnt += 2;
            }
        }
        for (int d = rdim; d < head_dim; ++d) {
            set_bit(d);
            ++safe_cnt;
        }
        if (safe_cnt < 8) {
            const int j0 = std::max(0, n_pairs - 8);
            for (int j = j0; j < n_pairs; ++j) {
                if (is_neox_rope) { set_bit(j); set_bit(j + n_pairs); }
                else              { set_bit(2 * j); set_bit(2 * j + 1); }
            }
            safe_cnt = 0;
            for (int d = 0; d < head_dim; ++d) {
                if ((rmask.w[d >> 6] >> (d & 63)) & 1ULL) ++safe_cnt;
            }
        }
    }

    ggml_cuda_set_device(device);
    const int64_t n_elem = static_cast<int64_t>(n_pages) * n_head_kv * head_dim;
    const size_t  bytes  = static_cast<size_t>(n_elem) * sizeof(int32_t);

    if (e->d_bbox_min_i != nullptr) { CUDA_CHECK(cudaFree(e->d_bbox_min_i)); e->d_bbox_min_i = nullptr; }
    if (e->d_bbox_max_i != nullptr) { CUDA_CHECK(cudaFree(e->d_bbox_max_i)); e->d_bbox_max_i = nullptr; }

    int32_t * d_min = nullptr;
    int32_t * d_max = nullptr;
    if (cudaMalloc(&d_min, bytes) != cudaSuccess || cudaMalloc(&d_max, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (d_min) (void) cudaFree(d_min);
        if (d_max) (void) cudaFree(d_max);
        return false;
    }

    if (cfg.stats && g_tmu_sparse_stats[device] == nullptr) {
        tmu_sparse_dev_stats * d_st = nullptr;
        if (cudaMalloc(&d_st, sizeof(tmu_sparse_dev_stats)) == cudaSuccess) {
            tmu_sparse_dev_stats init_st = {};
            init_st.min_pr_x1000 = ~0ULL;
            CUDA_CHECK(cudaMemcpy(d_st, &init_st, sizeof(init_st), cudaMemcpyHostToDevice));
            g_tmu_sparse_stats[device] = d_st;
        } else {
            (void) cudaGetLastError();
        }
    }

    e->d_bbox_min_i   = d_min;
    e->d_bbox_max_i   = d_max;
    e->rope_safe_mask = rmask;
    e->bbox_head_dim  = head_dim;
    e->bbox_n_head_kv = n_head_kv;
    e->bbox_n_rows    = n_rows;
    e->bbox_n_pages   = n_pages;
    e->rope_safe_dims = safe_cnt;
    e->bbox_valid     = true;

    const int nblk = static_cast<int>((n_elem + 255) / 256);
    k_tmu_bbox_fill_init<<<nblk, 256, 0, cudaStreamPerThread>>>(e->d_bbox_min_i, e->d_bbox_max_i, n_elem);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));

    static bool logged_once[GGML_CUDA_MAX_DEVICES] = {};
    if (!logged_once[device]) {
        logged_once[device] = true;
        fprintf(stderr,
            "TMU-SPARSE[dev=%d]: enabled B=%d rope_filter=%d safe_dims=%d/%d (rope_dim=%d base=%.0f neox=%d) k=[%d..%d] sink=%d recent=%d gamma=%.2f tau=%.2f beta=%.2f bbox=%.2f MiB/layer\n",
            device, TMU_SPARSE_BLOCK_SIZE, cfg.rope_filter ? 1 : 0, safe_cnt, head_dim,
            rope_dim, rope_freq_base, is_neox_rope ? 1 : 0,
            cfg.k_min, cfg.k_max, cfg.sink_blocks, cfg.recent_blocks,
            cfg.gamma, cfg.tau, cfg.beta, (2.0 * static_cast<double>(bytes)) / (1024.0 * 1024.0));
    }
    return true;
}

void ggml_cuda_tmu_kv_get_tensor(
        int device,
        const ggml_tensor * tensor,
        void * host_data,
        size_t offset,
        size_t size) {
    if (!tensor || !host_data || size == 0) return;
    ggml_cuda_set_device(device);
    ggml_cuda_tmu_entry * e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        e = tmu_find_entry_locked(device, tensor->data);
    }
    GGML_ASSERT(e != nullptr);

    const size_t type_size = (e->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const size_t base_off  = (reinterpret_cast<uintptr_t>(tensor->data) - e->base_addr) + offset;
    GGML_ASSERT(base_off % type_size == 0 && size % type_size == 0);
    const int64_t blk_start = static_cast<int64_t>(base_off / type_size);
    const int64_t n_blocks  = static_cast<int64_t>(size / type_size);

    void * d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, size));
    const int blocks = static_cast<int>((n_blocks + 255) / 256);
    if (e->type == GGML_TYPE_BC5_TMU) {
        k_tmu_array_to_linear_bc5<<<blocks, 256, 0, cudaStreamPerThread>>>(
            e->surf, e->d_scales, static_cast<uint8_t *>(d_tmp),
            blk_start, n_blocks, e->width_shift, e->width_mask);
    } else {
        k_tmu_array_to_linear_bc6h<<<blocks, 256, 0, cudaStreamPerThread>>>(
            e->surf, static_cast<uint4 *>(d_tmp),
            blk_start, n_blocks, e->width_shift, e->width_mask);
    }
    CUDA_CHECK(cudaMemcpyAsync(host_data, d_tmp, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaFree(d_tmp));
}

void ggml_cuda_tmu_kv_mark_dirty_from_linear(int device, const ggml_tensor * tensor) {
    if (!tensor || !ggml_cuda_tmu_kv_type_supported(tensor->type)) return;
    std::lock_guard<std::mutex> lock(g_tmu_mutex);
    ggml_cuda_tmu_entry * e = tmu_find_entry_locked(device, tensor->data);
    if (e != nullptr && !e->is_virtual) {
        e->dirty_from_linear = true;
    }
}

// ============================================================================
// Device Helpers: Warp-Shuffle FWHT-128, Exact BC5_SNORM & BC6H Mode-11 Encoders
// ============================================================================

static __device__ __forceinline__ void tmu_fwht_128(float * s, int tid) {
    const int lane = tid & 31;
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
}

static __device__ __forceinline__ void tmu_rotate_forward_128(
        const float * src_s,
        float * dst_s,
        int tid) {
    dst_s[tid] = src_s[tid] * d_tmu_signs1[tid];
    __syncthreads();
    tmu_fwht_128(dst_s, tid);
    dst_s[tid] *= 0.08838834764831845f * d_tmu_signs2[tid];
    __syncthreads();
}

static __device__ __forceinline__ float tmu_rotate_inverse_128(float * buf_s, int tid) {
    buf_s[tid] *= d_tmu_signs2[tid];
    __syncthreads();
    tmu_fwht_128(buf_s, tid);
    return buf_s[tid] * (0.08838834764831845f * d_tmu_signs1[tid]);
}

static __device__ __forceinline__ int d_bc4_expand15(int e) {
    if (e == -128) e = -127;
    const int s = (e < 0);
    const int m = s ? -e : e;
    const int r = (m << 8) + (m << 1) + (m >> 6);
    return s ? -r : r;
}

static __device__ __forceinline__ int d_float_to_bc6h_s10(float f) {
    if (!isfinite(f)) f = 0.0f;
    const half h = __float2half_rn(f);
    const uint16_t bits = __half_as_ushort(h);
    const int sign = (bits >> 15) & 1;
    int mag = bits & 0x7fff;
    if (mag > 0x7bff) mag = 0x7bff;
    int u = (mag * 32 + 15) / 31;
    if (u > 0x7fff) u = 0x7fff;
    int q = (u * 511 + 16383) / 32767;
    if (q > 511) q = 511;
    return sign ? -q : q;
}

static __device__ __forceinline__ int d_bc6h_unq_s10(int x) {
    if (x == 0) return 0;
    const int s = (x < 0);
    const int mag = s ? -x : x;
    const int u = (mag >= 511) ? 0x7fff : (((mag << 15) + 0x4000) >> 9);
    return s ? -u : u;
}

static __device__ __forceinline__ float d_bc6h_finish_sf16(int v) {
    const uint16_t hb = (v < 0)
        ? static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(((-v) * 31) >> 5))
        : static_cast<uint16_t>((v * 31) >> 5);
    return __half2float(__ushort_as_half(hb));
}

// ============================================================================
// GPU Write Kernels (CPY & SET_ROWS -> surf2Dwrite<uint4> + d_scales)
// ============================================================================

template<typename index_t>
static __global__ void __launch_bounds__(128)
k_tmu_bbox_reset_block_starts(
        const index_t * __restrict__ src1,
        void * __restrict__ dst,
        int32_t * __restrict__ d_bbox_min_i,
        int32_t * __restrict__ d_bbox_max_i,
        int32_t bbox_head_dim,
        int32_t bbox_n_head_kv,
        int32_t bbox_n_pages,
        uintptr_t entry_base_addr,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne11, int64_t ne12,
        int64_t s10, int64_t s11, int64_t s12,
        int64_t nb1, int64_t nb2, int64_t nb3,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    constexpr int qk = GGML_TMU_BC5_BLOCK_ELEMENTS; // 128
    const int64_t block_index  = blockIdx.x;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (block_index >= total_blocks) return;

    const int64_t base = block_index * qk;
    const int64_t i03  = base / (ne00 * ne01 * ne02);
    const int64_t i02  = (base / (ne00 * ne01)) % ne02;
    const int64_t i01  = (base / ne00) % ne01;
    const int64_t i00  = base % ne00;
    const int64_t dst_row = src1 ? src1[i01 * s10 + (i02 % ne11) * s11 + (i03 % ne12) * s12] : i01;
    if (dst_row < 0) return;

    char * dst_base = (cdst_indirect != nullptr && graph_cpynode_index >= 0)
        ? cdst_indirect[graph_cpynode_index]
        : static_cast<char *>(dst);
    const int64_t byte_off =
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst_base) - entry_base_addr) +
        dst_row * nb1 + i02 * nb2 + i03 * nb3 +
        (i00 / qk) * static_cast<int64_t>(GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t blk_idx = byte_off / static_cast<int64_t>(GGML_TMU_BC5_BLOCK_BYTES);

    const int     n_blk_per_head = bbox_head_dim >> 7;
    const int64_t row_flat       = blk_idx / n_blk_per_head;
    const int64_t token_row      = row_flat / bbox_n_head_kv;
    if ((token_row & (TMU_SPARSE_BLOCK_SIZE - 1)) != 0) return;

    const int64_t page_id = token_row >> 6;
    if (page_id < 0 || page_id >= bbox_n_pages) return;
    const int sub_blk = static_cast<int>(blk_idx - row_flat * n_blk_per_head);
    const int kv_head = static_cast<int>(row_flat % bbox_n_head_kv);
    const int64_t boff = (page_id * bbox_n_head_kv + kv_head) * bbox_head_dim + sub_blk * 128 + threadIdx.x;
    d_bbox_min_i[boff] = TMU_BBOX_INIT_MIN_I;
    d_bbox_max_i[boff] = TMU_BBOX_INIT_MAX_I;
}

template<typename index_t>
static __global__ void __launch_bounds__(128)
k_tmu_bc5_write(
        const float * __restrict__ src0,
        const index_t * __restrict__ src1,
        void * __restrict__ dst,
        cudaSurfaceObject_t surf,
        half * __restrict__ d_scales,
        uintptr_t entry_base_addr,
        uint32_t width_shift,
        uint32_t width_mask,
        bool write_linear,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne11, int64_t ne12,
        int64_t s01, int64_t s02, int64_t s03,
        int64_t s10, int64_t s11, int64_t s12,
        int64_t nb1, int64_t nb2, int64_t nb3,
        char ** cdst_indirect,
        int graph_cpynode_index,
        int32_t * __restrict__ d_bbox_min_i,
        int32_t * __restrict__ d_bbox_max_i,
        int32_t bbox_head_dim,
        int32_t bbox_n_head_kv,
        int32_t bbox_n_pages) {
    constexpr int qk = GGML_TMU_BC5_BLOCK_ELEMENTS; // 128
    const int64_t block_index  = blockIdx.x;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (block_index >= total_blocks) return;

    const int64_t base = block_index * qk;
    const int64_t i03  = base / (ne00 * ne01 * ne02);
    const int64_t i02  = (base / (ne00 * ne01)) % ne02;
    const int64_t i01  = (base / ne00) % ne01;
    const int64_t i00  = base % ne00;
    const int64_t dst_row = src1 ? src1[i01 * s10 + (i02 % ne11) * s11 + (i03 % ne12) * s12] : i01;
    if (dst_row < 0) return;

    char * dst_base = (cdst_indirect != nullptr && graph_cpynode_index >= 0)
        ? cdst_indirect[graph_cpynode_index]
        : static_cast<char *>(dst);
    const float * src_block = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    const int64_t byte_off =
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst_base) - entry_base_addr) +
        dst_row * nb1 + i02 * nb2 + i03 * nb3 +
        (i00 / qk) * static_cast<int64_t>(GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t blk_idx = byte_off / static_cast<int64_t>(GGML_TMU_BC5_BLOCK_BYTES);

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3 (== BC5 sub-block 0..3)
    const int lane    = tid & 31;    // 0..31 (0..15 = R channel, 16..31 = G channel)
    const int lane16  = tid & 15;    // 0..15 (texel index within BC4 channel)

    __shared__ float s_val[qk];
    __shared__ float s_wmax[4];
    __shared__ float s_inv_scale;
    __shared__ uint16_t s_scale_bits;

    const float x_raw = src_block[tid];
    if (d_bbox_min_i != nullptr) {
        const int     n_blk_per_head = bbox_head_dim >> 7;
        const int64_t row_flat       = blk_idx / n_blk_per_head;
        const int     sub_blk        = static_cast<int>(blk_idx - row_flat * n_blk_per_head);
        const int     kv_head        = static_cast<int>(row_flat % bbox_n_head_kv);
        const int64_t token_row      = row_flat / bbox_n_head_kv;
        const int64_t page_id        = token_row >> 6;
        if (page_id >= 0 && page_id < bbox_n_pages) {
            const int64_t boff = (page_id * bbox_n_head_kv + kv_head) * bbox_head_dim + sub_blk * 128 + tid;
            const int32_t si   = tmu_f2si(x_raw);
            atomicMin(&d_bbox_min_i[boff], si);
            atomicMax(&d_bbox_max_i[boff], si);
        }
    }
    s_val[tid] = x_raw * d_tmu_signs1[tid];
    __syncthreads();
    tmu_fwht_128(s_val, tid);

    const float y = s_val[tid] * (0.08838834764831845f * d_tmu_signs2[tid]);
    float wmax = fabsf(y);
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, mask));
    }
    if (lane == 0) s_wmax[warp_id] = wmax;
    __syncthreads();

    if (tid == 0) {
        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        if (amax > 0.0f && isfinite(amax)) {
            const half sc_h = __float2half_rn(amax);
            const float sc_f = __half2float(sc_h);
            s_scale_bits = __half_as_ushort(sc_h);
            s_inv_scale  = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
        } else {
            s_scale_bits = 0u;
            s_inv_scale  = 0.0f;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t lo32 = 0u, hi32 = 0u;
    if (inv_scale == 0.0f) {
        lo32 = 0x92490001u;
        hi32 = 0x24924924u;
    } else {
        const float nv = fmaxf(-1.0f, fminf(1.0f, y * inv_scale));
        float vmin = nv, vmax = nv;
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, mask));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, mask));
        }
        int e0 = max(-127, min(127, static_cast<int>(llroundf(vmax * 127.0f))));
        int e1 = max(-127, min(127, static_cast<int>(llroundf(vmin * 127.0f))));
        if (e0 <= e1) {
            if (e0 < 127) e0 = e1 + 1;
            else          e1 = e0 - 1;
        }
        const int a = d_bc4_expand15(e0);
        const int c = d_bc4_expand15(e1);
        const int d = e0 - e1;
        float pal[8];
        pal[0] = a / 32767.0f;
        pal[1] = c / 32767.0f;
        pal[2] = (a - d * 36) / 32767.0f;
        pal[3] = (a - d * 72) / 32767.0f;
        pal[4] = (c + d * 144) / 32767.0f;
        pal[5] = (a - d * 144) / 32767.0f;
        pal[6] = (c + d * 72) / 32767.0f;
        pal[7] = (c + d * 36) / 32767.0f;

        float best_d = 1.0e30f;
        int best_k = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dist = fabsf(nv - pal[k]);
            if (dist < best_d) {
                best_d = dist;
                best_k = k;
            }
        }
        const uint64_t my_bits = static_cast<uint64_t>(best_k & 7) << (16 + 3 * lane16);
        lo32 = static_cast<uint32_t>(my_bits);
        hi32 = static_cast<uint32_t>(my_bits >> 32);
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            lo32 |= __shfl_xor_sync(0xffffffffu, lo32, mask);
            hi32 |= __shfl_xor_sync(0xffffffffu, hi32, mask);
        }
        lo32 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(e0))) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(e1))) << 8);
    }

    // Warp lane 0 collects G channel from lane 16 of the same warp and writes uint4 to cudaArray!
    const uint32_t g_lo32 = __shfl_sync(0xffffffffu, lo32, 16);
    const uint32_t g_hi32 = __shfl_sync(0xffffffffu, hi32, 16);
    if (lane == 0) {
        const uint4 u4 = make_uint4(lo32, hi32, g_lo32, g_hi32);
        const int64_t u4_idx = blk_idx * 4 + warp_id;
        const int bx = static_cast<int>(u4_idx & width_mask);
        const int by = static_cast<int>(u4_idx >> width_shift);
        surf2Dwrite(u4, surf, bx * static_cast<int>(sizeof(uint4)), by);

        if (warp_id == 0) {
            d_scales[blk_idx] = __ushort_as_half(s_scale_bits);
        }
        if (write_linear) {
            uint8_t * lin = reinterpret_cast<uint8_t *>(entry_base_addr + byte_off);
            if (warp_id == 0) {
                lin[0] = static_cast<uint8_t>(s_scale_bits & 0xffu);
                lin[1] = static_cast<uint8_t>(s_scale_bits >> 8);
            }
            uint8_t * bp = lin + 2 + warp_id * 16;
            memcpy(bp +  0, &u4.x, 4);
            memcpy(bp +  4, &u4.y, 4);
            memcpy(bp +  8, &u4.z, 4);
            memcpy(bp + 12, &u4.w, 4);
        }
    }
}

// 128 threads = 8 half-warps of 16 threads -> 8 complete 48-element BC6H Mode-11 blocks per CTA!
// Zero shared memory, zero CTA barriers, pure 16-lane register shuffles!
template<typename index_t>
static __global__ void __launch_bounds__(128)
k_tmu_bc6h_write(
        const float * __restrict__ src0,
        const index_t * __restrict__ src1,
        void * __restrict__ dst,
        cudaSurfaceObject_t surf,
        uintptr_t entry_base_addr,
        uint32_t width_shift,
        uint32_t width_mask,
        bool write_linear,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t ne11, int64_t ne12,
        int64_t s01, int64_t s02, int64_t s03,
        int64_t s10, int64_t s11, int64_t s12,
        int64_t nb1, int64_t nb2, int64_t nb3,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    constexpr int qk = GGML_TMU_BC6H_BLOCK_ELEMENTS; // 48
    const int tid    = threadIdx.x;                  // 0..127
    const int sub    = tid >> 4;                     // 0..7
    const int lane16 = tid & 15;                     // 0..15 (texel index)
    const int lane32 = tid & 31;
    const int half_base = lane32 & 16;               // 0 or 16 within warp

    const int64_t block_index  = static_cast<int64_t>(blockIdx.x) * 8 + sub;
    const int64_t total_blocks = ne00 * ne01 * ne02 * ne03 / qk;
    if (block_index >= total_blocks) return;

    const int64_t base = block_index * qk;
    const int64_t i03  = base / (ne00 * ne01 * ne02);
    const int64_t i02  = (base / (ne00 * ne01)) % ne02;
    const int64_t i01  = (base / ne00) % ne01;
    const int64_t i00  = base % ne00;
    const int64_t dst_row = src1 ? src1[i01 * s10 + (i02 % ne11) * s11 + (i03 % ne12) * s12] : i01;
    if (dst_row < 0) return;

    char * dst_base = (cdst_indirect != nullptr && graph_cpynode_index >= 0)
        ? cdst_indirect[graph_cpynode_index]
        : static_cast<char *>(dst);
    const float * src_block = src0 + i01 * s01 + i02 * s02 + i03 * s03 + i00;
    const int64_t byte_off =
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst_base) - entry_base_addr) +
        dst_row * nb1 + i02 * nb2 + i03 * nb3 +
        (i00 / qk) * static_cast<int64_t>(GGML_TMU_BC6H_BLOCK_BYTES);
    const int64_t blk_idx = byte_off / static_cast<int64_t>(GGML_TMU_BC6H_BLOCK_BYTES);

    const float vr = src_block[3 * lane16 + 0];
    const float vg = src_block[3 * lane16 + 1];
    const float vb = src_block[3 * lane16 + 2];

    const unsigned active_mask = __activemask();
    auto shfl_sum16 = [&](float v) {
#pragma unroll
        for (int m = 8; m >= 1; m >>= 1) {
            v += __shfl_xor_sync(active_mask, v, m);
        }
        return v;
    };

    const float mr = shfl_sum16(vr) * 0.0625f;
    const float mg = shfl_sum16(vg) * 0.0625f;
    const float mb = shfl_sum16(vb) * 0.0625f;

    const float dx = vr - mr;
    const float dy = vg - mg;
    const float dz = vb - mb;

    const float c00 = shfl_sum16(dx * dx);
    const float c01 = shfl_sum16(dx * dy);
    const float c02 = shfl_sum16(dx * dz);
    const float c11 = shfl_sum16(dy * dy);
    const float c12 = shfl_sum16(dy * dz);
    const float c22 = shfl_sum16(dz * dz);

    float dr = 0.57735027f, dg = 0.57735027f, db = 0.57735027f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const float nx = c00 * dr + c01 * dg + c02 * db;
        const float ny = c01 * dr + c11 * dg + c12 * db;
        const float nz = c02 * dr + c12 * dg + c22 * db;
        const float norm = sqrtf(nx * nx + ny * ny + nz * nz);
        if (!(norm > 1.0e-12f)) {
            dr = 1.0f; dg = 0.0f; db = 0.0f;
            break;
        }
        const float inv = 1.0f / norm;
        dr = nx * inv; dg = ny * inv; db = nz * inv;
    }

    const float t = dx * dr + dy * dg + dz * db;
    float tmin = t, tmax = t;
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) {
        tmin = fminf(tmin, __shfl_xor_sync(active_mask, tmin, m));
        tmax = fmaxf(tmax, __shfl_xor_sync(active_mask, tmax, m));
    }

    int r0 = d_float_to_bc6h_s10(mr + tmin * dr);
    int g0 = d_float_to_bc6h_s10(mg + tmin * dg);
    int b0 = d_float_to_bc6h_s10(mb + tmin * db);
    int r1 = d_float_to_bc6h_s10(mr + tmax * dr);
    int g1 = d_float_to_bc6h_s10(mg + tmax * dg);
    int b1 = d_float_to_bc6h_s10(mb + tmax * db);

    const int ur0 = d_bc6h_unq_s10(r0), ug0 = d_bc6h_unq_s10(g0), ub0 = d_bc6h_unq_s10(b0);
    const int ur1 = d_bc6h_unq_s10(r1), ug1 = d_bc6h_unq_s10(g1), ub1 = d_bc6h_unq_s10(b1);

    float best_dist = 1.0e30f;
    int best_k = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int w = d_bc6h_w4[k];
        const float pr = d_bc6h_finish_sf16(((64 - w) * ur0 + w * ur1 + 32) >> 6);
        const float pg = d_bc6h_finish_sf16(((64 - w) * ug0 + w * ug1 + 32) >> 6);
        const float pb = d_bc6h_finish_sf16(((64 - w) * ub0 + w * ub1 + 32) >> 6);
        const float er = vr - pr, eg = vg - pg, eb = vb - pb;
        const float dist = er * er + eg * eg + eb * eb;
        if (dist < best_dist) {
            best_dist = dist;
            best_k = k;
        }
    }

    const int idx0 = __shfl_sync(active_mask, best_k, half_base);
    if (idx0 & 8) {
        const int tr = r0, tg = g0, tb = b0;
        r0 = r1; g0 = g1; b0 = b1;
        r1 = tr; g1 = tg; b1 = tb;
        best_k = 15 - best_k;
    }

    uint64_t hi_contrib = (lane16 == 0)
        ? (static_cast<uint64_t>(best_k & 7) << 1)
        : (static_cast<uint64_t>(best_k & 15) << (4 + (lane16 - 1) * 4));
    uint32_t hi_lo = static_cast<uint32_t>(hi_contrib);
    uint32_t hi_hi = static_cast<uint32_t>(hi_contrib >> 32);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) {
        hi_lo |= __shfl_xor_sync(active_mask, hi_lo, m);
        hi_hi |= __shfl_xor_sync(active_mask, hi_hi, m);
    }

    if (lane16 == 0) {
        uint64_t lo = 0x03ULL;
        lo |= static_cast<uint64_t>(r0 & 0x3ff) << 5;
        lo |= static_cast<uint64_t>(g0 & 0x3ff) << 15;
        lo |= static_cast<uint64_t>(b0 & 0x3ff) << 25;
        lo |= static_cast<uint64_t>(r1 & 0x3ff) << 35;
        lo |= static_cast<uint64_t>(g1 & 0x3ff) << 45;
        const uint64_t b1u = static_cast<uint64_t>(b1 & 0x3ff);
        lo |= b1u << 55;
        uint64_t hi = (static_cast<uint64_t>(hi_hi) << 32) | static_cast<uint64_t>(hi_lo);
        hi |= (b1u >> 9) & 1ULL;

        const uint4 u4 = make_uint4(
            static_cast<uint32_t>(lo),
            static_cast<uint32_t>(lo >> 32),
            static_cast<uint32_t>(hi),
            static_cast<uint32_t>(hi >> 32));
        const int bx = static_cast<int>(blk_idx & width_mask);
        const int by = static_cast<int>(blk_idx >> width_shift);
        surf2Dwrite(u4, surf, bx * static_cast<int>(sizeof(uint4)), by);
        if (write_linear) {
            *reinterpret_cast<uint4 *>(entry_base_addr + byte_off) = u4;
        }
    }
}

template<typename index_t>
static void launch_tmu_write(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);
    ggml_cuda_tmu_entry * e = tmu_ensure_entry(ctx.device, dst, /*need_linear_sync=*/false, ctx.stream());
    const bool write_linear = (!e->is_virtual) || tmu_kv_mirror_enabled();
    if (!e->is_virtual) {
        e->dirty_from_linear = false;
    }

    const index_t * idx_ptr = src1 ? static_cast<const index_t *>(src1->data) : nullptr;
    const int64_t ne11 = src1 ? src1->ne[1] : 1;
    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t s10  = src1 ? src1->nb[0] / sizeof(index_t) : 0;
    const int64_t s11  = src1 ? src1->nb[1] / sizeof(index_t) : 0;
    const int64_t s12  = src1 ? src1->nb[2] / sizeof(index_t) : 0;

    if (dst->type == GGML_TYPE_BC5_TMU) {
        const int64_t total_blocks = ggml_nelements(src0) / GGML_TMU_BC5_BLOCK_ELEMENTS;
        if (total_blocks <= 0) return;
        if (e->d_bbox_min_i != nullptr && e->d_bbox_max_i != nullptr) {
            k_tmu_bbox_reset_block_starts<index_t><<<static_cast<int>(total_blocks), 128, 0, ctx.stream()>>>(
                idx_ptr, dst->data,
                e->d_bbox_min_i, e->d_bbox_max_i,
                e->bbox_head_dim, e->bbox_n_head_kv, e->bbox_n_pages,
                e->base_addr,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ne11, ne12,
                s10, s11, s12, dst->nb[1], dst->nb[2], dst->nb[3],
                cdst_indirect, graph_cpynode_index);
        }
        k_tmu_bc5_write<index_t><<<static_cast<int>(total_blocks), 128, 0, ctx.stream()>>>(
            static_cast<const float *>(src0->data), idx_ptr, dst->data,
            e->surf, e->d_scales, e->base_addr, e->width_shift, e->width_mask, write_linear,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ne11, ne12,
            src0->nb[1] / sizeof(float), src0->nb[2] / sizeof(float), src0->nb[3] / sizeof(float),
            s10, s11, s12, dst->nb[1], dst->nb[2], dst->nb[3],
            cdst_indirect, graph_cpynode_index,
            e->d_bbox_min_i, e->d_bbox_max_i,
            e->bbox_head_dim, e->bbox_n_head_kv, e->bbox_n_pages);
    } else {
        const int64_t total_blocks = ggml_nelements(src0) / GGML_TMU_BC6H_BLOCK_ELEMENTS;
        if (total_blocks <= 0) return;
        const int grid = static_cast<int>((total_blocks + 7) / 8);
        k_tmu_bc6h_write<index_t><<<grid, 128, 0, ctx.stream()>>>(
            static_cast<const float *>(src0->data), idx_ptr, dst->data,
            e->surf, e->base_addr, e->width_shift, e->width_mask, write_linear,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], ne11, ne12,
            src0->nb[1] / sizeof(float), src0->nb[2] / sizeof(float), src0->nb[3] / sizeof(float),
            s10, s11, s12, dst->nb[1], dst->nb[2], dst->nb[3],
            cdst_indirect, graph_cpynode_index);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_tmu_kv_quantize(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * dst,
        char ** cdst_indirect,
        int graph_cpynode_index) {
    GGML_ASSERT(src->type == GGML_TYPE_F32 && src->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    launch_tmu_write<int32_t>(ctx, src, nullptr, dst, cdst_indirect, graph_cpynode_index);
}

void * ggml_cuda_tmu_kv_quantize_fn(ggml_type dst_type) {
    ggml_cuda_tmu_kv_ensure_tables(ggml_cuda_get_device());
    if (dst_type == GGML_TYPE_BC5_TMU) return (void *) k_tmu_bc5_write<int32_t>;
    if (dst_type == GGML_TYPE_BC6H)    return (void *) k_tmu_bc6h_write<int32_t>;
    return nullptr;
}

void ggml_cuda_tmu_kv_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (src1->type == GGML_TYPE_I64) {
        launch_tmu_write<int64_t>(ctx, src0, src1, dst, nullptr, -1);
    } else {
        launch_tmu_write<int32_t>(ctx, src0, src1, dst, nullptr, -1);
    }
}

// ============================================================================
// GPU Read Kernels via Hardware TMU tex2D (GET_ROWS, Unpack F16, Dequant F16, Rotate F32)
// ============================================================================

static __global__ void __launch_bounds__(128)
k_tmu_bc5_get_rows(
        cudaTextureObject_t tex,
        const half * __restrict__ d_scales,
        int64_t base_blk,
        uint32_t width_shift,
        uint32_t width_mask,
        const int32_t * __restrict__ src1,
        float * __restrict__ dst,
        int64_t ne00, int64_t ne01, int64_t ne10, int64_t ne11, int64_t ne12,
        int64_t nb01_blk, int64_t nb02_blk, int64_t nb03_blk,
        size_t s1, size_t s2, size_t s3,
        size_t s10, size_t s11, size_t s12) {
    const int64_t blk  = blockIdx.x;
    const int64_t i10  = blockIdx.y;
    const int64_t flat = blockIdx.z;
    const int64_t i11  = flat / ne12;
    const int64_t i12  = flat % ne12;
    const int tid      = threadIdx.x; // 0..127
    const int64_t i00  = blk * 128 + tid;
    if (i00 >= ne00 || i10 >= ne10 || i11 >= ne11) return;

    const int32_t i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];
    float * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;
    if (i01 < 0 || i01 >= ne01) {
        dst_row[i00] = 0.0f;
        return;
    }

    const int64_t blk_idx = base_blk + i01 * nb01_blk + i11 * nb02_blk + i12 * nb03_blk + blk;
    const float sc = __half2float(d_scales[blk_idx]);

    __shared__ float s_rot[128];
    if (tid < 64) {
        const int sub = tid >> 4; // 0..3
        const int ti  = tid & 15;
        const int tx  = ti & 3;
        const int ty  = ti >> 2;
        const int64_t u4_idx = blk_idx * 4 + sub;
        const float fx = static_cast<float>(((u4_idx & width_mask) << 2) + tx) + 0.5f;
        const float fy = static_cast<float>(((u4_idx >> width_shift) << 2) + ty) + 0.5f;
        const float2 v = tex2D<float2>(tex, fx, fy);
        s_rot[sub * 32 + ti]      = v.x * sc;
        s_rot[sub * 32 + 16 + ti] = v.y * sc;
    }
    __syncthreads();

    dst_row[i00] = tmu_rotate_inverse_128(s_rot, tid);
}

static __global__ void __launch_bounds__(64)
k_tmu_bc6h_get_rows(
        cudaTextureObject_t tex,
        int64_t base_blk,
        uint32_t width_shift,
        uint32_t width_mask,
        const int32_t * __restrict__ src1,
        float * __restrict__ dst,
        int64_t ne00, int64_t ne01, int64_t ne10, int64_t ne11, int64_t ne12,
        int64_t nb01_blk, int64_t nb02_blk, int64_t nb03_blk,
        size_t s1, size_t s2, size_t s3,
        size_t s10, size_t s11, size_t s12) {
    const int64_t blk  = blockIdx.x;
    const int64_t i10  = blockIdx.y;
    const int64_t flat = blockIdx.z;
    const int64_t i11  = flat / ne12;
    const int64_t i12  = flat % ne12;
    const int ti       = threadIdx.x; // 0..15 active
    if (ti >= 16 || i10 >= ne10 || i11 >= ne11) return;
    const int64_t i00_base = blk * 48 + ti * 3;
    if (i00_base >= ne00) return;

    const int32_t i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];
    float * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;
    if (i01 < 0 || i01 >= ne01) {
        dst_row[i00_base + 0] = 0.0f;
        dst_row[i00_base + 1] = 0.0f;
        dst_row[i00_base + 2] = 0.0f;
        return;
    }

    const int64_t blk_idx = base_blk + i01 * nb01_blk + i11 * nb02_blk + i12 * nb03_blk + blk;
    const int tx = ti & 3;
    const int ty = ti >> 2;
    const float fx = static_cast<float>(((blk_idx & width_mask) << 2) + tx) + 0.5f;
    const float fy = static_cast<float>(((blk_idx >> width_shift) << 2) + ty) + 0.5f;
    const float4 v = tex2D<float4>(tex, fx, fy);
    dst_row[i00_base + 0] = v.x;
    dst_row[i00_base + 1] = v.y;
    dst_row[i00_base + 2] = v.z;
}

void ggml_cuda_tmu_kv_get_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    ggml_cuda_tmu_entry * e = tmu_ensure_entry(ctx.device, src0, /*need_linear_sync=*/true, ctx.stream());

    const size_t type_size = (src0->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const int64_t base_blk = static_cast<int64_t>((reinterpret_cast<uintptr_t>(src0->data) - e->base_addr) / type_size);
    const int64_t nb01_blk = static_cast<int64_t>(nb01 / type_size);
    const int64_t nb02_blk = static_cast<int64_t>(nb02 / type_size);
    const int64_t nb03_blk = static_cast<int64_t>(nb03 / type_size);

    if (src0->type == GGML_TYPE_BC5_TMU) {
        const dim3 blocks(static_cast<int>(ne00 / 128), static_cast<int>(ne10), static_cast<int>(ne11 * ne12));
        if (blocks.x == 0 || blocks.y == 0 || blocks.z == 0) return;
        k_tmu_bc5_get_rows<<<blocks, 128, 0, ctx.stream()>>>(
            e->tex, e->d_scales, base_blk, e->width_shift, e->width_mask,
            static_cast<const int32_t *>(src1->data), static_cast<float *>(dst->data),
            ne00, ne01, ne10, ne11, ne12, nb01_blk, nb02_blk, nb03_blk,
            nb1 / sizeof(float), nb2 / sizeof(float), nb3 / sizeof(float),
            nb10 / sizeof(int32_t), nb11 / sizeof(int32_t), nb12 / sizeof(int32_t));
    } else {
        const dim3 blocks(static_cast<int>(ne00 / 48), static_cast<int>(ne10), static_cast<int>(ne11 * ne12));
        if (blocks.x == 0 || blocks.y == 0 || blocks.z == 0) return;
        k_tmu_bc6h_get_rows<<<blocks, 32, 0, ctx.stream()>>>(
            e->tex, base_blk, e->width_shift, e->width_mask,
            static_cast<const int32_t *>(src1->data), static_cast<float *>(dst->data),
            ne00, ne01, ne10, ne11, ne12, nb01_blk, nb02_blk, nb03_blk,
            nb1 / sizeof(float), nb2 / sizeof(float), nb3 / sizeof(float),
            nb10 / sizeof(int32_t), nb11 / sizeof(int32_t), nb12 / sizeof(int32_t));
    }
    CUDA_CHECK(cudaGetLastError());
}

// Fast zero-rotation hardware TMU -> F16 unpack (1 warp = 1 128-elem BC5 block via 2x tex2D<float2>).
static __global__ void __launch_bounds__(128)
k_tmu_bc5_unpack_rotated_f16(
        cudaTextureObject_t tex,
        const half * __restrict__ d_scales,
        int64_t base_blk,
        uint32_t width_shift,
        uint32_t width_mask,
        half * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t nb1_blk, int64_t nb2_blk, int64_t nb3_blk) {
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31
    const int b_half  = lane >> 4;   // 0 or 1
    const int ti      = lane & 15;
    const int tx      = ti & 3;
    const int ty      = ti >> 2;

    const int64_t blocks_per_row = ne0 / 128;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;
    const int64_t bi             = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (bi >= total_blocks) return;

    const int64_t b0 = bi % blocks_per_row;
    const int64_t r  = bi / blocks_per_row;
    const int64_t i1 = r % ne1;
    const int64_t i2 = (r / ne1) % ne2;
    const int64_t i3 = r / (ne1 * ne2);
    const int64_t blk_idx = base_blk + i1 * nb1_blk + i2 * nb2_blk + i3 * nb3_blk + b0;
    const float sc = __half2float(d_scales[blk_idx]);

    const int64_t u4_0 = blk_idx * 4 + b_half * 2;
    const float2 v0 = tex2D<float2>(
        tex,
        static_cast<float>(((u4_0 & width_mask) << 2) + tx) + 0.5f,
        static_cast<float>(((u4_0 >> width_shift) << 2) + ty) + 0.5f);
    const int64_t u4_1 = u4_0 + 1;
    const float2 v1 = tex2D<float2>(
        tex,
        static_cast<float>(((u4_1 & width_mask) << 2) + tx) + 0.5f,
        static_cast<float>(((u4_1 >> width_shift) << 2) + ty) + 0.5f);

    half * out = dst + bi * 128;
    const int base_off = b_half * 64;
    out[base_off +  0 + ti] = __float2half_rn(v0.x * sc);
    out[base_off + 16 + ti] = __float2half_rn(v0.y * sc);
    out[base_off + 32 + ti] = __float2half_rn(v1.x * sc);
    out[base_off + 48 + ti] = __float2half_rn(v1.y * sc);
}

static __global__ void __launch_bounds__(128)
k_tmu_bc5_dequantize_f16(
        cudaTextureObject_t tex,
        const half * __restrict__ d_scales,
        int64_t base_blk,
        uint32_t width_shift,
        uint32_t width_mask,
        half * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t nb1_blk, int64_t nb2_blk, int64_t nb3_blk) {
    const int tid = threadIdx.x;
    const int64_t blocks_per_row = ne0 / 128;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;
    const int64_t bi             = blockIdx.x;
    if (bi >= total_blocks) return;

    const int64_t b0 = bi % blocks_per_row;
    const int64_t r  = bi / blocks_per_row;
    const int64_t i1 = r % ne1;
    const int64_t i2 = (r / ne1) % ne2;
    const int64_t i3 = r / (ne1 * ne2);
    const int64_t blk_idx = base_blk + i1 * nb1_blk + i2 * nb2_blk + i3 * nb3_blk + b0;
    const float sc = __half2float(d_scales[blk_idx]);

    __shared__ float s_rot[128];
    if (tid < 64) {
        const int sub = tid >> 4;
        const int ti  = tid & 15;
        const int tx  = ti & 3;
        const int ty  = ti >> 2;
        const int64_t u4_idx = blk_idx * 4 + sub;
        const float2 v = tex2D<float2>(
            tex,
            static_cast<float>(((u4_idx & width_mask) << 2) + tx) + 0.5f,
            static_cast<float>(((u4_idx >> width_shift) << 2) + ty) + 0.5f);
        s_rot[sub * 32 + ti]      = v.x * sc;
        s_rot[sub * 32 + 16 + ti] = v.y * sc;
    }
    __syncthreads();

    dst[bi * 128 + tid] = __float2half_rn(tmu_rotate_inverse_128(s_rot, tid));
}

static __global__ void __launch_bounds__(128)
k_tmu_bc6h_unpack_f16(
        cudaTextureObject_t tex,
        int64_t base_blk,
        uint32_t width_shift,
        uint32_t width_mask,
        half * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t nb1_blk, int64_t nb2_blk, int64_t nb3_blk) {
    const int tid    = threadIdx.x; // 0..127 -> 8 blocks x 16 texels
    const int sub    = tid >> 4;
    const int ti     = tid & 15;
    const int tx     = ti & 3;
    const int ty     = ti >> 2;

    const int64_t blocks_per_row = ne0 / 48;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;
    const int64_t bi             = static_cast<int64_t>(blockIdx.x) * 8 + sub;
    if (bi >= total_blocks) return;

    const int64_t b0 = bi % blocks_per_row;
    const int64_t r  = bi / blocks_per_row;
    const int64_t i1 = r % ne1;
    const int64_t i2 = (r / ne1) % ne2;
    const int64_t i3 = r / (ne1 * ne2);
    const int64_t blk_idx = base_blk + i1 * nb1_blk + i2 * nb2_blk + i3 * nb3_blk + b0;

    const float4 v = tex2D<float4>(
        tex,
        static_cast<float>(((blk_idx & width_mask) << 2) + tx) + 0.5f,
        static_cast<float>(((blk_idx >> width_shift) << 2) + ty) + 0.5f);
    half * out = dst + bi * 48 + ti * 3;
    out[0] = __float2half_rn(v.x);
    out[1] = __float2half_rn(v.y);
    out[2] = __float2half_rn(v.z);
}

void ggml_cuda_tmu_kv_unpack_rotated_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst) {
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);
    ggml_cuda_tmu_entry * e = tmu_ensure_entry(ctx.device, src, /*need_linear_sync=*/true, ctx.stream());
    const size_t type_size = (src->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    const int64_t base_blk = static_cast<int64_t>((reinterpret_cast<uintptr_t>(src->data) - e->base_addr) / type_size);
    const int64_t nb1_blk  = static_cast<int64_t>(src->nb[1] / type_size);
    const int64_t nb2_blk  = static_cast<int64_t>(src->nb[2] / type_size);
    const int64_t nb3_blk  = static_cast<int64_t>(src->nb[3] / type_size);

    if (src->type == GGML_TYPE_BC5_TMU) {
        const int64_t total_blocks = (src->ne[0] / 128) * src->ne[1] * src->ne[2] * src->ne[3];
        if (total_blocks <= 0) return;
        k_tmu_bc5_unpack_rotated_f16<<<static_cast<int>((total_blocks + 3) / 4), 128, 0, ctx.stream()>>>(
            e->tex, e->d_scales, base_blk, e->width_shift, e->width_mask,
            static_cast<half *>(dst),
            src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            nb1_blk, nb2_blk, nb3_blk);
    } else {
        const int64_t total_blocks = (src->ne[0] / 48) * src->ne[1] * src->ne[2] * src->ne[3];
        if (total_blocks <= 0) return;
        k_tmu_bc6h_unpack_f16<<<static_cast<int>((total_blocks + 7) / 8), 128, 0, ctx.stream()>>>(
            e->tex, base_blk, e->width_shift, e->width_mask,
            static_cast<half *>(dst),
            src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            nb1_blk, nb2_blk, nb3_blk);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_tmu_kv_dequantize_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst) {
    if (src->type == GGML_TYPE_BC6H) {
        ggml_cuda_tmu_kv_unpack_rotated_f16(ctx, src, dst);
        return;
    }
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);
    ggml_cuda_tmu_entry * e = tmu_ensure_entry(ctx.device, src, /*need_linear_sync=*/true, ctx.stream());
    const int64_t base_blk = static_cast<int64_t>((reinterpret_cast<uintptr_t>(src->data) - e->base_addr) / GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t nb1_blk  = static_cast<int64_t>(src->nb[1] / GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t nb2_blk  = static_cast<int64_t>(src->nb[2] / GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t nb3_blk  = static_cast<int64_t>(src->nb[3] / GGML_TMU_BC5_BLOCK_BYTES);
    const int64_t total_blocks = (src->ne[0] / 128) * src->ne[1] * src->ne[2] * src->ne[3];
    if (total_blocks <= 0) return;

    k_tmu_bc5_dequantize_f16<<<static_cast<int>(total_blocks), 128, 0, ctx.stream()>>>(
        e->tex, e->d_scales, base_blk, e->width_shift, e->width_mask,
        static_cast<half *>(dst),
        src->ne[0], src->ne[1], src->ne[2], src->ne[3],
        nb1_blk, nb2_blk, nb3_blk);
    CUDA_CHECK(cudaGetLastError());
}

template<bool is_inverse>
static __global__ void __launch_bounds__(128)
k_tmu_rotate_f32(
        const void * __restrict__ src,
        float * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3) {
    const int tid = threadIdx.x;
    const int64_t blocks_per_row = ne0 / 128;
    const int64_t total_blocks   = blocks_per_row * ne1 * ne2 * ne3;
    const int64_t bi             = blockIdx.x;
    if (bi >= total_blocks) return;

    const int64_t b0 = bi % blocks_per_row;
    const int64_t r  = bi / blocks_per_row;
    const int64_t i1 = r % ne1;
    const int64_t i2 = (r / ne1) % ne2;
    const int64_t i3 = r / (ne1 * ne2);
    const float * rp = reinterpret_cast<const float *>(
        static_cast<const char *>(src) + i1 * nb1 + i2 * nb2 + i3 * nb3);

    __shared__ float s_buf[128];
    __shared__ float s_out[128];
    s_buf[tid] = rp[b0 * 128 + tid];
    __syncthreads();

    if constexpr (is_inverse) {
        dst[bi * 128 + tid] = tmu_rotate_inverse_128(s_buf, tid);
    } else {
        tmu_rotate_forward_128(s_buf, s_out, tid);
        dst[bi * 128 + tid] = s_out[tid];
    }
}

void ggml_cuda_tmu_kv_rotate_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        float * dst,
        bool inverse) {
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);
    const int64_t total_blocks = (src->ne[0] / 128) * src->ne[1] * src->ne[2] * src->ne[3];
    if (total_blocks <= 0) return;
    if (inverse) {
        k_tmu_rotate_f32<true><<<static_cast<int>(total_blocks), 128, 0, ctx.stream()>>>(
            src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            src->nb[1], src->nb[2], src->nb[3]);
    } else {
        k_tmu_rotate_f32<false><<<static_cast<int>(total_blocks), 128, 0, ctx.stream()>>>(
            src->data, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            src->nb[1], src->nb[2], src->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Fused Hardware-TMU FlashAttention Decode (BC5_TMU & BC6H, Independent K/V,
// GQA Head Sharing, FlashDecoding Split-K, Sparse kv_idx, Sinks, Softcap)
// ============================================================================

enum tmu_kv_mode {
    TMU_MODE_UNSUPPORTED = 0,
    TMU_MODE_BC5         = 1,
    TMU_MODE_BC6H        = 2,
    TMU_MODE_F16         = 3,
    TMU_MODE_Q4_0        = 4,
    TMU_MODE_Q8_0        = 5,
};

static inline int tmu_mode_for_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_BC5_TMU: return TMU_MODE_BC5;
        case GGML_TYPE_BC6H:    return TMU_MODE_BC6H;
        case GGML_TYPE_F16:     return TMU_MODE_F16;
        case GGML_TYPE_Q4_0:    return TMU_MODE_Q4_0;
        case GGML_TYPE_Q8_0:    return TMU_MODE_Q8_0;
        default:                return TMU_MODE_UNSUPPORTED;
    }
}

static __device__ __forceinline__ float tmu_alibi_slope(
        uint32_t h, float max_bias, float m0, float m1, uint32_t n_head_log2) {
    if (max_bias <= 0.0f) return 1.0f;
    return powf(h < n_head_log2 ? m0 : m1,
                static_cast<float>(h < n_head_log2 ? h + 1 : 2 * (h - n_head_log2) + 1));
}

template<int MODE>
static __device__ __forceinline__ float tmu_read_linear_elem(const char * row_ptr, int elem) {
    if constexpr (MODE == TMU_MODE_F16) {
        return __half2float(reinterpret_cast<const half *>(row_ptr)[elem]);
    } else if constexpr (MODE == TMU_MODE_Q4_0) {
        const auto * b = reinterpret_cast<const block_q4_0 *>(row_ptr) + (elem >> 5);
        const int j = elem & 31;
        const int q = (j < 16) ? (b->qs[j] & 0x0f) : (b->qs[j - 16] >> 4);
        return __half2float(b->d) * static_cast<float>(q - 8);
    } else if constexpr (MODE == TMU_MODE_Q8_0) {
        const auto * b = reinterpret_cast<const block_q8_0 *>(row_ptr) + (elem >> 5);
        return __half2float(b->d) * static_cast<float>(b->qs[elem & 31]);
    } else {
        return 0.0f;
    }
}

struct tmu_tex_desc_dev {
    cudaTextureObject_t tex;
    const half *        scales;
    int64_t             base_blk;
    int64_t             nb1_blk;
    int64_t             nb2_blk;
    int64_t             nb3_blk;
    uint32_t            wshift;
    uint32_t            wmask;
};

static inline tmu_tex_desc_dev make_tmu_tex_desc(
        ggml_cuda_tmu_entry * e,
        const ggml_tensor * t) {
    tmu_tex_desc_dev d = {};
    if (!e || !t) return d;
    const size_t ts = (t->type == GGML_TYPE_BC5_TMU) ? GGML_TMU_BC5_BLOCK_BYTES : GGML_TMU_BC6H_BLOCK_BYTES;
    d.tex      = e->tex;
    d.scales   = e->d_scales;
    d.base_blk = static_cast<int64_t>((reinterpret_cast<uintptr_t>(t->data) - e->base_addr) / ts);
    d.nb1_blk  = static_cast<int64_t>(t->nb[1] / ts);
    d.nb2_blk  = static_cast<int64_t>(t->nb[2] / ts);
    d.nb3_blk  = static_cast<int64_t>(t->nb[3] / ts);
    d.wshift   = e->width_shift;
    d.wmask    = e->width_mask;
    return d;
}

// Shared implementation body for BC5_TMU-family decode (D = 128 * N_BLK, N_BLK in {1, 2, 4}).
// Supports independent K_MODE & V_MODE in {BC5, F16, Q4_0, Q8_0}.
template<int K_MODE, int V_MODE, int N_BLK, int G_MAX>
static __device__ __forceinline__ void tmu_bc5_flash_attn_decode_impl(
        const char * __restrict__ q_data,
        const char * __restrict__ k_lin_data,
        const char * __restrict__ v_lin_data,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        const int32_t * __restrict__ active_n_keys,
        float * __restrict__ dst,
        float * __restrict__ partial_v,
        float2 * __restrict__ partial_ml,
        float scale,
        float max_bias,
        float m0,
        float m1,
        uint32_t n_head_log2,
        float logit_softcap,
        int32_t ne01, int32_t ne02, int32_t ne03,
        size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12,
        size_t nb11, size_t nb12, size_t nb13,
        size_t nb21, size_t nb22, size_t nb23,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t n_idx, int32_t idx_ne2, int32_t idx_ne3,
        size_t idx_nb1, size_t idx_nb2, size_t idx_nb3,
        int32_t n_splits,
        int32_t dst_stride) {
    constexpr int D       = 128 * N_BLK;
    constexpr int N_WARPS = 4;

    const int tid      = threadIdx.x; // 0..127
    const int warp_id  = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    const int b_half   = lane >> 4;   // 0 or 1
    const int ti       = lane & 15;
    const int tx       = ti & 3;
    const int ty       = ti >> 2;
    const int e_off0   = b_half * 64 +  0 + ti;
    const int e_off1   = b_half * 64 + 16 + ti;
    const int e_off2   = b_half * 64 + 32 + ti;
    const int e_off3   = b_half * 64 + 48 + ti;

    const int query           = blockIdx.x;
    const int gqa_ratio       = ne02 / ne12;
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_per_seq  = ne12 * n_groups_per_kv;
    const int sequence        = blockIdx.y / groups_per_seq;
    const int group_flat      = blockIdx.y % groups_per_seq;
    const int kv_head         = group_flat / n_groups_per_kv;
    const int local_g         = group_flat % n_groups_per_kv;
    const int h0              = kv_head * gqa_ratio + local_g * G_MAX;
    const int g_cnt           = min(G_MAX, (kv_head + 1) * gqa_ratio - h0);
    const int split_idx       = blockIdx.z;

    if (query >= ne01 || sequence >= ne03 || g_cnt <= 0) return;

    __shared__ float s_buf[128];
    __shared__ float s_rot[128];
    __shared__ float s_q[G_MAX][N_BLK * 4][32];
    __shared__ float s_wm[N_WARPS];
    __shared__ float s_wl[N_WARPS];
    __shared__ float s_wv[N_WARPS][D];

    // Step 1: Load Q (and forward-rotate ONCE per 128-block if K is BC5_TMU), folding `scale` into bank-conflict-free s_q.
    float slope[G_MAX];
    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        const float * q_ptr = reinterpret_cast<const float *>(
            q_data + sequence * nb03 + head * nb02 + query * nb01);
        slope[g] = tmu_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);
#pragma unroll
        for (int blk = 0; blk < N_BLK; ++blk) {
            if constexpr (K_MODE == TMU_MODE_BC5) {
                s_buf[tid] = q_ptr[blk * 128 + tid];
                __syncthreads();
                tmu_rotate_forward_128(s_buf, s_rot, tid);
                if (warp_id == 0) {
                    s_q[g][blk * 4 + 0][lane] = s_rot[e_off0] * scale;
                    s_q[g][blk * 4 + 1][lane] = s_rot[e_off1] * scale;
                    s_q[g][blk * 4 + 2][lane] = s_rot[e_off2] * scale;
                    s_q[g][blk * 4 + 3][lane] = s_rot[e_off3] * scale;
                }
                __syncthreads();
            } else {
                if (warp_id == 0) {
                    const float * qb = q_ptr + blk * 128;
                    s_q[g][blk * 4 + 0][lane] = qb[e_off0] * scale;
                    s_q[g][blk * 4 + 1][lane] = qb[e_off1] * scale;
                    s_q[g][blk * 4 + 2][lane] = qb[e_off2] * scale;
                    s_q[g][blk * 4 + 3][lane] = qb[e_off3] * scale;
                }
            }
        }
    }
    if constexpr (K_MODE != TMU_MODE_BC5) {
        __syncthreads();
    }

    const int64_t k_head_blk = k_tmu.base_blk + sequence * k_tmu.nb3_blk + kv_head * k_tmu.nb2_blk;
    const int64_t v_head_blk = v_tmu.base_blk + sequence * v_tmu.nb3_blk + kv_head * v_tmu.nb2_blk;
    const char *  k_lin_head = k_lin_data + sequence * nb13 + kv_head * nb12;
    const char *  v_lin_head = v_lin_data + sequence * nb23 + kv_head * nb22;
    const half *  mask       = mask_data ? reinterpret_cast<const half *>(
        mask_data + (sequence % ne33) * nb33 + query * nb31) : nullptr;
    const int32_t * idx_row  = kv_idx_data ? reinterpret_cast<const int32_t *>(
        kv_idx_data + (sequence % idx_ne3) * idx_nb3 + (kv_head % idx_ne2) * idx_nb2 + query * idx_nb1) : nullptr;
    const int dyn_n_keys     = active_n_keys ? active_n_keys[(sequence * ne12 + kv_head) * ne01 + query] : -2;
    if (dyn_n_keys == -1) {
        idx_row = nullptr;
    }

    const int n_total_keys   = (dyn_n_keys >= 0) ? dyn_n_keys : (idx_row ? n_idx : ne11);
    const int keys_per_split = (n_total_keys + n_splits - 1) / n_splits;
    const int k_begin        = split_idx * keys_per_split;
    const int k_end          = min(n_total_keys, k_begin + keys_per_split);

    float m[G_MAX], l[G_MAX];
    float v_acc[G_MAX][N_BLK * 4];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < N_BLK * 4; ++j) {
            v_acc[g][j] = 0.0f;
        }
    }

    // Step 2: Zero-barrier warp-independent KV scan via hardware TMU tex2D<float2>!
    for (int iter = k_begin + warp_id; iter < k_end; iter += N_WARPS) {
        const int key = idx_row ? idx_row[iter] : iter;
        if (key < 0 || key >= ne11) continue;

        const float m_raw = mask ? __half2float(mask[key]) : 0.0f;
        if (mask && isinf(m_raw) && m_raw < 0.0f) continue;

        float scores[G_MAX];
        {
            float kv[N_BLK * 4];
            float k_sc[N_BLK];
            if constexpr (K_MODE == TMU_MODE_BC5) {
                const int64_t k_row_blk = k_head_blk + key * k_tmu.nb1_blk;
                if constexpr (N_BLK == 2) {
                    const half2 sc2 = __ldg(reinterpret_cast<const half2 *>(k_tmu.scales + k_row_blk));
                    k_sc[0] = __low2float(sc2);
                    k_sc[1] = __high2float(sc2);
                }
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    const int64_t kb = k_row_blk + blk;
                    if constexpr (N_BLK != 2) {
                        k_sc[blk] = __half2float(__ldg(&k_tmu.scales[kb]));
                    }
                    const uint32_t u4_0 = static_cast<uint32_t>(kb * 4 + b_half * 2);
                    const float fx = static_cast<float>(((u4_0 & k_tmu.wmask) << 2) + static_cast<uint32_t>(tx)) + 0.5f;
                    const float fy = static_cast<float>(((u4_0 >> k_tmu.wshift) << 2) + static_cast<uint32_t>(ty)) + 0.5f;
                    const float2 t0 = tex2D<float2>(k_tmu.tex, fx, fy);
                    const float2 t1 = tex2D<float2>(k_tmu.tex, fx + 4.0f, fy);
                    kv[blk * 4 + 0] = t0.x;
                    kv[blk * 4 + 1] = t0.y;
                    kv[blk * 4 + 2] = t1.x;
                    kv[blk * 4 + 3] = t1.y;
                }
            } else {
                const char * k_row = k_lin_head + key * nb11;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    k_sc[blk] = 1.0f;
                    kv[blk * 4 + 0] = tmu_read_linear_elem<K_MODE>(k_row, blk * 128 + e_off0);
                    kv[blk * 4 + 1] = tmu_read_linear_elem<K_MODE>(k_row, blk * 128 + e_off1);
                    kv[blk * 4 + 2] = tmu_read_linear_elem<K_MODE>(k_row, blk * 128 + e_off2);
                    kv[blk * 4 + 3] = tmu_read_linear_elem<K_MODE>(k_row, blk * 128 + e_off3);
                }
            }

#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                if (g >= g_cnt) break;
                float dot = 0.0f;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    const float bdot = fmaf(s_q[g][blk * 4 + 0][lane], kv[blk * 4 + 0],
                                       fmaf(s_q[g][blk * 4 + 1][lane], kv[blk * 4 + 1],
                                       fmaf(s_q[g][blk * 4 + 2][lane], kv[blk * 4 + 2],
                                            s_q[g][blk * 4 + 3][lane] * kv[blk * 4 + 3])));
                    if constexpr (K_MODE == TMU_MODE_BC5) {
                        dot = fmaf(bdot, k_sc[blk], dot);
                    } else {
                        dot += bdot;
                    }
                }
                float score = warp_reduce_sum(dot);
                if (logit_softcap != 0.0f) {
                    score = logit_softcap * tanhf(score / logit_softcap);
                }
                if (mask) {
                    score += slope[g] * m_raw;
                }
                scores[g] = score;
            }
        }

        // Defer V loads until kv[] registers are dead -> cuts peak live registers by 8-16 floats/thread!
        float vv[N_BLK * 4];
        float v_sc[N_BLK];
        if constexpr (V_MODE == TMU_MODE_BC5) {
            const int64_t v_row_blk = v_head_blk + key * v_tmu.nb1_blk;
            if constexpr (N_BLK == 2) {
                const half2 sc2 = __ldg(reinterpret_cast<const half2 *>(v_tmu.scales + v_row_blk));
                v_sc[0] = __low2float(sc2);
                v_sc[1] = __high2float(sc2);
            }
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                const int64_t vb = v_row_blk + blk;
                if constexpr (N_BLK != 2) {
                    v_sc[blk] = __half2float(__ldg(&v_tmu.scales[vb]));
                }
                const uint32_t u4_0 = static_cast<uint32_t>(vb * 4 + b_half * 2);
                const float fx = static_cast<float>(((u4_0 & v_tmu.wmask) << 2) + static_cast<uint32_t>(tx)) + 0.5f;
                const float fy = static_cast<float>(((u4_0 >> v_tmu.wshift) << 2) + static_cast<uint32_t>(ty)) + 0.5f;
                const float2 t0 = tex2D<float2>(v_tmu.tex, fx, fy);
                const float2 t1 = tex2D<float2>(v_tmu.tex, fx + 4.0f, fy);
                vv[blk * 4 + 0] = t0.x;
                vv[blk * 4 + 1] = t0.y;
                vv[blk * 4 + 2] = t1.x;
                vv[blk * 4 + 3] = t1.y;
            }
        } else {
            const char * v_row = v_lin_head + key * nb21;
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                v_sc[blk] = 1.0f;
                vv[blk * 4 + 0] = tmu_read_linear_elem<V_MODE>(v_row, blk * 128 + e_off0);
                vv[blk * 4 + 1] = tmu_read_linear_elem<V_MODE>(v_row, blk * 128 + e_off1);
                vv[blk * 4 + 2] = tmu_read_linear_elem<V_MODE>(v_row, blk * 128 + e_off2);
                vv[blk * 4 + 3] = tmu_read_linear_elem<V_MODE>(v_row, blk * 128 + e_off3);
            }
        }

#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g >= g_cnt) break;
            const float score = scores[g];
            if (score > m[g]) {
                const float rescale = (l[g] > 0.0f) ? __expf(m[g] - score) : 0.0f;
                m[g] = score;
                l[g] = fmaf(l[g], rescale, 1.0f);
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    const float vs = v_sc[blk];
                    v_acc[g][blk * 4 + 0] = fmaf(v_acc[g][blk * 4 + 0], rescale, vv[blk * 4 + 0] * vs);
                    v_acc[g][blk * 4 + 1] = fmaf(v_acc[g][blk * 4 + 1], rescale, vv[blk * 4 + 1] * vs);
                    v_acc[g][blk * 4 + 2] = fmaf(v_acc[g][blk * 4 + 2], rescale, vv[blk * 4 + 2] * vs);
                    v_acc[g][blk * 4 + 3] = fmaf(v_acc[g][blk * 4 + 3], rescale, vv[blk * 4 + 3] * vs);
                }
            } else {
                const float weight = __expf(score - m[g]);
                l[g] += weight;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    const float ws = weight * v_sc[blk];
                    v_acc[g][blk * 4 + 0] = fmaf(vv[blk * 4 + 0], ws, v_acc[g][blk * 4 + 0]);
                    v_acc[g][blk * 4 + 1] = fmaf(vv[blk * 4 + 1], ws, v_acc[g][blk * 4 + 1]);
                    v_acc[g][blk * 4 + 2] = fmaf(vv[blk * 4 + 2], ws, v_acc[g][blk * 4 + 2]);
                    v_acc[g][blk * 4 + 3] = fmaf(vv[blk * 4 + 3], ws, v_acc[g][blk * 4 + 3]);
                }
            }
        }
    }

    // Step 3: Cross-warp softmax merge per query head, then split partial write or final inverse FWHT-128.
    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        if (lane == 0) {
            s_wm[warp_id] = m[g];
            s_wl[warp_id] = l[g];
        }
#pragma unroll
        for (int blk = 0; blk < N_BLK; ++blk) {
            s_wv[warp_id][blk * 128 + e_off0] = v_acc[g][blk * 4 + 0];
            s_wv[warp_id][blk * 128 + e_off1] = v_acc[g][blk * 4 + 1];
            s_wv[warp_id][blk * 128 + e_off2] = v_acc[g][blk * 4 + 2];
            s_wv[warp_id][blk * 128 + e_off3] = v_acc[g][blk * 4 + 3];
        }
        __syncthreads();

        float m_tot = -FLT_MAX * 0.5f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_wl[w] > 0.0f) m_tot = fmaxf(m_tot, s_wm[w]);
        }
        float ws[N_WARPS];
        float l_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            ws[w] = (s_wl[w] > 0.0f) ? expf(s_wm[w] - m_tot) : 0.0f;
            l_tot = fmaf(s_wl[w], ws[w], l_tot);
        }

        const int64_t qh_idx = (static_cast<int64_t>(sequence) * ne01 + query) * ne02 + head;
        if (n_splits > 1) {
            const int64_t sp_idx = qh_idx * n_splits + split_idx;
            if (tid == 0) {
                partial_ml[sp_idx] = make_float2(m_tot, l_tot);
            }
            float * pv = partial_v + sp_idx * D;
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                const int d = blk * 128 + tid;
                pv[d] = ws[0] * s_wv[0][d] + ws[1] * s_wv[1][d] + ws[2] * s_wv[2][d] + ws[3] * s_wv[3][d];
            }
        } else {
            float o_scale = 1.0f;
            if (sinks != nullptr) {
                const float sv    = sinks[head];
                const float new_m = (l_tot > 0.0f) ? fmaxf(m_tot, sv) : sv;
                const float r_old = (l_tot > 0.0f) ? expf(m_tot - new_m) : 0.0f;
                l_tot   = fmaf(l_tot, r_old, expf(sv - new_m));
                m_tot   = new_m;
                o_scale = r_old;
            }
            const float inv_l = (l_tot > 0.0f) ? (o_scale / l_tot) : 0.0f;
            float * out_row = dst + qh_idx * dst_stride;
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                const int d = blk * 128 + tid;
                const float merged = inv_l * (ws[0] * s_wv[0][d] + ws[1] * s_wv[1][d] + ws[2] * s_wv[2][d] + ws[3] * s_wv[3][d]);
                if constexpr (V_MODE == TMU_MODE_BC5) {
                    s_buf[tid] = merged;
                    __syncthreads();
                    out_row[d] = tmu_rotate_inverse_128(s_buf, tid);
                    __syncthreads();
                } else {
                    out_row[d] = merged;
                }
            }
            if (dst_stride == D + 1 && tid == 0) {
                out_row[D] = (l_tot > 0.0f) ? (m_tot + logf(l_tot)) : -1.0e30f;
            }
        }
        __syncthreads();
    }
}

// Standard kernel name vs "cutlass" kernel name (for ptxas heuristic A/B test!)
template<int K_MODE, int V_MODE, int N_BLK, int G_MAX>
static __global__ void __launch_bounds__(128)
k_tmu_bc5_flash_attn_decode_std(
        const char * __restrict__ q_data,
        const char * __restrict__ k_lin_data,
        const char * __restrict__ v_lin_data,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        const int32_t * __restrict__ active_n_keys,
        float * __restrict__ dst,
        float * __restrict__ partial_v,
        float2 * __restrict__ partial_ml,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        int32_t ne01, int32_t ne02, int32_t ne03, size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12, size_t nb11, size_t nb12, size_t nb13,
        size_t nb21, size_t nb22, size_t nb23,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t n_idx, int32_t idx_ne2, int32_t idx_ne3, size_t idx_nb1, size_t idx_nb2, size_t idx_nb3,
        int32_t n_splits,
        int32_t dst_stride) {
    tmu_bc5_flash_attn_decode_impl<K_MODE, V_MODE, N_BLK, G_MAX>(
        q_data, k_lin_data, v_lin_data, k_tmu, v_tmu, mask_data, sinks, kv_idx_data, active_n_keys,
        dst, partial_v, partial_ml, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne01, ne02, ne03, nb01, nb02, nb03, ne11, ne12, nb11, nb12, nb13, nb21, nb22, nb23,
        ne33, nb31, nb33, n_idx, idx_ne2, idx_ne3, idx_nb1, idx_nb2, idx_nb3, n_splits, dst_stride);
}

template<int N_BLK, int G_MAX>
static __global__ void __launch_bounds__(128)
k_tmu_bc5_flash_attn_decode_cutlass(
        const char * __restrict__ q_data,
        const char * __restrict__ k_lin_data,
        const char * __restrict__ v_lin_data,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        const int32_t * __restrict__ active_n_keys,
        float * __restrict__ dst,
        float * __restrict__ partial_v,
        float2 * __restrict__ partial_ml,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        int32_t ne01, int32_t ne02, int32_t ne03, size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12, size_t nb11, size_t nb12, size_t nb13,
        size_t nb21, size_t nb22, size_t nb23,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t n_idx, int32_t idx_ne2, int32_t idx_ne3, size_t idx_nb1, size_t idx_nb2, size_t idx_nb3,
        int32_t n_splits,
        int32_t dst_stride) {
    tmu_bc5_flash_attn_decode_impl<TMU_MODE_BC5, TMU_MODE_BC5, N_BLK, G_MAX>(
        q_data, k_lin_data, v_lin_data, k_tmu, v_tmu, mask_data, sinks, kv_idx_data, active_n_keys,
        dst, partial_v, partial_ml, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne01, ne02, ne03, nb01, nb02, nb03, ne11, ne12, nb11, nb12, nb13, nb21, nb22, nb23,
        ne33, nb31, nb33, n_idx, idx_ne2, idx_ne3, idx_nb1, idx_nb2, idx_nb3, n_splits, dst_stride);
}

// BC6H_SF16 Fused Hardware-TMU Decode Kernel:
// 1 warp (32 lanes = 2 half-warps of 16 texels) decodes 2 BC6H blocks = 96 floats per tex2D<float4>!
// Supports D = 48 * N_BLK6 (e.g. N_BLK6 = 2 -> D=96, 3 -> D=144, 4 -> D=192, 6 -> D=288).
template<int K_MODE, int V_MODE, int N_BLK6, int G_MAX>
static __global__ void __launch_bounds__(128)
k_tmu_bc6h_flash_attn_decode(
        const char * __restrict__ q_data,
        const char * __restrict__ k_lin_data,
        const char * __restrict__ v_lin_data,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        const char * __restrict__ kv_idx_data,
        float * __restrict__ dst,
        float * __restrict__ partial_v,
        float2 * __restrict__ partial_ml,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        int32_t ne01, int32_t ne02, int32_t ne03, size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12, size_t nb11, size_t nb12, size_t nb13,
        size_t nb21, size_t nb22, size_t nb23,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t n_idx, int32_t idx_ne2, int32_t idx_ne3, size_t idx_nb1, size_t idx_nb2, size_t idx_nb3,
        int32_t n_splits) {
    constexpr int D       = 48 * N_BLK6;
    constexpr int N_PASS  = (N_BLK6 + 1) / 2;
    constexpr int N_WARPS = 4;

    const int tid      = threadIdx.x; // 0..127
    const int warp_id  = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    const int half_w   = lane >> 4;   // 0 or 1
    const int ti       = lane & 15;   // 0..15
    const int tx       = ti & 3;
    const int ty       = ti >> 2;

    const int query           = blockIdx.x;
    const int gqa_ratio       = ne02 / ne12;
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_per_seq  = ne12 * n_groups_per_kv;
    const int sequence        = blockIdx.y / groups_per_seq;
    const int group_flat      = blockIdx.y % groups_per_seq;
    const int kv_head         = group_flat / n_groups_per_kv;
    const int local_g         = group_flat % n_groups_per_kv;
    const int h0              = kv_head * gqa_ratio + local_g * G_MAX;
    const int g_cnt           = min(G_MAX, (kv_head + 1) * gqa_ratio - h0);
    const int split_idx       = blockIdx.z;

    if (query >= ne01 || sequence >= ne03 || g_cnt <= 0) return;

    __shared__ float s_q[G_MAX][N_PASS * 3][32];
    __shared__ float s_wm[N_WARPS];
    __shared__ float s_wl[N_WARPS];
    __shared__ float s_wv[N_WARPS][D];

    float slope[G_MAX];
    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        const float * q_ptr = reinterpret_cast<const float *>(
            q_data + sequence * nb03 + head * nb02 + query * nb01);
        slope[g] = tmu_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);
        if (warp_id == 0) {
#pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int b = p * 2 + half_w;
                if (b < N_BLK6) {
                    const int e = b * 48 + ti * 3;
                    s_q[g][p * 3 + 0][lane] = q_ptr[e + 0] * scale;
                    s_q[g][p * 3 + 1][lane] = q_ptr[e + 1] * scale;
                    s_q[g][p * 3 + 2][lane] = q_ptr[e + 2] * scale;
                } else {
                    s_q[g][p * 3 + 0][lane] = 0.0f;
                    s_q[g][p * 3 + 1][lane] = 0.0f;
                    s_q[g][p * 3 + 2][lane] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    const int64_t k_head_blk = k_tmu.base_blk + sequence * k_tmu.nb3_blk + kv_head * k_tmu.nb2_blk;
    const int64_t v_head_blk = v_tmu.base_blk + sequence * v_tmu.nb3_blk + kv_head * v_tmu.nb2_blk;
    const char *  k_lin_head = k_lin_data + sequence * nb13 + kv_head * nb12;
    const char *  v_lin_head = v_lin_data + sequence * nb23 + kv_head * nb22;
    const half *  mask       = mask_data ? reinterpret_cast<const half *>(
        mask_data + (sequence % ne33) * nb33 + query * nb31) : nullptr;
    const int32_t * idx_row  = kv_idx_data ? reinterpret_cast<const int32_t *>(
        kv_idx_data + (sequence % idx_ne3) * idx_nb3 + (kv_head % idx_ne2) * idx_nb2 + query * idx_nb1) : nullptr;

    const int n_total_keys   = idx_row ? n_idx : ne11;
    const int keys_per_split = (n_total_keys + n_splits - 1) / n_splits;
    const int k_begin        = split_idx * keys_per_split;
    const int k_end          = min(n_total_keys, k_begin + keys_per_split);

    float m[G_MAX], l[G_MAX];
    float v_acc[G_MAX][N_PASS * 3];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        m[g] = -FLT_MAX * 0.5f;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < N_PASS * 3; ++j) v_acc[g][j] = 0.0f;
    }

    for (int iter = k_begin + warp_id; iter < k_end; iter += N_WARPS) {
        const int key = idx_row ? idx_row[iter] : iter;
        if (key < 0 || key >= ne11) continue;

        const float m_raw = mask ? __half2float(mask[key]) : 0.0f;
        if (mask && isinf(m_raw) && m_raw < 0.0f) continue;

        float kv[N_PASS * 3];
        if constexpr (K_MODE == TMU_MODE_BC6H) {
            const int64_t k_row_blk = k_head_blk + key * k_tmu.nb1_blk;
#pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int b = p * 2 + half_w;
                if (b < N_BLK6) {
                    const uint32_t kb = static_cast<uint32_t>(k_row_blk + b);
                    const float4 t = tex2D<float4>(
                        k_tmu.tex,
                        static_cast<float>(((kb & k_tmu.wmask) << 2) + static_cast<uint32_t>(tx)) + 0.5f,
                        static_cast<float>(((kb >> k_tmu.wshift) << 2) + static_cast<uint32_t>(ty)) + 0.5f);
                    kv[p * 3 + 0] = t.x;
                    kv[p * 3 + 1] = t.y;
                    kv[p * 3 + 2] = t.z;
                } else {
                    kv[p * 3 + 0] = 0.0f; kv[p * 3 + 1] = 0.0f; kv[p * 3 + 2] = 0.0f;
                }
            }
        } else {
            const char * k_row = k_lin_head + key * nb11;
#pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int b = p * 2 + half_w;
                if (b < N_BLK6) {
                    const int e = b * 48 + ti * 3;
                    kv[p * 3 + 0] = tmu_read_linear_elem<K_MODE>(k_row, e + 0);
                    kv[p * 3 + 1] = tmu_read_linear_elem<K_MODE>(k_row, e + 1);
                    kv[p * 3 + 2] = tmu_read_linear_elem<K_MODE>(k_row, e + 2);
                } else {
                    kv[p * 3 + 0] = 0.0f; kv[p * 3 + 1] = 0.0f; kv[p * 3 + 2] = 0.0f;
                }
            }
        }

        float vv[N_PASS * 3];
        if constexpr (V_MODE == TMU_MODE_BC6H) {
            const int64_t v_row_blk = v_head_blk + key * v_tmu.nb1_blk;
#pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int b = p * 2 + half_w;
                if (b < N_BLK6) {
                    const uint32_t vb = static_cast<uint32_t>(v_row_blk + b);
                    const float4 t = tex2D<float4>(
                        v_tmu.tex,
                        static_cast<float>(((vb & v_tmu.wmask) << 2) + static_cast<uint32_t>(tx)) + 0.5f,
                        static_cast<float>(((vb >> v_tmu.wshift) << 2) + static_cast<uint32_t>(ty)) + 0.5f);
                    vv[p * 3 + 0] = t.x;
                    vv[p * 3 + 1] = t.y;
                    vv[p * 3 + 2] = t.z;
                } else {
                    vv[p * 3 + 0] = 0.0f; vv[p * 3 + 1] = 0.0f; vv[p * 3 + 2] = 0.0f;
                }
            }
        } else {
            const char * v_row = v_lin_head + key * nb21;
#pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int b = p * 2 + half_w;
                if (b < N_BLK6) {
                    const int e = b * 48 + ti * 3;
                    vv[p * 3 + 0] = tmu_read_linear_elem<V_MODE>(v_row, e + 0);
                    vv[p * 3 + 1] = tmu_read_linear_elem<V_MODE>(v_row, e + 1);
                    vv[p * 3 + 2] = tmu_read_linear_elem<V_MODE>(v_row, e + 2);
                } else {
                    vv[p * 3 + 0] = 0.0f; vv[p * 3 + 1] = 0.0f; vv[p * 3 + 2] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (g >= g_cnt) break;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < N_PASS * 3; ++j) {
                dot = fmaf(s_q[g][j][lane], kv[j], dot);
            }
            float score = warp_reduce_sum(dot);
            if (logit_softcap != 0.0f) {
                score = logit_softcap * tanhf(score / logit_softcap);
            }
            if (mask) {
                score += slope[g] * m_raw;
            }
            if (score > m[g]) {
                const float rescale = (l[g] > 0.0f) ? __expf(m[g] - score) : 0.0f;
                m[g] = score;
                l[g] = fmaf(l[g], rescale, 1.0f);
#pragma unroll
                for (int j = 0; j < N_PASS * 3; ++j) {
                    v_acc[g][j] = fmaf(v_acc[g][j], rescale, vv[j]);
                }
            } else {
                const float weight = __expf(score - m[g]);
                l[g] += weight;
#pragma unroll
                for (int j = 0; j < N_PASS * 3; ++j) {
                    v_acc[g][j] = fmaf(vv[j], weight, v_acc[g][j]);
                }
            }
        }
    }

    for (int g = 0; g < g_cnt; ++g) {
        const int head = h0 + g;
        if (lane == 0) {
            s_wm[warp_id] = m[g];
            s_wl[warp_id] = l[g];
        }
#pragma unroll
        for (int p = 0; p < N_PASS; ++p) {
            const int b = p * 2 + half_w;
            if (b < N_BLK6) {
                const int e = b * 48 + ti * 3;
                s_wv[warp_id][e + 0] = v_acc[g][p * 3 + 0];
                s_wv[warp_id][e + 1] = v_acc[g][p * 3 + 1];
                s_wv[warp_id][e + 2] = v_acc[g][p * 3 + 2];
            }
        }
        __syncthreads();

        float m_tot = -FLT_MAX * 0.5f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_wl[w] > 0.0f) m_tot = fmaxf(m_tot, s_wm[w]);
        }
        float ws[N_WARPS];
        float l_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            ws[w] = (s_wl[w] > 0.0f) ? expf(s_wm[w] - m_tot) : 0.0f;
            l_tot = fmaf(s_wl[w], ws[w], l_tot);
        }

        const int64_t qh_idx = (static_cast<int64_t>(sequence) * ne01 + query) * ne02 + head;
        if (n_splits > 1) {
            const int64_t sp_idx = qh_idx * n_splits + split_idx;
            if (tid == 0) partial_ml[sp_idx] = make_float2(m_tot, l_tot);
            float * pv = partial_v + sp_idx * D;
            for (int d = tid; d < D; d += 128) {
                pv[d] = ws[0] * s_wv[0][d] + ws[1] * s_wv[1][d] + ws[2] * s_wv[2][d] + ws[3] * s_wv[3][d];
            }
        } else {
            float o_scale = 1.0f;
            if (sinks != nullptr) {
                const float sv    = sinks[head];
                const float new_m = (l_tot > 0.0f) ? fmaxf(m_tot, sv) : sv;
                const float r_old = (l_tot > 0.0f) ? expf(m_tot - new_m) : 0.0f;
                l_tot   = fmaf(l_tot, r_old, expf(sv - new_m));
                o_scale = r_old;
            }
            const float inv_l = (l_tot > 0.0f) ? (o_scale / l_tot) : 0.0f;
            float * out_row = dst + qh_idx * D;
            for (int d = tid; d < D; d += 128) {
                out_row[d] = inv_l * (ws[0] * s_wv[0][d] + ws[1] * s_wv[1][d] + ws[2] * s_wv[2][d] + ws[3] * s_wv[3][d]);
            }
        }
        __syncthreads();
    }
}

// FlashDecoding Split-K final reduction (supports both BC5_TMU with inverse FWHT-128 and BC6H/linear without FWHT).
template<bool V_IS_BC5>
static __global__ void __launch_bounds__(128)
k_tmu_flash_attn_reduce(
        const float * __restrict__ partial_v,
        const float2 * __restrict__ partial_ml,
        const float * __restrict__ sinks,
        float * __restrict__ dst,
        int32_t ne01, int32_t ne02, int32_t ne03,
        int32_t D,
        int32_t n_splits,
        int32_t dst_stride) {
    const int query = blockIdx.x;
    const int hs    = blockIdx.y;
    const int blk   = blockIdx.z;
    const int tid   = threadIdx.x; // 0..127
    if (query >= ne01 || hs >= ne02 * ne03) return;

    const int sequence = hs / ne02;
    const int head     = hs % ne02;
    const int64_t qh_idx = (static_cast<int64_t>(sequence) * ne01 + query) * ne02 + head;
    const float2 * ml_base = partial_ml + qh_idx * n_splits;
    const float *  v_base  = partial_v  + qh_idx * n_splits * D;

    float m_tot = -FLT_MAX * 0.5f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = ml_base[s];
        if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
    }

    float l_tot = 0.0f;
    if constexpr (V_IS_BC5) {
        const int d = blk * 128 + tid;
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float2 ml = ml_base[s];
            if (ml.y > 0.0f) {
                const float w = expf(ml.x - m_tot);
                l_tot = fmaf(ml.y, w, l_tot);
                acc   = fmaf(v_base[static_cast<int64_t>(s) * D + d], w, acc);
            }
        }
        float o_scale = 1.0f;
        if (sinks != nullptr) {
            const float sv    = sinks[head];
            const float new_m = (l_tot > 0.0f) ? fmaxf(m_tot, sv) : sv;
            const float r_old = (l_tot > 0.0f) ? expf(m_tot - new_m) : 0.0f;
            l_tot   = fmaf(l_tot, r_old, expf(sv - new_m));
            m_tot   = new_m;
            o_scale = r_old;
        }
        const float inv_l = (l_tot > 0.0f) ? (o_scale / l_tot) : 0.0f;
        __shared__ float s_buf[128];
        s_buf[tid] = acc * inv_l;
        __syncthreads();
        dst[qh_idx * dst_stride + d] = tmu_rotate_inverse_128(s_buf, tid);
        if (dst_stride == D + 1 && blk == 0 && tid == 0) {
            dst[qh_idx * dst_stride + D] = (l_tot > 0.0f) ? (m_tot + logf(l_tot)) : -1.0e30f;
        }
    } else {
        for (int s = 0; s < n_splits; ++s) {
            const float2 ml = ml_base[s];
            if (ml.y > 0.0f) {
                l_tot = fmaf(ml.y, expf(ml.x - m_tot), l_tot);
            }
        }
        float o_scale = 1.0f;
        if (sinks != nullptr) {
            const float sv    = sinks[head];
            const float new_m = (l_tot > 0.0f) ? fmaxf(m_tot, sv) : sv;
            const float r_old = (l_tot > 0.0f) ? expf(m_tot - new_m) : 0.0f;
            l_tot   = fmaf(l_tot, r_old, expf(sv - new_m));
            m_tot   = new_m;
            o_scale = r_old;
        }
        const float inv_l = (l_tot > 0.0f) ? (o_scale / l_tot) : 0.0f;
        for (int d = tid; d < D; d += 128) {
            float acc = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                const float2 ml = ml_base[s];
                if (ml.y > 0.0f) {
                    acc = fmaf(v_base[static_cast<int64_t>(s) * D + d], expf(ml.x - m_tot), acc);
                }
            }
            dst[qh_idx * dst_stride + d] = acc * inv_l;
        }
        if (dst_stride == D + 1 && tid == 0) {
            dst[qh_idx * dst_stride + D] = (l_tot > 0.0f) ? (m_tot + logf(l_tot)) : -1.0e30f;
        }
    }
}

// ============================================================================
// Zero-Scratch PTX Tensor-Core MMA Prefill Kernel (BC5_TMU D=128/256 & BC6H D=144/288)
// Streams K & V directly from hardware TMU tex2D -> half2 shared memory -> mma.sync!
// ============================================================================

#if ESE_TMU_KV_HAS_MMA
template<bool IS_BC6H, int D>
static __global__ void __launch_bounds__(128)
k_tmu_flash_attn_mma_prefill(
        const char * __restrict__ q_data,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        const char * __restrict__ mask_data,
        const float * __restrict__ sinks,
        float * __restrict__ dst,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        int32_t ne01, int32_t ne02, int32_t ne03, size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t G_heads,
        int32_t dst_stride) {
#if defined(INT8_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int D2     = D / 2;
    constexpr int D2_PAD = D2 + 4;
    constexpr int BN     = 32;

    const int lane    = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..3
    const int tid     = warp_id * 32 + lane;

    const int q_warps    = 4 / G_heads;
    const int BM         = 16 * q_warps;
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
    half2 * s_q       = reinterpret_cast<half2 *>(smem_raw);
    half2 * s_kv      = s_q + 64 * D2_PAD;
    float * s_rot_in  = reinterpret_cast<float *>(s_kv + BN * D2_PAD);
    float * s_rot_out = s_rot_in + 128;

    // Step 1: Load Q into s_q (forward-rotating via FWHT-128 for BC5_TMU; direct for BC6H).
    for (int row = 0; row < 64; ++row) {
        const int rw    = row >> 4;
        const int rr    = row & 15;
        const int r_q   = q0 + (rw / G_heads) * 16 + rr;
        const int r_h   = h_base + (rw % G_heads);
        half2 * dst_row = s_q + row * D2_PAD;
        if (r_q < ne01) {
            const float * qp = reinterpret_cast<const float *>(
                q_data + sequence * nb03 + r_h * nb02 + r_q * nb01);
            if constexpr (!IS_BC6H) {
                constexpr int N_BLK = D / 128;
#pragma unroll
                for (int blk = 0; blk < N_BLK; ++blk) {
                    s_rot_in[tid] = qp[blk * 128 + tid];
                    __syncthreads();
                    tmu_rotate_forward_128(s_rot_in, s_rot_out, tid);
                    if (tid < 64) {
                        dst_row[blk * 64 + tid] = __floats2half2_rn(s_rot_out[2 * tid], s_rot_out[2 * tid + 1]);
                    }
                    __syncthreads();
                }
            } else {
                for (int d2 = tid; d2 < D2; d2 += 128) {
                    dst_row[d2] = __floats2half2_rn(qp[2 * d2], qp[2 * d2 + 1]);
                }
            }
        } else {
            for (int d2 = tid; d2 < D2; d2 += 128) {
                dst_row[d2] = make_half2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const int64_t k_head_blk = k_tmu.base_blk + sequence * k_tmu.nb3_blk + kv_head * k_tmu.nb2_blk;
    const int64_t v_head_blk = v_tmu.base_blk + sequence * v_tmu.nb3_blk + kv_head * v_tmu.nb2_blk;
    const char *  mask_seq   = mask_data ? (mask_data + (sequence % ne33) * nb33) : nullptr;
    const float   slope      = tmu_alibi_slope(static_cast<uint32_t>(head), max_bias, m0, m1, n_head_log2);

    float m_row[2] = { -FLT_MAX * 0.5f, -FLT_MAX * 0.5f };
    float l_row[2] = { 0.0f, 0.0f };
    tile<16, 8, half2> o_acc[D / 16];

    const half2 * q_warp    = s_q + (warp_id * 16) * D2_PAD;
    const int r_local[2]    = { lane >> 2, 8 + (lane >> 2) };
    const int q_abs_r[2]    = { q_w0 + r_local[0], q_w0 + r_local[1] };

    const int half_w = lane >> 4;
    const int ti     = lane & 15;
    const int tx     = ti & 3;
    const int ty     = ti >> 2;

    auto unpack_kv_tile = [&](const tmu_tex_desc_dev & td, int64_t head_blk, int k0, int n_k_tile) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kl = warp_id * 8 + j;
            half2 * dst_row = s_kv + kl * D2_PAD;
            if (kl < n_k_tile) {
                const int64_t row_blk = head_blk + (k0 + kl) * td.nb1_blk;
                half * dst_h = reinterpret_cast<half *>(dst_row);
                if constexpr (!IS_BC6H) {
                    constexpr int N_BLK = D / 128;
#pragma unroll
                    for (int blk = 0; blk < N_BLK; ++blk) {
                        const int64_t bidx = row_blk + blk;
                        const float sc = __half2float(td.scales[bidx]);
                        const int64_t u4_0 = bidx * 4 + half_w * 2;
                        const float2 t0 = tex2D<float2>(
                            td.tex,
                            static_cast<float>(((u4_0 & td.wmask) << 2) + tx) + 0.5f,
                            static_cast<float>(((u4_0 >> td.wshift) << 2) + ty) + 0.5f);
                        const int64_t u4_1 = u4_0 + 1;
                        const float2 t1 = tex2D<float2>(
                            td.tex,
                            static_cast<float>(((u4_1 & td.wmask) << 2) + tx) + 0.5f,
                            static_cast<float>(((u4_1 >> td.wshift) << 2) + ty) + 0.5f);
                        half * bh = dst_h + blk * 128 + half_w * 64;
                        bh[ 0 + ti] = __float2half_rn(t0.x * sc);
                        bh[16 + ti] = __float2half_rn(t0.y * sc);
                        bh[32 + ti] = __float2half_rn(t1.x * sc);
                        bh[48 + ti] = __float2half_rn(t1.y * sc);
                    }
                } else {
                    constexpr int N_BLK6 = D / 48;
                    constexpr int N_PASS = (N_BLK6 + 1) / 2;
#pragma unroll
                    for (int p = 0; p < N_PASS; ++p) {
                        const int b = p * 2 + half_w;
                        if (b < N_BLK6) {
                            const int64_t bidx = row_blk + b;
                            const float4 t = tex2D<float4>(
                                td.tex,
                                static_cast<float>(((bidx & td.wmask) << 2) + tx) + 0.5f,
                                static_cast<float>(((bidx >> td.wshift) << 2) + ty) + 0.5f);
                            half * bh = dst_h + b * 48 + ti * 3;
                            bh[0] = __float2half_rn(t.x);
                            bh[1] = __float2half_rn(t.y);
                            bh[2] = __float2half_rn(t.z);
                        }
                    }
                }
            } else {
                for (int d2 = lane; d2 < D2; d2 += 32) {
                    dst_row[d2] = make_half2(0.0f, 0.0f);
                }
            }
        }
    };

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
                const float mf = __half2float(reinterpret_cast<const half *>(mask_seq + (q0 + ql) * nb31)[k0 + kl]);
                if (mf != 0.0f) any_nonzero = 1;
                if (!(isinf(mf) && mf < 0.0f)) any_valid = 1;
            }
            if (!__syncthreads_or(any_valid)) continue;
            tile_has_mask = (__syncthreads_or(any_nonzero) != 0);
        }

        unpack_kv_tile(k_tmu, k_head_blk, k0, n_k_tile);
        __syncthreads();

        tile<16, 16, float> s_c[2];
#pragma unroll
        for (int d2 = 0; d2 < D2; d2 += 8) {
            tile<16, 8, half2> q_a, k_b0, k_b1;
            load_ldmatrix(q_a,  q_warp + d2, D2_PAD);
            load_ldmatrix(k_b0, s_kv +  0 * D2_PAD + d2, D2_PAD);
            mma(s_c[0], q_a, k_b0);
            load_ldmatrix(k_b1, s_kv + 16 * D2_PAD + d2, D2_PAD);
            mma(s_c[1], q_a, k_b1);
        }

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
                        m_raw = __half2float(reinterpret_cast<const half *>(mask_seq + q_abs * nb31)[k_abs]);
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
            p_sum[ri] += __shfl_xor_sync(0xffffffffu, p_sum[ri], 1);
            p_sum[ri] += __shfl_xor_sync(0xffffffffu, p_sum[ri], 2);
            if (tile_max[ri] > -FLT_MAX * 0.25f) {
                l_row[ri] = fmaf(l_row[ri], rescale[ri], p_sum[ri]);
            }
        }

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

        unpack_kv_tile(v_tmu, v_head_blk, k0, n_k_tile);
        __syncthreads();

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

    const float sink_v = sinks ? sinks[head] : 0.0f;
    float inv_l[2];
    float lse_row[2];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        float l_fin   = l_row[ri];
        float o_scale = 1.0f;
        float m_fin   = m_row[ri];
        if (sinks != nullptr) {
            const float new_max = (l_fin > 0.0f) ? fmaxf(m_row[ri], sink_v) : sink_v;
            const float rescale = (l_fin > 0.0f) ? expf(m_row[ri] - new_max) : 0.0f;
            l_fin   = fmaf(l_fin, rescale, expf(sink_v - new_max));
            o_scale = rescale;
            m_fin   = new_max;
        }
        inv_l[ri]   = (l_fin > 0.0f) ? (o_scale / l_fin) : 0.0f;
        lse_row[ri] = (l_fin > 0.0f) ? (m_fin + logf(l_fin)) : -1.0e30f;
    }

    half2 * s_o_w = s_q + (warp_id * 16) * D2_PAD;
    const int c4  = lane & 3;
    if (dst_stride == D + 1 && c4 == 0) {
        s_rot_out[warp_id * 16 + r_local[0]] = lse_row[0];
        s_rot_out[warp_id * 16 + r_local[1]] = lse_row[1];
    }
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
        const int rw  = row >> 4;
        const int rr  = row & 15;
        const int r_q = q0 + (rw / G_heads) * 16 + rr;
        const int r_h = h_base + (rw % G_heads);
        if (r_q >= ne01) continue;
        const half2 * src_row = s_q + row * D2_PAD;
        const int64_t qh_idx  = (static_cast<int64_t>(sequence) * ne01 + r_q) * ne02 + r_h;
        if constexpr (!IS_BC6H) {
            constexpr int N_BLK = D / 128;
#pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                const half2 h = src_row[blk * 64 + (tid >> 1)];
                s_rot_in[tid] = (tid & 1) ? __high2float(h) : __low2float(h);
                __syncthreads();
                dst[qh_idx * dst_stride + blk * 128 + tid] = tmu_rotate_inverse_128(s_rot_in, tid);
                __syncthreads();
            }
        } else {
            for (int d = tid; d < D; d += 128) {
                const half2 h = src_row[d >> 1];
                dst[qh_idx * dst_stride + d] = (d & 1) ? __high2float(h) : __low2float(h);
            }
        }
        if (dst_stride == D + 1 && tid == 0) {
            dst[qh_idx * dst_stride + D] = s_rot_out[row];
        }
    }
#else
    GGML_UNUSED(q_data); GGML_UNUSED(k_tmu); GGML_UNUSED(v_tmu); GGML_UNUSED(mask_data);
    GGML_UNUSED(sinks); GGML_UNUSED(dst); GGML_UNUSED(scale); GGML_UNUSED(max_bias);
    GGML_UNUSED(m0); GGML_UNUSED(m1); GGML_UNUSED(n_head_log2); GGML_UNUSED(logit_softcap);
    GGML_UNUSED(ne01); GGML_UNUSED(ne02); GGML_UNUSED(ne03); GGML_UNUSED(nb01); GGML_UNUSED(nb02);
    GGML_UNUSED(nb03); GGML_UNUSED(ne11); GGML_UNUSED(ne12); GGML_UNUSED(ne33);
    GGML_UNUSED(nb31); GGML_UNUSED(nb33); GGML_UNUSED(G_heads); GGML_UNUSED(dst_stride);
#endif
}
#endif

// ============================================================================
// FlashAttention Dispatch & Launchers
// ============================================================================

static int tmu_choose_splits(int n_base_ctas, int ne11, int nsm, int max_ctas_per_sm = 4) {
    const int target_ctas = std::max(64, nsm * max_ctas_per_sm);
    if (ne11 < 512 || n_base_ctas >= target_ctas) return 1;
    int splits = target_ctas / n_base_ctas; // floor -> avoids partial tail wave!
    const int max_by_kv = std::max(1, ne11 / 128);
    splits = std::min(splits, std::min(128, max_by_kv));
    return std::max(1, splits);
}

static bool tmu_mma_prefill_supported(const ggml_tensor * dst) {
#if ESE_TMU_KV_HAS_MMA
    const int32_t precision = dst->op_params[3];
    if (precision == GGML_PREC_F32) return false;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < CC_TURING) return false;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (dst->src[5] != nullptr) return false; // sparse kv_idx uses direct O(n_idx) kernel!
    if (q->ne[1] <= 8) return false;
    if (k->type != v->type || k->ne[0] != v->ne[0] || k->ne[0] != q->ne[0]) return false;

    if (k->type == GGML_TYPE_BC6H) {
        return q->ne[0] == 144 || q->ne[0] == 288;
    }
    if (k->type == GGML_TYPE_BC5_TMU && (q->ne[0] == 128 || q->ne[0] == 256)) {
        if (dst->ne[0] == v->ne[0] + 1) {
            return true;
        }
        if (std::getenv("ESE_TMU_KV_ZERO_SCRATCH") != nullptr &&
            std::strcmp(std::getenv("ESE_TMU_KV_ZERO_SCRATCH"), "1") == 0) {
            return true;
        }
        const size_t f16_scratch_bytes =
            (static_cast<size_t>(ggml_nelements(k)) + static_cast<size_t>(ggml_nelements(v))) * sizeof(half);
        return f16_scratch_bytes > (128ULL * 1024ULL * 1024ULL);
    }
    return false;
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

static bool tmu_bc5_decode_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int km = tmu_mode_for_type(k->type);
    const int vm = tmu_mode_for_type(v->type);
    const bool want_lse = (dst->ne[0] == v->ne[0] + 1);
    const bool linear_lse_ok = want_lse && (km == vm) &&
        (km == TMU_MODE_F16 || km == TMU_MODE_Q8_0 || km == TMU_MODE_Q4_0);
    if (km != TMU_MODE_BC5 && vm != TMU_MODE_BC5 && !linear_lse_ok) return false;
    if (km == TMU_MODE_UNSUPPORTED || vm == TMU_MODE_UNSUPPORTED) return false;
    if (km == TMU_MODE_BC6H || vm == TMU_MODE_BC6H) return false;
    return q->ne[0] == k->ne[0] && k->ne[0] == v->ne[0] &&
           (q->ne[0] == 128 || q->ne[0] == 256 || q->ne[0] == 512);
}

static bool tmu_bc6h_decode_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int km = tmu_mode_for_type(k->type);
    const int vm = tmu_mode_for_type(v->type);
    if (km != TMU_MODE_BC6H && vm != TMU_MODE_BC6H) return false;
    if (km == TMU_MODE_UNSUPPORTED || vm == TMU_MODE_UNSUPPORTED) return false;
    if (km == TMU_MODE_BC5 || vm == TMU_MODE_BC5) return false;
    if (q->ne[0] != k->ne[0] || k->ne[0] != v->ne[0]) return false;
    if (q->ne[0] % 48 != 0) return false;
    const int n_blk6 = static_cast<int>(q->ne[0] / 48);
    const bool dim_ok = (n_blk6 == 2 || n_blk6 == 3 || n_blk6 == 4 || n_blk6 == 6);
    if (!dim_ok) return false;
    if ((km == TMU_MODE_Q4_0 || km == TMU_MODE_Q8_0 || vm == TMU_MODE_Q4_0 || vm == TMU_MODE_Q8_0) &&
        (q->ne[0] % 32 != 0)) {
        return false;
    }
    return true;
}

bool ggml_cuda_tmu_kv_fattn_is_supported(const ggml_tensor * dst) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * k      = dst->src[1];
    const ggml_tensor * v      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * kv_idx = dst->src[5];

    const bool want_lse = (dst->ne[0] == v->ne[0] + 1);
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (dst->ne[0] != v->ne[0] && !want_lse) return false;
    if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) return false;
    if (q->ne[2] % k->ne[2] != 0) return false;
    if (kv_idx && (kv_idx->type != GGML_TYPE_I32 || kv_idx->ne[1] < q->ne[1])) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1])) return false;

    if (want_lse) {
        return tmu_bc5_decode_supported(dst);
    }
    const bool sparse_direct = (kv_idx != nullptr) && (mask == nullptr);
    const bool is_decode_batch = (q->ne[1] <= 64) || sparse_direct;
    if (is_decode_batch && (tmu_bc5_decode_supported(dst) || tmu_bc6h_decode_supported(dst))) {
        return true;
    }
    if (tmu_mma_prefill_supported(dst)) {
        return true;
    }
    // Also support arbitrary-batch BC6H fallback on D=144/288 when precision==F32 (e.g., exact F32 tests!)
    if (tmu_bc6h_decode_supported(dst)) {
        return true;
    }
    return false;
}

// ============================================================================
// RoPE-Safe Bounding-Box + Participation-Ratio Adaptive Sparse Block Selector
// ============================================================================

static __device__ __forceinline__ float tmu_warp_max(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

static __device__ __forceinline__ float tmu_warp_min(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

static __device__ __forceinline__ int tmu_warp_sum_i(int v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

static __device__ __forceinline__ int tmu_warp_max_i(int v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v = max(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

static __device__ __forceinline__ int tmu_warp_min_i(int v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v = min(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

// Kernel 1 (SM-saturated): 1 warp per 64-token block across ALL SMs!
// Performs 100% coalesced mask classification (__ballot_sync) + RoPE-safe bounding-box scoring.
template<int D, int G_CHUNK>
static __global__ void __launch_bounds__(128)
k_tmu_sparse_score_blocks(
        const char * __restrict__ q_data,
        const int32_t * __restrict__ d_bbox_min_i,
        const int32_t * __restrict__ d_bbox_max_i,
        const char * __restrict__ mask_data,
        tmu_rope_mask_512 rope_mask,
        float scale,
        int32_t ne01, int32_t ne02, int32_t ne03,
        size_t nb01, size_t nb02, size_t nb03,
        int32_t ne11, int32_t ne12,
        int32_t ne33, size_t nb31, size_t nb33,
        float beta,
        int32_t n_blocks,
        uint8_t * __restrict__ d_blk_flag,
        float * __restrict__ d_u_scratch) {
    const int query    = blockIdx.z;
    const int hs       = blockIdx.y;
    const int sequence = hs / ne12;
    const int kv_head  = hs % ne12;
    if (query >= ne01 || sequence >= ne03) return;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31
    const int b       = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int cta_id  = (sequence * ne12 + kv_head) * ne01 + query;
    const int gqa     = ne02 / ne12;

    __shared__ float s_q[G_CHUNK][D];

    // Step 1: 100% coalesced 2-instruction mask classification per 64-token block!
    uint8_t fl = 0u;
    if (b < n_blocks) {
        const int t0 = b * TMU_SPARSE_BLOCK_SIZE;
        const int t1 = min(t0 + TMU_SPARSE_BLOCK_SIZE, ne11);
        int n_ok = 0;
        if (!mask_data) {
            n_ok = t1 - t0;
        } else {
            const half * mask = reinterpret_cast<const half *>(
                mask_data + (sequence % ne33) * nb33 + query * nb31);
            const int i0 = t0 + lane;
            const int i1 = t0 + 32 + lane;
            bool ok0 = false, ok1 = false;
            if (i0 < t1) {
                const float mv = __half2float(mask[i0]);
                ok0 = !(isinf(mv) && mv < 0.0f);
            }
            if (i1 < t1) {
                const float mv = __half2float(mask[i1]);
                ok1 = !(isinf(mv) && mv < 0.0f);
            }
            n_ok = __popc(__ballot_sync(0xffffffffu, ok0)) + __popc(__ballot_sync(0xffffffffu, ok1));
        }
        if (n_ok > 0) {
            fl = (n_ok == TMU_SPARSE_BLOCK_SIZE) ? 3u : 1u;
        }
        if (lane == 0) {
            d_blk_flag[static_cast<int64_t>(cta_id) * n_blocks + b] = fl;
        }
    }

    // Step 2: Coalesced RoPE-safe interval upper-bound scoring over all GQA heads in chunks of G_CHUNK.
    const int64_t boff = (static_cast<int64_t>(b) * ne12 + kv_head) * D;
    for (int g0 = 0; g0 < gqa; g0 += G_CHUNK) {
        const int gc = min(G_CHUNK, gqa - g0);
        for (int g = 0; g < gc; ++g) {
            const int head = kv_head * gqa + g0 + g;
            const float * q_ptr = reinterpret_cast<const float *>(
                q_data + sequence * nb03 + head * nb02 + query * nb01);
            for (int d = tid; d < D; d += 128) {
                const bool safe = ((rope_mask.w[d >> 6] >> (d & 63)) & 1ULL) != 0ULL;
                s_q[g][d] = safe ? (q_ptr[d] * scale) : 0.0f;
            }
        }
        __syncthreads();

        if (b < n_blocks && fl == 3u) {
            float acc[G_CHUNK];
#pragma unroll
            for (int g = 0; g < G_CHUNK; ++g) acc[g] = 0.0f;

            for (int d = lane; d < D; d += 32) {
                const bool safe = ((rope_mask.w[d >> 6] >> (d & 63)) & 1ULL) != 0ULL;
                if (safe) {
                    const float bmin = tmu_si2f(d_bbox_min_i[boff + d]);
                    const float bmax = tmu_si2f(d_bbox_max_i[boff + d]);
                    const float mid  = 0.5f * (bmin + bmax);
                    const float half = 0.5f * (bmax - bmin);
#pragma unroll
                    for (int g = 0; g < G_CHUNK; ++g) {
                        if (g < gc) {
                            const float qv = s_q[g][d];
                            if (beta == 1.0f) {
                                acc[g] = fmaf(qv, (qv >= 0.0f ? bmax : bmin), acc[g]);
                            } else {
                                acc[g] = fmaf(qv, mid, fmaf(beta * fabsf(qv), half, acc[g]));
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < G_CHUNK; ++g) {
                if (g < gc) {
                    const float u_gb = warp_reduce_sum(acc[g]);
                    if (lane == 0) {
                        d_u_scratch[(static_cast<int64_t>(cta_id) * gqa + g0 + g) * n_blocks + b] = u_gb;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Kernel 2 (L2-hot reduction): Participation-Ratio adaptive k + Top-k threshold + ascending index emission.
static __global__ void __launch_bounds__(128)
k_tmu_sparse_finalize_blocks(
        const uint8_t * __restrict__ d_blk_flag,
        const float * __restrict__ d_u_scratch,
        const char * __restrict__ mask_data,
        int32_t ne01, int32_t ne02, int32_t ne03,
        int32_t ne11, int32_t ne12,
        int32_t ne33, size_t nb31, size_t nb33,
        int32_t sink_blocks,
        int32_t recent_blocks,
        int32_t k_min,
        int32_t k_max,
        float gamma,
        float tau,
        int32_t max_sparse_blocks,
        int32_t max_sparse_keys,
        int32_t * __restrict__ out_kv_idx,
        int32_t * __restrict__ out_n_keys,
        tmu_sparse_dev_stats * __restrict__ d_stats) {
    const int query    = blockIdx.x;
    const int hs       = blockIdx.y;
    const int sequence = hs / ne12;
    const int kv_head  = hs % ne12;
    if (query >= ne01 || sequence >= ne03) return;

    const int tid      = threadIdx.x; // 0..127
    const int warp_id  = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    const int n_blocks = (ne11 + TMU_SPARSE_BLOCK_SIZE - 1) / TMU_SPARSE_BLOCK_SIZE;
    const int cta_id   = (sequence * ne12 + kv_head) * ne01 + query;
    const int gqa      = ne02 / ne12;
    const half * mask  = mask_data ? reinterpret_cast<const half *>(
        mask_data + (sequence % ne33) * nb33 + query * nb31) : nullptr;

    __shared__ float    s_score[TMU_SPARSE_MAX_BLOCKS];
    __shared__ uint8_t  s_flag[TMU_SPARSE_MAX_BLOCKS];
    __shared__ uint16_t s_kept_blks[TMU_SPARSE_MAX_BLOCKS];
    __shared__ float    s_wred_f[4];
    __shared__ float    s_wred_f2[4];
    __shared__ int      s_wred_i[4];
    __shared__ int      s_first_valid;
    __shared__ int      s_last_valid;
    __shared__ int      s_n_valid_blks;
    __shared__ int      s_n_mandatory;
    __shared__ int      s_n_mid;
    __shared__ int      s_emitted;
    __shared__ int      s_n_kept_blks;
    __shared__ int      s_out_pos;
    __shared__ int      s_k_mid_sel;
    __shared__ float    s_pr_val;

    // Step 1: Load L2-hot pre-classified block flags.
    const uint8_t * fl_row = d_blk_flag + static_cast<int64_t>(cta_id) * n_blocks;
    int my_first = TMU_SPARSE_MAX_BLOCKS;
    int my_last  = -1;
    int my_valid = 0;
    for (int b = tid; b < n_blocks; b += 128) {
        const uint8_t fl = fl_row[b];
        s_flag[b] = fl;
        if (fl & 1u) {
            if (b < my_first) my_first = b;
            if (b > my_last)  my_last  = b;
            ++my_valid;
        }
    }
    int w_first = tmu_warp_min_i(my_first);
    int w_last  = tmu_warp_max_i(my_last);
    int w_valid = tmu_warp_sum_i(my_valid);
    if (lane == 0) s_wred_i[warp_id] = w_first;
    __syncthreads();
    if (tid == 0) s_first_valid = min(min(s_wred_i[0], s_wred_i[1]), min(s_wred_i[2], s_wred_i[3]));
    __syncthreads();
    if (lane == 0) s_wred_i[warp_id] = w_last;
    __syncthreads();
    if (tid == 0) s_last_valid = max(max(s_wred_i[0], s_wred_i[1]), max(s_wred_i[2], s_wred_i[3]));
    __syncthreads();
    if (lane == 0) s_wred_i[warp_id] = w_valid;
    __syncthreads();
    if (tid == 0) s_n_valid_blks = s_wred_i[0] + s_wred_i[1] + s_wred_i[2] + s_wred_i[3];
    __syncthreads();

    const int first_valid = s_first_valid;
    const int last_valid  = s_last_valid;
    if (last_valid < 0 || first_valid > last_valid) {
        if (tid == 0) out_n_keys[cta_id] = 0;
        return;
    }

    int my_mand = 0;
    int my_mid  = 0;
    for (int b = tid; b < n_blocks; b += 128) {
        uint8_t fl = s_flag[b];
        if (!(fl & 1u)) continue;
        const bool is_sink   = (b < first_valid + sink_blocks);
        const bool is_recent = (b > last_valid  - recent_blocks);
        const bool is_full   = (fl & 2u) != 0;
        if (is_sink || is_recent || !is_full) {
            fl |= 4u;
            ++my_mand;
        } else {
            fl |= 8u;
            s_score[b] = -FLT_MAX * 0.5f;
            ++my_mid;
        }
        s_flag[b] = fl;
    }
    int w_mand = tmu_warp_sum_i(my_mand);
    int w_mid  = tmu_warp_sum_i(my_mid);
    if (lane == 0) s_wred_i[warp_id] = w_mand;
    __syncthreads();
    if (tid == 0) s_n_mandatory = s_wred_i[0] + s_wred_i[1] + s_wred_i[2] + s_wred_i[3];
    __syncthreads();
    if (lane == 0) s_wred_i[warp_id] = w_mid;
    __syncthreads();
    if (tid == 0) {
        s_n_mid     = s_wred_i[0] + s_wred_i[1] + s_wred_i[2] + s_wred_i[3];
        s_k_mid_sel = s_n_mid;
        s_pr_val    = static_cast<float>(s_n_mid);
    }
    __syncthreads();

    const int n_mandatory = s_n_mandatory;
    const int n_mid       = s_n_mid;
    if (n_mandatory > max_sparse_blocks) {
        if (tid == 0) out_n_keys[cta_id] = -1;
        return;
    }

    const int k_mid_cap = max(0, max_sparse_blocks - n_mandatory);
    if (n_mid <= k_min && n_mid <= k_mid_cap) {
        for (int b = tid; b < n_blocks; b += 128) {
            if (s_flag[b] & 8u) s_flag[b] |= 4u;
        }
        __syncthreads();
    } else if (n_mid > 0) {
        // Step 2: Per-head max-normalized GQA aggregation from L2-hot d_u_scratch.
        const float * u_cta = d_u_scratch + static_cast<int64_t>(cta_id) * gqa * n_blocks;
        for (int g = 0; g < gqa; ++g) {
            const float * u_row = u_cta + static_cast<int64_t>(g) * n_blocks;
            float lmax = -FLT_MAX * 0.5f;
            for (int b = tid; b < n_blocks; b += 128) {
                if (s_flag[b] & 8u) lmax = fmaxf(lmax, u_row[b]);
            }
            const float wm = tmu_warp_max(lmax);
            if (lane == 0) s_wred_f[warp_id] = wm;
            __syncthreads();
            const float mg = fmaxf(fmaxf(s_wred_f[0], s_wred_f[1]), fmaxf(s_wred_f[2], s_wred_f[3]));
            __syncthreads();
            for (int b = tid; b < n_blocks; b += 128) {
                if (s_flag[b] & 8u) {
                    s_score[b] = fmaxf(s_score[b], u_row[b] - mg);
                }
            }
        }
        __syncthreads();

        // Step 3: Participation-Ratio Adaptive k = clamp(ceil(gamma * p(w)), k_min, min(k_max, n_mid, k_mid_cap))
        float l_max = -FLT_MAX * 0.5f;
        float l_min =  FLT_MAX * 0.5f;
        float l_sum =  0.0f;
        float l_sq  =  0.0f;
        for (int b = tid; b < n_blocks; b += 128) {
            if (!(s_flag[b] & 8u)) continue;
            const float v = s_score[b];
            l_max  = fmaxf(l_max, v);
            l_min  = fminf(l_min, v);
            l_sum += v;
            l_sq  += v * v;
        }
        const float w_smax = tmu_warp_max(l_max);
        const float w_smin = tmu_warp_min(l_min);
        const float w_sum  = warp_reduce_sum(l_sum);
        const float w_sq   = warp_reduce_sum(l_sq);

        if (lane == 0) { s_wred_f[warp_id] = w_smax; s_wred_f2[warp_id] = w_smin; }
        __syncthreads();
        const float s_max = fmaxf(fmaxf(s_wred_f[0], s_wred_f[1]), fmaxf(s_wred_f[2], s_wred_f[3]));
        const float s_min = fminf(fminf(s_wred_f2[0], s_wred_f2[1]), fminf(s_wred_f2[2], s_wred_f2[3]));
        __syncthreads();

        if (lane == 0) { s_wred_f[warp_id] = w_sum; s_wred_f2[warp_id] = w_sq; }
        __syncthreads();
        const float tot_sum  = s_wred_f[0] + s_wred_f[1] + s_wred_f[2] + s_wred_f[3];
        const float tot_sq   = s_wred_f2[0] + s_wred_f2[1] + s_wred_f2[2] + s_wred_f2[3];
        const float mean_s   = tot_sum / static_cast<float>(n_mid);
        const float var_s    = fmaxf(tot_sq / static_cast<float>(n_mid) - mean_s * mean_s, 0.0f);
        const float inv_temp = 1.0f / fmaxf(tau * sqrtf(var_s), 1.0e-6f);
        __syncthreads();

        float l_z1 = 0.0f;
        float l_z2 = 0.0f;
        for (int b = tid; b < n_blocks; b += 128) {
            if (!(s_flag[b] & 8u)) continue;
            const float ex = __expf((s_score[b] - s_max) * inv_temp);
            l_z1 += ex;
            l_z2 += ex * ex;
        }
        const float w_z1 = warp_reduce_sum(l_z1);
        const float w_z2 = warp_reduce_sum(l_z2);
        if (lane == 0) { s_wred_f[warp_id] = w_z1; s_wred_f2[warp_id] = w_z2; }
        __syncthreads();
        const float z1 = s_wred_f[0] + s_wred_f[1] + s_wred_f[2] + s_wred_f[3];
        const float z2 = s_wred_f2[0] + s_wred_f2[1] + s_wred_f2[2] + s_wred_f2[3];
        const float pr = (z2 > 1.0e-12f) ? ((z1 * z1) / z2) : static_cast<float>(n_mid);
        const int   k_hi  = min(min(k_max, n_mid), k_mid_cap);
        const int   k_lo  = min(k_min, k_hi);
        const int   k_mid = max(k_lo, min(k_hi, static_cast<int>(ceilf(gamma * pr))));
        if (tid == 0) {
            s_k_mid_sel = k_mid;
            s_pr_val    = pr;
        }
        __syncthreads();

        // Step 4: Exact Top-k_mid threshold selection via 22-iteration parallel binary search in shared memory.
        if (k_mid >= n_mid) {
            for (int b = tid; b < n_blocks; b += 128) {
                if (s_flag[b] & 8u) s_flag[b] |= 4u;
            }
            __syncthreads();
        } else if (k_mid > 0) {
            float lo = s_min;
            float hi = s_max;
            for (int it = 0; it < 22; ++it) {
                const float mid = 0.5f * (lo + hi);
                int c = 0;
                for (int b = tid; b < n_blocks; b += 128) {
                    if ((s_flag[b] & 8u) && s_score[b] >= mid) ++c;
                }
                const int wc = tmu_warp_sum_i(c);
                if (lane == 0) s_wred_i[warp_id] = wc;
                __syncthreads();
                const int tot_c = s_wred_i[0] + s_wred_i[1] + s_wred_i[2] + s_wred_i[3];
                if (tot_c >= k_mid) lo = mid;
                else                hi = mid;
                __syncthreads();
            }
            const float thresh = lo;
            if (tid == 0) s_emitted = 0;
            __syncthreads();

            for (int b = tid; b < n_blocks; b += 128) {
                if ((s_flag[b] & 8u) && s_score[b] > thresh) {
                    const int slot = atomicAdd(&s_emitted, 1);
                    if (slot < k_mid) s_flag[b] |= 4u;
                }
            }
            __syncthreads();
            for (int b = tid; b < n_blocks; b += 128) {
                if ((s_flag[b] & 8u) && !(s_flag[b] & 4u) && s_score[b] >= thresh) {
                    const int slot = atomicAdd(&s_emitted, 1);
                    if (slot < k_mid) s_flag[b] |= 4u;
                }
            }
            __syncthreads();
        }
    }

    // Step 5: Compact kept blocks in strictly ascending order and emit token IDs.
    if (tid == 0) {
        int nk = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (s_flag[b] & 4u) {
                s_kept_blks[nk++] = static_cast<uint16_t>(b);
            }
        }
        s_n_kept_blks = nk;
        s_out_pos     = 0;
    }
    __syncthreads();

    const int n_kept_blks = s_n_kept_blks;
    int32_t * out_row = out_kv_idx + static_cast<int64_t>(cta_id) * max_sparse_keys;
    int out_pos = 0;
    for (int j = 0; j < n_kept_blks; ++j) {
        const int blk = static_cast<int>(s_kept_blks[j]);
        const int t0  = blk * TMU_SPARSE_BLOCK_SIZE;
        const int t1  = min(t0 + TMU_SPARSE_BLOCK_SIZE, ne11);
        if ((s_flag[blk] & 2u) && (t1 - t0 == TMU_SPARSE_BLOCK_SIZE)) {
            if (tid < TMU_SPARSE_BLOCK_SIZE && out_pos + tid < max_sparse_keys) {
                out_row[out_pos + tid] = t0 + tid;
            }
            out_pos += TMU_SPARSE_BLOCK_SIZE;
        } else {
            if (tid == 0) {
                int p = out_pos;
                for (int t = t0; t < t1 && p < max_sparse_keys; ++t) {
                    if (!mask) {
                        out_row[p++] = t;
                    } else {
                        const float mv = __half2float(mask[t]);
                        if (!(isinf(mv) && mv < 0.0f)) {
                            out_row[p++] = t;
                        }
                    }
                }
                s_out_pos = p;
            }
            __syncthreads();
            out_pos = s_out_pos;
        }
    }

    if (tid == 0) {
        out_n_keys[cta_id] = min(out_pos, max_sparse_keys);
        if (d_stats != nullptr) {
            const unsigned long long pr_x1000 = static_cast<unsigned long long>(llroundf(s_pr_val * 1000.0f));
            atomicAdd(&d_stats->calls, 1ULL);
            atomicAdd(&d_stats->total_valid_blocks, static_cast<unsigned long long>(s_n_valid_blks));
            atomicAdd(&d_stats->kept_total_blocks, static_cast<unsigned long long>(n_kept_blks));
            atomicAdd(&d_stats->total_mid_blocks, static_cast<unsigned long long>(n_mid));
            atomicAdd(&d_stats->kept_mid_blocks, static_cast<unsigned long long>(s_k_mid_sel));
            atomicAdd(&d_stats->sum_pr_x1000, pr_x1000);
            atomicMax(&d_stats->max_pr_x1000, pr_x1000);
            atomicMin(&d_stats->min_pr_x1000, pr_x1000);
        }
    }
}

template<int K_MODE, int V_MODE, int N_BLK, int G_MAX>
static void launch_tmu_bc5_decode_typed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        ggml_cuda_tmu_entry * ek,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        bool use_cutlass_name) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * k      = dst->src[1];
    const ggml_tensor * v      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * sinks  = dst->src[4];
    const ggml_tensor * kv_idx = dst->src[5];

    constexpr int D       = 128 * N_BLK;
    constexpr int G_CHUNK = (D <= 256) ? 8 : 4;

    // Optional RoPE-safe bounding-box + participation-ratio adaptive sparse decode for BC5_TMU K:
    const tmu_sparse_kv_cfg scfg = tmu_sparse_kv_get_cfg();
    const int n_kv_blocks = static_cast<int>((k->ne[1] + TMU_SPARSE_BLOCK_SIZE - 1) / TMU_SPARSE_BLOCK_SIZE);
    const bool can_sparse =
        (K_MODE == TMU_MODE_BC5) &&
        scfg.enabled &&
        (kv_idx == nullptr) &&
        (ek != nullptr) &&
        ek->bbox_valid &&
        (ek->d_bbox_min_i != nullptr) &&
        (ek->d_bbox_max_i != nullptr) &&
        (ek->bbox_head_dim == D) &&
        (ek->bbox_n_head_kv == k->ne[2]) &&
        (k_tmu.base_blk == 0) &&
        (k_tmu.nb2_blk == N_BLK) &&
        (k_tmu.nb1_blk == static_cast<int64_t>(k->ne[2]) * N_BLK) &&
        (max_bias == 0.0f) &&
        (q->ne[1] <= 8) &&
        (q->ne[3] == 1) &&
        (k->ne[1] >= scfg.min_kv) &&
        (n_kv_blocks <= TMU_SPARSE_MAX_BLOCKS) &&
        (n_kv_blocks <= ek->bbox_n_pages) &&
        (n_kv_blocks > scfg.sink_blocks + scfg.recent_blocks + scfg.k_min);

    ggml_cuda_pool_alloc<int32_t> sparse_kv_idx(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> sparse_n_keys(ctx.pool());
    ggml_cuda_pool_alloc<float>   sparse_u_buf(ctx.pool());
    ggml_cuda_pool_alloc<uint8_t> sparse_blk_flag(ctx.pool());

    const char *    eff_kv_idx_data  = kv_idx ? static_cast<const char *>(kv_idx->data) : nullptr;
    const int32_t * eff_active_nkeys = nullptr;
    int32_t         eff_n_idx        = kv_idx ? int32_t(kv_idx->ne[0]) : 0;
    int32_t         eff_idx_ne2      = kv_idx ? int32_t(kv_idx->ne[2]) : 1;
    int32_t         eff_idx_ne3      = kv_idx ? int32_t(kv_idx->ne[3]) : 1;
    size_t          eff_idx_nb1      = kv_idx ? kv_idx->nb[1] : 0;
    size_t          eff_idx_nb2      = kv_idx ? kv_idx->nb[2] : 0;
    size_t          eff_idx_nb3      = kv_idx ? kv_idx->nb[3] : 0;
    int             n_iter_keys      = kv_idx ? static_cast<int>(kv_idx->ne[0]) : static_cast<int>(k->ne[1]);

    if (can_sparse) {
        const int max_sparse_blocks = std::min(n_kv_blocks, scfg.sink_blocks + scfg.recent_blocks + scfg.k_max + 8);
        const int max_sparse_keys   = std::min<int>(static_cast<int>(k->ne[1]), max_sparse_blocks * TMU_SPARSE_BLOCK_SIZE);
        const int n_ctas            = static_cast<int>(q->ne[1] * k->ne[2] * q->ne[3]);
        const int gqa_all           = static_cast<int>(q->ne[2] / k->ne[2]);

        sparse_kv_idx.alloc(static_cast<size_t>(n_ctas) * static_cast<size_t>(max_sparse_keys));
        sparse_n_keys.alloc(static_cast<size_t>(n_ctas));
        sparse_u_buf.alloc(static_cast<size_t>(n_ctas) * static_cast<size_t>(gqa_all) * static_cast<size_t>(n_kv_blocks));
        sparse_blk_flag.alloc(static_cast<size_t>(n_ctas) * static_cast<size_t>(n_kv_blocks));

        const dim3 score_grid(static_cast<int>((n_kv_blocks + 3) / 4), static_cast<int>(k->ne[2] * q->ne[3]), static_cast<int>(q->ne[1]));
        k_tmu_sparse_score_blocks<D, G_CHUNK><<<score_grid, 128, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            ek->d_bbox_min_i, ek->d_bbox_max_i,
            mask ? static_cast<const char *>(mask->data) : nullptr,
            ek->rope_safe_mask,
            scale,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]),
            q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]),
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            scfg.beta, n_kv_blocks,
            sparse_blk_flag.get(),
            sparse_u_buf.get());
        CUDA_CHECK(cudaGetLastError());

        const dim3 fin_grid(static_cast<int>(q->ne[1]), static_cast<int>(k->ne[2] * q->ne[3]), 1);
        k_tmu_sparse_finalize_blocks<<<fin_grid, 128, 0, ctx.stream()>>>(
            sparse_blk_flag.get(),
            sparse_u_buf.get(),
            mask ? static_cast<const char *>(mask->data) : nullptr,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]),
            int32_t(k->ne[1]), int32_t(k->ne[2]),
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            scfg.sink_blocks, scfg.recent_blocks, scfg.k_min, scfg.k_max,
            scfg.gamma, scfg.tau,
            max_sparse_blocks, max_sparse_keys,
            sparse_kv_idx.get(),
            sparse_n_keys.get(),
            scfg.stats ? g_tmu_sparse_stats[ctx.device] : nullptr);
        CUDA_CHECK(cudaGetLastError());

        eff_kv_idx_data  = reinterpret_cast<const char *>(sparse_kv_idx.get());
        eff_active_nkeys = sparse_n_keys.get();
        eff_n_idx        = max_sparse_keys;
        eff_idx_ne2      = int32_t(k->ne[2]);
        eff_idx_ne3      = int32_t(q->ne[3]);
        eff_idx_nb1      = static_cast<size_t>(max_sparse_keys) * sizeof(int32_t);
        eff_idx_nb2      = static_cast<size_t>(q->ne[1]) * eff_idx_nb1;
        eff_idx_nb3      = static_cast<size_t>(k->ne[2]) * eff_idx_nb2;
        n_iter_keys      = max_sparse_keys;
    }

    const int gqa_ratio       = static_cast<int>(q->ne[2] / k->ne[2]);
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_y        = static_cast<int>(k->ne[2] * n_groups_per_kv * q->ne[3]);
    const int n_base_ctas     = static_cast<int>(q->ne[1]) * groups_y;
    const int nsm             = ggml_cuda_info().devices[ctx.device].nsm;
    const int ctas_per_sm     = (N_BLK >= 2 && G_MAX >= 8) ? 3 : 4;
    const int n_splits        = tmu_choose_splits(n_base_ctas, n_iter_keys, nsm, ctas_per_sm);

    ggml_cuda_pool_alloc<float>  partial_v(ctx.pool());
    ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
    if (n_splits > 1) {
        const size_t total_qh = static_cast<size_t>(q->ne[1]) * static_cast<size_t>(q->ne[2]) * static_cast<size_t>(q->ne[3]);
        partial_v.alloc(total_qh * static_cast<size_t>(n_splits) * static_cast<size_t>(128 * N_BLK));
        partial_ml.alloc(total_qh * static_cast<size_t>(n_splits));
    }

    const int32_t dst_stride = static_cast<int32_t>(dst->ne[0]);
    const dim3 blocks(static_cast<int>(q->ne[1]), groups_y, n_splits);
    if constexpr (K_MODE == TMU_MODE_BC5 && V_MODE == TMU_MODE_BC5) {
        if (use_cutlass_name) {
            k_tmu_bc5_flash_attn_decode_cutlass<N_BLK, G_MAX><<<blocks, 128, 0, ctx.stream()>>>(
                static_cast<const char *>(q->data),
                static_cast<const char *>(k->data),
                static_cast<const char *>(v->data),
                k_tmu, v_tmu,
                mask ? static_cast<const char *>(mask->data) : nullptr,
                sinks ? static_cast<const float *>(sinks->data) : nullptr,
                eff_kv_idx_data, eff_active_nkeys,
                static_cast<float *>(dst->data),
                n_splits > 1 ? partial_v.get() : nullptr,
                n_splits > 1 ? partial_ml.get() : nullptr,
                scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
                int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
                v->nb[1], v->nb[2], v->nb[3],
                mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
                eff_n_idx, eff_idx_ne2, eff_idx_ne3, eff_idx_nb1, eff_idx_nb2, eff_idx_nb3,
                n_splits, dst_stride);
        } else {
            k_tmu_bc5_flash_attn_decode_std<K_MODE, V_MODE, N_BLK, G_MAX><<<blocks, 128, 0, ctx.stream()>>>(
                static_cast<const char *>(q->data),
                static_cast<const char *>(k->data),
                static_cast<const char *>(v->data),
                k_tmu, v_tmu,
                mask ? static_cast<const char *>(mask->data) : nullptr,
                sinks ? static_cast<const float *>(sinks->data) : nullptr,
                eff_kv_idx_data, eff_active_nkeys,
                static_cast<float *>(dst->data),
                n_splits > 1 ? partial_v.get() : nullptr,
                n_splits > 1 ? partial_ml.get() : nullptr,
                scale, max_bias, m0, m1, n_head_log2, logit_softcap,
                int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
                int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
                v->nb[1], v->nb[2], v->nb[3],
                mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
                eff_n_idx, eff_idx_ne2, eff_idx_ne3, eff_idx_nb1, eff_idx_nb2, eff_idx_nb3,
                n_splits, dst_stride);
        }
    } else {
        GGML_UNUSED(use_cutlass_name);
        k_tmu_bc5_flash_attn_decode_std<K_MODE, V_MODE, N_BLK, G_MAX><<<blocks, 128, 0, ctx.stream()>>>(
            static_cast<const char *>(q->data),
            static_cast<const char *>(k->data),
            static_cast<const char *>(v->data),
            k_tmu, v_tmu,
            mask ? static_cast<const char *>(mask->data) : nullptr,
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            eff_kv_idx_data, eff_active_nkeys,
            static_cast<float *>(dst->data),
            n_splits > 1 ? partial_v.get() : nullptr,
            n_splits > 1 ? partial_ml.get() : nullptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
            int32_t(k->ne[1]), int32_t(k->ne[2]), k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3],
            mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
            eff_n_idx, eff_idx_ne2, eff_idx_ne3, eff_idx_nb1, eff_idx_nb2, eff_idx_nb3,
            n_splits, dst_stride);
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 rblocks(static_cast<int>(q->ne[1]), static_cast<int>(q->ne[2] * q->ne[3]), (V_MODE == TMU_MODE_BC5) ? N_BLK : 1);
        k_tmu_flash_attn_reduce<(V_MODE == TMU_MODE_BC5)><<<rblocks, 128, 0, ctx.stream()>>>(
            partial_v.get(), partial_ml.get(),
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            static_cast<float *>(dst->data),
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), 128 * N_BLK, n_splits, dst_stride);
        CUDA_CHECK(cudaGetLastError());
    }
}

template<int K_MODE, int V_MODE>
static void dispatch_tmu_bc5_dim(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        ggml_cuda_tmu_entry * ek,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap,
        bool use_cutlass_name) {
    const int64_t D = dst->src[0]->ne[0];
    const int gqa   = static_cast<int>(dst->src[0]->ne[2] / dst->src[1]->ne[2]);
    if (D == 128) {
        if (gqa >= 8) launch_tmu_bc5_decode_typed<K_MODE, V_MODE, 1, 8>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
        else          launch_tmu_bc5_decode_typed<K_MODE, V_MODE, 1, 4>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
    } else if (D == 256) {
        if (gqa >= 8) launch_tmu_bc5_decode_typed<K_MODE, V_MODE, 2, 8>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
        else          launch_tmu_bc5_decode_typed<K_MODE, V_MODE, 2, 4>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
    } else {
        launch_tmu_bc5_decode_typed<K_MODE, V_MODE, 4, 2>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
    }
}

template<int K_MODE, int V_MODE, int N_BLK6, int G_MAX>
static void launch_tmu_bc6h_decode_typed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * k      = dst->src[1];
    const ggml_tensor * v      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * sinks  = dst->src[4];
    const ggml_tensor * kv_idx = dst->src[5];

    const int gqa_ratio       = static_cast<int>(q->ne[2] / k->ne[2]);
    const int n_groups_per_kv = (gqa_ratio + G_MAX - 1) / G_MAX;
    const int groups_y        = static_cast<int>(k->ne[2] * n_groups_per_kv * q->ne[3]);
    const int n_base_ctas     = static_cast<int>(q->ne[1]) * groups_y;
    const int n_iter_keys     = kv_idx ? static_cast<int>(kv_idx->ne[0]) : static_cast<int>(k->ne[1]);
    const int nsm             = ggml_cuda_info().devices[ctx.device].nsm;
    const int ctas_per_sm     = (N_BLK6 >= 6 && G_MAX >= 8) ? 3 : 4;
    const int n_splits        = tmu_choose_splits(n_base_ctas, n_iter_keys, nsm, ctas_per_sm);

    ggml_cuda_pool_alloc<float>  partial_v(ctx.pool());
    ggml_cuda_pool_alloc<float2> partial_ml(ctx.pool());
    if (n_splits > 1) {
        const size_t total_qh = static_cast<size_t>(q->ne[1]) * static_cast<size_t>(q->ne[2]) * static_cast<size_t>(q->ne[3]);
        partial_v.alloc(total_qh * static_cast<size_t>(n_splits) * static_cast<size_t>(48 * N_BLK6));
        partial_ml.alloc(total_qh * static_cast<size_t>(n_splits));
    }

    const dim3 blocks(static_cast<int>(q->ne[1]), groups_y, n_splits);
    k_tmu_bc6h_flash_attn_decode<K_MODE, V_MODE, N_BLK6, G_MAX><<<blocks, 128, 0, ctx.stream()>>>(
        static_cast<const char *>(q->data),
        static_cast<const char *>(k->data),
        static_cast<const char *>(v->data),
        k_tmu, v_tmu,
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
        kv_idx ? kv_idx->nb[1] : 0, kv_idx ? kv_idx->nb[2] : 0, kv_idx ? kv_idx->nb[3] : 0,
        n_splits);
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 rblocks(static_cast<int>(q->ne[1]), static_cast<int>(q->ne[2] * q->ne[3]), 1);
        k_tmu_flash_attn_reduce<false><<<rblocks, 128, 0, ctx.stream()>>>(
            partial_v.get(), partial_ml.get(),
            sinks ? static_cast<const float *>(sinks->data) : nullptr,
            static_cast<float *>(dst->data),
            int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), 48 * N_BLK6, n_splits, 48 * N_BLK6);
        CUDA_CHECK(cudaGetLastError());
    }
}

template<int K_MODE, int V_MODE>
static void dispatch_tmu_bc6h_dim(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap) {
    const int n_blk6 = static_cast<int>(dst->src[0]->ne[0] / 48);
    const int gqa    = static_cast<int>(dst->src[0]->ne[2] / dst->src[1]->ne[2]);
    if      (n_blk6 == 2) launch_tmu_bc6h_decode_typed<K_MODE, V_MODE, 2, 4>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (n_blk6 == 3) launch_tmu_bc6h_decode_typed<K_MODE, V_MODE, 3, 4>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (n_blk6 == 4) launch_tmu_bc6h_decode_typed<K_MODE, V_MODE, 4, 4>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else if (gqa >= 8)    launch_tmu_bc6h_decode_typed<K_MODE, V_MODE, 6, 8>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
    else                  launch_tmu_bc6h_decode_typed<K_MODE, V_MODE, 6, 4>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
}

#if ESE_TMU_KV_HAS_MMA
template<bool IS_BC6H, int D>
static void launch_tmu_mma_prefill(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        tmu_tex_desc_dev k_tmu,
        tmu_tex_desc_dev v_tmu,
        float scale, float max_bias, float m0, float m1, uint32_t n_head_log2, float logit_softcap) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int32_t gqa     = int32_t(q->ne[2] / k->ne[2]);
    const int32_t G_heads = (gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
    const int32_t BM      = 16 * (4 / G_heads);
    const int32_t n_hg    = int32_t(q->ne[2]) / G_heads;
    const dim3 blocks(int((q->ne[1] + BM - 1) / BM), int(n_hg * q->ne[3]), 1);
    const dim3 threads(32, 4, 1);

    constexpr size_t smem_bytes = (64u + 32u) * (static_cast<size_t>(D / 2) + 4u) * sizeof(half2) + 256u * sizeof(float);
    if constexpr (smem_bytes > 48u * 1024u) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_tmu_flash_attn_mma_prefill<IS_BC6H, D>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }
    k_tmu_flash_attn_mma_prefill<IS_BC6H, D><<<blocks, threads, smem_bytes, ctx.stream()>>>(
        static_cast<const char *>(q->data),
        k_tmu, v_tmu,
        mask ? static_cast<const char *>(mask->data) : nullptr,
        sinks ? static_cast<const float *>(sinks->data) : nullptr,
        static_cast<float *>(dst->data),
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        int32_t(q->ne[1]), int32_t(q->ne[2]), int32_t(q->ne[3]), q->nb[1], q->nb[2], q->nb[3],
        int32_t(k->ne[1]), int32_t(k->ne[2]),
        mask ? int32_t(mask->ne[3]) : 1, mask ? mask->nb[1] : 0, mask ? mask->nb[3] : 0,
        G_heads,
        int32_t(dst->ne[0]));
    CUDA_CHECK(cudaGetLastError());
}
#endif

void ggml_cuda_tmu_kv_flash_attn(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tmu_kv_fattn_is_supported(dst));
    ggml_cuda_tmu_kv_ensure_tables(ctx.device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const uint32_t n_head      = static_cast<uint32_t>(q->ne[2]);
    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(floorf(log2f(static_cast<float>(n_head))));
    const float m0 = powf(2.0f, -max_bias / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    tmu_tex_desc_dev k_tmu = {};
    tmu_tex_desc_dev v_tmu = {};
    ggml_cuda_tmu_entry * ek = nullptr;
    if (ggml_cuda_tmu_kv_type_supported(k->type)) {
        ek = tmu_ensure_entry(ctx.device, k, /*need_linear_sync=*/true, ctx.stream());
        k_tmu = make_tmu_tex_desc(ek, k);
    }
    if (ggml_cuda_tmu_kv_type_supported(v->type)) {
        ggml_cuda_tmu_entry * ev = tmu_ensure_entry(ctx.device, v, /*need_linear_sync=*/true, ctx.stream());
        v_tmu = make_tmu_tex_desc(ev, v);
    }

#if ESE_TMU_KV_HAS_MMA
    if ((dst->ne[0] == v->ne[0] || dst->ne[0] == v->ne[0] + 1) && tmu_mma_prefill_supported(dst)) {
        if (k->type == GGML_TYPE_BC6H) {
            if (q->ne[0] == 144) launch_tmu_mma_prefill<true, 144>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else                 launch_tmu_mma_prefill<true, 288>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        } else {
            if (q->ne[0] == 128) launch_tmu_mma_prefill<false, 128>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
            else                 launch_tmu_mma_prefill<false, 256>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        }
        return;
    }
#endif

    // ptxas "cutlass" kernel-name heuristic: verified on RTX 3080 (sm_86) to eliminate
    // 16B/8B local spills at D=128 and win +2.2%..+3.5% on both D=128 and D=256.
    // Enabled by default for BC5+BC5 decode (set ESE_TMU_KV_CUTLASS_NAME=0 to force std).
    static const bool use_cutlass_name = []() {
        const char * e = std::getenv("ESE_TMU_KV_CUTLASS_NAME");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();

    const int km = tmu_mode_for_type(k->type);
    const int vm = tmu_mode_for_type(v->type);

    if (tmu_bc5_decode_supported(dst)) {
        if      (km == TMU_MODE_BC5  && vm == TMU_MODE_BC5)  dispatch_tmu_bc5_dim<TMU_MODE_BC5,  TMU_MODE_BC5 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, use_cutlass_name);
        else if (km == TMU_MODE_BC5  && vm == TMU_MODE_F16)  dispatch_tmu_bc5_dim<TMU_MODE_BC5,  TMU_MODE_F16 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_BC5  && vm == TMU_MODE_Q4_0) dispatch_tmu_bc5_dim<TMU_MODE_BC5,  TMU_MODE_Q4_0>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_BC5  && vm == TMU_MODE_Q8_0) dispatch_tmu_bc5_dim<TMU_MODE_BC5,  TMU_MODE_Q8_0>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_F16  && vm == TMU_MODE_BC5)  dispatch_tmu_bc5_dim<TMU_MODE_F16,  TMU_MODE_BC5 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_Q4_0 && vm == TMU_MODE_BC5)  dispatch_tmu_bc5_dim<TMU_MODE_Q4_0, TMU_MODE_BC5 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_Q8_0 && vm == TMU_MODE_BC5)  dispatch_tmu_bc5_dim<TMU_MODE_Q8_0, TMU_MODE_BC5 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_F16  && vm == TMU_MODE_F16)  dispatch_tmu_bc5_dim<TMU_MODE_F16,  TMU_MODE_F16 >(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_Q8_0 && vm == TMU_MODE_Q8_0) dispatch_tmu_bc5_dim<TMU_MODE_Q8_0, TMU_MODE_Q8_0>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else if (km == TMU_MODE_Q4_0 && vm == TMU_MODE_Q4_0) dispatch_tmu_bc5_dim<TMU_MODE_Q4_0, TMU_MODE_Q4_0>(ctx, dst, k_tmu, v_tmu, ek, scale, max_bias, m0, m1, n_head_log2, logit_softcap, false);
        else GGML_ABORT("unsupported TMU BC5 K/V mode pair (%d, %d)", km, vm);
        return;
    }

    if (tmu_bc6h_decode_supported(dst)) {
        if      (km == TMU_MODE_BC6H && vm == TMU_MODE_BC6H) dispatch_tmu_bc6h_dim<TMU_MODE_BC6H, TMU_MODE_BC6H>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_BC6H && vm == TMU_MODE_F16)  dispatch_tmu_bc6h_dim<TMU_MODE_BC6H, TMU_MODE_F16 >(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_BC6H && vm == TMU_MODE_Q4_0) dispatch_tmu_bc6h_dim<TMU_MODE_BC6H, TMU_MODE_Q4_0>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_BC6H && vm == TMU_MODE_Q8_0) dispatch_tmu_bc6h_dim<TMU_MODE_BC6H, TMU_MODE_Q8_0>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_F16  && vm == TMU_MODE_BC6H) dispatch_tmu_bc6h_dim<TMU_MODE_F16,  TMU_MODE_BC6H>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_Q4_0 && vm == TMU_MODE_BC6H) dispatch_tmu_bc6h_dim<TMU_MODE_Q4_0, TMU_MODE_BC6H>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else if (km == TMU_MODE_Q8_0 && vm == TMU_MODE_BC6H) dispatch_tmu_bc6h_dim<TMU_MODE_Q8_0, TMU_MODE_BC6H>(ctx, dst, k_tmu, v_tmu, scale, max_bias, m0, m1, n_head_log2, logit_softcap);
        else GGML_ABORT("unsupported TMU BC6H K/V mode pair (%d, %d)", km, vm);
        return;
    }

    GGML_ABORT("ggml_cuda_tmu_kv_flash_attn: unsupported shape/type");
}

// ============================================================================
// ptxas "cutlass" Kernel-Name A/B Benchmark Hook (called by test-tmu-kv-cuda)
// ============================================================================

template <int NB, int GM>
static void tmu_kv_bench_cutlass_ab_impl(
        const dim3 blocks,
        const void * d_q,
        void * d_o,
        float * d_pv,
        float2 * d_pml,
        const tmu_tex_desc_dev k_tmu,
        const tmu_tex_desc_dev v_tmu,
        const float scale,
        const uint32_t nh_log2,
        const int head_dim,
        const int n_kv,
        const int n_head_q,
        const int n_head_kv,
        const int n_splits,
        const int iters,
        int * out_regs_std,
        size_t * out_local_std,
        float * out_us_std,
        int * out_regs_cutlass,
        size_t * out_local_cutlass,
        float * out_us_cutlass) {
    cudaFuncAttributes attr_std = {}, attr_cut = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr_std, k_tmu_bc5_flash_attn_decode_std<TMU_MODE_BC5, TMU_MODE_BC5, NB, GM>));
    CUDA_CHECK(cudaFuncGetAttributes(&attr_cut, k_tmu_bc5_flash_attn_decode_cutlass<NB, GM>));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

    // Lock GPU solidly into P0 boost clocks (~50-100ms warmup) before A/B timing!
    for (int w = 0; w < 400; ++w) {
        k_tmu_bc5_flash_attn_decode_std<TMU_MODE_BC5, TMU_MODE_BC5, NB, GM><<<blocks, 128>>>(
            static_cast<const char *>(d_q), nullptr, nullptr, k_tmu, v_tmu,
            nullptr, nullptr, nullptr, nullptr, static_cast<float *>(d_o), d_pv, d_pml,
            scale, 0.0f, 1.0f, 1.0f, nh_log2, 0.0f,
            1, n_head_q, 1, head_dim * sizeof(float), head_dim * sizeof(float), 0,
            n_kv, n_head_kv, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, n_splits, head_dim);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    // Timed ABBA (std -> cutlass -> cutlass -> std) in locked P0 clocks to eliminate order bias
    const int n_timed = std::max(iters, 200);
    auto time_std = [&]() {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int it = 0; it < n_timed; ++it) {
            k_tmu_bc5_flash_attn_decode_std<TMU_MODE_BC5, TMU_MODE_BC5, NB, GM><<<blocks, 128>>>(
                static_cast<const char *>(d_q), nullptr, nullptr, k_tmu, v_tmu,
                nullptr, nullptr, nullptr, nullptr, static_cast<float *>(d_o), d_pv, d_pml,
                scale, 0.0f, 1.0f, 1.0f, nh_log2, 0.0f,
                1, n_head_q, 1, head_dim * sizeof(float), head_dim * sizeof(float), 0,
                n_kv, n_head_kv, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, n_splits, head_dim);
        }
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        return ms;
    };
    auto time_cut = [&]() {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int it = 0; it < n_timed; ++it) {
            k_tmu_bc5_flash_attn_decode_cutlass<NB, GM><<<blocks, 128>>>(
                static_cast<const char *>(d_q), nullptr, nullptr, k_tmu, v_tmu,
                nullptr, nullptr, nullptr, nullptr, static_cast<float *>(d_o), d_pv, d_pml,
                scale, 0.0f, 1.0f, 1.0f, nh_log2, 0.0f,
                1, n_head_q, 1, head_dim * sizeof(float), head_dim * sizeof(float), 0,
                n_kv, n_head_kv, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, n_splits, head_dim);
        }
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        return ms;
    };
    const float ms_std1 = time_std();
    const float ms_cut1 = time_cut();
    const float ms_cut2 = time_cut();
    const float ms_std2 = time_std();
    const float ms_std = 0.5f * (ms_std1 + ms_std2);
    const float ms_cut = 0.5f * (ms_cut1 + ms_cut2);

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));

    if (out_regs_std)      *out_regs_std      = attr_std.numRegs;
    if (out_local_std)     *out_local_std     = attr_std.localSizeBytes;
    if (out_us_std)        *out_us_std        = (ms_std * 1000.0f) / static_cast<float>(n_timed);
    if (out_regs_cutlass)  *out_regs_cutlass  = attr_cut.numRegs;
    if (out_local_cutlass) *out_local_cutlass = attr_cut.localSizeBytes;
    if (out_us_cutlass)    *out_us_cutlass    = (ms_cut * 1000.0f) / static_cast<float>(n_timed);
}

extern "C" GGML_CALL void ggml_cuda_tmu_kv_bench_cutlass_ab(
        int device,
        int head_dim,
        int n_kv,
        int n_head_q,
        int n_head_kv,
        int iters,
        int * out_regs_std,
        size_t * out_local_std,
        float * out_us_std,
        int * out_regs_cutlass,
        size_t * out_local_cutlass,
        float * out_us_cutlass) {
    ggml_cuda_set_device(device);
    ggml_cuda_tmu_kv_ensure_tables(device);

    const int n_blk = head_dim / 128;
    const size_t k_bytes = static_cast<size_t>(n_kv) * n_head_kv * n_blk * GGML_TMU_BC5_BLOCK_BYTES;
    const size_t q_bytes = static_cast<size_t>(n_head_q) * head_dim * sizeof(float);

    void * d_q = nullptr;
    void * d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_o, q_bytes));
    CUDA_CHECK(cudaMemset(d_q, 0, q_bytes));

    // Create two virtual TMU entries (K and V) at synthetic addresses (no linear DRAM needed).
    void * k_base = reinterpret_cast<void *>(static_cast<uintptr_t>(0x700000000000ULL));
    void * v_base = reinterpret_cast<void *>(static_cast<uintptr_t>(0x700100000000ULL));
    size_t arr_b = 0, sc_b = 0;
    GGML_ASSERT(ggml_cuda_tmu_kv_register_virtual(device, GGML_TYPE_BC5_TMU, k_base, k_bytes, &arr_b, &sc_b));
    GGML_ASSERT(ggml_cuda_tmu_kv_register_virtual(device, GGML_TYPE_BC5_TMU, v_base, k_bytes, &arr_b, &sc_b));

    ggml_cuda_tmu_entry * ek = nullptr;
    ggml_cuda_tmu_entry * ev = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tmu_mutex);
        ek = tmu_find_entry_locked(device, k_base);
        ev = tmu_find_entry_locked(device, v_base);
    }
    tmu_zero_entry_on_stream(ek, 0);
    tmu_zero_entry_on_stream(ev, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    tmu_tex_desc_dev k_tmu = { ek->tex, ek->d_scales, 0, static_cast<int64_t>(n_head_kv * n_blk), n_blk, 0, ek->width_shift, ek->width_mask };
    tmu_tex_desc_dev v_tmu = { ev->tex, ev->d_scales, 0, static_cast<int64_t>(n_head_kv * n_blk), n_blk, 0, ev->width_shift, ev->width_mask };

    const int gqa = n_head_q / n_head_kv;
    const int g_max = (gqa >= 8 && n_blk <= 2) ? 8 : 4;
    const int groups_y = n_head_kv * ((gqa + g_max - 1) / g_max);
    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int ctas_per_sm = (n_blk >= 2 && g_max >= 8) ? 3 : 4;
    const int n_splits = tmu_choose_splits(groups_y, n_kv, nsm, ctas_per_sm);

    float * d_pv = nullptr;
    float2 * d_pml = nullptr;
    if (n_splits > 1) {
        CUDA_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(n_head_q) * n_splits * head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pml, static_cast<size_t>(n_head_q) * n_splits * sizeof(float2)));
    }

    const dim3 blocks(1, groups_y, n_splits);
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const uint32_t nh_log2 = 1u << static_cast<uint32_t>(floorf(log2f(static_cast<float>(n_head_q))));

    if (n_blk == 1 && g_max == 8) {
        tmu_kv_bench_cutlass_ab_impl<1, 8>(
            blocks, d_q, d_o, d_pv, d_pml, k_tmu, v_tmu, scale, nh_log2,
            head_dim, n_kv, n_head_q, n_head_kv, n_splits, iters,
            out_regs_std, out_local_std, out_us_std,
            out_regs_cutlass, out_local_cutlass, out_us_cutlass);
    } else if (n_blk == 1) {
        tmu_kv_bench_cutlass_ab_impl<1, 4>(
            blocks, d_q, d_o, d_pv, d_pml, k_tmu, v_tmu, scale, nh_log2,
            head_dim, n_kv, n_head_q, n_head_kv, n_splits, iters,
            out_regs_std, out_local_std, out_us_std,
            out_regs_cutlass, out_local_cutlass, out_us_cutlass);
    } else if (g_max == 8) {
        tmu_kv_bench_cutlass_ab_impl<2, 8>(
            blocks, d_q, d_o, d_pv, d_pml, k_tmu, v_tmu, scale, nh_log2,
            head_dim, n_kv, n_head_q, n_head_kv, n_splits, iters,
            out_regs_std, out_local_std, out_us_std,
            out_regs_cutlass, out_local_cutlass, out_us_cutlass);
    } else {
        tmu_kv_bench_cutlass_ab_impl<2, 4>(
            blocks, d_q, d_o, d_pv, d_pml, k_tmu, v_tmu, scale, nh_log2,
            head_dim, n_kv, n_head_q, n_head_kv, n_splits, iters,
            out_regs_std, out_local_std, out_us_std,
            out_regs_cutlass, out_local_cutlass, out_us_cutlass);
    }

    if (d_pv)  CUDA_CHECK(cudaFree(d_pv));
    if (d_pml) CUDA_CHECK(cudaFree(d_pml));
    ggml_cuda_tmu_kv_unregister_range(device, k_base, k_bytes);
    ggml_cuda_tmu_kv_unregister_range(device, v_base, k_bytes);
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_o));
}
