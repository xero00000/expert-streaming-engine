// SPDX-License-Identifier: MIT
/*
 * ESE FlashKV Phase 6 / 6B: GPU-Resident Per-Layer Sparse KV Page Cache.
 *
 * Eliminates all per-layer CPU synchronization, CPU page scoring, per-span
 * cudaMemcpyAsync loops, and CUDA Graph invalidation by executing the entire
 * sparse page-cache pipeline natively on compute_stream inside CUDA Graphs:
 *   1) Per-layer compact VRAM page cache (C = top_k_pages slots):
 *      - [0 .. sink-1]                       : pinned sink pages
 *      - [sink .. sink+recent-2]             : recent completed-page ring
 *      - [sink+recent-1 .. C-2]              : True-LRU oversized middle pool
 *      - [C-1]                               : active open page
 *   2) Compact Q8 per-64-dim block GPU-resident K mid/span descriptors
 *      (1.94x smaller VRAM and ~2x higher scoring bandwidth than FP16 min/max),
 *      backed by an exact FP32 open-page accumulator for zero drift across
 *      incremental prefill/decode token updates.
 *   3) Zero-spill templated GQA-shared __dp4a Quest (beta=0.5) scoring reading
 *      each Q8 K descriptor ONCE per KV head across 64 page tiles.
 *   4) Exact peak-normalized sharpness-weighted aggregation + peak-protected
 *      sticky hysteresis + Top-K + 256-thread parallel True-LRU:
 *      - <= 2048 pages (<= 32K allocated): single-block register-resident path.
 *      - >  2048 pages (64K..1M+): multi-block (64-SM) parallel aggregation +
 *        2048-bin histogram Top-K + exact float tie-break (~40x faster at 1M).
 *   5) Vectorized 128-bit UVA direct gather reading ONLY cache-miss pages from
 *      pinned host RAM, plus final-prefill VRAM->VRAM (D2D) warm seeding.
 */

#include "flash-kv-sparse.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define ESE_FKV_GRAPH_CONDITIONAL 1
using fkv_cond_handle_t = cudaGraphConditionalHandle;
#else
#define ESE_FKV_GRAPH_CONDITIONAL 0
using fkv_cond_handle_t = unsigned long long;
#endif

namespace {

struct fkv_cond_capture {
    fkv_cond_handle_t handle = 0ULL;
    void *            graph  = nullptr;
};

static __device__ __forceinline__ void fkv_set_graph_conditional(fkv_cond_handle_t handle, unsigned int val) {
#if ESE_FKV_GRAPH_CONDITIONAL
    if (handle != (cudaGraphConditionalHandle) 0) {
        cudaGraphSetConditional(handle, val);
    }
#else
    (void) handle;
    (void) val;
#endif
}

static bool fkv_cuda_graph_conditional_enabled() {
#if ESE_FKV_GRAPH_CONDITIONAL
    static const int env_mode = []() {
        const char * dis = std::getenv("ESE_DISABLE_GRAPH_CONDITIONAL");
        if (dis != nullptr && std::strcmp(dis, "1") == 0) {
            return -1;
        }
        int driver_ver = 0;
        if (cudaDriverGetVersion(&driver_ver) != cudaSuccess || driver_ver < 12040) {
            return -1;
        }
        const char * en = std::getenv("ESE_GRAPH_CONDITIONAL");
        if (en != nullptr) {
            return std::strcmp(en, "1") == 0 ? 1 : -1;
        }
        return 0;
    }();
    if (env_mode != 0) {
        return env_mode > 0;
    }
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    // Default ON for Hopper/Blackwell (sm_90+); opt-in via ESE_GRAPH_CONDITIONAL=1 on sm_8x
    // where Ampere sub-graph dispatch (~6-8 us) exceeds flat early-exit gather (~1.5 us).
    const int cc = ggml_cuda_info().devices[dev].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 900;
#else
    return false;
#endif
}

static fkv_cond_capture fkv_try_create_stream_cond_handle(cudaStream_t stream) {
    fkv_cond_capture out;
#if ESE_FKV_GRAPH_CONDITIONAL
    if (!fkv_cuda_graph_conditional_enabled()) {
        return out;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t cap_graph = nullptr;
    const cudaGraphNode_t * deps = nullptr;
    size_t n_deps = 0;
#if CUDART_VERSION >= 13000
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &cap_graph, &deps, nullptr, &n_deps) != cudaSuccess) {
        (void) cudaGetLastError();
        return out;
    }
#else
    if (cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &cap_graph, &deps, &n_deps) != cudaSuccess) {
        (void) cudaGetLastError();
        return out;
    }
#endif
    if (status != cudaStreamCaptureStatusActive || cap_graph == nullptr) {
        return out;
    }
    cudaGraphConditionalHandle handle = 0ULL;
    if (cudaGraphConditionalHandleCreate(&handle, cap_graph, 0u, cudaGraphCondAssignDefault) != cudaSuccess || handle == 0ULL) {
        (void) cudaGetLastError();
        return out;
    }
    out.handle = handle;
    out.graph  = reinterpret_cast<void *>(cap_graph);
#else
    (void) stream;
#endif
    return out;
}

static bool fkv_try_add_conditional_kernel_node(
        cudaStream_t stream,
        const fkv_cond_capture & cap,
        dim3 grid_dim,
        dim3 block_dim,
        size_t shared_mem_bytes,
        void * kernel_fn,
        void ** kernel_params) {
#if ESE_FKV_GRAPH_CONDITIONAL
    if (cap.handle == 0ULL || cap.graph == nullptr) {
        return false;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t cap_graph = nullptr;
    const cudaGraphNode_t * deps = nullptr;
    size_t n_deps = 0;
#if CUDART_VERSION >= 13000
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &cap_graph, &deps, nullptr, &n_deps) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#else
    if (cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &cap_graph, &deps, &n_deps) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#endif
    if (status != cudaStreamCaptureStatusActive || cap_graph == nullptr ||
        cap_graph != reinterpret_cast<cudaGraph_t>(cap.graph)) {
        return false;
    }

    cudaGraphNodeParams np = {};
    np.type               = cudaGraphNodeTypeConditional;
    np.conditional.handle = cap.handle;
    np.conditional.type   = cudaGraphCondTypeIf;
    np.conditional.size   = 1;

    cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaGraphAddNode(&cond_node, cap_graph, deps, nullptr, n_deps, &np);
#else
    cudaError_t err = cudaGraphAddNode(&cond_node, cap_graph, deps, n_deps, &np);
#endif
    if (err != cudaSuccess || cond_node == nullptr ||
        np.conditional.phGraph_out == nullptr || np.conditional.phGraph_out[0] == nullptr) {
        (void) cudaGetLastError();
        return false;
    }

    cudaGraph_t body_graph = np.conditional.phGraph_out[0];
    cudaKernelNodeParams kp = {};
    kp.func           = kernel_fn;
    kp.gridDim        = grid_dim;
    kp.blockDim       = block_dim;
    kp.sharedMemBytes = (unsigned int) shared_mem_bytes;
    kp.kernelParams   = kernel_params;
    kp.extra          = nullptr;

    cudaGraphNode_t k_node = nullptr;
    err = cudaGraphAddKernelNode(&k_node, body_graph, nullptr, 0, &kp);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

#if CUDART_VERSION >= 13000
    err = cudaStreamUpdateCaptureDependencies(stream, &cond_node, nullptr, 1, cudaStreamSetCaptureDependencies);
#else
    err = cudaStreamUpdateCaptureDependencies(stream, &cond_node, 1, cudaStreamSetCaptureDependencies);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    (void) stream; (void) cap; (void) grid_dim; (void) block_dim;
    (void) shared_mem_bytes; (void) kernel_fn; (void) kernel_params;
    return false;
#endif
}

constexpr uint32_t k_desc_blk          = 64u;   // 64 dims per Q8 mid/span descriptor scale block
constexpr uint32_t k_desc_blk_i32      = k_desc_blk / 4u; // 16 int32s per 64-dim block
constexpr uint32_t k_super_group       = 16u;   // 16 fine pages (256 tokens) per coarse super-page
constexpr uint32_t k_super_max_cand    = 4096u; // max Stage-2 fine candidate pages (16 regs/thread, 16 KiB d_agg in L2)
constexpr uint32_t k_super_default_thr = 2048u; // activate 2-level super-page scoring when n_mid > 2048 (>32K: 64K..1M+)
constexpr uint32_t k_agg_fast_blocks   = 32u;   // 32-SM parallel head aggregation for super-pages & candidates
constexpr uint32_t k_score_page_tiles  = 64u;
constexpr uint32_t k_mb_blocks         = 64u;   // multi-block Top-K grid size (saturates all SMs)
constexpr uint32_t k_hist_bins         = 2048u; // 11-bit histogram bins (8 KiB shared mem)
constexpr uint32_t k_mb_page_threshold = 2048u; // use multi-block Top-K when allocated n_pages > 2048 (32K+)
constexpr uint32_t k_gather_blocks     = 32u;
constexpr uint32_t k_block_threads     = 256u;
constexpr uint32_t k_warps_per_blk     = k_block_threads / WARP_SIZE;
constexpr uint32_t k_resolve_reg_slots = 32u;   // 256 * 32 = 8192 pages in registers
constexpr uint32_t k_max_shared_hmax   = 128u;
constexpr uint32_t k_max_shared_pool   = 1024u;

static bool flash_kv_super_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("ESE_FLASH_KV_NO_SUPERPAGE");
        return !(env && env[0] != '\0' && std::strcmp(env, "0") != 0);
    }();
    return enabled;
}

static uint32_t flash_kv_super_threshold() {
    static const uint32_t thr = []() -> uint32_t {
        const char * env = std::getenv("ESE_FLASH_KV_SUPER_THRESHOLD");
        if (env && env[0] != '\0') {
            const int v = std::atoi(env);
            if (v >= 32) {
                return std::min<uint32_t>((uint32_t) v, 65536u);
            }
        }
        return k_super_default_thr;
    }();
    return thr;
}

static float flash_kv_super_span_mult() {
    static const float mult = []() -> float {
        const char * env = std::getenv("ESE_FLASH_KV_SUPER_SPAN_MULT");
        if (env && env[0] != '\0') {
            const float v = (float) std::atof(env);
            if (v >= 0.5f && v <= 4.0f) {
                return v;
            }
        }
        return 1.5f;
    }();
    return mult;
}

static float flash_kv_mgf_beta() {
    static const float beta = []() -> float {
        const char * env = std::getenv("ESE_FLASH_KV_MGF_BETA");
        if (env && env[0] != '\0') {
            const float v = (float) std::atof(env);
            if (v >= 0.0f && v <= 8.0f) {
                return v;
            }
        }
        return 1.0f;
    }();
    return beta;
}

// Dynamic per-token parameters uploaded via pinned H2D memcpy before cudaGraphLaunch.
struct flash_kv_sparse_pass_arg {
    uint32_t write_row;
    uint32_t total_pages;
    uint32_t sink_pages;
    uint32_t recent_pages;
    uint32_t top_k_pages;     // physical VRAM pool capacity C
    uint32_t select_k_pages;  // per-token active selection budget (<= top_k_pages)
    uint32_t open_slot_row;
    uint32_t compact_store;
    uint32_t force_cold;
    uint32_t invalidate_from_page; // 0xffffffffu = none; >= mid_end = warm tail sync only; < mid_end = cold
    uint32_t is_seed;         // 1 during final-prefill D2D seed (cold fill, don't count decode stats)
    uint32_t n_commit_rows;   // 1 for single-token decode; 2..8 for batched speculative verification
    float    sticky_frac;     // span-normalized hysteresis for resident non-peak pages (default 0.25)
    float    peak_frac;       // top score-span fraction protected above boost ceiling (default 0.03)
};

struct flash_kv_sparse_gpu_layer {
    ggml_cuda_flash_kv_sparse_layer_desc desc;
    int32_t  local_idx  = -1; // index inside device's pass_args array
    void *   dev_host_k = nullptr;
    void *   dev_host_v = nullptr;
    uint32_t d_pad      = 0;  // head_dim_k rounded up to multiple of k_desc_blk (64)
    uint32_t n_blks     = 0;  // d_pad / k_desc_blk

    // Compact Q8 per-64-dim block GPU-resident K mid/span descriptors:
    //   d_k_mid_q8  : [n_pages * n_head_kv * d_pad] int8_t in [-127, 127]
    //   d_k_span_q8 : [n_pages * n_head_kv * d_pad] int8_t in [0, 127]
    //   d_k_scales  : [n_pages * n_head_kv * n_blks] half2 (s_mid, s_span)
    int8_t *  d_k_mid_q8   = nullptr;
    int8_t *  d_k_span_q8  = nullptr;
    half2 *   d_k_scales   = nullptr;
    uint8_t * d_page_valid = nullptr;

    // Level-2 coarse super-page Q8 descriptors (16 fine pages = 256 tokens/super-page, +6.25% VRAM).
    // Allocated only when n_pages > flash_kv_super_threshold() and super-pages are enabled.
    uint32_t  n_super            = 0;
    int8_t *  d_super_k_mid_q8   = nullptr;
    int8_t *  d_super_k_span_q8  = nullptr;
    half2 *   d_super_k_scales   = nullptr;
    uint8_t * d_super_valid      = nullptr;

    // Exact FP32 open-page accumulator [n_head_kv * head_dim_k] for zero quantization drift
    // across incremental ubatch/decode token updates into the active open page.
    float *   d_open_k_min   = nullptr;
    float *   d_open_k_max   = nullptr;
    int32_t * d_open_page_id = nullptr; // [1], -1 if none

    // O(1) VRAM page-table state
    int32_t *  d_slot_to_page      = nullptr; // [top_k_pages]
    int32_t *  d_page_to_slot      = nullptr; // [n_pages]
    uint32_t * d_slot_last_used    = nullptr; // [top_k_pages]
    int32_t *  d_miss_src_page     = nullptr; // [top_k_pages]
    int32_t *  d_miss_dst_slot     = nullptr; // [top_k_pages]
    int32_t *  d_miss_n_rows       = nullptr; // [top_k_pages]
    int32_t *  d_n_misses          = nullptr; // [1]
    int32_t *  d_cache_initialized = nullptr; // [1]
    uint32_t * d_step_counter      = nullptr; // [1]

    // Stats: [0]=steps, [1]=pages_possible, [2]=pages_selected, [3]=cache_hits, [4]=cache_misses,
    //        [5]=p2p_hits, [6]=p2p_bytes
    unsigned long long * d_stats   = nullptr; // [7]

    // Optional Cross-GPU P2P FlashKV overflow pool (NVLink / PCIe-P2P VRAM->VRAM miss gather)
    int32_t  peer_device  = -1;
    uint32_t peer_n_pages = 0;
    void *   peer_k       = nullptr;
    void *   peer_v       = nullptr;

    // Host-side pending invalidation state (consumed on next upload_pass_args)
    bool     host_force_cold           = true;
    uint32_t host_invalidate_from_page = 0xffffffffu;
};

struct flash_kv_sparse_dev_scratch {
    int32_t  device           = -1;
    uint32_t n_layers         = 0;
    uint32_t max_n_hq         = 0;
    uint32_t max_n_pages      = 0;
    uint32_t max_n_super      = 0;
    uint32_t max_top_k_pages  = 0;

    half *    d_scores       = nullptr; // [max_n_hq * max_n_pages]
    float *   d_head_max     = nullptr; // [max_n_hq]
    float *   d_head_sum     = nullptr; // [max_n_hq]
    uint8_t * d_wanted_flags = nullptr; // [max_n_pages]
    int32_t * d_wanted_pages = nullptr; // [max_top_k_pages]
    int32_t * d_cand_pages   = nullptr; // [k_super_max_cand] Stage-2 fine candidate page IDs
    uint32_t * d_n_cand      = nullptr; // [1] active candidate count (0 = flat mode)

    // Multi-block histogram Top-K scratch (allocated when max_n_pages > k_mb_page_threshold)
    float *    d_agg        = nullptr; // [max_n_pages]
    int32_t *  d_agg_minmax = nullptr; // [2]: ordered float min, ordered float max
    uint32_t * d_hist       = nullptr; // [k_hist_bins]
    // d_cut_info: [0]=b_cut, [1]=n_strict, [2]=n_ties, [3]=skip_topk, [4]=is_cold
    uint32_t * d_cut_info   = nullptr; // [5]
    int32_t *  d_tie_pages  = nullptr; // [max_n_pages]

    flash_kv_sparse_pass_arg * d_pass_args = nullptr; // [n_layers] device
    flash_kv_sparse_pass_arg * h_pass_args = nullptr; // [n_layers] pinned host
    bool                       h_pass_pinned = false;
};

} // namespace

struct ggml_cuda_flash_kv_sparse_cache {
    std::vector<flash_kv_sparse_gpu_layer> layers;
    std::vector<int32_t>                   layer_to_entry;
    flash_kv_sparse_dev_scratch            devs[GGML_CUDA_MAX_DEVICES];
    uint64_t                               descriptor_vram_bytes = 0;
    uint64_t                               cache_vram_bytes      = 0;
};

namespace {

static __device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (int32_t) ((uint32_t) i ^ 0x7fffffffu);
}

static __device__ __forceinline__ float ordered_to_float(int32_t o) {
    const int32_t i = o >= 0 ? o : (int32_t) ((uint32_t) o ^ 0x7fffffffu);
    return __int_as_float(i);
}

static __device__ __forceinline__ uint32_t score_to_hist_bin(float v, float gmin, float inv_span) {
    if (!isfinite(v)) return 0u;
    const float f = (v - gmin) * inv_span;
    if (f <= 0.0f) return 0u;
    const int bi = __float2int_rd(f);
    if (bi <= 0) return 0u;
    if (bi >= (int) (k_hist_bins - 1u)) return k_hist_bins - 1u;
    return (uint32_t) bi;
}

static __device__ __forceinline__ void atomic_max_float(float * addr, float val) {
    if (!isfinite(val)) return;
    int * addr_i = reinterpret_cast<int *>(addr);
    int old = *addr_i;
    while (true) {
        const float old_f = __int_as_float(old);
        if (old_f >= val) break;
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

static __device__ __forceinline__ int8_t clamp_i8_signed(float v) {
    int q = __float2int_rn(v);
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return (int8_t) q;
}

static __device__ __forceinline__ int8_t clamp_i8_nonneg(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q <   0) q =   0;
    return (int8_t) q;
}

static __device__ __forceinline__ void copy_bytes_block(
        char * __restrict__ dst,
        const char * __restrict__ src,
        size_t nbytes) {
    const uintptr_t align_mask = (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src));
    if ((align_mask & 15u) == 0u) {
        const size_t n_u4 = nbytes >> 4;
        uint4 * __restrict__ d4 = reinterpret_cast<uint4 *>(dst);
        const uint4 * __restrict__ s4 = reinterpret_cast<const uint4 *>(src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
            d4[i] = s4[i];
        }
        const size_t tail_off = n_u4 << 4;
        for (size_t i = tail_off + threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n_u1 = nbytes >> 2;
        uint32_t * __restrict__ d1 = reinterpret_cast<uint32_t *>(dst);
        const uint32_t * __restrict__ s1 = reinterpret_cast<const uint32_t *>(src);
        for (size_t i = threadIdx.x; i < n_u1; i += blockDim.x) {
            d1[i] = s1[i];
        }
        const size_t tail_off = n_u1 << 2;
        for (size_t i = tail_off + threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// Block-cooperative quantization of [0..d_pad) FP32 (s_mid, s_span) arrays in shared
// memory into Q8 per-64-dim block arrays (d_k_mid_q8, d_k_span_q8, d_k_scales).
// Requires blockDim.x == 256 (8 warps); uses warps cooperatively per 64-dim block.
static __device__ __forceinline__ void quantize_mid_span_block_coop(
        const float * __restrict__ s_mid,
        const float * __restrict__ s_span,
        int8_t * __restrict__ dst_mid_q8,
        int8_t * __restrict__ dst_span_q8,
        half2 * __restrict__ dst_scales,
        uint32_t n_blks) {
    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    for (uint32_t b = warp_id; b < n_blks; b += k_warps_per_blk) {
        const uint32_t off0 = b * k_desc_blk + lane;
        const uint32_t off1 = off0 + WARP_SIZE;
        const float m0 = s_mid[off0];
        const float m1 = s_mid[off1];
        const float u0 = s_span[off0];
        const float u1 = s_span[off1];

        float max_m = fmaxf(fabsf(m0), fabsf(m1));
        float max_u = fmaxf(u0, u1);
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            max_m = fmaxf(max_m, __shfl_xor_sync(0xffffffffu, max_m, offset));
            max_u = fmaxf(max_u, __shfl_xor_sync(0xffffffffu, max_u, offset));
        }

        const float s_m    = max_m * (1.0f / 127.0f);
        const float s_u    = max_u * (1.0f / 127.0f);
        const float inv_sm = max_m > 0.0f ? (127.0f / max_m) : 0.0f;
        const float inv_su = max_u > 0.0f ? (127.0f / max_u) : 0.0f;

        dst_mid_q8[off0]  = clamp_i8_signed(m0 * inv_sm);
        dst_mid_q8[off1]  = clamp_i8_signed(m1 * inv_sm);
        dst_span_q8[off0] = clamp_i8_nonneg(u0 * inv_su);
        dst_span_q8[off1] = clamp_i8_nonneg(u1 * inv_su);

        if (lane == 0u) {
            dst_scales[b] = __halves2half2(__float2half(s_m), __float2half(s_u));
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 0: Convert uploaded FP16 k_min/k_max -> Q8 per-64-dim mid/span descriptors
// Grid: (n_chunk_pages, n_head_kv), Block: 256 threads
// Dynamic smem: 2 * d_pad * sizeof(float)
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_quantize_f16_desc_kernel(
        const half * __restrict__ src_k_min,
        const half * __restrict__ src_k_max,
        int8_t * __restrict__ d_k_mid_q8,
        int8_t * __restrict__ d_k_span_q8,
        half2 * __restrict__ d_k_scales,
        uint32_t page_offset,
        uint32_t chunk_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t d_pad,
        uint32_t n_blks,
        uint8_t mgf_mode) {
    const uint32_t lp  = blockIdx.x;
    const uint32_t hkv = blockIdx.y;
    if (lp >= chunk_pages || hkv >= n_head_kv) return;

    extern __shared__ float smem[];
    float * s_mid  = smem;
    float * s_span = smem + d_pad;

    const size_t src_base = ((size_t) lp * n_head_kv + hkv) * D;
    for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
        if (d < D) {
            const float mn = __half2float(src_k_min[src_base + d]);
            const float mx = __half2float(src_k_max[src_base + d]);
            s_mid[d]  = 0.5f * (mx + mn);
            if (mgf_mode != 0u) {
                const float rng = fmaxf(mx - mn, 0.0f);
                s_span[d] = (rng * rng) * (1.0f / 12.0f);
            } else {
                s_span[d] = fmaxf(0.25f * (mx - mn), 0.0f);
            }
        } else {
            s_mid[d]  = 0.0f;
            s_span[d] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t p = page_offset + lp;
    const size_t dst_q_base = ((size_t) p * n_head_kv + hkv) * d_pad;
    const size_t dst_s_base = ((size_t) p * n_head_kv + hkv) * n_blks;
    quantize_mid_span_block_coop(
            s_mid, s_span,
            d_k_mid_q8  + dst_q_base,
            d_k_span_q8 + dst_q_base,
            d_k_scales  + dst_s_base,
            n_blks);
}

// -----------------------------------------------------------------------------
// Kernel 1: Prefill / dense-step Q8 descriptor update directly from post-RoPE k_cur
// Grid: (n_touched_pages, n_head_kv), Block: 256 threads
// Dynamic smem: 2 * d_pad * sizeof(float)
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_update_desc_prefill_kernel(
        const float * __restrict__ k_cur_f32,
        const half * __restrict__ stage_k_f16,
        int8_t * __restrict__ d_k_mid_q8,
        int8_t * __restrict__ d_k_span_q8,
        half2 * __restrict__ d_k_scales,
        int8_t * __restrict__ d_super_k_mid_q8,
        int8_t * __restrict__ d_super_k_span_q8,
        half2 * __restrict__ d_super_k_scales,
        uint8_t * __restrict__ d_super_valid,
        uint32_t n_super,
        float * __restrict__ d_open_k_min,
        float * __restrict__ d_open_k_max,
        int32_t * __restrict__ d_open_page_id,
        uint8_t * __restrict__ d_page_valid,
        int32_t * __restrict__ d_cache_initialized,
        uint32_t row_start,
        uint32_t n_tokens,
        uint32_t page_tokens,
        uint32_t first_page,
        uint32_t n_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t D_alloc,
        uint32_t d_pad,
        uint32_t n_blks,
        uint8_t mgf_mode) {
    const uint32_t p   = first_page + blockIdx.x;
    const uint32_t hkv = blockIdx.y;
    if (p >= n_pages || hkv >= n_head_kv) {
        return;
    }

    const uint32_t page_r0   = p * page_tokens;
    const uint32_t r_begin   = row_start > page_r0 ? row_start : page_r0;
    const uint32_t r_end_raw = row_start + n_tokens;
    const uint32_t page_r1   = page_r0 + page_tokens;
    const uint32_t r_end     = r_end_raw < page_r1 ? r_end_raw : page_r1;
    if (r_begin >= r_end) {
        return;
    }

    extern __shared__ float smem[];
    float * s_mid  = smem;
    float * s_span = smem + d_pad;

    const bool reset          = (d_page_valid[p] == 0u) || (r_begin == page_r0);
    const bool is_open_resume = !reset && (*d_open_page_id == (int32_t) p);
    const bool keep_open      = (r_end < page_r1);

    const size_t open_base = (size_t) hkv * D;
    const size_t q_base    = ((size_t) p * n_head_kv + hkv) * d_pad;
    const size_t s_base    = ((size_t) p * n_head_kv + hkv) * n_blks;

    if (mgf_mode != 0u) {
        const uint32_t count_before = reset ? 0u : (r_begin - page_r0);
        const uint32_t count_after  = r_end - page_r0;
        const float    inv_cnt      = 1.0f / (float) (count_after > 0u ? count_after : 1u);
        for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
            if (d < D) {
                float sum_v  = 0.0f;
                float sum_v2 = 0.0f;
                if (!reset) {
                    if (is_open_resume) {
                        sum_v  = d_open_k_min[open_base + d];
                        sum_v2 = d_open_k_max[open_base + d];
                    } else {
                        const uint32_t b = d / k_desc_blk;
                        const half2 sc   = d_k_scales[s_base + b];
                        const float mu0  = __low2float(sc)  * (float) d_k_mid_q8[q_base + d];
                        const float var0 = __high2float(sc) * (float) d_k_span_q8[q_base + d];
                        sum_v  = (float) count_before * mu0;
                        sum_v2 = (float) count_before * (var0 + mu0 * mu0);
                    }
                }
                for (uint32_t r = r_begin; r < r_end; ++r) {
                    float v;
                    if (k_cur_f32 != nullptr) {
                        v = k_cur_f32[((size_t) (r - row_start) * n_head_kv + hkv) * D_alloc + d];
                    } else {
                        v = __half2float(stage_k_f16[((size_t) r * n_head_kv + hkv) * D_alloc + d]);
                    }
                    sum_v  += v;
                    sum_v2  = fmaf(v, v, sum_v2);
                }
                if (keep_open) {
                    d_open_k_min[open_base + d] = sum_v;
                    d_open_k_max[open_base + d] = sum_v2;
                }
                const float mean = sum_v * inv_cnt;
                const float var  = fmaxf(sum_v2 * inv_cnt - mean * mean, 0.0f);
                s_mid[d]  = mean;
                s_span[d] = var;
            } else {
                s_mid[d]  = 0.0f;
                s_span[d] = 0.0f;
            }
        }
    } else {
        for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
            if (d < D) {
                float mn, mx;
                uint32_t r = r_begin;
                if (reset) {
                    float v0;
                    if (k_cur_f32 != nullptr) {
                        v0 = k_cur_f32[((size_t) (r - row_start) * n_head_kv + hkv) * D_alloc + d];
                    } else {
                        v0 = __half2float(stage_k_f16[((size_t) r * n_head_kv + hkv) * D_alloc + d]);
                    }
                    mn = v0;
                    mx = v0;
                    ++r;
                } else if (is_open_resume) {
                    mn = d_open_k_min[open_base + d];
                    mx = d_open_k_max[open_base + d];
                } else {
                    const uint32_t b = d / k_desc_blk;
                    const half2 sc   = d_k_scales[s_base + b];
                    const float mid  = __low2float(sc)  * (float) d_k_mid_q8[q_base + d];
                    const float spn  = __high2float(sc) * (float) d_k_span_q8[q_base + d];
                    mn = mid - 2.0f * spn;
                    mx = mid + 2.0f * spn;
                }
                for (; r < r_end; ++r) {
                    float v;
                    if (k_cur_f32 != nullptr) {
                        v = k_cur_f32[((size_t) (r - row_start) * n_head_kv + hkv) * D_alloc + d];
                    } else {
                        v = __half2float(stage_k_f16[((size_t) r * n_head_kv + hkv) * D_alloc + d]);
                    }
                    mn = fminf(mn, v);
                    mx = fmaxf(mx, v);
                }
                if (keep_open) {
                    d_open_k_min[open_base + d] = mn;
                    d_open_k_max[open_base + d] = mx;
                }
                s_mid[d]  = 0.5f * (mx + mn);
                s_span[d] = fmaxf(0.25f * (mx - mn), 0.0f);
            } else {
                s_mid[d]  = 0.0f;
                s_span[d] = 0.0f;
            }
        }
    }
    __syncthreads();

    quantize_mid_span_block_coop(
            s_mid, s_span,
            d_k_mid_q8  + q_base,
            d_k_span_q8 + q_base,
            d_k_scales  + s_base,
            n_blks);
    __syncthreads();

    if (threadIdx.x == 0 && hkv == 0) {
        d_page_valid[p] = 1u;
        if (keep_open) {
            *d_open_page_id = (int32_t) p;
        }
        if (blockIdx.x == 0) {
            *d_cache_initialized = 0;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1B: Build/rebuild coarse super-page Q8 descriptors [first_sp .. last_sp]
// from up to k_super_group (16) fine Q8 page descriptors.
// Grid: (n_touched_super, n_head_kv), Block: 256 threads
// Dynamic smem: 2 * d_pad * sizeof(float)
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_build_super_desc_kernel(
        const int8_t * __restrict__ d_k_mid_q8,
        const int8_t * __restrict__ d_k_span_q8,
        const half2 * __restrict__ d_k_scales,
        const uint8_t * __restrict__ d_page_valid,
        int8_t * __restrict__ d_super_k_mid_q8,
        int8_t * __restrict__ d_super_k_span_q8,
        half2 * __restrict__ d_super_k_scales,
        uint8_t * __restrict__ d_super_valid,
        uint32_t first_sp,
        uint32_t n_super,
        uint32_t n_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t d_pad,
        uint32_t n_blks,
        uint8_t mgf_mode) {
    const uint32_t sp  = first_sp + blockIdx.x;
    const uint32_t hkv = blockIdx.y;
    if (sp >= n_super || hkv >= n_head_kv) {
        return;
    }

    const uint32_t p_begin = sp * k_super_group;
    const uint32_t p_end_r = p_begin + k_super_group;
    const uint32_t p_end   = p_end_r < n_pages ? p_end_r : n_pages;

    extern __shared__ float smem[];
    float * s_mid  = smem;
    float * s_span = smem + d_pad;

    const size_t page_q  = (size_t) n_head_kv * d_pad;
    const size_t page_sc = (size_t) n_head_kv * n_blks;

    uint32_t valid_cnt = 0u;
    for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
        if (d < D) {
            const uint32_t b = d / k_desc_blk;
            if (mgf_mode != 0u) {
                float sum_mu = 0.0f;
                float sum_e2 = 0.0f;
                uint32_t vc  = 0u;
                for (uint32_t p = p_begin; p < p_end; ++p) {
                    if (d_page_valid[p] == 0u) continue;
                    const size_t qb = (size_t) p * page_q  + (size_t) hkv * d_pad;
                    const size_t sb = (size_t) p * page_sc + (size_t) hkv * n_blks;
                    const half2 sc  = d_k_scales[sb + b];
                    const float mu  = __low2float(sc)  * (float) d_k_mid_q8[qb + d];
                    const float var = __high2float(sc) * (float) d_k_span_q8[qb + d];
                    sum_mu += mu;
                    sum_e2 += var + mu * mu;
                    ++vc;
                }
                if (vc > 0u) {
                    const float inv_vc = 1.0f / (float) vc;
                    const float mu_s   = sum_mu * inv_vc;
                    s_mid[d]  = mu_s;
                    s_span[d] = fmaxf(sum_e2 * inv_vc - mu_s * mu_s, 0.0f);
                    valid_cnt = vc;
                } else {
                    s_mid[d]  = 0.0f;
                    s_span[d] = 0.0f;
                }
            } else {
                float mn = INFINITY;
                float mx = -INFINITY;
                uint32_t vc = 0u;
                for (uint32_t p = p_begin; p < p_end; ++p) {
                    if (d_page_valid[p] == 0u) continue;
                    const size_t qb = (size_t) p * page_q  + (size_t) hkv * d_pad;
                    const size_t sb = (size_t) p * page_sc + (size_t) hkv * n_blks;
                    const half2 sc  = d_k_scales[sb + b];
                    const float mid = __low2float(sc)  * (float) d_k_mid_q8[qb + d];
                    const float spn = __high2float(sc) * (float) d_k_span_q8[qb + d];
                    mn = fminf(mn, mid - 2.0f * spn);
                    mx = fmaxf(mx, mid + 2.0f * spn);
                    ++vc;
                }
                if (vc > 0u) {
                    s_mid[d]  = 0.5f * (mx + mn);
                    s_span[d] = fmaxf(0.25f * (mx - mn), 0.0f);
                    valid_cnt = vc;
                } else {
                    s_mid[d]  = 0.0f;
                    s_span[d] = 0.0f;
                }
            }
        } else {
            s_mid[d]  = 0.0f;
            s_span[d] = 0.0f;
        }
    }
    __syncthreads();

    const size_t sq_base = ((size_t) sp * n_head_kv + hkv) * d_pad;
    const size_t ss_base = ((size_t) sp * n_head_kv + hkv) * n_blks;
    quantize_mid_span_block_coop(
            s_mid, s_span,
            d_super_k_mid_q8  + sq_base,
            d_super_k_span_q8 + sq_base,
            d_super_k_scales  + ss_base,
            n_blks);
    __syncthreads();

    if (threadIdx.x == 0 && hkv == 0) {
        d_super_valid[sp] = valid_cnt > 0u ? 1u : 0u;
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Decode 1-row UVA writeback to authoritative host KV + GPU Q8 desc
//           update + fused reset of d_head_max/sum & multi-block Top-K scratch.
// Grid: 1 block, Block: 256 threads (CUDA Graph safe).
// Dynamic smem: 2 * d_pad * sizeof(float)
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_decode_commit_row_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const char * __restrict__ vram_k,
        char * __restrict__ dev_host_k,
        size_t k_row_bytes,
        const char * __restrict__ vram_v,
        char * __restrict__ dev_host_v,
        size_t v_row_bytes,
        char * __restrict__ peer_k,
        char * __restrict__ peer_v,
        uint32_t peer_n_rows,
        const float * __restrict__ k_cur_f32,
        bool k_is_f16,
        int8_t * __restrict__ d_k_mid_q8,
        int8_t * __restrict__ d_k_span_q8,
        half2 * __restrict__ d_k_scales,
        int8_t * __restrict__ d_super_k_mid_q8,
        int8_t * __restrict__ d_super_k_span_q8,
        half2 * __restrict__ d_super_k_scales,
        uint8_t * __restrict__ d_super_valid,
        uint32_t n_super,
        float * __restrict__ d_open_k_min,
        float * __restrict__ d_open_k_max,
        int32_t * __restrict__ d_open_page_id,
        uint8_t * __restrict__ d_page_valid,
        int32_t * __restrict__ d_cache_initialized,
        const int32_t * __restrict__ d_slot_to_page,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        int32_t * __restrict__ d_agg_minmax,
        uint32_t * __restrict__ d_hist,
        uint32_t * __restrict__ d_cut_info,
        uint32_t n_head_q,
        uint32_t page_tokens,
        uint32_t n_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t D_alloc,
        uint32_t d_pad,
        uint32_t n_blks,
        uint8_t mgf_mode) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t write_row     = arg.write_row;
    const uint32_t compact_store = arg.compact_store;
    const uint32_t n_commit_rows = arg.n_commit_rows > 0u ? arg.n_commit_rows : 1u;
    const uint32_t cur_page      = write_row / page_tokens;

    // 0) Fused reset of per-head max/sum + multi-block histogram scratch (zero extra launch!).
    for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
        d_head_max[hq] = -INFINITY;
        d_head_sum[hq] = 0.0f;
    }
    if (d_hist != nullptr) {
        for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
            d_hist[b] = 0u;
        }
    }

    // 1) Mirror newly written K and V rows from compact VRAM open slot -> UVA host KV
    //    (and to Cross-GPU P2P overflow slab when within [0 .. peer_n_rows)).
    if (vram_k != nullptr && dev_host_k != nullptr && k_row_bytes > 0) {
        copy_bytes_block(
                dev_host_k + (size_t) write_row * k_row_bytes,
                vram_k + (size_t) compact_store * k_row_bytes,
                (size_t) n_commit_rows * k_row_bytes);
        if (peer_k != nullptr && write_row < peer_n_rows) {
            const uint32_t pr = min(n_commit_rows, peer_n_rows - write_row);
            copy_bytes_block(
                    peer_k + (size_t) write_row * k_row_bytes,
                    vram_k + (size_t) compact_store * k_row_bytes,
                    (size_t) pr * k_row_bytes);
        }
    }
    if (vram_v != nullptr && dev_host_v != nullptr && v_row_bytes > 0) {
        copy_bytes_block(
                dev_host_v + (size_t) write_row * v_row_bytes,
                vram_v + (size_t) compact_store * v_row_bytes,
                (size_t) n_commit_rows * v_row_bytes);
        if (peer_v != nullptr && write_row < peer_n_rows) {
            const uint32_t pr = min(n_commit_rows, peer_n_rows - write_row);
            copy_bytes_block(
                    peer_v + (size_t) write_row * v_row_bytes,
                    vram_v + (size_t) compact_store * v_row_bytes,
                    (size_t) pr * v_row_bytes);
        }
    }

    // 2) Update GPU-resident exact FP32 open-page bounds + seal Q8 descriptor for cur_page.
    if (cur_page < n_pages) {
        extern __shared__ float smem[];
        float * s_mid  = smem;
        float * s_span = smem + d_pad;

        const bool reset          = (d_page_valid[cur_page] == 0u) || ((write_row % page_tokens) == 0u);
        const bool is_open_resume = !reset && (*d_open_page_id == (int32_t) cur_page);
        const half * vram_k_row_f16 = k_is_f16
            ? reinterpret_cast<const half *>(vram_k + (size_t) compact_store * k_row_bytes)
            : nullptr;
        const size_t vram_k_row_h_stride = k_row_bytes / sizeof(half);

        const uint32_t cur_page_rows = min(n_commit_rows, page_tokens - (write_row % page_tokens));
        const uint32_t count_before  = reset ? 0u : (write_row % page_tokens);
        const uint32_t count_after   = count_before + cur_page_rows;
        const float    inv_cnt_after = 1.0f / (float) (count_after > 0u ? count_after : 1u);
        for (uint32_t hkv = 0u; hkv < n_head_kv; ++hkv) {
            const size_t open_base = (size_t) hkv * D;
            const size_t q_base    = ((size_t) cur_page * n_head_kv + hkv) * d_pad;
            const size_t s_base    = ((size_t) cur_page * n_head_kv + hkv) * n_blks;

            for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
                if (d < D) {
                    if (mgf_mode != 0u) {
                        float r_sum  = 0.0f;
                        float r_sum2 = 0.0f;
                        for (uint32_t r = 0u; r < cur_page_rows; ++r) {
                            float v = 0.0f;
                            if (k_cur_f32 != nullptr) {
                                v = k_cur_f32[((size_t) r * n_head_kv + hkv) * D_alloc + d];
                            } else if (vram_k_row_f16 != nullptr) {
                                v = __half2float(vram_k_row_f16[(size_t) r * vram_k_row_h_stride + (size_t) hkv * D_alloc + d]);
                            }
                            r_sum  += v;
                            r_sum2  = fmaf(v, v, r_sum2);
                        }
                        float sum_v  = r_sum;
                        float sum_v2 = r_sum2;
                        if (!reset) {
                            if (is_open_resume) {
                                sum_v  += d_open_k_min[open_base + d];
                                sum_v2 += d_open_k_max[open_base + d];
                            } else {
                                const uint32_t b = d / k_desc_blk;
                                const half2 sc   = d_k_scales[s_base + b];
                                const float mu0  = __low2float(sc)  * (float) d_k_mid_q8[q_base + d];
                                const float var0 = __high2float(sc) * (float) d_k_span_q8[q_base + d];
                                sum_v  += (float) count_before * mu0;
                                sum_v2 += (float) count_before * (var0 + mu0 * mu0);
                            }
                        }
                        d_open_k_min[open_base + d] = sum_v;
                        d_open_k_max[open_base + d] = sum_v2;
                        const float mean = sum_v * inv_cnt_after;
                        const float var  = fmaxf(sum_v2 * inv_cnt_after - mean * mean, 0.0f);
                        s_mid[d]  = mean;
                        s_span[d] = var;
                    } else {
                        float r_mn = INFINITY;
                        float r_mx = -INFINITY;
                        for (uint32_t r = 0u; r < cur_page_rows; ++r) {
                            float v = 0.0f;
                            if (k_cur_f32 != nullptr) {
                                v = k_cur_f32[((size_t) r * n_head_kv + hkv) * D_alloc + d];
                            } else if (vram_k_row_f16 != nullptr) {
                                v = __half2float(vram_k_row_f16[(size_t) r * vram_k_row_h_stride + (size_t) hkv * D_alloc + d]);
                            }
                            if (v < r_mn) r_mn = v;
                            if (v > r_mx) r_mx = v;
                        }
                        float mn, mx;
                        if (reset) {
                            mn = r_mn;
                            mx = r_mx;
                        } else if (is_open_resume) {
                            mn = fminf(r_mn, d_open_k_min[open_base + d]);
                            mx = fmaxf(r_mx, d_open_k_max[open_base + d]);
                        } else {
                            const uint32_t b = d / k_desc_blk;
                            const half2 sc   = d_k_scales[s_base + b];
                            const float mid0 = __low2float(sc)  * (float) d_k_mid_q8[q_base + d];
                            const float spn0 = __high2float(sc) * (float) d_k_span_q8[q_base + d];
                            mn = fminf(r_mn, mid0 - 2.0f * spn0);
                            mx = fmaxf(r_mx, mid0 + 2.0f * spn0);
                        }
                        d_open_k_min[open_base + d] = mn;
                        d_open_k_max[open_base + d] = mx;
                        s_mid[d]  = 0.5f * (mx + mn);
                        s_span[d] = fmaxf(0.25f * (mx - mn), 0.0f);
                    }
                } else {
                    s_mid[d]  = 0.0f;
                    s_span[d] = 0.0f;
                }
            }
            __syncthreads();

            quantize_mid_span_block_coop(
                    s_mid, s_span,
                    d_k_mid_q8  + q_base,
                    d_k_span_q8 + q_base,
                    d_k_scales  + s_base,
                    n_blks);
            __syncthreads();
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if (cur_page < n_pages) {
            d_page_valid[cur_page] = 1u;
            *d_open_page_id        = (int32_t) cur_page;
        }
        if (arg.force_cold != 0u) {
            *d_cache_initialized = 0;
        }
        if (d_agg_minmax != nullptr) {
            d_agg_minmax[0] = float_to_ordered(INFINITY);
            d_agg_minmax[1] = float_to_ordered(-INFINITY);
        }
        if (d_cut_info != nullptr) {
            const bool is_resident = (arg.total_pages <= arg.top_k_pages);
            const uint32_t mid_end_c = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : arg.sink_pages;
            const bool deep_inv = (arg.invalidate_from_page != 0xffffffffu && arg.invalidate_from_page < mid_end_c);
            bool cold = is_resident
                ? ((arg.is_seed != 0u) || (arg.force_cold != 0u) || (*d_cache_initialized != 2))
                : ((arg.is_seed != 0u) || (arg.force_cold != 0u) || deep_inv || (*d_cache_initialized != 1));
            if (!is_resident && !cold && arg.sink_pages > 0u && d_slot_to_page[0] != 0) {
                cold = true;
            }
            d_cut_info[0] = 0u;
            d_cut_info[1] = 0u;
            d_cut_info[2] = 0u;
            d_cut_info[3] = is_resident ? 1u : 0u;
            d_cut_info[4] = cold ? 1u : 0u;
        }
    }

    // 3) Maintain coarse super-page descriptor on page seal / new super-page / batched commit.
    if (d_super_k_mid_q8 != nullptr && cur_page < n_pages) {
        __syncthreads();
        const uint32_t sp = cur_page / k_super_group;
        if (sp < n_super) {
            const bool need_super_rebuild =
                (((write_row + n_commit_rows) % page_tokens) == 0u) ||
                (d_super_valid[sp] == 0u) ||
                (arg.recent_pages <= 1u) ||
                (n_commit_rows > 1u);
            if (need_super_rebuild) {
                extern __shared__ float smem[];
                float * s_mid  = smem;
                float * s_span = smem + d_pad;
                const uint32_t p_begin = sp * k_super_group;
                const uint32_t p_end_r = p_begin + k_super_group;
                const uint32_t p_end   = p_end_r < n_pages ? p_end_r : n_pages;
                const size_t page_q    = (size_t) n_head_kv * d_pad;
                const size_t page_sc   = (size_t) n_head_kv * n_blks;

                for (uint32_t hkv = 0u; hkv < n_head_kv; ++hkv) {
                    for (uint32_t d = threadIdx.x; d < d_pad; d += blockDim.x) {
                        if (d < D) {
                            const uint32_t b = d / k_desc_blk;
                            if (mgf_mode != 0u) {
                                float sum_mu = 0.0f;
                                float sum_e2 = 0.0f;
                                uint32_t vc  = 0u;
                                for (uint32_t p = p_begin; p < p_end; ++p) {
                                    if (d_page_valid[p] == 0u) continue;
                                    const size_t qb = (size_t) p * page_q  + (size_t) hkv * d_pad;
                                    const size_t sb = (size_t) p * page_sc + (size_t) hkv * n_blks;
                                    const half2 sc  = d_k_scales[sb + b];
                                    const float mu  = __low2float(sc)  * (float) d_k_mid_q8[qb + d];
                                    const float var = __high2float(sc) * (float) d_k_span_q8[qb + d];
                                    sum_mu += mu;
                                    sum_e2 += var + mu * mu;
                                    ++vc;
                                }
                                if (vc > 0u) {
                                    const float inv_vc = 1.0f / (float) vc;
                                    const float mu_s   = sum_mu * inv_vc;
                                    s_mid[d]  = mu_s;
                                    s_span[d] = fmaxf(sum_e2 * inv_vc - mu_s * mu_s, 0.0f);
                                } else {
                                    s_mid[d]  = 0.0f;
                                    s_span[d] = 0.0f;
                                }
                            } else {
                                float mn = INFINITY;
                                float mx = -INFINITY;
                                uint32_t vc = 0u;
                                for (uint32_t p = p_begin; p < p_end; ++p) {
                                    if (d_page_valid[p] == 0u) continue;
                                    const size_t qb = (size_t) p * page_q  + (size_t) hkv * d_pad;
                                    const size_t sb = (size_t) p * page_sc + (size_t) hkv * n_blks;
                                    const half2 sc  = d_k_scales[sb + b];
                                    const float mid = __low2float(sc)  * (float) d_k_mid_q8[qb + d];
                                    const float spn = __high2float(sc) * (float) d_k_span_q8[qb + d];
                                    mn = fminf(mn, mid - 2.0f * spn);
                                    mx = fmaxf(mx, mid + 2.0f * spn);
                                    ++vc;
                                }
                                if (vc > 0u) {
                                    s_mid[d]  = 0.5f * (mx + mn);
                                    s_span[d] = fmaxf(0.25f * (mx - mn), 0.0f);
                                } else {
                                    s_mid[d]  = 0.0f;
                                    s_span[d] = 0.0f;
                                }
                            }
                        } else {
                            s_mid[d]  = 0.0f;
                            s_span[d] = 0.0f;
                        }
                    }
                    __syncthreads();
                    const size_t sq_base = ((size_t) sp * n_head_kv + hkv) * d_pad;
                    const size_t ss_base = ((size_t) sp * n_head_kv + hkv) * n_blks;
                    quantize_mid_span_block_coop(
                            s_mid, s_span,
                            d_super_k_mid_q8  + sq_base,
                            d_super_k_span_q8 + sq_base,
                            d_super_k_scales  + ss_base,
                            n_blks);
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    d_super_valid[sp] = 1u;
                }
            }
        }
    }
}

// Standalone tiny reset kernel used only during final-prefill D2D seed.
__global__ void flash_kv_sparse_reset_head_max_kernel(
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        int32_t * __restrict__ d_agg_minmax,
        uint32_t * __restrict__ d_hist,
        uint32_t * __restrict__ d_cut_info,
        uint32_t n_head_q) {
    for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
        d_head_max[hq] = -INFINITY;
        d_head_sum[hq] = 0.0f;
    }
    if (d_hist != nullptr) {
        for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
            d_hist[b] = 0u;
        }
    }
    if (threadIdx.x == 0) {
        if (d_agg_minmax != nullptr) {
            d_agg_minmax[0] = float_to_ordered(INFINITY);
            d_agg_minmax[1] = float_to_ordered(-INFINITY);
        }
        if (d_cut_info != nullptr) {
            d_cut_info[0]   = 0u;
            d_cut_info[1]   = 0u;
            d_cut_info[2]   = 0u;
            d_cut_info[3]   = 0u;
            d_cut_info[4]   = 1u; // prefill seed is always cold
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Zero-spill templated GQA-shared __dp4a Q8 Quest scoring.
// Quantizes Q once into shared memory per 64-dim block (s_q_i8, s_aq_i8, s_q_scale)
// and reads compact Q8 K mid/span descriptors ONCE per KV head across 64 page tiles
// using coalesced 128-byte warp loads + hardware __dp4a (4 MACs/instr).
// Grid: (n_head_kv, k_score_page_tiles), Block: 256 threads (8 warps).
// Dynamic smem: GQA * (2 * d_pad + n_blks * 4) bytes (aligned).
// -----------------------------------------------------------------------------
template <int GQA, bool MGF_MODE>
__global__ void flash_kv_sparse_score_pages_gqa_q8_tpl_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ q_cur,
        const int8_t * __restrict__ d_k_mid_q8,
        const int8_t * __restrict__ d_k_span_q8,
        const half2 * __restrict__ d_k_scales,
        const uint8_t * __restrict__ d_page_valid,
        const int32_t * __restrict__ d_cand_pages,
        const uint32_t * __restrict__ d_n_cand,
        half * __restrict__ d_scores,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t score_stride_flat,
        uint32_t score_stride_cand,
        uint32_t super_threshold,
        float span_mult,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t d_pad,
        uint32_t n_blks) {
    const uint32_t hkv     = blockIdx.x;
    const uint32_t tile_id = blockIdx.y;
    const uint32_t n_tiles = gridDim.y;
    if (hkv >= n_head_kv) {
        return;
    }

    const flash_kv_sparse_pass_arg arg = *d_arg;
    if (arg.total_pages <= arg.top_k_pages) {
        return;
    }
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) {
        return;
    }

    uint32_t n_items      = 0u;
    uint32_t item_base    = mid_begin;
    uint32_t score_stride = score_stride_flat;
    bool     use_cand_arr = false;

    if (super_threshold > 0u) {
        if (n_mid <= super_threshold) {
            return;
        }
        const uint32_t sp_begin = mid_begin / k_super_group;
        const uint32_t sp_end   = (mid_end + k_super_group - 1u) / k_super_group;
        n_items   = sp_end > sp_begin ? (sp_end - sp_begin) : 0u;
        item_base = sp_begin;
    } else if (d_n_cand != nullptr && d_cand_pages != nullptr) {
        const uint32_t nc = *d_n_cand;
        if (nc > 0u) {
            n_items      = nc;
            score_stride = score_stride_cand;
            use_cand_arr = true;
        } else {
            n_items = n_mid;
        }
    } else {
        n_items = n_mid;
    }
    if (n_items == 0u) {
        return;
    }

    const uint32_t tile_pages = (n_items + n_tiles - 1u) / n_tiles;
    const uint32_t mi_begin   = tile_id * tile_pages;
    const uint32_t mi_end_raw = mi_begin + tile_pages;
    const uint32_t mi_end     = mi_end_raw < n_items ? mi_end_raw : n_items;
    if (mi_begin >= mi_end) {
        return;
    }

    const uint32_t d_i32 = d_pad >> 2;
    extern __shared__ int32_t smem_i32[];
    int32_t * s_q_i8    = smem_i32;                                             // [GQA * d_i32]
    int32_t * s_aq_i8   = s_q_i8  + (size_t) GQA * d_i32;                       // [GQA * d_i32]
    float   * s_q_scale = reinterpret_cast<float *>(s_aq_i8 + (size_t) GQA * d_i32); // [GQA * n_blks]

    __shared__ float s_warp_max[GQA][k_warps_per_blk];
    __shared__ float s_warp_sum[GQA][k_warps_per_blk];

    const uint32_t warp_id  = threadIdx.x / WARP_SIZE;
    const uint32_t lane     = threadIdx.x % WARP_SIZE;
    const uint32_t hq_begin = hkv * (uint32_t) GQA;

    // Cooperatively quantize all (GQA * n_blks) query 64-dim blocks into shared memory once!
    const uint32_t total_q_blks = (uint32_t) GQA * n_blks;
    for (uint32_t qb = warp_id; qb < total_q_blks; qb += k_warps_per_blk) {
        const uint32_t g = qb / n_blks;
        const uint32_t b = qb - g * n_blks;
        const float * q_vec = q_cur + (size_t) (hq_begin + g) * D;
        const uint32_t d0 = b * k_desc_blk + lane * 2u;
        const float v0 = (d0      < D) ? q_vec[d0]      : 0.0f;
        const float v1 = (d0 + 1u < D) ? q_vec[d0 + 1u] : 0.0f;

        float max_q = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            max_q = fmaxf(max_q, __shfl_xor_sync(0xffffffffu, max_q, offset));
        }

        const float sq     = max_q * (1.0f / 127.0f);
        const float inv_sq = max_q > 0.0f ? (127.0f / max_q) : 0.0f;
        if (lane == 0u) {
            s_q_scale[(size_t) g * n_blks + b] = sq;
        }

        const int8_t q0 = clamp_i8_signed(v0 * inv_sq);
        const int8_t q1 = clamp_i8_signed(v1 * inv_sq);
        const int8_t a0 = MGF_MODE
            ? (int8_t) (((int32_t) q0 * (int32_t) q0 + 63) / 127)
            : (q0 < 0 ? (int8_t) (-q0) : q0);
        const int8_t a1 = MGF_MODE
            ? (int8_t) (((int32_t) q1 * (int32_t) q1 + 63) / 127)
            : (q1 < 0 ? (int8_t) (-q1) : q1);

        const uint16_t qp  = (uint16_t) ((uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8));
        const uint16_t aqp = (uint16_t) ((uint32_t) (uint8_t) a0 | ((uint32_t) (uint8_t) a1 << 8));
        // Pair adjacent lanes (even/odd) via shuffle to pack 4 int8s into 1 int32!
        const uint32_t qp_hi  = __shfl_down_sync(0xffffffffu, (uint32_t) qp,  1);
        const uint32_t aqp_hi = __shfl_down_sync(0xffffffffu, (uint32_t) aqp, 1);
        if ((lane & 1u) == 0u) {
            const uint32_t w = lane >> 1; // 0..15
            s_q_i8[(size_t) g * d_i32 + b * k_desc_blk_i32 + w]  = (int32_t) ((uint32_t) qp  | (qp_hi  << 16));
            s_aq_i8[(size_t) g * d_i32 + b * k_desc_blk_i32 + w] = (int32_t) ((uint32_t) aqp | (aqp_hi << 16));
        }
    }
    __syncthreads();

    const int4 * __restrict__ kmid_i4 = reinterpret_cast<const int4 *>(d_k_mid_q8);
    const int4 * __restrict__ kspn_i4 = reinterpret_cast<const int4 *>(d_k_span_q8);
    const int4 * __restrict__ sq_i4   = reinterpret_cast<const int4 *>(s_q_i8);
    const int4 * __restrict__ saq_i4  = reinterpret_cast<const int4 *>(s_aq_i8);
    const uint32_t d_i4   = d_pad >> 4; // 4 int4s per 64-dim block
    const size_t page_i4  = (size_t) n_head_kv * d_i4;
    const size_t page_sc  = (size_t) n_head_kv * n_blks;

    float w_max[GQA];
    float w_sum[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        w_max[g] = -INFINITY;
        w_sum[g] = 0.0f;
    }

    if (n_blks <= 4u) {
        // 16-lane half-warp per page (2 pages/warp, 16 pages/block-iter):
        // Each lane reads 16 dims (128-bit __ldcs int4) -> 100% coalesced 256 B/page,
        // 4x fewer FP32 FMAs/converts, zero loop iterations for D <= 256!
        const uint32_t half_id   = (warp_id << 1) | (lane >> 4); // 0..15
        const uint32_t half_mask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
        const uint32_t lane16    = lane & 15u;
        const uint32_t blk_idx   = lane16 >> 2;                  // 0..3
        const uint32_t off_i4    = lane16;                       // blk_idx * 4 + (lane16 & 3)
        const bool     active_l  = (blk_idx < n_blks);

        for (uint32_t mi = mi_begin + half_id; mi < mi_end; mi += (k_warps_per_blk << 1)) {
            const uint32_t p = use_cand_arr ? (uint32_t) d_cand_pages[mi] : (item_base + mi);
            if (d_page_valid[p] == 0u) {
                if (lane16 == 0u) {
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        d_scores[(size_t) (hq_begin + g) * score_stride + mi] = __float2half(-INFINITY);
                    }
                }
                continue;
            }

            float acc[GQA];
            if (active_l) {
                const size_t base_i4 = (size_t) p * page_i4 + (size_t) hkv * d_i4;
                const size_t base_sc = (size_t) p * page_sc + (size_t) hkv * n_blks;
                const int4  m4 = __ldcs(kmid_i4 + base_i4 + off_i4);
                const int4  s4 = __ldcs(kspn_i4 + base_i4 + off_i4);
                const half2 sc = d_k_scales[base_sc + blk_idx];
                const float sm = __low2float(sc);
                const float ss = __high2float(sc) * span_mult;

                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const int4 q4  = sq_i4[(size_t) g * d_i4 + off_i4];
                    const int4 aq4 = saq_i4[(size_t) g * d_i4 + off_i4];
                    int32_t dm = ggml_cuda_dp4a(q4.x, m4.x, 0);
                    int32_t ds = ggml_cuda_dp4a(aq4.x, s4.x, 0);
                    dm = ggml_cuda_dp4a(q4.y, m4.y, dm);
                    ds = ggml_cuda_dp4a(aq4.y, s4.y, ds);
                    dm = ggml_cuda_dp4a(q4.z, m4.z, dm);
                    ds = ggml_cuda_dp4a(aq4.z, s4.z, ds);
                    dm = ggml_cuda_dp4a(q4.w, m4.w, dm);
                    ds = ggml_cuda_dp4a(aq4.w, s4.w, ds);
                    const float sq = s_q_scale[(size_t) g * n_blks + blk_idx];
                    acc[g] = MGF_MODE
                        ? (sq * fmaf(sm, (float) dm, (sq * ss) * (float) ds))
                        : (sq * fmaf(sm, (float) dm, ss * (float) ds));
                }
            } else {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) acc[g] = 0.0f;
            }

            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float v = acc[g];
                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    v += __shfl_down_sync(half_mask, v, offset, 16);
                }
                if (lane16 == 0u) {
                    if (MGF_MODE) {
                        v = fminf(fmaxf(v, -65000.0f), 65000.0f);
                    }
                    d_scores[(size_t) (hq_begin + g) * score_stride + mi] = __float2half(v);
                    if (isfinite(v)) {
                        if (v > w_max[g]) w_max[g] = v;
                        w_sum[g] += v;
                    }
                }
            }
        }
        // Merge both half-warp accumulators (lane 0 and lane 16) before writing s_warp_max/sum.
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float om = __shfl_down_sync(0xffffffffu, w_max[g], 16);
            const float os = __shfl_down_sync(0xffffffffu, w_sum[g], 16);
            if (lane == 0u) {
                if (om > w_max[g]) w_max[g] = om;
                w_sum[g] += os;
            }
        }
    } else {
        // 32-lane full warp per page (D > 256, e.g. D=512 = 8 blocks in 1 single 128-bit load!).
        const uint32_t lane_blk = lane >> 2; // 0..7
        const uint32_t lane_qi  = lane & 3u; // 0..3

        for (uint32_t mi = mi_begin + warp_id; mi < mi_end; mi += k_warps_per_blk) {
            const uint32_t p = use_cand_arr ? (uint32_t) d_cand_pages[mi] : (item_base + mi);
            if (d_page_valid[p] == 0u) {
                if (lane == 0u) {
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        d_scores[(size_t) (hq_begin + g) * score_stride + mi] = __float2half(-INFINITY);
                    }
                }
                continue;
            }

            const size_t base_i4 = (size_t) p * page_i4 + (size_t) hkv * d_i4;
            const size_t base_sc = (size_t) p * page_sc + (size_t) hkv * n_blks;

            float acc[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) acc[g] = 0.0f;

            for (uint32_t b = 0u; b < n_blks; b += 8u) {
                const uint32_t blk_idx = b + lane_blk;
                if (blk_idx < n_blks) {
                    const uint32_t off_i4 = (blk_idx << 2) | lane_qi;
                    const int4  m4 = __ldcs(kmid_i4 + base_i4 + off_i4);
                    const int4  s4 = __ldcs(kspn_i4 + base_i4 + off_i4);
                    const half2 sc = d_k_scales[base_sc + blk_idx];
                    const float sm = __low2float(sc);
                    const float ss = __high2float(sc) * span_mult;

                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const int4 q4  = sq_i4[(size_t) g * d_i4 + off_i4];
                        const int4 aq4 = saq_i4[(size_t) g * d_i4 + off_i4];
                        int32_t dm = ggml_cuda_dp4a(q4.x, m4.x, 0);
                        int32_t ds = ggml_cuda_dp4a(aq4.x, s4.x, 0);
                        dm = ggml_cuda_dp4a(q4.y, m4.y, dm);
                        ds = ggml_cuda_dp4a(aq4.y, s4.y, ds);
                        dm = ggml_cuda_dp4a(q4.z, m4.z, dm);
                        ds = ggml_cuda_dp4a(aq4.z, s4.z, ds);
                        dm = ggml_cuda_dp4a(q4.w, m4.w, dm);
                        ds = ggml_cuda_dp4a(aq4.w, s4.w, ds);
                        const float sq = s_q_scale[(size_t) g * n_blks + blk_idx];
                        acc[g] = fmaf(sq, fmaf(sm, (float) dm, (MGF_MODE ? (sq * ss) : ss) * (float) ds), acc[g]);
                    }
                }
            }

            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float v = acc[g];
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    v += __shfl_down_sync(0xffffffffu, v, offset);
                }
                if (lane == 0u) {
                    if (MGF_MODE) {
                        v = fminf(fmaxf(v, -65000.0f), 65000.0f);
                    }
                    d_scores[(size_t) (hq_begin + g) * score_stride + mi] = __float2half(v);
                    if (isfinite(v)) {
                        if (v > w_max[g]) w_max[g] = v;
                        w_sum[g] += v;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            s_warp_max[g][warp_id] = w_max[g];
            s_warp_sum[g][warp_id] = w_sum[g];
        }
    }
    __syncthreads();

    if (threadIdx.x < (uint32_t) GQA) {
        const uint32_t g = threadIdx.x;
        float bm = -INFINITY;
        float bs = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < k_warps_per_blk; ++w) {
            if (s_warp_max[g][w] > bm) bm = s_warp_max[g][w];
            bs += s_warp_sum[g][w];
        }
        atomic_max_float(&d_head_max[hq_begin + g], bm);
        if (isfinite(bs) && bs != 0.0f) {
            atomicAdd(&d_head_sum[hq_begin + g], bs);
        }
    }
}

// Generic fallback Q8 scoring kernel for non-standard GQA ratios.
__global__ void flash_kv_sparse_score_pages_generic_q8_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ q_cur,
        const int8_t * __restrict__ d_k_mid_q8,
        const int8_t * __restrict__ d_k_span_q8,
        const half2 * __restrict__ d_k_scales,
        const uint8_t * __restrict__ d_page_valid,
        const int32_t * __restrict__ d_cand_pages,
        const uint32_t * __restrict__ d_n_cand,
        half * __restrict__ d_scores,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t score_stride_flat,
        uint32_t score_stride_cand,
        uint32_t super_threshold,
        float span_mult,
        uint32_t n_head_q,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t d_pad,
        uint32_t n_blks,
        uint8_t mgf_mode) {
    const uint32_t hkv     = blockIdx.x;
    const uint32_t tile_id = blockIdx.y;
    const uint32_t n_tiles = gridDim.y;
    if (hkv >= n_head_kv) return;

    const flash_kv_sparse_pass_arg arg = *d_arg;
    if (arg.total_pages <= arg.top_k_pages) return;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) return;

    uint32_t n_items      = 0u;
    uint32_t item_base    = mid_begin;
    uint32_t score_stride = score_stride_flat;
    bool     use_cand_arr = false;
    if (super_threshold > 0u) {
        if (n_mid <= super_threshold) return;
        const uint32_t sp_begin = mid_begin / k_super_group;
        const uint32_t sp_end   = (mid_end + k_super_group - 1u) / k_super_group;
        n_items   = sp_end > sp_begin ? (sp_end - sp_begin) : 0u;
        item_base = sp_begin;
    } else if (d_n_cand != nullptr && d_cand_pages != nullptr) {
        const uint32_t nc = *d_n_cand;
        if (nc > 0u) {
            n_items      = nc;
            score_stride = score_stride_cand;
            use_cand_arr = true;
        } else {
            n_items = n_mid;
        }
    } else {
        n_items = n_mid;
    }
    if (n_items == 0u) return;

    const uint32_t gqa      = n_head_q >= n_head_kv ? (n_head_q / n_head_kv) : 1u;
    const uint32_t hq_begin = hkv * gqa;
    const uint32_t hq_end   = (hq_begin + gqa) < n_head_q ? (hq_begin + gqa) : n_head_q;
    const uint32_t my_gqa   = hq_end > hq_begin ? (hq_end - hq_begin) : 0u;
    if (my_gqa == 0u) return;

    const uint32_t tile_pages = (n_items + n_tiles - 1u) / n_tiles;
    const uint32_t mi_begin   = tile_id * tile_pages;
    const uint32_t mi_end_raw = mi_begin + tile_pages;
    const uint32_t mi_end     = mi_end_raw < n_items ? mi_end_raw : n_items;
    if (mi_begin >= mi_end) return;

    extern __shared__ float s_q[];
    __shared__ float s_wmax[k_warps_per_blk];
    __shared__ float s_wsum[k_warps_per_blk];
    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    const size_t   page_q  = (size_t) n_head_kv * d_pad;
    const size_t   page_sc = (size_t) n_head_kv * n_blks;

    for (uint32_t g = 0; g < my_gqa; ++g) {
        const uint32_t hq = hq_begin + g;
        const float * qh  = q_cur + (size_t) hq * D;
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            s_q[d] = qh[d];
        }
        __syncthreads();
        float wm = -INFINITY;
        float ws = 0.0f;
        for (uint32_t mi = mi_begin + warp_id; mi < mi_end; mi += k_warps_per_blk) {
            const uint32_t p = use_cand_arr ? (uint32_t) d_cand_pages[mi] : (item_base + mi);
            if (d_page_valid[p] == 0u) {
                if (lane == 0u) d_scores[(size_t) hq * score_stride + mi] = __float2half(-INFINITY);
                continue;
            }
            const size_t base_q  = (size_t) p * page_q  + (size_t) hkv * d_pad;
            const size_t base_sc = (size_t) p * page_sc + (size_t) hkv * n_blks;
            float acc = 0.0f;
            for (uint32_t d = lane; d < D; d += WARP_SIZE) {
                const half2 sc = d_k_scales[base_sc + (d / k_desc_blk)];
                const float mid  = __low2float(sc)  * (float) d_k_mid_q8[base_q + d];
                const float span = __high2float(sc) * span_mult * (float) d_k_span_q8[base_q + d];
                const float qv   = s_q[d];
                if (mgf_mode != 0u) {
                    acc = fmaf(qv, mid, fmaf(qv * qv, span, acc));
                } else {
                    acc = fmaf(qv, mid, fmaf(fabsf(qv), span, acc));
                }
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0u) {
                if (mgf_mode != 0u) {
                    acc = fminf(fmaxf(acc, -65000.0f), 65000.0f);
                }
                d_scores[(size_t) hq * score_stride + mi] = __float2half(acc);
                if (isfinite(acc)) {
                    if (acc > wm) wm = acc;
                    ws += acc;
                }
            }
        }
        if (lane == 0u) {
            s_wmax[warp_id] = wm;
            s_wsum[warp_id] = ws;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bm = -INFINITY;
            float bs = 0.0f;
            for (uint32_t w = 0; w < k_warps_per_blk; ++w) {
                if (s_wmax[w] > bm) bm = s_wmax[w];
                bs += s_wsum[w];
            }
            atomic_max_float(&d_head_max[hq], bm);
            if (isfinite(bs) && bs != 0.0f) atomicAdd(&d_head_sum[hq], bs);
        }
        __syncthreads();
    }
}

static void launch_score_desc_gqa(
        const flash_kv_sparse_pass_arg * d_arg,
        const float * q_cur,
        const int8_t * d_k_mid_q8,
        const int8_t * d_k_span_q8,
        const half2 * d_k_scales,
        const uint8_t * d_page_valid,
        const int32_t * d_cand_pages,
        const uint32_t * d_n_cand,
        uint32_t score_stride_flat,
        uint32_t score_stride_cand,
        uint32_t super_threshold,
        float span_mult,
        const flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream) {
    const uint32_t n_hq  = ly.desc.n_head_q;
    const uint32_t n_hkv = ly.desc.n_head_kv;
    const uint32_t D     = ly.desc.head_dim_k;
    const bool exact_div = (n_hkv > 0u) && ((n_hq % n_hkv) == 0u);
    const uint32_t gqa   = exact_div ? (n_hq / n_hkv) : 0u;
    const size_t smem_gqa = (size_t) gqa * (2u * ly.d_pad + ly.n_blks * sizeof(float));
    const dim3 grid(n_hkv, k_score_page_tiles, 1u);
    const bool mgf_on = (ly.desc.mgf_mode != 0u);
    const float eff_generic_mult = mgf_on
        ? (span_mult * flash_kv_mgf_beta() / (2.0f * sqrtf((float) std::max<uint32_t>(D, 1u))))
        : span_mult;
    const float eff_tpl_mult = mgf_on ? (127.0f * eff_generic_mult) : span_mult;

    auto dispatch_tpl = [&](auto gqa_tag) {
        constexpr int G = decltype(gqa_tag)::value;
        if (mgf_on) {
            flash_kv_sparse_score_pages_gqa_q8_tpl_kernel<G, true><<<grid, k_block_threads, smem_gqa, stream>>>(
                    d_arg, q_cur, d_k_mid_q8, d_k_span_q8, d_k_scales, d_page_valid,
                    d_cand_pages, d_n_cand, ds.d_scores, ds.d_head_max, ds.d_head_sum,
                    score_stride_flat, score_stride_cand, super_threshold, eff_tpl_mult,
                    n_hkv, D, ly.d_pad, ly.n_blks);
        } else {
            flash_kv_sparse_score_pages_gqa_q8_tpl_kernel<G, false><<<grid, k_block_threads, smem_gqa, stream>>>(
                    d_arg, q_cur, d_k_mid_q8, d_k_span_q8, d_k_scales, d_page_valid,
                    d_cand_pages, d_n_cand, ds.d_scores, ds.d_head_max, ds.d_head_sum,
                    score_stride_flat, score_stride_cand, super_threshold, eff_tpl_mult,
                    n_hkv, D, ly.d_pad, ly.n_blks);
        }
    };

    if (exact_div && smem_gqa <= 44u * 1024u) {
        switch (gqa) {
            case 1u:  dispatch_tpl(std::integral_constant<int, 1>{});  return;
            case 2u:  dispatch_tpl(std::integral_constant<int, 2>{});  return;
            case 4u:  dispatch_tpl(std::integral_constant<int, 4>{});  return;
            case 6u:  dispatch_tpl(std::integral_constant<int, 6>{});  return;
            case 8u:  dispatch_tpl(std::integral_constant<int, 8>{});  return;
            case 12u: dispatch_tpl(std::integral_constant<int, 12>{}); return;
            case 16u: dispatch_tpl(std::integral_constant<int, 16>{}); return;
            default:
                break;
        }
    }

    const size_t smem_fb = (size_t) D * sizeof(float);
    flash_kv_sparse_score_pages_generic_q8_kernel<<<grid, k_block_threads, smem_fb, stream>>>(
            d_arg, q_cur, d_k_mid_q8, d_k_span_q8, d_k_scales, d_page_valid,
            d_cand_pages, d_n_cand, ds.d_scores, ds.d_head_max, ds.d_head_sum,
            score_stride_flat, score_stride_cand, super_threshold, eff_generic_mult,
            n_hq, n_hkv, D, ly.d_pad, ly.n_blks, ly.desc.mgf_mode);
}

static void launch_score_pages_gqa(
        const flash_kv_sparse_pass_arg * d_arg,
        const float * q_cur,
        const flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream,
        bool use_cand = false) {
    const uint32_t cand_stride = std::min<uint32_t>(k_super_max_cand, ds.max_n_pages);
    launch_score_desc_gqa(
            d_arg, q_cur,
            ly.d_k_mid_q8, ly.d_k_span_q8, ly.d_k_scales, ly.d_page_valid,
            use_cand ? ds.d_cand_pages : nullptr,
            use_cand ? ds.d_n_cand     : nullptr,
            ds.max_n_pages, cand_stride, 0u, 1.0f,
            ly, ds, stream);
}

static void launch_score_super_gqa(
        const flash_kv_sparse_pass_arg * d_arg,
        const float * q_cur,
        const flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream) {
    launch_score_desc_gqa(
            d_arg, q_cur,
            ly.d_super_k_mid_q8, ly.d_super_k_span_q8, ly.d_super_k_scales, ly.d_super_valid,
            nullptr, nullptr,
            ds.max_n_super, ds.max_n_super, flash_kv_super_threshold(), flash_kv_super_span_mult(),
            ly, ds, stream);
}

// -----------------------------------------------------------------------------
// Shared helper device function: True-LRU cold-start & warm-hit/eviction resolution
// Called at the end of BOTH the single-block small-context resolve kernel AND
// Kernel 4E (final stage of the multi-block large-context Top-K pipeline).
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void flash_kv_sparse_finish_lru_block(
        const flash_kv_sparse_pass_arg & arg,
        bool cold,
        uint32_t step,
        uint32_t eff_budget,
        uint32_t mid_begin,
        uint32_t mid_end,
        uint32_t picked,
        uint8_t * __restrict__ d_wanted_flags,
        const int32_t * __restrict__ d_wanted_pages,
        int32_t * __restrict__ d_slot_to_page,
        int32_t * __restrict__ d_page_to_slot,
        uint32_t * __restrict__ d_slot_last_used,
        int32_t * __restrict__ d_miss_src_page,
        int32_t * __restrict__ d_miss_dst_slot,
        int32_t * __restrict__ d_miss_n_rows,
        int32_t * __restrict__ d_n_misses,
        int32_t * __restrict__ d_cache_initialized,
        unsigned long long * __restrict__ d_stats,
        uint32_t page_tokens,
        uint32_t n_pages,
        fkv_cond_handle_t cond_handle) {
    const uint32_t total_pages     = arg.total_pages;
    const uint32_t sink_pages      = arg.sink_pages;
    const uint32_t recent_pages    = arg.recent_pages;
    const uint32_t top_k_pages     = arg.top_k_pages;
    const uint32_t recent_ring_cap = recent_pages > 1u ? (recent_pages - 1u) : 0u;
    const uint32_t mid_slot_begin  = sink_pages + recent_ring_cap;
    const uint32_t open_slot       = top_k_pages - 1u;

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;

    __shared__ uint32_t s_wcnt[k_warps_per_blk];
    __shared__ uint32_t s_wlru[k_warps_per_blk];
    __shared__ int32_t  s_wslot[k_warps_per_blk];
    __shared__ uint32_t s_slot_lu[k_max_shared_pool];
    __shared__ int32_t  s_miss_pages[k_max_shared_pool];
    __shared__ uint64_t s_bitonic_key[k_block_threads];
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_hits;
    __shared__ int32_t  s_emitted_misses;

    if (cold) {
        // Clear page tables cleanly inside the single block before populating.
        for (uint32_t s = threadIdx.x; s < top_k_pages; s += blockDim.x) {
            d_slot_to_page[s]   = -1;
            d_slot_last_used[s] = 0u;
        }
        for (uint32_t p = threadIdx.x; p < n_pages; p += blockDim.x) {
            d_page_to_slot[p] = -1;
        }
        __syncthreads();

        const uint32_t n_sinks  = sink_pages < total_pages ? sink_pages : total_pages;
        const uint32_t n_recent = (recent_ring_cap > 0u && total_pages >= 2u && total_pages - 1u > mid_end)
            ? (total_pages - 1u - mid_end) : 0u;
        const uint32_t has_open = (arg.open_slot_row > 0u && total_pages >= 1u) ? 1u : 0u;
        const uint32_t max_mid  = open_slot > mid_slot_begin ? (open_slot - mid_slot_begin) : 0u;
        const uint32_t n_mid_cp = picked < max_mid ? picked : max_mid;

        const uint32_t off_rec  = n_sinks;
        const uint32_t off_open = off_rec + n_recent;
        const uint32_t off_mid  = off_open + has_open;
        const uint32_t tot_miss = off_mid + n_mid_cp;

        for (uint32_t p = threadIdx.x; p < n_sinks; p += blockDim.x) {
            d_slot_to_page[p]          = (int32_t) p;
            d_page_to_slot[p]          = (int32_t) p;
            d_slot_last_used[p]        = step;
            d_miss_src_page[p]         = (int32_t) p;
            d_miss_dst_slot[p]         = (int32_t) p;
            d_miss_n_rows[p]           = (int32_t) page_tokens;
        }
        for (uint32_t r = threadIdx.x; r < n_recent; r += blockDim.x) {
            const uint32_t p        = mid_end + r;
            const uint32_t dst_slot = sink_pages + (p % recent_ring_cap);
            d_slot_to_page[dst_slot]       = (int32_t) p;
            d_page_to_slot[p]              = (int32_t) dst_slot;
            d_slot_last_used[dst_slot]     = step;
            d_miss_src_page[off_rec + r]   = (int32_t) p;
            d_miss_dst_slot[off_rec + r]   = (int32_t) dst_slot;
            d_miss_n_rows[off_rec + r]     = (int32_t) page_tokens;
        }
        if (has_open && threadIdx.x == 0) {
            d_miss_src_page[off_open] = (int32_t) (total_pages - 1u);
            d_miss_dst_slot[off_open] = (int32_t) open_slot;
            d_miss_n_rows[off_open]   = (int32_t) arg.open_slot_row;
        }
        for (uint32_t i = threadIdx.x; i < n_mid_cp; i += blockDim.x) {
            const uint32_t dst_slot = mid_slot_begin + i;
            const int32_t  p        = d_wanted_pages[i];
            d_slot_to_page[dst_slot]     = p;
            d_page_to_slot[p]            = (int32_t) dst_slot;
            d_slot_last_used[dst_slot]   = step;
            d_miss_src_page[off_mid + i] = p;
            d_miss_dst_slot[off_mid + i] = (int32_t) dst_slot;
            d_miss_n_rows[off_mid + i]   = (int32_t) page_tokens;
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < picked; i += blockDim.x) {
            const int32_t p = d_wanted_pages[i];
            if (p >= 0 && p < (int32_t) n_pages) {
                d_wanted_flags[p] = 0u;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *d_cache_initialized = 1;
            *d_n_misses = (int32_t) tot_miss;
            fkv_set_graph_conditional(cond_handle, tot_miss > 0u ? 1u : 0u);
            if (arg.is_seed == 0u) {
                d_stats[0] += 1ULL;
                d_stats[1] += (unsigned long long) total_pages;
                d_stats[2] += (unsigned long long) eff_budget;
                d_stats[3] += 0ULL;
                d_stats[4] += (unsigned long long) tot_miss;
            }
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_n_miss         = 0u;
        s_hits           = 0u;
        s_emitted_misses = 0;
    }
    __syncthreads();

    // Warm steady-state: 256-thread parallel hit marking + True-LRU eviction!
    const bool use_sh_pool = (open_slot <= k_max_shared_pool && picked <= k_max_shared_pool);
    uint32_t local_hits = 0u;
    for (uint32_t s = mid_slot_begin + threadIdx.x; s < open_slot; s += blockDim.x) {
        const int32_t cur_p = d_slot_to_page[s];
        uint32_t lu = d_slot_last_used[s];
        if (cur_p >= (int32_t) mid_begin && cur_p < (int32_t) mid_end && d_wanted_flags[cur_p] == 1u) {
            d_wanted_flags[cur_p] = 2u; // resident cache hit
            d_slot_last_used[s]   = step;
            lu = step;
            ++local_hits;
        }
        if (use_sh_pool) {
            s_slot_lu[s] = lu;
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_hits += __shfl_down_sync(0xffffffffu, local_hits, offset);
    }
    if (lane == 0u) s_wcnt[warp_id] = local_hits;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t tot_hits = sink_pages + recent_pages;
        #pragma unroll
        for (uint32_t w = 0; w < k_warps_per_blk; ++w) tot_hits += s_wcnt[w];
        s_hits = tot_hits;
    }

    for (uint32_t i = threadIdx.x; i < picked; i += blockDim.x) {
        const int32_t p = d_wanted_pages[i];
        if (d_wanted_flags[p] == 1u) {
            const uint32_t m = atomicAdd(&s_n_miss, 1u);
            if (use_sh_pool) {
                s_miss_pages[m] = p;
            } else {
                d_miss_src_page[m] = p;
            }
        }
    }
    __syncthreads();

    const uint32_t n_miss_wanted = s_n_miss;
    if (n_miss_wanted > 0u) {
        const uint32_t n_pool_mid = open_slot > mid_slot_begin ? (open_slot - mid_slot_begin) : 0u;
        if (n_miss_wanted >= 4u && use_sh_pool && n_pool_mid > 0u && n_pool_mid <= k_block_threads) {
            // Parallel 256-thread bitonic True-LRU selection: finds ALL n_miss_wanted victims in O(log^2 P)
            // (~1.5 us regardless of whether 4 or 128 pages missed on a topic switch, bit-identical order!).
            const uint32_t tid = threadIdx.x;
            uint64_t key = UINT64_MAX;
            if (tid < n_pool_mid) {
                const uint32_t s  = mid_slot_begin + tid;
                const uint32_t lu = s_slot_lu[s];
                if (lu < step) {
                    key = ((uint64_t) lu << 16) | (uint64_t) s;
                }
            }
            s_bitonic_key[tid] = key;
            __syncthreads();

            for (uint32_t k = 2u; k <= k_block_threads; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    const uint32_t ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint64_t a = s_bitonic_key[tid];
                        const uint64_t b = s_bitonic_key[ixj];
                        const bool asc = ((tid & k) == 0u);
                        if (asc ? (a > b) : (a < b)) {
                            s_bitonic_key[tid] = b;
                            s_bitonic_key[ixj] = a;
                        }
                    }
                    __syncthreads();
                }
            }

            const uint32_t max_emit = n_miss_wanted < n_pool_mid ? n_miss_wanted : n_pool_mid;
            if (tid < max_emit) {
                const uint64_t kv = s_bitonic_key[tid];
                if (kv != UINT64_MAX) {
                    const int32_t vs    = (int32_t) (kv & 0xffffu);
                    const int32_t old_p = d_slot_to_page[vs];
                    if (old_p >= 0 && old_p < (int32_t) n_pages && d_page_to_slot[old_p] == vs) {
                        d_page_to_slot[old_p] = -1;
                    }
                }
            }
            __syncthreads();

            if (tid < max_emit) {
                const uint64_t kv = s_bitonic_key[tid];
                if (kv != UINT64_MAX) {
                    const int32_t vs = (int32_t) (kv & 0xffffu);
                    const int32_t p  = s_miss_pages[tid];
                    d_slot_to_page[vs]    = p;
                    d_page_to_slot[p]     = vs;
                    d_slot_last_used[vs]  = step;
                    d_miss_src_page[tid]  = p;
                    d_miss_dst_slot[tid]  = vs;
                    d_miss_n_rows[tid]    = (int32_t) page_tokens;
                    atomicAdd(&s_emitted_misses, 1);
                }
            }
            __syncthreads();
        } else {
            for (uint32_t m = 0u; m < n_miss_wanted; ++m) {
                uint32_t best_lu = 0xffffffffu;
                int32_t  best_s  = -1;
                for (uint32_t s = mid_slot_begin + threadIdx.x; s < open_slot; s += blockDim.x) {
                    const uint32_t lu = use_sh_pool ? s_slot_lu[s] : d_slot_last_used[s];
                    if (lu < step && (lu < best_lu || (lu == best_lu && (best_s < 0 || (int32_t) s < best_s)))) {
                        best_lu = lu;
                        best_s  = (int32_t) s;
                    }
                }
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    const uint32_t olu = __shfl_down_sync(0xffffffffu, best_lu, offset);
                    const int32_t  os  = __shfl_down_sync(0xffffffffu, best_s,  offset);
                    if (os >= 0 && (best_s < 0 || olu < best_lu || (olu == best_lu && os < best_s))) {
                        best_lu = olu;
                        best_s  = os;
                    }
                }
                if (lane == 0u) {
                    s_wlru[warp_id]  = best_lu;
                    s_wslot[warp_id] = best_s;
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    uint32_t glu = 0xffffffffu;
                    int32_t  vs  = -1;
                    #pragma unroll
                    for (uint32_t w = 0; w < k_warps_per_blk; ++w) {
                        const int32_t  ws  = s_wslot[w];
                        const uint32_t wlu = s_wlru[w];
                        if (ws >= 0 && (vs < 0 || wlu < glu || (wlu == glu && ws < vs))) {
                            glu = wlu;
                            vs  = ws;
                        }
                    }
                    if (vs >= 0) {
                        const int32_t p     = use_sh_pool ? s_miss_pages[m] : d_miss_src_page[m];
                        const int32_t old_p = d_slot_to_page[vs];
                        if (old_p >= 0 && old_p < (int32_t) n_pages && d_page_to_slot[old_p] == vs) {
                            d_page_to_slot[old_p] = -1;
                        }
                        d_slot_to_page[vs]   = p;
                        d_page_to_slot[p]    = vs;
                        d_slot_last_used[vs] = step;
                        if (use_sh_pool) {
                            s_slot_lu[vs] = step;
                        }
                        const int32_t out_idx    = s_emitted_misses++;
                        d_miss_src_page[out_idx] = p;
                        d_miss_dst_slot[out_idx] = vs;
                        d_miss_n_rows[out_idx]   = (int32_t) page_tokens;
                    }
                }
                __syncthreads();
            }
        }
    }

    for (uint32_t i = threadIdx.x; i < picked; i += blockDim.x) {
        const int32_t p = d_wanted_pages[i];
        if (p >= 0 && p < (int32_t) n_pages) {
            d_wanted_flags[p] = 0u;
        }
    }
    __syncthreads();

    // Surgical warm-tail sync after speculative rollback (arg.invalidate_from_page >= mid_end):
    // refreshes only affected recent-ring and open-slot pages while keeping all historical
    // middle-pool VRAM pages 100% resident!
    if (arg.invalidate_from_page != 0xffffffffu && threadIdx.x == 0) {
        const uint32_t tail_p_begin = arg.invalidate_from_page;
        const uint32_t n_recent = (recent_ring_cap > 0u && total_pages > mid_end + 1u)
            ? min(recent_ring_cap, (total_pages - 1u) - mid_end) : 0u;
        for (uint32_t r = 0u; r < n_recent; ++r) {
            const uint32_t p        = mid_end + r;
            const uint32_t dst_slot = sink_pages + (p % recent_ring_cap);
            if (d_slot_to_page[dst_slot] != (int32_t) p || p >= tail_p_begin) {
                const int32_t old_p = d_slot_to_page[dst_slot];
                if (old_p >= 0 && old_p < (int32_t) n_pages && d_page_to_slot[old_p] == (int32_t) dst_slot) {
                    d_page_to_slot[old_p] = -1;
                }
                const int32_t prev_slot = d_page_to_slot[p];
                if (prev_slot >= 0 && prev_slot != (int32_t) dst_slot && prev_slot < (int32_t) top_k_pages &&
                    d_slot_to_page[prev_slot] == (int32_t) p) {
                    d_slot_to_page[prev_slot] = -1;
                }
                d_slot_to_page[dst_slot]   = (int32_t) p;
                d_page_to_slot[p]          = (int32_t) dst_slot;
                d_slot_last_used[dst_slot] = step;
                if (s_emitted_misses < (int32_t) top_k_pages) {
                    const int32_t out_idx    = s_emitted_misses++;
                    d_miss_src_page[out_idx] = (int32_t) p;
                    d_miss_dst_slot[out_idx] = (int32_t) dst_slot;
                    d_miss_n_rows[out_idx]   = (int32_t) page_tokens;
                }
            }
        }
        if (total_pages > 0u && arg.open_slot_row > 0u && s_emitted_misses < (int32_t) top_k_pages) {
            const int32_t out_idx    = s_emitted_misses++;
            d_miss_src_page[out_idx] = (int32_t) (total_pages - 1u);
            d_miss_dst_slot[out_idx] = (int32_t) open_slot;
            d_miss_n_rows[out_idx]   = (int32_t) arg.open_slot_row;
        }
    }

    if (threadIdx.x == 0) {
        const int32_t n_misses = s_emitted_misses;
        *d_n_misses = n_misses;
        fkv_set_graph_conditional(cond_handle, n_misses > 0 ? 1u : 0u);
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) total_pages;
        d_stats[2] += (unsigned long long) eff_budget;
        d_stats[3] += (unsigned long long) s_hits;
        d_stats[4] += (unsigned long long) n_misses;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3A-agg: 32-SM parallel head aggregation -> L2-resident d_agg + d_agg_minmax.
// Eliminates the 1-SM (16-head x N) bottleneck for BOTH Stage-1 super-pages and
// Stage-2 fine candidates (~3 us across 32 SMs vs ~55 us on 1 SM!).
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_mb_agg_fast_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const half * __restrict__ d_scores,
        const float * __restrict__ d_head_max,
        const float * __restrict__ d_head_sum,
        const uint32_t * __restrict__ d_n_cand,
        float * __restrict__ d_agg,
        int32_t * __restrict__ d_agg_minmax,
        uint32_t score_stride_flat,
        uint32_t score_stride_cand,
        uint32_t super_threshold,
        uint32_t n_head_q) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    if (arg.total_pages <= arg.top_k_pages) return;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) return;

    uint32_t n_items      = 0u;
    uint32_t score_stride = score_stride_flat;
    if (super_threshold > 0u) {
        if (n_mid <= super_threshold) return;
        const uint32_t sp_begin = mid_begin / k_super_group;
        const uint32_t sp_end   = (mid_end + k_super_group - 1u) / k_super_group;
        n_items = sp_end > sp_begin ? (sp_end - sp_begin) : 0u;
    } else if (d_n_cand != nullptr) {
        const uint32_t nc = *d_n_cand;
        if (nc > 0u) {
            n_items      = nc;
            score_stride = score_stride_cand;
        } else {
            n_items = n_mid;
        }
    } else {
        n_items = n_mid;
    }
    if (n_items == 0u) return;

    __shared__ float s_hmax[k_max_shared_hmax];
    __shared__ float s_hbias[k_max_shared_hmax];
    __shared__ float s_wmin[k_warps_per_blk];
    __shared__ float s_wmax[k_warps_per_blk];

    const bool use_sh_hmax = (n_head_q <= k_max_shared_hmax);
    const float inv_n_it   = 1.0f / (float) n_items;
    if (use_sh_hmax) {
        for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
            const float mh = d_head_max[hq];
            const float mn = d_head_sum[hq] * inv_n_it;
            s_hmax[hq]  = mh;
            s_hbias[hq] = (isfinite(mh) && isfinite(mn)) ? (0.10f * fmaxf(mh - mn, 0.0f)) : 0.0f;
        }
    }
    __syncthreads();

    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    float t_min = INFINITY;
    float t_max = -INFINITY;
    for (uint32_t i = gid; i < n_items; i += stride) {
        float best_norm = -INFINITY;
        for (uint32_t hq = 0u; hq < n_head_q; ++hq) {
            const float mh = use_sh_hmax ? s_hmax[hq] : d_head_max[hq];
            if (!isfinite(mh)) continue;
            const float hb = use_sh_hmax
                ? s_hbias[hq]
                : (0.10f * fmaxf(mh - d_head_sum[hq] * inv_n_it, 0.0f));
            const float diff = (__half2float(d_scores[(size_t) hq * score_stride + i]) - mh) + hb;
            if (diff > best_norm) best_norm = diff;
        }
        d_agg[i] = best_norm;
        if (isfinite(best_norm)) {
            if (best_norm < t_min) t_min = best_norm;
            if (best_norm > t_max) t_max = best_norm;
        }
    }

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float omn = __shfl_down_sync(0xffffffffu, t_min, offset);
        const float omx = __shfl_down_sync(0xffffffffu, t_max, offset);
        if (omn < t_min) t_min = omn;
        if (omx > t_max) t_max = omx;
    }
    if (lane == 0u) {
        s_wmin[warp_id] = t_min;
        s_wmax[warp_id] = t_max;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float bmin = INFINITY, bmax = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < k_warps_per_blk; ++w) {
            if (s_wmin[w] < bmin) bmin = s_wmin[w];
            if (s_wmax[w] > bmax) bmax = s_wmax[w];
        }
        if (isfinite(bmin)) atomicMin(&d_agg_minmax[0], float_to_ordered(bmin));
        if (isfinite(bmax)) atomicMax(&d_agg_minmax[1], float_to_ordered(bmax));
    }
}

// -----------------------------------------------------------------------------
// Kernel 3B (Stage 1B of 2-Level Hierarchical Super-Page Selection):
// Reads L2-resident pre-aggregated d_agg + d_agg_minmax -> 2048-bin shared-memory
// histogram Top-K_super -> warp-ballot parallel expansion into d_cand_pages +
// resident middle-page union -> resets d_head_max/sum & d_agg_minmax for Stage 2.
// Grid: 1 block, Block: 256 threads (CUDA Graph safe; exits immediately if n_mid <= threshold).
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_select_super_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ d_agg,
        int32_t * __restrict__ d_agg_minmax,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        const uint8_t * __restrict__ d_page_valid,
        const int32_t * __restrict__ d_slot_to_page,
        const int32_t * __restrict__ d_cache_initialized,
        uint8_t * __restrict__ d_wanted_flags,
        int32_t * __restrict__ d_cand_pages,
        uint32_t * __restrict__ d_n_cand,
        uint32_t n_head_q,
        uint32_t super_threshold) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t total_pages = arg.total_pages;
    const uint32_t sink_pages  = arg.sink_pages;
    const uint32_t recent_pages = arg.recent_pages;
    const uint32_t mid_begin   = sink_pages;
    const uint32_t mid_end     = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t n_mid       = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;

    if (total_pages <= arg.top_k_pages || n_mid <= super_threshold) {
        if (threadIdx.x == 0u) {
            *d_n_cand = 0u;
        }
        return;
    }

    const uint32_t sp_begin = mid_begin / k_super_group;
    const uint32_t sp_end   = (mid_end + k_super_group - 1u) / k_super_group;
    const uint32_t n_super  = sp_end > sp_begin ? (sp_end - sp_begin) : 0u;

    __shared__ uint32_t s_hist[k_hist_bins];
    __shared__ uint32_t s_sel_sp[512];
    __shared__ uint32_t s_wsum[k_warps_per_blk];
    __shared__ uint32_t s_b_cut;
    __shared__ uint32_t s_sp_picked;
    __shared__ uint32_t s_cand_cnt;
    __shared__ int32_t  s_cold;

    for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    if (threadIdx.x == 0u) {
        const bool deep_inv = (arg.invalidate_from_page != 0xffffffffu && arg.invalidate_from_page < mid_end);
        bool cold = (arg.is_seed != 0u) || (arg.force_cold != 0u) || deep_inv || (*d_cache_initialized != 1);
        if (!cold && sink_pages > 0u && d_slot_to_page[0] != 0) {
            cold = true;
        }
        s_cold      = cold ? 1 : 0;
        s_sp_picked = 0u;
        s_cand_cnt  = 0u;
        s_b_cut     = 0u;
    }
    __syncthreads();

    const bool     cold       = (s_cold != 0);
    const uint32_t eff_budget = cold ? arg.top_k_pages : arg.select_k_pages;
    const uint32_t k_mid      = eff_budget > (sink_pages + recent_pages)
        ? (eff_budget - sink_pages - recent_pages) : 0u;
    uint32_t max_k_sp = (k_super_max_cand > arg.top_k_pages)
        ? ((k_super_max_cand - arg.top_k_pages) / k_super_group) : 64u;
    if (max_k_sp > 512u) max_k_sp = 512u;
    const uint32_t min_k_sp = (n_super < 256u)
        ? max(((k_mid + k_super_group - 1u) / k_super_group) * 2u, max(4u, n_super / 4u))
        : 96u;
    uint32_t k_super = max(min_k_sp, n_super / 16u);
    if (k_super < 128u && n_super >= 1024u) k_super = 128u;
    if (k_super > 192u) k_super = 192u;
    if (k_super > max_k_sp) k_super = max_k_sp;
    if (k_super > n_super)  k_super = n_super;

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;

    if (n_super == 0u || n_super > k_block_threads * k_resolve_reg_slots) {
        for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
            d_head_max[hq] = -INFINITY;
            d_head_sum[hq] = 0.0f;
        }
        if (threadIdx.x == 0u) {
            d_agg_minmax[0] = float_to_ordered(INFINITY);
            d_agg_minmax[1] = float_to_ordered(-INFINITY);
            *d_n_cand = 0u;
        }
        return;
    }

    if (k_super >= n_super) {
        for (uint32_t si = threadIdx.x; si < n_super; si += blockDim.x) {
            s_sel_sp[si] = sp_begin + si;
        }
        if (threadIdx.x == 0u) s_sp_picked = n_super;
        __syncthreads();
    } else {
        float gmin = ordered_to_float(d_agg_minmax[0]);
        float gmax = ordered_to_float(d_agg_minmax[1]);
        if (!isfinite(gmin) || !isfinite(gmax) || gmin > gmax) {
            gmin = -1.0f;
            gmax =  0.0f;
        }
        const float span     = fmaxf(gmax - gmin, 1e-4f);
        const float inv_span = (float) (k_hist_bins - 1u) / span;

        uint16_t r_bin[k_resolve_reg_slots];
        uint32_t r_cnt = 0u;
        for (uint32_t si = threadIdx.x; si < n_super; si += blockDim.x) {
            const uint32_t bin = score_to_hist_bin(d_agg[si], gmin, inv_span);
            r_bin[r_cnt++] = (uint16_t) bin;
            atomicAdd(&s_hist[bin], 1u);
        }
        __syncthreads();

        // 1-pass suffix scan over 2048 shared-memory histogram bins.
        constexpr uint32_t k_per_t = k_hist_bins / k_block_threads; // 8
        uint32_t local_bins[k_per_t];
        uint32_t my_sum = 0u;
        const uint32_t rev_start = (k_hist_bins - 1u) - threadIdx.x * k_per_t;
        #pragma unroll
        for (uint32_t k = 0u; k < k_per_t; ++k) {
            const uint32_t c = s_hist[rev_start - k];
            local_bins[k] = c;
            my_sum += c;
        }
        uint32_t w_inc = my_sum;
        #pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, offset);
            if (lane >= (uint32_t) offset) w_inc += prev;
        }
        if (lane == WARP_SIZE - 1u) s_wsum[warp_id] = w_inc;
        __syncthreads();

        if (warp_id == 0u) {
            uint32_t ws = lane < k_warps_per_blk ? s_wsum[lane] : 0u;
            #pragma unroll
            for (int offset = 1; offset < k_warps_per_blk; offset <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, ws, offset);
                if (lane >= (uint32_t) offset) ws += prev;
            }
            if (lane < k_warps_per_blk) s_wsum[lane] = ws;
        }
        __syncthreads();

        const uint32_t warp_base = warp_id > 0u ? s_wsum[warp_id - 1u] : 0u;
        const uint32_t chunk_end = warp_base + w_inc;
        const uint32_t chunk_beg = chunk_end - my_sum;
        if (chunk_beg < k_super && chunk_end >= k_super) {
            uint32_t acc = chunk_beg;
            uint32_t bc  = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < k_per_t; ++k) {
                acc += local_bins[k];
                if (acc >= k_super) {
                    bc = rev_start - k;
                    break;
                }
            }
            s_b_cut = bc;
        }
        __syncthreads();

        const uint32_t b_cut = s_b_cut;
        for (uint32_t k = 0u; k < r_cnt; ++k) {
            if ((uint32_t) r_bin[k] > b_cut) {
                const uint32_t slot = atomicAdd(&s_sp_picked, 1u);
                if (slot < k_super) {
                    s_sel_sp[slot] = sp_begin + threadIdx.x + k * blockDim.x;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u && s_sp_picked > k_super) s_sp_picked = k_super;
        __syncthreads();

        if (s_sp_picked < k_super) {
            for (uint32_t k = 0u; k < r_cnt; ++k) {
                if ((uint32_t) r_bin[k] == b_cut) {
                    const uint32_t slot = atomicAdd(&s_sp_picked, 1u);
                    if (slot < k_super) {
                        s_sel_sp[slot] = sp_begin + threadIdx.x + k * blockDim.x;
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u && s_sp_picked > k_super) s_sp_picked = k_super;
            __syncthreads();
        }
    }

    // Parallel warp-aggregated expansion of all selected super-pages into fine pages!
    // Only 1 atomicAdd per 32 fine pages instead of 1 per fine page (~32x less atomic contention!).
    const uint32_t n_sel_sp     = s_sp_picked;
    const uint32_t total_expand = n_sel_sp * k_super_group;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    for (uint32_t base = warp_id * WARP_SIZE; base < total_expand; base += blockDim.x) {
        const uint32_t idx = base + lane;
        bool ok = false;
        uint32_t p = 0u;
        if (idx < total_expand) {
            const uint32_t sp = s_sel_sp[idx / k_super_group];
            p = sp * k_super_group + (idx % k_super_group);
            ok = (p >= mid_begin && p < mid_end && d_page_valid[p] != 0u);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (mask != 0u) {
            uint32_t warp_off = 0u;
            if (lane == 0u) {
                warp_off = atomicAdd(&s_cand_cnt, (uint32_t) __popc(mask));
            }
            warp_off = __shfl_sync(0xffffffffu, warp_off, 0);
            if (ok) {
                const uint32_t pos = warp_off + (uint32_t) __popc(mask & lane_lt_mask);
                if (pos < k_super_max_cand) {
                    d_cand_pages[pos] = (int32_t) p;
                    d_wanted_flags[p] = 3u;
                }
            }
        }
    }
    __syncthreads();

    // Union with currently resident VRAM middle pages (!cold) so sticky hysteresis is 100% exact!
    if (!cold) {
        const uint32_t recent_ring_cap = recent_pages > 1u ? (recent_pages - 1u) : 0u;
        const uint32_t mid_slot_begin  = sink_pages + recent_ring_cap;
        const uint32_t open_slot       = arg.top_k_pages - 1u;
        for (uint32_t s = mid_slot_begin + threadIdx.x; s < open_slot; s += blockDim.x) {
            const int32_t p = d_slot_to_page[s];
            if (p >= (int32_t) mid_begin && p < (int32_t) mid_end &&
                d_page_valid[p] != 0u && d_wanted_flags[p] == 0u) {
                const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                if (pos < k_super_max_cand) {
                    d_cand_pages[pos] = p;
                    d_wanted_flags[p] = 3u;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t m_cand = s_cand_cnt < k_super_max_cand ? s_cand_cnt : k_super_max_cand;
    for (uint32_t ci = threadIdx.x; ci < m_cand; ci += blockDim.x) {
        d_wanted_flags[d_cand_pages[ci]] = 0u;
    }

    // Reset d_head_max/sum & d_agg_minmax cleanly for Stage 2 fine scoring!
    for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
        d_head_max[hq] = -INFINITY;
        d_head_sum[hq] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        d_agg_minmax[0] = float_to_ordered(INFINITY);
        d_agg_minmax[1] = float_to_ordered(-INFINITY);
        *d_n_cand = m_cand;
    }
}

// -----------------------------------------------------------------------------
// Kernel 4 (Small Context <= 8192 pages OR Stage-2 Super-Page Candidates <= 8192):
// Single-block register-resident aggregation + sticky hysteresis + 1-pass
// 2048-bin shared-memory histogram Top-K + register boundary tie-break + True-LRU.
// Grid: 1 block, Block: 256 threads (CUDA Graph safe, zero global scratch traffic).
// -----------------------------------------------------------------------------
// Short-context Resident Identity Pool Mode (1 <= total_pages <= top_k_pages):
// Every active page p resides at identity VRAM slot p (0 evictions, 0 dropped pages,
// 100% exact full dense attention, 0 PCIe reads on warm steps, full CUDA Graphs from token 0!).
// Sets *d_cache_initialized = 2 so crossing total_pages > top_k_pages cleanly triggers
// a 1-time cold reorganize into [sink | recent_ring | mid | open_slot] sparse mode (= 1).
__device__ static void flash_kv_sparse_resolve_resident_block(
        const flash_kv_sparse_pass_arg & arg,
        int32_t * __restrict__ d_slot_to_page,
        int32_t * __restrict__ d_page_to_slot,
        uint32_t * __restrict__ d_slot_last_used,
        int32_t * __restrict__ d_miss_src_page,
        int32_t * __restrict__ d_miss_dst_slot,
        int32_t * __restrict__ d_miss_n_rows,
        int32_t * __restrict__ d_n_misses,
        int32_t * __restrict__ d_cache_initialized,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        uint32_t page_tokens,
        uint32_t n_pages,
        fkv_cond_handle_t cond_handle) {
    const uint32_t total_pages = arg.total_pages;
    const uint32_t top_k_pages = arg.top_k_pages;

    __shared__ int32_t  s_cold;
    __shared__ uint32_t s_step;
    __shared__ int32_t  s_emitted;
    __shared__ uint32_t s_hits;

    if (threadIdx.x == 0u) {
        const bool need_cold = (arg.is_seed != 0u) || (arg.force_cold != 0u) || (*d_cache_initialized != 2);
        s_cold    = need_cold ? 1 : 0;
        const uint32_t next_step = (*d_step_counter) + 1u;
        *d_step_counter = next_step;
        s_step    = next_step;
        s_emitted = 0;
        s_hits    = 0u;
    }
    __syncthreads();

    const uint32_t step = s_step;
    if (s_cold != 0) {
        for (uint32_t s = threadIdx.x; s < top_k_pages; s += blockDim.x) {
            d_slot_to_page[s]   = -1;
            d_slot_last_used[s] = 0u;
        }
        for (uint32_t p = threadIdx.x; p < n_pages; p += blockDim.x) {
            d_page_to_slot[p] = -1;
        }
        __syncthreads();

        const uint32_t n_full   = total_pages > 0u ? (total_pages - 1u) : 0u;
        const bool single_tail_open = (total_pages > 0u) &&
            (arg.is_seed != 0u || ((arg.write_row / page_tokens) == n_full && arg.n_commit_rows <= 1u));
        const uint32_t last_rows = single_tail_open ? arg.open_slot_row : page_tokens;
        const uint32_t has_open = (total_pages > 0u && last_rows > 0u) ? 1u : 0u;
        const uint32_t tot_miss = n_full + has_open;

        for (uint32_t p = threadIdx.x; p < total_pages; p += blockDim.x) {
            d_slot_to_page[p]   = (int32_t) p;
            if (p < n_pages) d_page_to_slot[p] = (int32_t) p;
            d_slot_last_used[p] = step;
            if (p < n_full) {
                d_miss_src_page[p] = (int32_t) p;
                d_miss_dst_slot[p] = (int32_t) p;
                d_miss_n_rows[p]   = (int32_t) page_tokens;
            }
        }
        if (has_open && threadIdx.x == 0u) {
            const uint32_t lp = total_pages - 1u;
            d_miss_src_page[n_full] = (int32_t) lp;
            d_miss_dst_slot[n_full] = (int32_t) lp;
            d_miss_n_rows[n_full]   = (int32_t) last_rows;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            *d_cache_initialized = 2;
            *d_n_misses = (int32_t) tot_miss;
            fkv_set_graph_conditional(cond_handle, tot_miss > 0u ? 1u : 0u);
            if (arg.is_seed == 0u) {
                d_stats[0] += 1ULL;
                d_stats[1] += (unsigned long long) total_pages;
                d_stats[2] += (unsigned long long) total_pages;
                d_stats[3] += 0ULL;
                d_stats[4] += (unsigned long long) tot_miss;
            }
        }
        return;
    }

    // Warm resident identity step: clear any rolled-back trailing slots, verify identity
    // residency (only re-fetching invalidated/unmapped pages — 0 misses on normal decode!).
    const uint32_t inv_from = arg.invalidate_from_page;
    for (uint32_t s = total_pages + threadIdx.x; s < top_k_pages; s += blockDim.x) {
        const int32_t old_p = d_slot_to_page[s];
        if (old_p >= 0 && old_p < (int32_t) n_pages && d_page_to_slot[old_p] == (int32_t) s) {
            d_page_to_slot[old_p] = -1;
        }
        d_slot_to_page[s]   = -1;
        d_slot_last_used[s] = 0u;
    }
    __syncthreads();

    uint32_t local_hits = 0u;
    for (uint32_t p = threadIdx.x; p < total_pages; p += blockDim.x) {
        const bool is_open   = (p + 1u == total_pages);
        const bool is_mapped = (d_slot_to_page[p] == (int32_t) p);
        const bool is_inv    = (inv_from != 0xffffffffu && p >= inv_from);
        if (!is_mapped || is_inv) {
            d_slot_to_page[p]   = (int32_t) p;
            if (p < n_pages) d_page_to_slot[p] = (int32_t) p;
            d_slot_last_used[p] = step;
            const bool fresh_single_open = is_open && ((arg.write_row / page_tokens) == p) && (arg.n_commit_rows <= 1u);
            const uint32_t rows = fresh_single_open ? arg.open_slot_row : page_tokens;
            if (rows > 0u) {
                const int32_t out_idx = atomicAdd(&s_emitted, 1);
                if (out_idx < (int32_t) top_k_pages) {
                    d_miss_src_page[out_idx] = (int32_t) p;
                    d_miss_dst_slot[out_idx] = (int32_t) p;
                    d_miss_n_rows[out_idx]   = (int32_t) rows;
                }
            }
        } else {
            d_slot_last_used[p] = step;
            if (!is_open) ++local_hits;
        }
    }
    if (local_hits > 0u) {
        atomicAdd(&s_hits, local_hits);
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        const int32_t n_misses = s_emitted < (int32_t) top_k_pages ? s_emitted : (int32_t) top_k_pages;
        *d_n_misses = n_misses;
        fkv_set_graph_conditional(cond_handle, n_misses > 0 ? 1u : 0u);
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) total_pages;
        d_stats[2] += (unsigned long long) total_pages;
        d_stats[3] += (unsigned long long) s_hits;
        d_stats[4] += (unsigned long long) n_misses;
    }
}

__global__ void flash_kv_sparse_resolve_cache_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        half * __restrict__ d_scores,
        const float * __restrict__ d_head_max,
        const float * __restrict__ d_head_sum,
        const float * __restrict__ d_agg_in,
        const int32_t * __restrict__ d_agg_minmax_in,
        const int32_t * __restrict__ d_cand_pages,
        const uint32_t * __restrict__ d_n_cand,
        uint8_t * __restrict__ d_wanted_flags,
        int32_t * __restrict__ d_wanted_pages,
        int32_t * __restrict__ d_slot_to_page,
        int32_t * __restrict__ d_page_to_slot,
        uint32_t * __restrict__ d_slot_last_used,
        int32_t * __restrict__ d_miss_src_page,
        int32_t * __restrict__ d_miss_dst_slot,
        int32_t * __restrict__ d_miss_n_rows,
        int32_t * __restrict__ d_n_misses,
        int32_t * __restrict__ d_cache_initialized,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        uint32_t page_tokens,
        uint32_t score_stride_flat,
        uint32_t score_stride_cand,
        uint32_t n_pages,
        uint32_t n_head_q,
        fkv_cond_handle_t cond_handle) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t total_pages    = arg.total_pages;
    const uint32_t sink_pages     = arg.sink_pages;
    const uint32_t recent_pages   = arg.recent_pages;
    const uint32_t top_k_pages    = arg.top_k_pages;
    if (total_pages <= top_k_pages) {
        flash_kv_sparse_resolve_resident_block(
                arg, d_slot_to_page, d_page_to_slot, d_slot_last_used,
                d_miss_src_page, d_miss_dst_slot, d_miss_n_rows,
                d_n_misses, d_cache_initialized, d_step_counter, d_stats,
                page_tokens, n_pages, cond_handle);
        return;
    }
    const uint32_t select_k_pages = arg.select_k_pages;
    const uint32_t mid_begin      = sink_pages;
    const uint32_t mid_end        = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t n_mid          = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;

    const uint32_t nc             = (d_n_cand != nullptr && d_cand_pages != nullptr) ? *d_n_cand : 0u;
    const bool     use_cand       = (nc > 0u);
    const uint32_t n_items        = use_cand ? nc : n_mid;
    const uint32_t score_stride   = use_cand ? score_stride_cand : score_stride_flat;

    __shared__ int32_t  s_cold;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_picked;
    __shared__ uint32_t s_b_cut;
    __shared__ float    s_hmax[k_max_shared_hmax];
    __shared__ float    s_hbias[k_max_shared_hmax];
    __shared__ uint32_t s_hist[k_hist_bins];
    __shared__ float    s_wmin[k_warps_per_blk];
    __shared__ float    s_wmax[k_warps_per_blk];
    __shared__ uint32_t s_wcnt[k_warps_per_blk];
    __shared__ float    s_lo;
    __shared__ float    s_hi;

    const bool use_pre_agg = (d_agg_in != nullptr && d_agg_minmax_in != nullptr);
    const bool use_sh_hmax = (!use_pre_agg && n_head_q <= k_max_shared_hmax);
    const float inv_n_it   = n_items > 0u ? (1.0f / (float) n_items) : 0.0f;
    if (use_sh_hmax) {
        for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
            const float mh = d_head_max[hq];
            const float mn = d_head_sum[hq] * inv_n_it;
            s_hmax[hq]  = mh;
            s_hbias[hq] = (isfinite(mh) && isfinite(mn)) ? (0.10f * fmaxf(mh - mn, 0.0f)) : 0.0f;
        }
    }
    for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
        s_hist[b] = 0u;
    }

    if (threadIdx.x == 0) {
        const bool deep_inv = (arg.invalidate_from_page != 0xffffffffu && arg.invalidate_from_page < mid_end);
        bool cold = (arg.is_seed != 0u) || (arg.force_cold != 0u) || deep_inv || (*d_cache_initialized != 1);
        if (!cold && sink_pages > 0u && d_slot_to_page[0] != 0) {
            cold = true;
        }
        s_cold   = cold ? 1 : 0;
        s_picked = 0u;
        s_b_cut  = 0u;
        const uint32_t next_step = (*d_step_counter) + 1u;
        *d_step_counter = next_step;
        s_step = next_step;
    }
    __syncthreads();

    const bool     cold       = (s_cold != 0);
    const uint32_t step       = s_step;
    const uint32_t eff_budget = cold ? top_k_pages : select_k_pages;
    const uint32_t k_mid      = eff_budget > (sink_pages + recent_pages)
        ? (eff_budget - sink_pages - recent_pages) : 0u;
    const uint32_t take       = k_mid < n_items ? k_mid : n_items;
    const float sticky_frac   = cold ? 0.0f : arg.sticky_frac;
    const float peak_frac     = arg.peak_frac;

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;

    auto item_page = [&](uint32_t idx) -> uint32_t {
        return use_cand ? (uint32_t) d_cand_pages[idx] : (mid_begin + idx);
    };

    if (take > 0u) {
        if (take >= n_items) {
            for (uint32_t mi = threadIdx.x; mi < n_items; mi += blockDim.x) {
                const uint32_t p = item_page(mi);
                d_wanted_flags[p]  = 1u;
                d_wanted_pages[mi] = (int32_t) p;
            }
            if (threadIdx.x == 0) s_picked = n_items;
            __syncthreads();
        } else {
            float * agg_g = reinterpret_cast<float *>(d_scores);
            float r_agg[k_resolve_reg_slots];
            uint16_t r_bin[k_resolve_reg_slots];
            uint32_t r_res_mask = 0u;
            uint32_t r_cnt = 0u;
            const bool all_in_reg = (n_items <= k_block_threads * k_resolve_reg_slots);

            if (use_pre_agg) {
                for (uint32_t mi = threadIdx.x; mi < n_items; mi += blockDim.x) {
                    const float best_norm = d_agg_in[mi];
                    const uint32_t p = item_page(mi);
                    if (r_cnt < k_resolve_reg_slots) {
                        if (sticky_frac > 0.0f && d_page_to_slot[p] >= 0) {
                            r_res_mask |= (1u << r_cnt);
                        }
                        r_agg[r_cnt++] = best_norm;
                    } else {
                        agg_g[mi] = best_norm;
                    }
                }
                if (threadIdx.x == 0) {
                    float gmin = ordered_to_float(d_agg_minmax_in[0]);
                    float gmax = ordered_to_float(d_agg_minmax_in[1]);
                    if (!isfinite(gmin) || !isfinite(gmax) || gmin > gmax) {
                        gmin = -1.0f;
                        gmax =  0.0f;
                    }
                    s_lo = gmin;
                    s_hi = gmax;
                }
                __syncthreads();
            } else {
                float t_min = INFINITY;
                float t_max = -INFINITY;
                for (uint32_t mi = threadIdx.x; mi < n_items; mi += blockDim.x) {
                    float best_norm = -INFINITY;
                    for (uint32_t hq = 0; hq < n_head_q; ++hq) {
                        const float mh = use_sh_hmax ? s_hmax[hq] : d_head_max[hq];
                        if (!isfinite(mh)) continue;
                        const float hb = use_sh_hmax
                            ? s_hbias[hq]
                            : (0.10f * fmaxf(mh - d_head_sum[hq] * inv_n_it, 0.0f));
                        const float diff = (__half2float(d_scores[(size_t) hq * score_stride + mi]) - mh) + hb;
                        if (diff > best_norm) best_norm = diff;
                    }
                    const uint32_t p = item_page(mi);
                    if (r_cnt < k_resolve_reg_slots) {
                        if (sticky_frac > 0.0f && d_page_to_slot[p] >= 0) {
                            r_res_mask |= (1u << r_cnt);
                        }
                        r_agg[r_cnt++] = best_norm;
                    } else {
                        agg_g[mi] = best_norm;
                    }
                    if (isfinite(best_norm)) {
                        if (best_norm < t_min) t_min = best_norm;
                        if (best_norm > t_max) t_max = best_norm;
                    }
                }

                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    const float omn = __shfl_down_sync(0xffffffffu, t_min, offset);
                    const float omx = __shfl_down_sync(0xffffffffu, t_max, offset);
                    if (omn < t_min) t_min = omn;
                    if (omx > t_max) t_max = omx;
                }
                if (lane == 0u) {
                    s_wmin[warp_id] = t_min;
                    s_wmax[warp_id] = t_max;
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    float gmin = INFINITY, gmax = -INFINITY;
                    #pragma unroll
                    for (uint32_t w = 0; w < k_warps_per_blk; ++w) {
                        if (s_wmin[w] < gmin) gmin = s_wmin[w];
                        if (s_wmax[w] > gmax) gmax = s_wmax[w];
                    }
                    if (!isfinite(gmin) || !isfinite(gmax)) {
                        gmin = -1.0f;
                        gmax = 0.0f;
                    }
                    s_lo = gmin;
                    s_hi = gmax;
                }
                __syncthreads();
            }

            const float gmin_all = s_lo;
            const float span_all = fmaxf(s_hi - s_lo, 1e-4f);
            const float inv_span = (float) (k_hist_bins - 1u) / span_all;

            if (sticky_frac > 0.0f) {
                const float eff_sticky  = sticky_frac * span_all;
                const float eff_ceiling = s_hi - peak_frac * span_all;
                for (uint32_t k = 0; k < r_cnt; ++k) {
                    if (((r_res_mask >> k) & 1u) != 0u && isfinite(r_agg[k]) && r_agg[k] < eff_ceiling) {
                        r_agg[k] = fminf(r_agg[k] + eff_sticky, eff_ceiling);
                    }
                }
                if (!all_in_reg) {
                    for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                        const uint32_t p = item_page(mi);
                        const float v = agg_g[mi];
                        if (d_page_to_slot[p] >= 0 && isfinite(v) && v < eff_ceiling) {
                            agg_g[mi] = fminf(v + eff_sticky, eff_ceiling);
                        }
                    }
                }
            }

            // 1-pass 2048-bin shared-memory histogram Top-K (caches bin in r_bin[k]!).
            for (uint32_t k = 0; k < r_cnt; ++k) {
                const uint32_t bin = score_to_hist_bin(r_agg[k], gmin_all, inv_span);
                r_bin[k] = (uint16_t) bin;
                atomicAdd(&s_hist[bin], 1u);
            }
            if (!all_in_reg) {
                for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                    atomicAdd(&s_hist[score_to_hist_bin(agg_g[mi], gmin_all, inv_span)], 1u);
                }
            }
            __syncthreads();

            constexpr uint32_t k_per_t = k_hist_bins / k_block_threads; // 8
            uint32_t local_bins[k_per_t];
            uint32_t my_sum = 0u;
            const uint32_t rev_start = (k_hist_bins - 1u) - threadIdx.x * k_per_t;
            #pragma unroll
            for (uint32_t k = 0u; k < k_per_t; ++k) {
                const uint32_t c = s_hist[rev_start - k];
                local_bins[k] = c;
                my_sum += c;
            }
            uint32_t w_inc = my_sum;
            #pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, offset);
                if (lane >= (uint32_t) offset) w_inc += prev;
            }
            if (lane == WARP_SIZE - 1u) s_wcnt[warp_id] = w_inc;
            __syncthreads();

            if (warp_id == 0u) {
                uint32_t ws = lane < k_warps_per_blk ? s_wcnt[lane] : 0u;
                #pragma unroll
                for (int offset = 1; offset < k_warps_per_blk; offset <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, ws, offset);
                    if (lane >= (uint32_t) offset) ws += prev;
                }
                if (lane < k_warps_per_blk) s_wcnt[lane] = ws;
            }
            __syncthreads();

            const uint32_t warp_base = warp_id > 0u ? s_wcnt[warp_id - 1u] : 0u;
            const uint32_t chunk_end = warp_base + w_inc;
            const uint32_t chunk_beg = chunk_end - my_sum;
            if (chunk_beg < take && chunk_end >= take) {
                uint32_t acc = chunk_beg;
                uint32_t bc  = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < k_per_t; ++k) {
                    acc += local_bins[k];
                    if (acc >= take) {
                        bc = rev_start - k;
                        break;
                    }
                }
                s_b_cut = bc;
            }
            __syncthreads();

            const uint32_t b_cut = s_b_cut;
            for (uint32_t k = 0; k < r_cnt; ++k) {
                if ((uint32_t) r_bin[k] > b_cut) {
                    const uint32_t slot = atomicAdd(&s_picked, 1u);
                    if (slot < take) {
                        const uint32_t p = item_page(threadIdx.x + k * blockDim.x);
                        d_wanted_flags[p]    = 1u;
                        d_wanted_pages[slot] = (int32_t) p;
                    }
                }
            }
            if (!all_in_reg) {
                for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                    if (score_to_hist_bin(agg_g[mi], gmin_all, inv_span) > b_cut) {
                        const uint32_t slot = atomicAdd(&s_picked, 1u);
                        if (slot < take) {
                            const uint32_t p = item_page(mi);
                            d_wanted_flags[p]    = 1u;
                            d_wanted_pages[slot] = (int32_t) p;
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0 && s_picked > take) s_picked = take;
            __syncthreads();

            // Exact float tie-break ONLY on the single boundary bin == b_cut (100% in registers!).
            if (s_picked < take) {
                const uint32_t rem = take - s_picked;
                float b_min = INFINITY;
                float b_max = -INFINITY;
                for (uint32_t k = 0; k < r_cnt; ++k) {
                    const float v = r_agg[k];
                    if ((uint32_t) r_bin[k] == b_cut && isfinite(v)) {
                        if (v < b_min) b_min = v;
                        if (v > b_max) b_max = v;
                    }
                }
                if (!all_in_reg) {
                    for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                        const float v = agg_g[mi];
                        if (score_to_hist_bin(v, gmin_all, inv_span) == b_cut && isfinite(v)) {
                            if (v < b_min) b_min = v;
                            if (v > b_max) b_max = v;
                        }
                    }
                }
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    const float omn = __shfl_down_sync(0xffffffffu, b_min, offset);
                    const float omx = __shfl_down_sync(0xffffffffu, b_max, offset);
                    if (omn < b_min) b_min = omn;
                    if (omx > b_max) b_max = omx;
                }
                if (lane == 0u) {
                    s_wmin[warp_id] = b_min;
                    s_wmax[warp_id] = b_max;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    float tl = INFINITY, th = -INFINITY;
                    #pragma unroll
                    for (uint32_t w = 0; w < k_warps_per_blk; ++w) {
                        if (s_wmin[w] < tl) tl = s_wmin[w];
                        if (s_wmax[w] > th) th = s_wmax[w];
                    }
                    if (!isfinite(tl) || !isfinite(th)) { tl = gmin_all; th = gmin_all; }
                    s_lo = tl;
                    s_hi = th;
                }
                __syncthreads();

                if (s_hi - s_lo > 1e-6f) {
                    for (int iter = 0; iter < 8; ++iter) {
                        const float mid = 0.5f * (s_lo + s_hi);
                        uint32_t cnt = 0u;
                        for (uint32_t k = 0; k < r_cnt; ++k) {
                            if ((uint32_t) r_bin[k] == b_cut && r_agg[k] > mid) ++cnt;
                        }
                        if (!all_in_reg) {
                            for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                                const float v = agg_g[mi];
                                if (score_to_hist_bin(v, gmin_all, inv_span) == b_cut && v > mid) ++cnt;
                            }
                        }
                        #pragma unroll
                        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                            cnt += __shfl_down_sync(0xffffffffu, cnt, offset);
                        }
                        if (lane == 0u) s_wcnt[warp_id] = cnt;
                        __syncthreads();
                        if (threadIdx.x == 0) {
                            uint32_t tot = 0u;
                            #pragma unroll
                            for (uint32_t w = 0; w < k_warps_per_blk; ++w) tot += s_wcnt[w];
                            if (tot >= rem) s_lo = mid; else s_hi = mid;
                        }
                        __syncthreads();
                    }

                    const float hi_th = s_hi;
                    const float lo_th = s_lo;
                    for (uint32_t k = 0; k < r_cnt; ++k) {
                        if ((uint32_t) r_bin[k] == b_cut && r_agg[k] > hi_th) {
                            const uint32_t slot = atomicAdd(&s_picked, 1u);
                            if (slot < take) {
                                const uint32_t p = item_page(threadIdx.x + k * blockDim.x);
                                d_wanted_flags[p]    = 1u;
                                d_wanted_pages[slot] = (int32_t) p;
                            }
                        }
                    }
                    if (!all_in_reg) {
                        for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                            const float v = agg_g[mi];
                            if (score_to_hist_bin(v, gmin_all, inv_span) == b_cut && v > hi_th) {
                                const uint32_t slot = atomicAdd(&s_picked, 1u);
                                if (slot < take) {
                                    const uint32_t p = item_page(mi);
                                    d_wanted_flags[p]    = 1u;
                                    d_wanted_pages[slot] = (int32_t) p;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0 && s_picked > take) s_picked = take;
                    __syncthreads();

                    if (s_picked < take) {
                        for (uint32_t k = 0; k < r_cnt; ++k) {
                            const float v = r_agg[k];
                            const uint32_t p = item_page(threadIdx.x + k * blockDim.x);
                            if ((uint32_t) r_bin[k] == b_cut &&
                                v >= lo_th && v <= hi_th && d_wanted_flags[p] == 0u) {
                                const uint32_t slot = atomicAdd(&s_picked, 1u);
                                if (slot < take) {
                                    d_wanted_flags[p]    = 1u;
                                    d_wanted_pages[slot] = (int32_t) p;
                                }
                            }
                        }
                        if (!all_in_reg) {
                            for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                                const float v = agg_g[mi];
                                const uint32_t p = item_page(mi);
                                if (score_to_hist_bin(v, gmin_all, inv_span) == b_cut &&
                                    v >= lo_th && v <= hi_th && d_wanted_flags[p] == 0u) {
                                    const uint32_t slot = atomicAdd(&s_picked, 1u);
                                    if (slot < take) {
                                        d_wanted_flags[p]    = 1u;
                                        d_wanted_pages[slot] = (int32_t) p;
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (threadIdx.x == 0 && s_picked > take) s_picked = take;
                        __syncthreads();
                    }
                } else {
                    for (uint32_t k = 0; k < r_cnt; ++k) {
                        const uint32_t p = item_page(threadIdx.x + k * blockDim.x);
                        if ((uint32_t) r_bin[k] == b_cut && d_wanted_flags[p] == 0u) {
                            const uint32_t slot = atomicAdd(&s_picked, 1u);
                            if (slot < take) {
                                d_wanted_flags[p]    = 1u;
                                d_wanted_pages[slot] = (int32_t) p;
                            }
                        }
                    }
                    if (!all_in_reg) {
                        for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_items; mi += blockDim.x) {
                            const uint32_t p = item_page(mi);
                            if (score_to_hist_bin(agg_g[mi], gmin_all, inv_span) == b_cut && d_wanted_flags[p] == 0u) {
                                const uint32_t slot = atomicAdd(&s_picked, 1u);
                                if (slot < take) {
                                    d_wanted_flags[p]    = 1u;
                                    d_wanted_pages[slot] = (int32_t) p;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0 && s_picked > take) s_picked = take;
                    __syncthreads();
                }
            }

            if (s_picked < take && threadIdx.x == 0) {
                for (uint32_t mi = 0; mi < n_items && s_picked < take; ++mi) {
                    const uint32_t p = item_page(mi);
                    if (d_wanted_flags[p] == 0u) {
                        d_wanted_flags[p]          = 1u;
                        d_wanted_pages[s_picked++] = (int32_t) p;
                    }
                }
            }
            __syncthreads();
        }
    }

    flash_kv_sparse_finish_lru_block(
            arg, cold, step, eff_budget, mid_begin, mid_end, s_picked,
            d_wanted_flags, d_wanted_pages,
            d_slot_to_page, d_page_to_slot, d_slot_last_used,
            d_miss_src_page, d_miss_dst_slot, d_miss_n_rows,
            d_n_misses, d_cache_initialized, d_stats,
            page_tokens, n_pages, cond_handle);
}

// -----------------------------------------------------------------------------
// Kernel 4A..4E (Large Context > 2048 pages, 64K..1M+):
// Multi-Block (64-SM) Parallel Aggregation + 2048-Bin Histogram Top-K + True-LRU
// Eliminates the 1-SM bottleneck (~1,234 us -> ~25 us/layer at 1M!).
// -----------------------------------------------------------------------------

// 4A: Parallel head aggregation -> L2-resident d_agg[n_mid], global [min, max], clear flags.
__global__ void flash_kv_sparse_mb_agg_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const half * __restrict__ d_scores,
        const float * __restrict__ d_head_max,
        const float * __restrict__ d_head_sum,
        uint8_t * __restrict__ d_wanted_flags,
        int32_t * __restrict__ d_wanted_pages,
        float * __restrict__ d_agg,
        int32_t * __restrict__ d_agg_minmax,
        uint32_t * __restrict__ d_cut_info,
        uint32_t max_n_pages,
        uint32_t n_pages,
        uint32_t n_head_q) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t total_pages = arg.total_pages;
    if (total_pages <= arg.top_k_pages) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_cut_info[3] = 1u;
        }
        return;
    }
    const uint32_t sink_pages  = arg.sink_pages;
    const uint32_t recent_pages = arg.recent_pages;
    const uint32_t mid_begin   = sink_pages;
    const uint32_t mid_end     = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t n_mid       = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;

    const bool     cold       = (d_cut_info[4] != 0u);
    const uint32_t eff_budget = cold ? arg.top_k_pages : arg.select_k_pages;
    const uint32_t k_mid      = eff_budget > (sink_pages + recent_pages)
        ? (eff_budget - sink_pages - recent_pages) : 0u;
    const uint32_t take       = k_mid < n_mid ? k_mid : n_mid;

    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    // Parallel clear of d_wanted_flags across all 64 SMs!
    const uint32_t clear_lim = total_pages < n_pages ? total_pages : n_pages;
    for (uint32_t p = gid; p < clear_lim; p += stride) {
        d_wanted_flags[p] = 0u;
    }

    if (take == 0u || take >= n_mid) {
        if (take >= n_mid && n_mid > 0u) {
            for (uint32_t mi = gid; mi < n_mid; mi += stride) {
                const uint32_t p = mid_begin + mi;
                d_wanted_flags[p]  = 1u;
                d_wanted_pages[mi] = (int32_t) p;
            }
        }
        if (gid == 0u) {
            d_cut_info[1] = (take >= n_mid) ? n_mid : 0u;
            d_cut_info[3] = 1u; // skip histogram stages
        }
        return;
    }

    __shared__ float s_hmax[k_max_shared_hmax];
    __shared__ float s_hbias[k_max_shared_hmax];
    __shared__ float s_wmin[k_warps_per_blk];
    __shared__ float s_wmax[k_warps_per_blk];

    const bool use_sh_hmax = (n_head_q <= k_max_shared_hmax);
    const float inv_n_mid  = 1.0f / (float) n_mid;
    if (use_sh_hmax) {
        for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
            const float mh = d_head_max[hq];
            const float mn = d_head_sum[hq] * inv_n_mid;
            s_hmax[hq]  = mh;
            s_hbias[hq] = (isfinite(mh) && isfinite(mn)) ? (0.10f * fmaxf(mh - mn, 0.0f)) : 0.0f;
        }
    }
    __syncthreads();

    float t_min = INFINITY;
    float t_max = -INFINITY;
    for (uint32_t mi = gid; mi < n_mid; mi += stride) {
        float best_norm = -INFINITY;
        for (uint32_t hq = 0u; hq < n_head_q; ++hq) {
            const float mh = use_sh_hmax ? s_hmax[hq] : d_head_max[hq];
            if (!isfinite(mh)) continue;
            const float hb = use_sh_hmax
                ? s_hbias[hq]
                : (0.10f * fmaxf(mh - d_head_sum[hq] * inv_n_mid, 0.0f));
            const float diff = (__half2float(d_scores[(size_t) hq * max_n_pages + mi]) - mh) + hb;
            if (diff > best_norm) best_norm = diff;
        }
        d_agg[mi] = best_norm;
        if (isfinite(best_norm)) {
            if (best_norm < t_min) t_min = best_norm;
            if (best_norm > t_max) t_max = best_norm;
        }
    }

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float omn = __shfl_down_sync(0xffffffffu, t_min, offset);
        const float omx = __shfl_down_sync(0xffffffffu, t_max, offset);
        if (omn < t_min) t_min = omn;
        if (omx > t_max) t_max = omx;
    }
    if (lane == 0u) {
        s_wmin[warp_id] = t_min;
        s_wmax[warp_id] = t_max;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float bmin = INFINITY, bmax = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < k_warps_per_blk; ++w) {
            if (s_wmin[w] < bmin) bmin = s_wmin[w];
            if (s_wmax[w] > bmax) bmax = s_wmax[w];
        }
        if (isfinite(bmin)) atomicMin(&d_agg_minmax[0], float_to_ordered(bmin));
        if (isfinite(bmax)) atomicMax(&d_agg_minmax[1], float_to_ordered(bmax));
    }
}

// 4B: Parallel sticky hysteresis + 2048-bin shared->global histogram across all 64 SMs!
__global__ void flash_kv_sparse_mb_hist_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const int32_t * __restrict__ d_page_to_slot,
        float * __restrict__ d_agg,
        const int32_t * __restrict__ d_agg_minmax,
        uint32_t * __restrict__ d_hist,
        const uint32_t * __restrict__ d_cut_info) {
    if (d_cut_info[3] != 0u) return;

    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) return;

    float gmin = ordered_to_float(d_agg_minmax[0]);
    float gmax = ordered_to_float(d_agg_minmax[1]);
    if (!isfinite(gmin) || !isfinite(gmax) || gmin > gmax) {
        gmin = -1.0f;
        gmax =  0.0f;
    }

    const bool  cold        = (d_cut_info[4] != 0u);
    const float sticky_frac = cold ? 0.0f : arg.sticky_frac;
    const float span        = fmaxf(gmax - gmin, 1e-4f);
    const float eff_sticky  = sticky_frac * span;
    const float eff_ceiling = gmax - arg.peak_frac * span;
    const float inv_span    = (float) (k_hist_bins - 1u) / span;

    __shared__ uint32_t s_hist[k_hist_bins];
    for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t mi = gid; mi < n_mid; mi += stride) {
        float v = d_agg[mi];
        if (sticky_frac > 0.0f && isfinite(v) && v < eff_ceiling) {
            const uint32_t p = mid_begin + mi;
            if (d_page_to_slot[p] >= 0) {
                v = fminf(v + eff_sticky, eff_ceiling);
                d_agg[mi] = v;
            }
        }
        const uint32_t bin = score_to_hist_bin(v, gmin, inv_span);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (uint32_t b = threadIdx.x; b < k_hist_bins; b += blockDim.x) {
        const uint32_t c = s_hist[b];
        if (c > 0u) {
            atomicAdd(&d_hist[b], c);
        }
    }
}

// 4C: Exact cutoff-bin finder via 256-thread shared-memory suffix scan over 2048 bins (~1.5 us!).
__global__ void flash_kv_sparse_mb_find_cut_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const uint32_t * __restrict__ d_hist,
        uint32_t * __restrict__ d_cut_info) {
    if (d_cut_info[3] != 0u) return;

    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    const bool     cold      = (d_cut_info[4] != 0u);
    const uint32_t eff_budget = cold ? arg.top_k_pages : arg.select_k_pages;
    const uint32_t k_mid     = eff_budget > (arg.sink_pages + arg.recent_pages)
        ? (eff_budget - arg.sink_pages - arg.recent_pages) : 0u;
    const uint32_t take      = k_mid < n_mid ? k_mid : n_mid;

    // 256 threads each summarize 8 consecutive bins in reverse order (from bin 2047 down to 0).
    constexpr uint32_t k_per_t = k_hist_bins / k_block_threads; // 8
    __shared__ uint32_t s_wsum[k_warps_per_blk];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid / WARP_SIZE;
    const uint32_t lane    = tid % WARP_SIZE;

    uint32_t local_bins[k_per_t];
    uint32_t my_sum = 0u;
    const uint32_t rev_start = (k_hist_bins - 1u) - tid * k_per_t;
    #pragma unroll
    for (uint32_t k = 0u; k < k_per_t; ++k) {
        const uint32_t c = d_hist[rev_start - k];
        local_bins[k] = c;
        my_sum += c;
    }

    // Inclusive warp prefix scan of my_sum.
    uint32_t w_inc = my_sum;
    #pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, offset);
        if (lane >= (uint32_t) offset) w_inc += prev;
    }
    if (lane == WARP_SIZE - 1u) s_wsum[warp_id] = w_inc;
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t ws = lane < k_warps_per_blk ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int offset = 1; offset < k_warps_per_blk; offset <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, ws, offset);
            if (lane >= (uint32_t) offset) ws += prev;
        }
        if (lane < k_warps_per_blk) s_wsum[lane] = ws;
    }
    __syncthreads();

    const uint32_t warp_base = warp_id > 0u ? s_wsum[warp_id - 1u] : 0u;
    const uint32_t chunk_end = warp_base + w_inc;
    const uint32_t chunk_beg = chunk_end - my_sum;

    // Exactly one thread spans the threshold (chunk_beg < take <= chunk_end).
    if (chunk_beg < take && chunk_end >= take) {
        uint32_t acc = chunk_beg;
        uint32_t b_cut = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < k_per_t; ++k) {
            acc += local_bins[k];
            if (acc >= take) {
                b_cut = rev_start - k;
                break;
            }
        }
        d_cut_info[0] = b_cut;
    }
}

// 4D: Parallel candidate extraction across all 64 SMs (strictly > b_cut emitted immediately;
//     boundary bin == b_cut compacted into d_tie_pages).
__global__ void flash_kv_sparse_mb_extract_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ d_agg,
        const int32_t * __restrict__ d_agg_minmax,
        uint32_t * __restrict__ d_cut_info,
        uint8_t * __restrict__ d_wanted_flags,
        int32_t * __restrict__ d_wanted_pages,
        int32_t * __restrict__ d_tie_pages) {
    if (d_cut_info[3] != 0u) return;

    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) return;

    const bool     cold       = (d_cut_info[4] != 0u);
    const uint32_t eff_budget = cold ? arg.top_k_pages : arg.select_k_pages;
    const uint32_t k_mid      = eff_budget > (arg.sink_pages + arg.recent_pages)
        ? (eff_budget - arg.sink_pages - arg.recent_pages) : 0u;
    const uint32_t take       = k_mid < n_mid ? k_mid : n_mid;

    float gmin = ordered_to_float(d_agg_minmax[0]);
    float gmax = ordered_to_float(d_agg_minmax[1]);
    if (!isfinite(gmin) || !isfinite(gmax) || gmin > gmax) {
        gmin = -1.0f;
        gmax =  0.0f;
    }
    const float span     = fmaxf(gmax - gmin, 1e-4f);
    const float inv_span = (float) (k_hist_bins - 1u) / span;
    const uint32_t b_cut = d_cut_info[0];

    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t mi = gid; mi < n_mid; mi += stride) {
        const float    v   = d_agg[mi];
        const uint32_t bin = score_to_hist_bin(v, gmin, inv_span);
        if (bin > b_cut) {
            const uint32_t slot = atomicAdd(&d_cut_info[1], 1u);
            if (slot < take) {
                const uint32_t p = mid_begin + mi;
                d_wanted_flags[p]    = 1u;
                d_wanted_pages[slot] = (int32_t) p;
            }
        } else if (bin == b_cut) {
            const uint32_t tslot = atomicAdd(&d_cut_info[2], 1u);
            d_tie_pages[tslot] = (int32_t) (mid_begin + mi);
        }
    }
}

// 4E: Exact float tie-break on the tiny boundary bin + 256-thread parallel True-LRU!
__global__ void flash_kv_sparse_mb_lru_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ d_agg,
        const uint32_t * __restrict__ d_cut_info,
        const int32_t * __restrict__ d_tie_pages,
        uint8_t * __restrict__ d_wanted_flags,
        int32_t * __restrict__ d_wanted_pages,
        int32_t * __restrict__ d_slot_to_page,
        int32_t * __restrict__ d_page_to_slot,
        uint32_t * __restrict__ d_slot_last_used,
        int32_t * __restrict__ d_miss_src_page,
        int32_t * __restrict__ d_miss_dst_slot,
        int32_t * __restrict__ d_miss_n_rows,
        int32_t * __restrict__ d_n_misses,
        int32_t * __restrict__ d_cache_initialized,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        uint32_t page_tokens,
        uint32_t n_pages,
        fkv_cond_handle_t cond_handle) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t total_pages = arg.total_pages;
    if (total_pages <= arg.top_k_pages) {
        flash_kv_sparse_resolve_resident_block(
                arg, d_slot_to_page, d_page_to_slot, d_slot_last_used,
                d_miss_src_page, d_miss_dst_slot, d_miss_n_rows,
                d_n_misses, d_cache_initialized, d_step_counter, d_stats,
                page_tokens, n_pages, cond_handle);
        return;
    }
    const uint32_t sink_pages  = arg.sink_pages;
    const uint32_t recent_pages = arg.recent_pages;
    const uint32_t mid_begin   = sink_pages;
    const uint32_t mid_end     = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t n_mid       = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;

    const bool     cold       = (d_cut_info[4] != 0u);
    const uint32_t eff_budget = cold ? arg.top_k_pages : arg.select_k_pages;
    const uint32_t k_mid      = eff_budget > (sink_pages + recent_pages)
        ? (eff_budget - sink_pages - recent_pages) : 0u;
    const uint32_t take       = k_mid < n_mid ? k_mid : n_mid;

    __shared__ uint32_t s_step;
    __shared__ uint32_t s_picked;
    __shared__ float    s_wmin[k_warps_per_blk];
    __shared__ float    s_wmax[k_warps_per_blk];
    __shared__ uint32_t s_wcnt[k_warps_per_blk];
    __shared__ float    s_lo;
    __shared__ float    s_hi;

    if (threadIdx.x == 0u) {
        const uint32_t next_step = (*d_step_counter) + 1u;
        *d_step_counter = next_step;
        s_step   = next_step;
        const uint32_t n_strict = d_cut_info[1];
        s_picked = n_strict < take ? n_strict : take;
    }
    __syncthreads();

    const uint32_t step = s_step;
    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;

    // Exact float tie-break on d_tie_pages[0 .. n_ties-1] to fill remaining `take - s_picked`.
    if (d_cut_info[3] == 0u && s_picked < take) {
        const uint32_t n_ties = d_cut_info[2];
        const uint32_t rem    = take - s_picked;
        if (n_ties <= rem) {
            for (uint32_t i = threadIdx.x; i < n_ties; i += blockDim.x) {
                const int32_t p = d_tie_pages[i];
                const uint32_t slot = atomicAdd(&s_picked, 1u);
                if (slot < take) {
                    d_wanted_flags[p]    = 1u;
                    d_wanted_pages[slot] = p;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u && s_picked > take) s_picked = take;
            __syncthreads();
        } else {
            // Compute exact [min, max] of the tiny tie bin (~30-200 pages typically).
            float t_min = INFINITY, t_max = -INFINITY;
            for (uint32_t i = threadIdx.x; i < n_ties; i += blockDim.x) {
                const float v = d_agg[(uint32_t) d_tie_pages[i] - mid_begin];
                if (isfinite(v)) {
                    if (v < t_min) t_min = v;
                    if (v > t_max) t_max = v;
                }
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float omn = __shfl_down_sync(0xffffffffu, t_min, offset);
                const float omx = __shfl_down_sync(0xffffffffu, t_max, offset);
                if (omn < t_min) t_min = omn;
                if (omx > t_max) t_max = omx;
            }
            if (lane == 0u) { s_wmin[warp_id] = t_min; s_wmax[warp_id] = t_max; }
            __syncthreads();
            if (threadIdx.x == 0u) {
                float gmin = INFINITY, gmax = -INFINITY;
                #pragma unroll
                for (uint32_t w = 0u; w < k_warps_per_blk; ++w) {
                    if (s_wmin[w] < gmin) gmin = s_wmin[w];
                    if (s_wmax[w] > gmax) gmax = s_wmax[w];
                }
                if (!isfinite(gmin) || !isfinite(gmax)) { gmin = -1.0f; gmax = 0.0f; }
                s_lo = gmin;
                s_hi = gmax;
            }
            __syncthreads();

            if (s_hi - s_lo > 1e-6f) {
                for (int iter = 0; iter < 16; ++iter) {
                    const float mid = 0.5f * (s_lo + s_hi);
                    uint32_t cnt = 0u;
                    for (uint32_t i = threadIdx.x; i < n_ties; i += blockDim.x) {
                        if (d_agg[(uint32_t) d_tie_pages[i] - mid_begin] > mid) ++cnt;
                    }
                    #pragma unroll
                    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                        cnt += __shfl_down_sync(0xffffffffu, cnt, offset);
                    }
                    if (lane == 0u) s_wcnt[warp_id] = cnt;
                    __syncthreads();
                    if (threadIdx.x == 0u) {
                        uint32_t tot = 0u;
                        #pragma unroll
                        for (uint32_t w = 0u; w < k_warps_per_blk; ++w) tot += s_wcnt[w];
                        if (tot >= rem) s_lo = mid; else s_hi = mid;
                    }
                    __syncthreads();
                }

                const float hi_th = s_hi;
                const float lo_th = s_lo;
                for (uint32_t i = threadIdx.x; i < n_ties; i += blockDim.x) {
                    const int32_t p = d_tie_pages[i];
                    if (d_agg[(uint32_t) p - mid_begin] > hi_th) {
                        const uint32_t slot = atomicAdd(&s_picked, 1u);
                        if (slot < take) {
                            d_wanted_flags[p]    = 1u;
                            d_wanted_pages[slot] = p;
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u && s_picked > take) s_picked = take;
                __syncthreads();

                if (s_picked < take) {
                    for (uint32_t i = threadIdx.x; i < n_ties; i += blockDim.x) {
                        const int32_t p = d_tie_pages[i];
                        const float   v = d_agg[(uint32_t) p - mid_begin];
                        if (v >= lo_th && v <= hi_th && d_wanted_flags[p] == 0u) {
                            const uint32_t slot = atomicAdd(&s_picked, 1u);
                            if (slot < take) {
                                d_wanted_flags[p]    = 1u;
                                d_wanted_pages[slot] = p;
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u && s_picked > take) s_picked = take;
                    __syncthreads();
                }
            } else {
                // Degenerate all-equal tie bin: take first `rem` entries in parallel!
                const uint32_t base_slot = s_picked;
                for (uint32_t i = threadIdx.x; i < rem; i += blockDim.x) {
                    const int32_t p = d_tie_pages[i];
                    d_wanted_flags[p]             = 1u;
                    d_wanted_pages[base_slot + i] = p;
                }
                __syncthreads();
                if (threadIdx.x == 0u) s_picked = take;
                __syncthreads();
            }
        }

        // Safety net for NaN/degenerate cases.
        if (s_picked < take && threadIdx.x == 0u) {
            for (uint32_t mi = 0u; mi < n_mid && s_picked < take; ++mi) {
                const uint32_t p = mid_begin + mi;
                if (d_wanted_flags[p] == 0u) {
                    d_wanted_flags[p]          = 1u;
                    d_wanted_pages[s_picked++] = (int32_t) p;
                }
            }
        }
        __syncthreads();
    }

    flash_kv_sparse_finish_lru_block(
            arg, cold, step, eff_budget, mid_begin, mid_end, s_picked,
            d_wanted_flags, d_wanted_pages,
            d_slot_to_page, d_page_to_slot, d_slot_last_used,
            d_miss_src_page, d_miss_dst_slot, d_miss_n_rows,
            d_n_misses, d_cache_initialized, d_stats,
            page_tokens, n_pages, cond_handle);
}

static void launch_resolve_cache(
        const flash_kv_sparse_pass_arg * d_arg,
        flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream,
        bool use_cand = false,
        fkv_cond_handle_t cond_handle = 0ULL) {
    if (!use_cand && ds.d_agg != nullptr && ds.d_hist != nullptr &&
        ds.d_cut_info != nullptr && ds.d_tie_pages != nullptr &&
        ly.desc.n_pages > k_mb_page_threshold) {
        flash_kv_sparse_mb_agg_kernel<<<k_mb_blocks, k_block_threads, 0, stream>>>(
                d_arg, ds.d_scores, ds.d_head_max, ds.d_head_sum,
                ds.d_wanted_flags, ds.d_wanted_pages,
                ds.d_agg, ds.d_agg_minmax, ds.d_cut_info,
                ds.max_n_pages, ly.desc.n_pages, ly.desc.n_head_q);
        flash_kv_sparse_mb_hist_kernel<<<k_mb_blocks, k_block_threads, 0, stream>>>(
                d_arg, ly.d_page_to_slot, ds.d_agg, ds.d_agg_minmax, ds.d_hist, ds.d_cut_info);
        flash_kv_sparse_mb_find_cut_kernel<<<1, k_block_threads, 0, stream>>>(
                d_arg, ds.d_hist, ds.d_cut_info);
        flash_kv_sparse_mb_extract_kernel<<<k_mb_blocks, k_block_threads, 0, stream>>>(
                d_arg, ds.d_agg, ds.d_agg_minmax, ds.d_cut_info,
                ds.d_wanted_flags, ds.d_wanted_pages, ds.d_tie_pages);
        flash_kv_sparse_mb_lru_kernel<<<1, k_block_threads, 0, stream>>>(
                d_arg, ds.d_agg, ds.d_cut_info, ds.d_tie_pages,
                ds.d_wanted_flags, ds.d_wanted_pages,
                ly.d_slot_to_page, ly.d_page_to_slot, ly.d_slot_last_used,
                ly.d_miss_src_page, ly.d_miss_dst_slot, ly.d_miss_n_rows,
                ly.d_n_misses, ly.d_cache_initialized, ly.d_step_counter, ly.d_stats,
                ly.desc.page_tokens, ly.desc.n_pages, cond_handle);
    } else {
        const uint32_t cand_stride = std::min<uint32_t>(k_super_max_cand, ds.max_n_pages);
        const bool pre_agg = use_cand && (ds.d_agg != nullptr) && (ds.d_agg_minmax != nullptr);
        flash_kv_sparse_resolve_cache_kernel<<<1, k_block_threads, 0, stream>>>(
                d_arg,
                ds.d_scores,
                ds.d_head_max,
                ds.d_head_sum,
                pre_agg ? ds.d_agg        : nullptr,
                pre_agg ? ds.d_agg_minmax : nullptr,
                use_cand ? ds.d_cand_pages : nullptr,
                use_cand ? ds.d_n_cand     : nullptr,
                ds.d_wanted_flags,
                ds.d_wanted_pages,
                ly.d_slot_to_page,
                ly.d_page_to_slot,
                ly.d_slot_last_used,
                ly.d_miss_src_page,
                ly.d_miss_dst_slot,
                ly.d_miss_n_rows,
                ly.d_n_misses,
                ly.d_cache_initialized,
                ly.d_step_counter,
                ly.d_stats,
                ly.desc.page_tokens,
                ds.max_n_pages,
                cand_stride,
                ly.desc.n_pages,
                ly.desc.n_head_q,
                cond_handle);
    }
}

static void launch_score_and_resolve(
        const flash_kv_sparse_pass_arg * d_arg,
        const float * q_cur,
        flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream,
        fkv_cond_handle_t cond_handle = 0ULL) {
    if (ly.d_super_k_mid_q8 != nullptr && ds.d_cand_pages != nullptr && ds.d_n_cand != nullptr &&
        ds.d_agg != nullptr && ds.d_agg_minmax != nullptr) {
        // 2-Level Hierarchical Super-Page Pipeline (32-SM parallel agg, CUDA Graph safe, 0 host syncs):
        //   Stage 1A: Score coarse 16-page super-pages (exits immediately if n_mid <= threshold)
        //   Stage 1B: 32-SM parallel head aggregation -> L2-resident d_agg + d_agg_minmax
        //   Stage 1C: 1-block 2048-bin smem hist Top-K_super + warp-ballot fine expansion + resident union
        //   Stage 2A: Fine-score ONLY d_cand_pages (or all n_mid if *d_n_cand == 0)
        //   Stage 2B: 32-SM parallel head aggregation -> L2-resident d_agg + d_agg_minmax
        //   Stage 2C: 1-block register sticky + 2048-bin smem hist Top-K + tie-break + True-LRU
        const uint32_t cand_stride = std::min<uint32_t>(k_super_max_cand, ds.max_n_pages);
        const uint32_t super_thr   = flash_kv_super_threshold();
        launch_score_super_gqa(d_arg, q_cur, ly, ds, stream);
        flash_kv_sparse_mb_agg_fast_kernel<<<k_agg_fast_blocks, k_block_threads, 0, stream>>>(
                d_arg, ds.d_scores, ds.d_head_max, ds.d_head_sum, nullptr,
                ds.d_agg, ds.d_agg_minmax, ds.max_n_super, ds.max_n_super, super_thr, ly.desc.n_head_q);
        flash_kv_sparse_select_super_kernel<<<1, k_block_threads, 0, stream>>>(
                d_arg, ds.d_agg, ds.d_agg_minmax, ds.d_head_max, ds.d_head_sum,
                ly.d_page_valid, ly.d_slot_to_page, ly.d_cache_initialized,
                ds.d_wanted_flags, ds.d_cand_pages, ds.d_n_cand,
                ly.desc.n_head_q, super_thr);
        launch_score_pages_gqa(d_arg, q_cur, ly, ds, stream, /*use_cand=*/true);
        flash_kv_sparse_mb_agg_fast_kernel<<<k_agg_fast_blocks, k_block_threads, 0, stream>>>(
                d_arg, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.d_n_cand,
                ds.d_agg, ds.d_agg_minmax, ds.max_n_pages, cand_stride, 0u, ly.desc.n_head_q);
        launch_resolve_cache(d_arg, ly, ds, stream, /*use_cand=*/true, cond_handle);
    } else {
        launch_score_pages_gqa(d_arg, q_cur, ly, ds, stream, /*use_cand=*/false);
        launch_resolve_cache(d_arg, ly, ds, stream, /*use_cand=*/false, cond_handle);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Vectorized 128-bit direct gather of ONLY cache-miss pages.
// Works identically for UVA host->VRAM miss gather AND final-prefill VRAM->VRAM D2D seed!
// Fixed grid (k_gather_blocks x 256 threads) for constant CUDA Graph topology.
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_gather_misses_uva_kernel(
        const char * __restrict__ src_k,
        char * __restrict__ dst_k,
        size_t k_row_bytes,
        const char * __restrict__ src_v,
        char * __restrict__ dst_v,
        size_t v_row_bytes,
        const char * __restrict__ peer_k,
        const char * __restrict__ peer_v,
        uint32_t peer_n_pages,
        unsigned long long * __restrict__ d_stats,
        const int32_t * __restrict__ d_miss_src_page,
        const int32_t * __restrict__ d_miss_dst_slot,
        const int32_t * __restrict__ d_miss_n_rows,
        const int32_t * __restrict__ d_n_misses,
        uint32_t page_tokens) {
    const int32_t n = *d_n_misses;
    if (n <= 0) {
        return;
    }

    for (int32_t m = (int32_t) blockIdx.x; m < n; m += (int32_t) gridDim.x) {
        const uint32_t src_page = (uint32_t) d_miss_src_page[m];
        const size_t   src_row0 = (size_t) src_page * page_tokens;
        const size_t   dst_row0 = (size_t) d_miss_dst_slot[m] * page_tokens;
        const size_t   n_rows   = (size_t) d_miss_n_rows[m];
        if (n_rows == 0) {
            continue;
        }
        const bool use_peer_k = (peer_k != nullptr && src_page < peer_n_pages);
        const bool use_peer_v = (peer_v != nullptr && src_page < peer_n_pages);
        if ((use_peer_k || use_peer_v) && threadIdx.x == 0 && d_stats != nullptr) {
            atomicAdd(&d_stats[5], 1ULL);
            const uint64_t pb = (use_peer_k ? (uint64_t) n_rows * k_row_bytes : 0ULL) +
                                (use_peer_v ? (uint64_t) n_rows * v_row_bytes : 0ULL);
            atomicAdd(&d_stats[6], (unsigned long long) pb);
        }
        const char * eff_src_k = use_peer_k ? peer_k : src_k;
        const char * eff_src_v = use_peer_v ? peer_v : src_v;
        if (eff_src_k != nullptr && dst_k != nullptr && k_row_bytes > 0) {
            copy_bytes_block(
                    dst_k + dst_row0 * k_row_bytes,
                    eff_src_k + src_row0 * k_row_bytes,
                    n_rows * k_row_bytes);
        }
        if (eff_src_v != nullptr && dst_v != nullptr && v_row_bytes > 0) {
            copy_bytes_block(
                    dst_v + dst_row0 * v_row_bytes,
                    eff_src_v + src_row0 * v_row_bytes,
                    n_rows * v_row_bytes);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 6: Post-FA page-boundary rotation (D2D open_slot -> recent ring slot).
// Grid: 1 block, Block: 256 threads (CUDA Graph safe; exits immediately 15/16 steps).
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_post_fa_rotate_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        char * __restrict__ vram_k,
        size_t k_row_bytes,
        char * __restrict__ vram_v,
        size_t v_row_bytes,
        int32_t * __restrict__ d_slot_to_page,
        int32_t * __restrict__ d_page_to_slot,
        uint32_t * __restrict__ d_slot_last_used,
        const uint32_t * __restrict__ d_step_counter,
        uint32_t page_tokens,
        uint32_t n_pages) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    if (arg.open_slot_row + 1u != page_tokens || arg.recent_pages <= 1u || arg.total_pages == 0u ||
        arg.total_pages <= arg.top_k_pages) {
        return;
    }

    const uint32_t completed_page  = arg.total_pages - 1u;
    const uint32_t recent_ring_cap = arg.recent_pages - 1u;
    const uint32_t dst_slot        = arg.sink_pages + (completed_page % recent_ring_cap);
    const uint32_t src_slot        = arg.top_k_pages - 1u;

    const size_t src_row0 = (size_t) src_slot * page_tokens;
    const size_t dst_row0 = (size_t) dst_slot * page_tokens;

    if (vram_k != nullptr && k_row_bytes > 0) {
        copy_bytes_block(
                vram_k + dst_row0 * k_row_bytes,
                vram_k + src_row0 * k_row_bytes,
                (size_t) page_tokens * k_row_bytes);
    }
    if (vram_v != nullptr && v_row_bytes > 0) {
        copy_bytes_block(
                vram_v + dst_row0 * v_row_bytes,
                vram_v + src_row0 * v_row_bytes,
                (size_t) page_tokens * v_row_bytes);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t old_p = d_slot_to_page[dst_slot];
        if (old_p >= 0 && old_p < (int32_t) n_pages && d_page_to_slot[old_p] == (int32_t) dst_slot) {
            d_page_to_slot[old_p] = -1;
        }
        d_slot_to_page[dst_slot] = (int32_t) completed_page;
        if (completed_page < n_pages) {
            d_page_to_slot[completed_page] = (int32_t) dst_slot;
        }
        d_slot_last_used[dst_slot] = *d_step_counter;
    }
}

static flash_kv_sparse_gpu_layer * find_layer(ggml_cuda_flash_kv_sparse_cache * cache, int32_t layer_idx) {
    if (!cache || layer_idx < 0 || (size_t) layer_idx >= cache->layer_to_entry.size()) {
        return nullptr;
    }
    const int32_t idx = cache->layer_to_entry[(size_t) layer_idx];
    return idx >= 0 ? &cache->layers[(size_t) idx] : nullptr;
}

static void free_cache_resources(ggml_cuda_flash_kv_sparse_cache * cache) {
    if (!cache) return;
    int prev_dev = 0;
    (void) cudaGetDevice(&prev_dev);

    for (auto & ly : cache->layers) {
        if (ly.desc.device >= 0) {
            (void) cudaSetDevice(ly.desc.device);
        }
        if (ly.d_k_mid_q8)          cudaFree(ly.d_k_mid_q8);
        if (ly.d_k_span_q8)         cudaFree(ly.d_k_span_q8);
        if (ly.d_k_scales)          cudaFree(ly.d_k_scales);
        if (ly.d_super_k_mid_q8)    cudaFree(ly.d_super_k_mid_q8);
        if (ly.d_super_k_span_q8)   cudaFree(ly.d_super_k_span_q8);
        if (ly.d_super_k_scales)    cudaFree(ly.d_super_k_scales);
        if (ly.d_super_valid)       cudaFree(ly.d_super_valid);
        if (ly.d_open_k_min)        cudaFree(ly.d_open_k_min);
        if (ly.d_open_k_max)        cudaFree(ly.d_open_k_max);
        if (ly.d_open_page_id)      cudaFree(ly.d_open_page_id);
        if (ly.d_page_valid)        cudaFree(ly.d_page_valid);
        if (ly.d_slot_to_page)      cudaFree(ly.d_slot_to_page);
        if (ly.d_page_to_slot)      cudaFree(ly.d_page_to_slot);
        if (ly.d_slot_last_used)    cudaFree(ly.d_slot_last_used);
        if (ly.d_miss_src_page)     cudaFree(ly.d_miss_src_page);
        if (ly.d_miss_dst_slot)     cudaFree(ly.d_miss_dst_slot);
        if (ly.d_miss_n_rows)       cudaFree(ly.d_miss_n_rows);
        if (ly.d_n_misses)          cudaFree(ly.d_n_misses);
        if (ly.d_cache_initialized) cudaFree(ly.d_cache_initialized);
        if (ly.d_step_counter)      cudaFree(ly.d_step_counter);
        if (ly.d_stats)             cudaFree(ly.d_stats);
    }

    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        auto & ds = cache->devs[d];
        if (ds.device < 0) continue;
        (void) cudaSetDevice(ds.device);
        if (ds.d_scores)       cudaFree(ds.d_scores);
        if (ds.d_head_max)     cudaFree(ds.d_head_max);
        if (ds.d_head_sum)     cudaFree(ds.d_head_sum);
        if (ds.d_wanted_flags) cudaFree(ds.d_wanted_flags);
        if (ds.d_wanted_pages) cudaFree(ds.d_wanted_pages);
        if (ds.d_cand_pages)   cudaFree(ds.d_cand_pages);
        if (ds.d_n_cand)       cudaFree(ds.d_n_cand);
        if (ds.d_agg)          cudaFree(ds.d_agg);
        if (ds.d_agg_minmax)   cudaFree(ds.d_agg_minmax);
        if (ds.d_hist)         cudaFree(ds.d_hist);
        if (ds.d_cut_info)     cudaFree(ds.d_cut_info);
        if (ds.d_tie_pages)    cudaFree(ds.d_tie_pages);
        if (ds.d_pass_args)    cudaFree(ds.d_pass_args);
        if (ds.h_pass_args) {
            if (ds.h_pass_pinned) {
                cudaFreeHost(ds.h_pass_args);
            } else {
                delete[] ds.h_pass_args;
            }
        }
    }

    (void) cudaSetDevice(prev_dev);
    delete cache;
}

} // namespace

// -----------------------------------------------------------------------------
// Public C ABI
// -----------------------------------------------------------------------------

GGML_CALL struct ggml_cuda_flash_kv_sparse_cache * ggml_backend_cuda_flash_kv_sparse_create(
        const struct ggml_cuda_flash_kv_sparse_layer_desc * layers,
        int n_layers) {
    if (!layers || n_layers <= 0) {
        return nullptr;
    }

    int prev_dev = 0;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        return nullptr;
    }

    auto * cache = new ggml_cuda_flash_kv_sparse_cache();
    int32_t max_il = -1;
    for (int i = 0; i < n_layers; ++i) {
        max_il = std::max(max_il, layers[i].layer_idx);
    }
    if (max_il < 0) {
        delete cache;
        return nullptr;
    }
    cache->layer_to_entry.assign((size_t) max_il + 1u, -1);
    cache->layers.reserve((size_t) n_layers);

    bool ok = true;
    for (int i = 0; i < n_layers; ++i) {
        const auto & d = layers[i];
        if (d.layer_idx < 0 || d.device < 0 || d.device >= GGML_CUDA_MAX_DEVICES ||
            d.page_tokens == 0 || d.top_k_pages < 3u || d.n_pages == 0 ||
            d.n_head_q == 0 || d.n_head_kv == 0 || d.head_dim_k == 0 ||
            !d.host_k || !d.vram_k) {
            ok = false;
            break;
        }
        if (cudaSetDevice(d.device) != cudaSuccess) {
            ok = false;
            break;
        }

        void * dev_hk = nullptr;
        void * dev_hv = nullptr;
        if (cudaHostGetDevicePointer(&dev_hk, d.host_k, 0) != cudaSuccess || dev_hk == nullptr) {
            cudaGetLastError();
            ok = false;
            break;
        }
        if (d.host_v != nullptr) {
            if (cudaHostGetDevicePointer(&dev_hv, d.host_v, 0) != cudaSuccess || dev_hv == nullptr) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }

        flash_kv_sparse_gpu_layer ly;
        ly.desc       = d;
        ly.dev_host_k = dev_hk;
        ly.dev_host_v = dev_hv;
        ly.d_pad      = (d.head_dim_k + k_desc_blk - 1u) & ~(k_desc_blk - 1u);
        ly.n_blks     = ly.d_pad / k_desc_blk;

        const bool use_super = flash_kv_super_enabled() && (d.n_pages > flash_kv_super_threshold());
        ly.n_super = use_super ? ((d.n_pages + k_super_group - 1u) / k_super_group) : 0u;

        auto & ds = cache->devs[d.device];
        ds.device          = d.device;
        ly.local_idx       = (int32_t) ds.n_layers++;
        ds.max_n_hq        = std::max(ds.max_n_hq, d.n_head_q);
        ds.max_n_pages     = std::max(ds.max_n_pages, d.n_pages);
        ds.max_n_super     = std::max(ds.max_n_super, ly.n_super);
        ds.max_top_k_pages = std::max(ds.max_top_k_pages, d.top_k_pages);

        const size_t q_bytes     = (size_t) d.n_pages * d.n_head_kv * ly.d_pad * sizeof(int8_t);
        const size_t scale_bytes = (size_t) d.n_pages * d.n_head_kv * ly.n_blks * sizeof(half2);
        const size_t open_bytes  = (size_t) d.n_head_kv * d.head_dim_k * sizeof(float);
        const size_t sq_bytes    = (size_t) ly.n_super * d.n_head_kv * ly.d_pad * sizeof(int8_t);
        const size_t ss_bytes    = (size_t) ly.n_super * d.n_head_kv * ly.n_blks * sizeof(half2);

        auto alloc_zero = [&](auto ** ptr, size_t bytes) -> bool {
            const size_t ab = std::max<size_t>(bytes, 16u);
            if (cudaMalloc((void **) ptr, ab) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (cudaMemset(*ptr, 0, ab) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return true;
        };

        if (!alloc_zero(&ly.d_k_mid_q8, q_bytes) ||
            !alloc_zero(&ly.d_k_span_q8, q_bytes) ||
            !alloc_zero(&ly.d_k_scales, scale_bytes) ||
            (use_super && (!alloc_zero(&ly.d_super_k_mid_q8, sq_bytes) ||
                           !alloc_zero(&ly.d_super_k_span_q8, sq_bytes) ||
                           !alloc_zero(&ly.d_super_k_scales, ss_bytes) ||
                           !alloc_zero(&ly.d_super_valid, ly.n_super * sizeof(uint8_t)))) ||
            !alloc_zero(&ly.d_open_k_min, open_bytes) ||
            !alloc_zero(&ly.d_open_k_max, open_bytes) ||
            !alloc_zero(&ly.d_open_page_id, sizeof(int32_t)) ||
            !alloc_zero(&ly.d_page_valid, d.n_pages * sizeof(uint8_t)) ||
            !alloc_zero(&ly.d_slot_to_page, d.top_k_pages * sizeof(int32_t)) ||
            !alloc_zero(&ly.d_page_to_slot, d.n_pages * sizeof(int32_t)) ||
            !alloc_zero(&ly.d_slot_last_used, d.top_k_pages * sizeof(uint32_t)) ||
            !alloc_zero(&ly.d_miss_src_page, d.top_k_pages * sizeof(int32_t)) ||
            !alloc_zero(&ly.d_miss_dst_slot, d.top_k_pages * sizeof(int32_t)) ||
            !alloc_zero(&ly.d_miss_n_rows, d.top_k_pages * sizeof(int32_t)) ||
            !alloc_zero(&ly.d_n_misses, sizeof(int32_t)) ||
            !alloc_zero(&ly.d_cache_initialized, sizeof(int32_t)) ||
            !alloc_zero(&ly.d_step_counter, sizeof(uint32_t)) ||
            !alloc_zero(&ly.d_stats, 7u * sizeof(unsigned long long))) {
            cache->layers.push_back(ly);
            ok = false;
            break;
        }
        (void) cudaMemset(ly.d_open_page_id, 0xff, sizeof(int32_t));
        (void) cudaMemset(ly.d_slot_to_page, 0xff, d.top_k_pages * sizeof(int32_t));
        (void) cudaMemset(ly.d_page_to_slot, 0xff, d.n_pages * sizeof(int32_t));

        cache->descriptor_vram_bytes += 2u * q_bytes + scale_bytes + 2u * open_bytes + d.n_pages;
        if (use_super) {
            cache->descriptor_vram_bytes += 2u * sq_bytes + ss_bytes + ly.n_super;
        }
        cache->cache_vram_bytes      += (uint64_t) d.top_k_pages * d.page_tokens * (d.k_row_bytes + d.v_row_bytes);

        cache->layer_to_entry[(size_t) d.layer_idx] = (int32_t) cache->layers.size();
        cache->layers.push_back(ly);
    }

    if (ok) {
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
            auto & ds = cache->devs[dev];
            if (ds.device < 0 || ds.n_layers == 0) continue;
            if (cudaSetDevice(ds.device) != cudaSuccess) {
                ok = false;
                break;
            }
            auto alloc_buf = [&](auto ** ptr, size_t bytes) -> bool {
                const size_t ab = std::max<size_t>(bytes, 16u);
                if (cudaMalloc((void **) ptr, ab) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                if (cudaMemset(*ptr, 0, ab) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                return true;
            };
            if (!alloc_buf(&ds.d_scores, std::max<size_t>(2u, ds.max_n_hq) * (size_t) ds.max_n_pages * sizeof(half)) ||
                !alloc_buf(&ds.d_head_max, (size_t) ds.max_n_hq * sizeof(float)) ||
                !alloc_buf(&ds.d_head_sum, (size_t) ds.max_n_hq * sizeof(float)) ||
                !alloc_buf(&ds.d_wanted_flags, (size_t) ds.max_n_pages * sizeof(uint8_t)) ||
                !alloc_buf(&ds.d_wanted_pages, (size_t) ds.max_top_k_pages * sizeof(int32_t)) ||
                !alloc_buf(&ds.d_pass_args, (size_t) ds.n_layers * sizeof(flash_kv_sparse_pass_arg))) {
                ok = false;
                break;
            }
            bool has_medium_non_super = false;
            for (const auto & ly_chk : cache->layers) {
                if (ly_chk.desc.device == ds.device &&
                    ly_chk.desc.n_pages > k_mb_page_threshold &&
                    ly_chk.n_super == 0u) {
                    has_medium_non_super = true;
                    break;
                }
            }
            const bool need_full_agg = has_medium_non_super || (ds.max_n_super > 8192u);
            if (ds.max_n_super > 0u) {
                const size_t fast_agg_elems = need_full_agg
                    ? (size_t) ds.max_n_pages
                    : std::max<size_t>(
                        std::max<size_t>(k_super_max_cand, ds.max_n_super),
                        flash_kv_super_threshold());
                if (!alloc_buf(&ds.d_cand_pages, (size_t) k_super_max_cand * sizeof(int32_t)) ||
                    !alloc_buf(&ds.d_n_cand, sizeof(uint32_t)) ||
                    !alloc_buf(&ds.d_agg, fast_agg_elems * sizeof(float)) ||
                    !alloc_buf(&ds.d_agg_minmax, 2u * sizeof(int32_t))) {
                    ok = false;
                    break;
                }
            }
            if (has_medium_non_super) {
                if ((ds.d_agg == nullptr && !alloc_buf(&ds.d_agg, (size_t) ds.max_n_pages * sizeof(float))) ||
                    (ds.d_agg_minmax == nullptr && !alloc_buf(&ds.d_agg_minmax, 2u * sizeof(int32_t))) ||
                    !alloc_buf(&ds.d_hist, k_hist_bins * sizeof(uint32_t)) ||
                    !alloc_buf(&ds.d_cut_info, 5u * sizeof(uint32_t)) ||
                    !alloc_buf(&ds.d_tie_pages, (size_t) ds.max_n_pages * sizeof(int32_t))) {
                    ok = false;
                    break;
                }
            }
            const size_t h_bytes = (size_t) ds.n_layers * sizeof(flash_kv_sparse_pass_arg);
            if (cudaHostAlloc((void **) &ds.h_pass_args, h_bytes, cudaHostAllocDefault) == cudaSuccess) {
                ds.h_pass_pinned = true;
            } else {
                cudaGetLastError();
                ds.h_pass_args   = new flash_kv_sparse_pass_arg[ds.n_layers];
                ds.h_pass_pinned = false;
            }
            std::memset(ds.h_pass_args, 0, h_bytes);
        }
    }

    (void) cudaSetDevice(prev_dev);
    if (!ok) {
        free_cache_resources(cache);
        return nullptr;
    }
    return cache;
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_destroy(struct ggml_cuda_flash_kv_sparse_cache * cache) {
    free_cache_resources(cache);
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_clear(struct ggml_cuda_flash_kv_sparse_cache * cache) {
    if (!cache) return;
    int prev_dev = 0;
    (void) cudaGetDevice(&prev_dev);
    for (auto & ly : cache->layers) {
        (void) cudaSetDevice(ly.desc.device);
        CUDA_CHECK(cudaMemset(ly.d_page_valid, 0, ly.desc.n_pages * sizeof(uint8_t)));
        if (ly.d_super_valid != nullptr && ly.n_super > 0u) {
            CUDA_CHECK(cudaMemset(ly.d_super_valid, 0, ly.n_super * sizeof(uint8_t)));
        }
        CUDA_CHECK(cudaMemset(ly.d_cache_initialized, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ly.d_open_page_id, 0xff, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ly.d_slot_to_page, 0xff, ly.desc.top_k_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ly.d_page_to_slot, 0xff, ly.desc.n_pages * sizeof(int32_t)));
        ly.host_force_cold           = true;
        ly.host_invalidate_from_page = 0xffffffffu;
    }
    (void) cudaSetDevice(prev_dev);
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_invalidate_vram(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx) {
    if (!cache) return;
    if (layer_idx <= -2) {
        // Encoded surgical tail invalidation from row_begin = -(layer_idx + 2).
        const uint32_t row_begin = (uint32_t) (-(int64_t) layer_idx - 2);
        for (auto & ly : cache->layers) {
            const uint32_t p_begin = ly.desc.page_tokens > 0u ? (row_begin / ly.desc.page_tokens) : 0u;
            if (p_begin < ly.host_invalidate_from_page) {
                ly.host_invalidate_from_page = p_begin;
            }
        }
    } else if (layer_idx < 0) {
        for (auto & ly : cache->layers) {
            ly.host_force_cold           = true;
            ly.host_invalidate_from_page = 0xffffffffu;
        }
    } else if (auto * ly = find_layer(cache, layer_idx)) {
        ly->host_force_cold           = true;
        ly->host_invalidate_from_page = 0xffffffffu;
    }
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_upload_descriptors(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx,
        const void * k_min_f16,
        const void * k_max_f16,
        const uint8_t * page_valid,
        uint32_t n_pages) {
    auto * ly = find_layer(cache, layer_idx);
    if (!ly || !k_min_f16 || !k_max_f16 || !page_valid) return;
    const uint32_t cnt = std::min(n_pages, ly->desc.n_pages);
    if (cnt == 0u) return;

    int prev_dev = 0;
    (void) cudaGetDevice(&prev_dev);
    (void) cudaSetDevice(ly->desc.device);

    const uint32_t chunk_cap  = std::min<uint32_t>(cnt, 4096u);
    const size_t   page_elems = (size_t) ly->desc.n_head_kv * ly->desc.head_dim_k;
    const size_t   chunk_bytes = (size_t) chunk_cap * page_elems * sizeof(half);

    half * d_tmp_min = nullptr;
    half * d_tmp_max = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &d_tmp_min, chunk_bytes));
    CUDA_CHECK(cudaMalloc((void **) &d_tmp_max, chunk_bytes));

    const half * h_min = static_cast<const half *>(k_min_f16);
    const half * h_max = static_cast<const half *>(k_max_f16);
    const size_t smem  = 2u * (size_t) ly->d_pad * sizeof(float);

    for (uint32_t off = 0u; off < cnt; off += chunk_cap) {
        const uint32_t cur = std::min(chunk_cap, cnt - off);
        const size_t   cb  = (size_t) cur * page_elems * sizeof(half);
        CUDA_CHECK(cudaMemcpy(d_tmp_min, h_min + (size_t) off * page_elems, cb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tmp_max, h_max + (size_t) off * page_elems, cb, cudaMemcpyHostToDevice));
        const dim3 grid(cur, ly->desc.n_head_kv, 1u);
        flash_kv_sparse_quantize_f16_desc_kernel<<<grid, k_block_threads, smem>>>(
                d_tmp_min, d_tmp_max,
                ly->d_k_mid_q8, ly->d_k_span_q8, ly->d_k_scales,
                off, cur, ly->desc.n_head_kv, ly->desc.head_dim_k, ly->d_pad, ly->n_blks,
                ly->desc.mgf_mode);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_tmp_min));
    CUDA_CHECK(cudaFree(d_tmp_max));

    CUDA_CHECK(cudaMemcpy(ly->d_page_valid, page_valid, cnt * sizeof(uint8_t), cudaMemcpyHostToDevice));
    if (ly->d_super_k_mid_q8 != nullptr && ly->n_super > 0u) {
        const uint32_t sp_cnt = std::min<uint32_t>(ly->n_super, (cnt + k_super_group - 1u) / k_super_group);
        if (sp_cnt > 0u) {
            const dim3 sgrid(sp_cnt, ly->desc.n_head_kv, 1u);
            flash_kv_sparse_build_super_desc_kernel<<<sgrid, k_block_threads, smem>>>(
                    ly->d_k_mid_q8, ly->d_k_span_q8, ly->d_k_scales, ly->d_page_valid,
                    ly->d_super_k_mid_q8, ly->d_super_k_span_q8, ly->d_super_k_scales, ly->d_super_valid,
                    0u, ly->n_super, ly->desc.n_pages, ly->desc.n_head_kv,
                    ly->desc.head_dim_k, ly->d_pad, ly->n_blks, ly->desc.mgf_mode);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    CUDA_CHECK(cudaMemset(ly->d_open_page_id, 0xff, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(ly->d_cache_initialized, 0, sizeof(int32_t)));
    if (ly->peer_n_pages > 0u && ly->peer_k != nullptr && cnt > 0u) {
        const uint32_t p_pages = std::min<uint32_t>(cnt, ly->peer_n_pages);
        const size_t   p_rows  = (size_t) p_pages * ly->desc.page_tokens;
        if (ly->desc.host_k != nullptr && ly->desc.k_row_bytes > 0u) {
            (void) cudaSetDevice(ly->peer_device);
            CUDA_CHECK(cudaMemcpy(ly->peer_k, ly->desc.host_k, p_rows * ly->desc.k_row_bytes, cudaMemcpyHostToDevice));
            if (ly->peer_v != nullptr && ly->desc.host_v != nullptr && ly->desc.v_row_bytes > 0u) {
                CUDA_CHECK(cudaMemcpy(ly->peer_v, ly->desc.host_v, p_rows * ly->desc.v_row_bytes, cudaMemcpyHostToDevice));
            }
            (void) cudaSetDevice(ly->desc.device);
        }
    }
    ly->host_force_cold           = true;
    ly->host_invalidate_from_page = 0xffffffffu;
    (void) cudaSetDevice(prev_dev);
}

GGML_CALL bool ggml_backend_cuda_flash_kv_sparse_set_peer_pool(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx,
        int32_t peer_device,
        void * peer_vram_k,
        void * peer_vram_v,
        uint32_t peer_n_pages) {
    auto * ly = find_layer(cache, layer_idx);
    if (!ly) return false;
    if (peer_n_pages == 0u || peer_vram_k == nullptr) {
        ly->peer_device  = -1;
        ly->peer_n_pages = 0u;
        ly->peer_k       = nullptr;
        ly->peer_v       = nullptr;
        return true;
    }
    if (peer_device != ly->desc.device) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, ly->desc.device, peer_device) != cudaSuccess || can == 0) {
            (void) cudaGetLastError();
            return false;
        }
        int prev_dev = -1;
        (void) cudaGetDevice(&prev_dev);
        (void) cudaSetDevice(ly->desc.device);
        cudaError_t err = cudaDeviceEnablePeerAccess(peer_device, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            err = cudaSuccess;
        } else if (err != cudaSuccess) {
            (void) cudaGetLastError();
        }
        if (prev_dev >= 0 && prev_dev != ly->desc.device) {
            (void) cudaSetDevice(prev_dev);
        }
        if (err != cudaSuccess) {
            return false;
        }
    }
    ly->peer_device  = peer_device;
    ly->peer_n_pages = std::min<uint32_t>(peer_n_pages, ly->desc.n_pages);
    ly->peer_k       = peer_vram_k;
    ly->peer_v       = peer_vram_v;
    return true;
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_get_stats(
        const struct ggml_cuda_flash_kv_sparse_cache * cache,
        struct ggml_cuda_flash_kv_sparse_stats * out_stats) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!cache) return;
    out_stats->descriptor_vram_bytes = cache->descriptor_vram_bytes;
    out_stats->cache_vram_bytes      = cache->cache_vram_bytes;

    int prev_dev = 0;
    (void) cudaGetDevice(&prev_dev);
    for (const auto & ly : cache->layers) {
        (void) cudaSetDevice(ly.desc.device);
        unsigned long long s[7] = {};
        if (cudaMemcpy(s, ly.d_stats, sizeof(s), cudaMemcpyDeviceToHost) == cudaSuccess) {
            out_stats->steps          += s[0];
            out_stats->pages_possible += s[1];
            out_stats->pages_selected += s[2];
            out_stats->cache_hits     += s[3];
            out_stats->cache_misses   += s[4];
            out_stats->p2p_hits       += s[5];
            out_stats->p2p_bytes      += s[6];
        }
        if (ly.peer_n_pages > 0u && ly.peer_k != nullptr) {
            out_stats->p2p_vram_bytes += (uint64_t) ly.peer_n_pages * ly.desc.page_tokens *
                (ly.desc.k_row_bytes + (ly.peer_v != nullptr ? ly.desc.v_row_bytes : 0u));
        }
    }
    (void) cudaSetDevice(prev_dev);
}

// -----------------------------------------------------------------------------
// Internal CUDA backend hooks invoked by ggml-cuda.cu
// -----------------------------------------------------------------------------

void ggml_cuda_flash_kv_sparse_upload_pass_args(
        int device,
        const ggml_flash_kv_layer_step * steps,
        size_t n_steps,
        cudaStream_t stream) {
    if (!steps || n_steps == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_flash_kv_sparse_cache * cache = nullptr;
    for (size_t i = 0; i < n_steps; ++i) {
        if (steps[i].gpu_sparse_cache != nullptr && steps[i].gpu_sparse_decode_active == 1u) {
            cache = steps[i].gpu_sparse_cache;
            break;
        }
    }
    if (!cache) return;

    auto & ds = cache->devs[device];
    if (ds.device != device || ds.n_layers == 0 || !ds.d_pass_args || !ds.h_pass_args) return;

    static const float sticky_frac = []() {
        const char * env = std::getenv("ESE_FLASH_KV_SPARSE_STICKY");
        if (env && env[0] != '\0') {
            return std::max(0.0f, (float) std::atof(env));
        }
        return 0.25f;
    }();
    static const float peak_frac = []() {
        const char * env = std::getenv("ESE_FLASH_KV_SPARSE_PEAK_PROTECT");
        if (env && env[0] != '\0') {
            return std::min(0.5f, std::max(0.0f, (float) std::atof(env)));
        }
        return 0.03f;
    }();

    bool any_updated = false;
    for (size_t i = 0; i < n_steps; ++i) {
        const auto & st = steps[i];
        if (st.gpu_sparse_cache != cache || st.gpu_sparse_decode_active != 1u) continue;
        auto * ly = find_layer(cache, st.gpu_sparse_layer_idx);
        if (!ly || ly->desc.device != device || ly->local_idx < 0) continue;

        const uint32_t sel_k = st.gpu_sparse_select_k_pages > 0u
            ? std::min(st.gpu_sparse_select_k_pages, st.gpu_sparse_top_k_pages)
            : (ly->desc.select_k_pages > 0u ? std::min(ly->desc.select_k_pages, st.gpu_sparse_top_k_pages) : st.gpu_sparse_top_k_pages);

        flash_kv_sparse_pass_arg arg = {};
        arg.write_row      = st.gpu_sparse_write_row;
        arg.total_pages    = st.gpu_sparse_total_pages;
        arg.sink_pages     = st.gpu_sparse_sink_pages;
        arg.recent_pages   = st.gpu_sparse_recent_pages;
        arg.top_k_pages    = st.gpu_sparse_top_k_pages;
        arg.select_k_pages = sel_k;
        arg.open_slot_row  = st.gpu_sparse_write_row % ly->desc.page_tokens;
        arg.compact_store  = st.gpu_sparse_compact_store;
        arg.force_cold           = ly->host_force_cold ? 1u : 0u;
        arg.invalidate_from_page = ly->host_force_cold ? 0xffffffffu : ly->host_invalidate_from_page;
        arg.is_seed              = 0u;
        arg.n_commit_rows        = st.gpu_sparse_n_tokens > 0u ? st.gpu_sparse_n_tokens : 1u;
        arg.sticky_frac          = sticky_frac;
        arg.peak_frac            = peak_frac;
        ly->host_force_cold           = false;
        ly->host_invalidate_from_page = 0xffffffffu;

        ds.h_pass_args[(size_t) ly->local_idx] = arg;
        any_updated = true;
    }

    if (any_updated) {
        CUDA_CHECK(cudaMemcpyAsync(
                ds.d_pass_args,
                ds.h_pass_args,
                (size_t) ds.n_layers * sizeof(flash_kv_sparse_pass_arg),
                cudaMemcpyHostToDevice,
                stream));
    }
}

void ggml_cuda_flash_kv_sparse_update_desc_prefill(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream) {
    auto * ly = find_layer(step.gpu_sparse_cache, step.gpu_sparse_layer_idx);
    if (!ly || step.gpu_sparse_n_tokens == 0u) return;

    const ggml_tensor * k_src = (step.k_cpy_node != nullptr) ? step.k_cpy_node->src[0] : nullptr;
    const float * k_cur_f32 = (k_src != nullptr && k_src->type == GGML_TYPE_F32 && ggml_is_contiguous(k_src))
        ? static_cast<const float *>(k_src->data) : nullptr;
    const bool stage_is_f16 = (step.k_cpy_node != nullptr && step.k_cpy_node->src[1] != nullptr &&
                               step.k_cpy_node->src[1]->type == GGML_TYPE_F16);
    const half * stage_k_f16 = (k_cur_f32 == nullptr && stage_is_f16)
        ? static_cast<const half *>(step.stage_k) : nullptr;
    if (k_cur_f32 == nullptr && stage_k_f16 == nullptr) {
        return;
    }

    const uint32_t ptoks      = ly->desc.page_tokens;
    const uint32_t row_start  = step.gpu_sparse_write_row;
    const uint32_t n_tokens   = step.gpu_sparse_n_tokens;
    const uint32_t first_page = row_start / ptoks;
    const uint32_t last_page  = std::min(ly->desc.n_pages - 1u, (row_start + n_tokens - 1u) / ptoks);
    if (first_page > last_page) return;

    const dim3 grid(last_page - first_page + 1u, ly->desc.n_head_kv, 1u);
    const size_t smem = 2u * (size_t) ly->d_pad * sizeof(float);
    flash_kv_sparse_update_desc_prefill_kernel<<<grid, k_block_threads, smem, stream>>>(
            k_cur_f32,
            stage_k_f16,
            ly->d_k_mid_q8,
            ly->d_k_span_q8,
            ly->d_k_scales,
            ly->d_super_k_mid_q8,
            ly->d_super_k_span_q8,
            ly->d_super_k_scales,
            ly->d_super_valid,
            ly->n_super,
            ly->d_open_k_min,
            ly->d_open_k_max,
            ly->d_open_page_id,
            ly->d_page_valid,
            ly->d_cache_initialized,
            row_start,
            n_tokens,
            ptoks,
            first_page,
            ly->desc.n_pages,
            ly->desc.n_head_kv,
            ly->desc.head_dim_k,
            ly->desc.head_dim_k_alloc,
            ly->d_pad,
            ly->n_blks,
            ly->desc.mgf_mode);
    if (ly->d_super_k_mid_q8 != nullptr && ly->n_super > 0u) {
        const uint32_t first_sp = first_page / k_super_group;
        const uint32_t last_sp  = std::min<uint32_t>(ly->n_super - 1u, last_page / k_super_group);
        if (first_sp <= last_sp) {
            const dim3 sgrid(last_sp - first_sp + 1u, ly->desc.n_head_kv, 1u);
            flash_kv_sparse_build_super_desc_kernel<<<sgrid, k_block_threads, smem, stream>>>(
                    ly->d_k_mid_q8, ly->d_k_span_q8, ly->d_k_scales, ly->d_page_valid,
                    ly->d_super_k_mid_q8, ly->d_super_k_span_q8, ly->d_super_k_scales, ly->d_super_valid,
                    first_sp, ly->n_super, ly->desc.n_pages, ly->desc.n_head_kv,
                    ly->desc.head_dim_k, ly->d_pad, ly->n_blks, ly->desc.mgf_mode);
        }
    }
    if (ly->peer_n_pages > 0u && ly->peer_k != nullptr) {
        const uint32_t peer_max_rows = ly->peer_n_pages * ptoks;
        if (row_start < peer_max_rows) {
            const uint32_t copy_rows = std::min<uint32_t>(n_tokens, peer_max_rows - row_start);
            if (copy_rows > 0u && step.stage_k != nullptr && ly->desc.k_row_bytes > 0u) {
                char * pk_dst = static_cast<char *>(ly->peer_k) + (size_t) row_start * ly->desc.k_row_bytes;
                const char * sk_src = static_cast<const char *>(step.stage_k) + (size_t) row_start * ly->desc.k_row_bytes;
                const size_t kb = (size_t) copy_rows * ly->desc.k_row_bytes;
                if (ly->peer_device == ly->desc.device) {
                    CUDA_CHECK(cudaMemcpyAsync(pk_dst, sk_src, kb, cudaMemcpyDeviceToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(pk_dst, ly->peer_device, sk_src, ly->desc.device, kb, stream));
                }
            }
            if (copy_rows > 0u && ly->peer_v != nullptr && step.stage_v != nullptr && ly->desc.v_row_bytes > 0u) {
                char * pv_dst = static_cast<char *>(ly->peer_v) + (size_t) row_start * ly->desc.v_row_bytes;
                const char * sv_src = static_cast<const char *>(step.stage_v) + (size_t) row_start * ly->desc.v_row_bytes;
                const size_t vb = (size_t) copy_rows * ly->desc.v_row_bytes;
                if (ly->peer_device == ly->desc.device) {
                    CUDA_CHECK(cudaMemcpyAsync(pv_dst, sv_src, vb, cudaMemcpyDeviceToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(pv_dst, ly->peer_device, sv_src, ly->desc.device, vb, stream));
                }
            }
        }
    }
    ly->host_force_cold           = true;
    ly->host_invalidate_from_page = 0xffffffffu;
}

void ggml_cuda_flash_kv_sparse_prefill_seed(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream) {
    auto * cache = step.gpu_sparse_cache;
    auto * ly = find_layer(cache, step.gpu_sparse_layer_idx);
    if (!ly || step.sparse_q_node == nullptr || step.stage_k == nullptr || step.gpu_sparse_n_tokens == 0u) {
        return;
    }

    auto & ds = cache->devs[ly->desc.device];
    if (!ds.d_pass_args || !ds.h_pass_args || ly->local_idx < 0) return;

    const uint32_t end_row = step.gpu_sparse_write_row + step.gpu_sparse_n_tokens;
    const uint32_t ptoks   = ly->desc.page_tokens;
    const uint32_t sel_k   = step.gpu_sparse_select_k_pages > 0u
        ? std::min(step.gpu_sparse_select_k_pages, step.gpu_sparse_top_k_pages)
        : step.gpu_sparse_top_k_pages;

    flash_kv_sparse_pass_arg arg = {};
    arg.write_row      = end_row;
    arg.total_pages    = step.gpu_sparse_total_pages;
    arg.sink_pages     = step.gpu_sparse_sink_pages;
    arg.recent_pages   = step.gpu_sparse_recent_pages;
    arg.top_k_pages    = step.gpu_sparse_top_k_pages;
    arg.select_k_pages = sel_k;
    arg.open_slot_row  = end_row % ptoks;
    arg.compact_store  = (arg.total_pages <= arg.top_k_pages)
        ? end_row
        : ((arg.top_k_pages - 1u) * ptoks + arg.open_slot_row);
    arg.force_cold           = 1u;
    arg.invalidate_from_page = 0xffffffffu;
    arg.is_seed              = 1u;
    arg.sticky_frac    = 0.0f;
    arg.peak_frac      = 0.0f;

    ds.h_pass_args[(size_t) ly->local_idx] = arg;
    flash_kv_sparse_pass_arg * d_arg = ds.d_pass_args + ly->local_idx;
    CUDA_CHECK(cudaMemcpyAsync(
            d_arg,
            ds.h_pass_args + ly->local_idx,
            sizeof(flash_kv_sparse_pass_arg),
            cudaMemcpyHostToDevice,
            stream));

    const size_t q_tok_elems = (size_t) ly->desc.n_head_q * ly->desc.head_dim_k;
    const float * q_last = static_cast<const float *>(step.sparse_q_node->data) +
                           (size_t) (step.gpu_sparse_n_tokens - 1u) * q_tok_elems;

    flash_kv_sparse_reset_head_max_kernel<<<1, k_block_threads, 0, stream>>>(
            ds.d_head_max, ds.d_head_sum, ds.d_agg_minmax, ds.d_hist, ds.d_cut_info, ly->desc.n_head_q);
    launch_score_and_resolve(d_arg, q_last, *ly, ds, stream);

    flash_kv_sparse_gather_misses_uva_kernel<<<k_gather_blocks, k_block_threads, 0, stream>>>(
            static_cast<const char *>(step.stage_k),
            static_cast<char *>(ly->desc.vram_k),
            ly->desc.k_row_bytes,
            static_cast<const char *>(step.stage_v),
            static_cast<char *>(ly->desc.vram_v),
            ly->desc.v_row_bytes,
            nullptr,
            nullptr,
            0u,
            nullptr,
            ly->d_miss_src_page,
            ly->d_miss_dst_slot,
            ly->d_miss_n_rows,
            ly->d_n_misses,
            ly->desc.page_tokens);

    ly->host_force_cold           = false;
    ly->host_invalidate_from_page = 0xffffffffu;
}

void ggml_cuda_flash_kv_sparse_decode_prepare(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream) {
    auto * cache = step.gpu_sparse_cache;
    auto * ly = find_layer(cache, step.gpu_sparse_layer_idx);
    if (!ly || step.sparse_q_node == nullptr) return;

    auto & ds = cache->devs[ly->desc.device];
    const flash_kv_sparse_pass_arg * d_arg = ds.d_pass_args + ly->local_idx;

    const ggml_tensor * k_src = (step.k_cpy_node != nullptr) ? step.k_cpy_node->src[0] : nullptr;
    const float * k_cur_f32 = (k_src != nullptr && k_src->type == GGML_TYPE_F32 && ggml_is_contiguous(k_src))
        ? static_cast<const float *>(k_src->data) : nullptr;
    const bool k_is_f16 = (step.k_cpy_node != nullptr && step.k_cpy_node->src[1] != nullptr &&
                           step.k_cpy_node->src[1]->type == GGML_TYPE_F16);

    const size_t smem_commit = 2u * (size_t) ly->d_pad * sizeof(float);
    flash_kv_sparse_decode_commit_row_kernel<<<1, k_block_threads, smem_commit, stream>>>(
            d_arg,
            static_cast<const char *>(ly->desc.vram_k),
            static_cast<char *>(ly->dev_host_k),
            ly->desc.k_row_bytes,
            static_cast<const char *>(ly->desc.vram_v),
            static_cast<char *>(ly->dev_host_v),
            ly->desc.v_row_bytes,
            static_cast<char *>(ly->peer_k),
            static_cast<char *>(ly->peer_v),
            ly->peer_n_pages * ly->desc.page_tokens,
            k_cur_f32,
            k_is_f16,
            ly->d_k_mid_q8,
            ly->d_k_span_q8,
            ly->d_k_scales,
            ly->d_super_k_mid_q8,
            ly->d_super_k_span_q8,
            ly->d_super_k_scales,
            ly->d_super_valid,
            ly->n_super,
            ly->d_open_k_min,
            ly->d_open_k_max,
            ly->d_open_page_id,
            ly->d_page_valid,
            ly->d_cache_initialized,
            ly->d_slot_to_page,
            ds.d_head_max,
            ds.d_head_sum,
            ds.d_agg_minmax,
            ds.d_hist,
            ds.d_cut_info,
            ly->desc.n_head_q,
            ly->desc.page_tokens,
            ly->desc.n_pages,
            ly->desc.n_head_kv,
            ly->desc.head_dim_k,
            ly->desc.head_dim_k_alloc,
            ly->d_pad,
            ly->n_blks,
            ly->desc.mgf_mode);

    const fkv_cond_capture cond_cap = fkv_try_create_stream_cond_handle(stream);
    launch_score_and_resolve(
            d_arg, static_cast<const float *>(step.sparse_q_node->data), *ly, ds, stream, cond_cap.handle);

    const char * src_k      = static_cast<const char *>(ly->dev_host_k);
    char *       dst_k      = static_cast<char *>(ly->desc.vram_k);
    size_t       k_rb       = ly->desc.k_row_bytes;
    const char * src_v      = static_cast<const char *>(ly->dev_host_v);
    char *       dst_v      = static_cast<char *>(ly->desc.vram_v);
    size_t       v_rb       = ly->desc.v_row_bytes;
    const char * peer_k     = static_cast<const char *>(ly->peer_k);
    const char * peer_v     = static_cast<const char *>(ly->peer_v);
    uint32_t     peer_np    = ly->peer_n_pages;
    unsigned long long * p_stats = ly->d_stats;
    const int32_t * p_src   = ly->d_miss_src_page;
    const int32_t * p_dst   = ly->d_miss_dst_slot;
    const int32_t * p_rows  = ly->d_miss_n_rows;
    const int32_t * p_nmiss = ly->d_n_misses;
    uint32_t        ptok    = ly->desc.page_tokens;

    if (cond_cap.handle != 0ULL && cond_cap.graph != nullptr) {
        void * kargs[] = {
            (void *) &src_k,
            (void *) &dst_k,
            (void *) &k_rb,
            (void *) &src_v,
            (void *) &dst_v,
            (void *) &v_rb,
            (void *) &peer_k,
            (void *) &peer_v,
            (void *) &peer_np,
            (void *) &p_stats,
            (void *) &p_src,
            (void *) &p_dst,
            (void *) &p_rows,
            (void *) &p_nmiss,
            (void *) &ptok,
        };
        if (fkv_try_add_conditional_kernel_node(
                stream, cond_cap,
                dim3(k_gather_blocks), dim3(k_block_threads), 0,
                reinterpret_cast<void *>(&flash_kv_sparse_gather_misses_uva_kernel),
                kargs)) {
            return;
        }
    }

    flash_kv_sparse_gather_misses_uva_kernel<<<k_gather_blocks, k_block_threads, 0, stream>>>(
            src_k,
            dst_k,
            k_rb,
            src_v,
            dst_v,
            v_rb,
            peer_k,
            peer_v,
            peer_np,
            p_stats,
            p_src,
            p_dst,
            p_rows,
            p_nmiss,
            ptok);
}

void ggml_cuda_flash_kv_sparse_decode_post_fa(
        const ggml_flash_kv_layer_step & step,
        cudaStream_t stream) {
    auto * cache = step.gpu_sparse_cache;
    auto * ly = find_layer(cache, step.gpu_sparse_layer_idx);
    if (!ly) return;

    auto & ds = cache->devs[ly->desc.device];
    const flash_kv_sparse_pass_arg * d_arg = ds.d_pass_args + ly->local_idx;

    flash_kv_sparse_post_fa_rotate_kernel<<<1, k_block_threads, 0, stream>>>(
            d_arg,
            static_cast<char *>(ly->desc.vram_k),
            ly->desc.k_row_bytes,
            static_cast<char *>(ly->desc.vram_v),
            ly->desc.v_row_bytes,
            ly->d_slot_to_page,
            ly->d_page_to_slot,
            ly->d_slot_last_used,
            ly->d_step_counter,
            ly->desc.page_tokens,
            ly->desc.n_pages);
}
