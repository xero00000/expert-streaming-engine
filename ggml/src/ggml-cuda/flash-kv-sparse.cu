// SPDX-License-Identifier: MIT
/*
 * ESE FlashKV Phase 6: GPU-Resident Per-Layer Sparse KV Page Cache.
 *
 * Eliminates all per-layer CPU synchronization, CPU page scoring, per-span
 * cudaMemcpyAsync loops, and CUDA Graph invalidation by executing the entire
 * sparse page-cache pipeline natively on compute_stream inside CUDA Graphs:
 *   1) Per-layer compact VRAM page cache (C = top_k_pages slots):
 *      - [0 .. sink-1]                       : pinned sink pages
 *      - [sink .. sink+recent-2]             : recent completed-page ring
 *      - [sink+recent-1 .. C-2]              : True-LRU oversized middle pool
 *      - [C-1]                               : active open page
 *   2) GPU-resident FP16 K min/max descriptors updated directly from post-RoPE
 *      FP32 k_cur (zero CPU dequantization for F16 / Q8_0 / Q4_0 / TurboKV).
 *   3) Zero-spill templated GQA-shared vectorized 128-bit Quest (beta=0.5)
 *      scoring reading each K descriptor ONCE per KV head across 32 page tiles.
 *   4) Register-resident peak-normalized aggregation with peak-protected sticky
 *      hysteresis + 16-step binary-search Top-K + 256-thread parallel True-LRU.
 *   5) Vectorized 128-bit UVA direct gather reading ONLY cache-miss pages from
 *      pinned host RAM, plus final-prefill VRAM->VRAM (D2D) warm seeding.
 */

#include "flash-kv-sparse.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t k_score_page_tiles  = 32u;
constexpr uint32_t k_gather_blocks     = 32u;
constexpr uint32_t k_block_threads     = 256u;
constexpr uint32_t k_warps_per_blk     = k_block_threads / WARP_SIZE;
constexpr uint32_t k_resolve_reg_slots = 32u;  // 256 * 32 = 8192 pages (128K tok) in registers
constexpr uint32_t k_max_shared_hmax   = 128u;
constexpr uint32_t k_max_shared_pool   = 1024u;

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
    uint32_t is_seed;         // 1 during final-prefill D2D seed (cold fill, don't count decode stats)
    float    sticky_frac;     // span-normalized hysteresis for resident non-peak pages (default 0.25)
    float    peak_frac;       // top score-span fraction protected above boost ceiling (default 0.03)
};

struct flash_kv_sparse_gpu_layer {
    ggml_cuda_flash_kv_sparse_layer_desc desc;
    int32_t  local_idx  = -1; // index inside device's pass_args array
    void *   dev_host_k = nullptr;
    void *   dev_host_v = nullptr;

    // GPU-resident K min/max descriptors [n_pages * n_head_kv * head_dim_k]
    half *    d_k_min      = nullptr;
    half *    d_k_max      = nullptr;
    uint8_t * d_page_valid = nullptr;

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

    // Stats: [0]=steps, [1]=pages_possible, [2]=pages_selected, [3]=cache_hits, [4]=cache_misses
    unsigned long long * d_stats   = nullptr; // [5]

    // Host-side pending invalidation flag (consumed on next upload_pass_args)
    bool host_force_cold = true;
};

struct flash_kv_sparse_dev_scratch {
    int32_t  device           = -1;
    uint32_t n_layers         = 0;
    uint32_t max_n_hq         = 0;
    uint32_t max_n_pages      = 0;
    uint32_t max_top_k_pages  = 0;

    float *   d_scores       = nullptr; // [max_n_hq * max_n_pages]
    float *   d_head_max     = nullptr; // [max_n_hq]
    float *   d_head_sum     = nullptr; // [max_n_hq]
    uint8_t * d_wanted_flags = nullptr; // [max_n_pages]
    int32_t * d_wanted_pages = nullptr; // [max_top_k_pages]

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

// -----------------------------------------------------------------------------
// Kernel 1: Prefill / dense-step descriptor update directly from post-RoPE k_cur
// Grid: (n_touched_pages, n_head_kv), Block: 256 threads
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_update_desc_prefill_kernel(
        const float * __restrict__ k_cur_f32,
        const half * __restrict__ stage_k_f16,
        half * __restrict__ d_k_min,
        half * __restrict__ d_k_max,
        uint8_t * __restrict__ d_page_valid,
        int32_t * __restrict__ d_cache_initialized,
        uint32_t row_start,
        uint32_t n_tokens,
        uint32_t page_tokens,
        uint32_t first_page,
        uint32_t n_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t D_alloc) {
    const uint32_t p   = first_page + blockIdx.x;
    const uint32_t hkv = blockIdx.y;
    if (p >= n_pages || hkv >= n_head_kv) {
        return;
    }

    const uint32_t page_r0 = p * page_tokens;
    const uint32_t r_begin = row_start > page_r0 ? row_start : page_r0;
    const uint32_t r_end_raw = row_start + n_tokens;
    const uint32_t page_r1 = page_r0 + page_tokens;
    const uint32_t r_end   = r_end_raw < page_r1 ? r_end_raw : page_r1;
    if (r_begin >= r_end) {
        return;
    }

    const bool reset = (d_page_valid[p] == 0u) || (r_begin == page_r0);
    const size_t base_off = ((size_t) p * n_head_kv + hkv) * D;

    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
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
        } else {
            mn = __half2float(d_k_min[base_off + d]);
            mx = __half2float(d_k_max[base_off + d]);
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
        d_k_min[base_off + d] = __float2half(mn);
        d_k_max[base_off + d] = __float2half(mx);
    }

    __syncthreads();
    if (threadIdx.x == 0 && hkv == 0) {
        d_page_valid[p] = 1u;
        if (blockIdx.x == 0) {
            *d_cache_initialized = 0;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Decode 1-row UVA writeback to authoritative host KV + GPU desc update
//           + fused reset of d_head_max (eliminating a separate kernel launch!).
// Grid: 1 block, Block: 256 threads (CUDA Graph safe).
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_decode_commit_row_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const char * __restrict__ vram_k,
        char * __restrict__ dev_host_k,
        size_t k_row_bytes,
        const char * __restrict__ vram_v,
        char * __restrict__ dev_host_v,
        size_t v_row_bytes,
        const float * __restrict__ k_cur_f32,
        bool k_is_f16,
        half * __restrict__ d_k_min,
        half * __restrict__ d_k_max,
        uint8_t * __restrict__ d_page_valid,
        int32_t * __restrict__ d_cache_initialized,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t n_head_q,
        uint32_t page_tokens,
        uint32_t n_pages,
        uint32_t n_head_kv,
        uint32_t D,
        uint32_t D_alloc) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t write_row     = arg.write_row;
    const uint32_t compact_store = arg.compact_store;
    const uint32_t cur_page      = write_row / page_tokens;

    // 0) Fused reset of per-head max/sum arrays for the upcoming score kernel.
    for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
        d_head_max[hq] = -INFINITY;
        d_head_sum[hq] = 0.0f;
    }

    // 1) Mirror newly written K and V rows from compact VRAM open slot -> UVA host KV.
    if (vram_k != nullptr && dev_host_k != nullptr && k_row_bytes > 0) {
        copy_bytes_block(
                dev_host_k + (size_t) write_row * k_row_bytes,
                vram_k + (size_t) compact_store * k_row_bytes,
                k_row_bytes);
    }
    if (vram_v != nullptr && dev_host_v != nullptr && v_row_bytes > 0) {
        copy_bytes_block(
                dev_host_v + (size_t) write_row * v_row_bytes,
                vram_v + (size_t) compact_store * v_row_bytes,
                v_row_bytes);
    }

    // 2) Update GPU-resident K min/max descriptor for cur_page.
    if (cur_page < n_pages) {
        const bool reset = (d_page_valid[cur_page] == 0u) || ((write_row % page_tokens) == 0u);
        const size_t total_elems = (size_t) n_head_kv * D;
        const size_t p_off = (size_t) cur_page * total_elems;
        const half * vram_k_row_f16 = k_is_f16
            ? reinterpret_cast<const half *>(vram_k + (size_t) compact_store * k_row_bytes)
            : nullptr;

        for (size_t idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
            const uint32_t hkv = (uint32_t) (idx / D);
            const uint32_t d   = (uint32_t) (idx - (size_t) hkv * D);
            float v = 0.0f;
            if (k_cur_f32 != nullptr) {
                v = k_cur_f32[(size_t) hkv * D_alloc + d];
            } else if (vram_k_row_f16 != nullptr) {
                v = __half2float(vram_k_row_f16[(size_t) hkv * D_alloc + d]);
            }
            if (reset) {
                const half hv = __float2half(v);
                d_k_min[p_off + idx] = hv;
                d_k_max[p_off + idx] = hv;
            } else {
                const float mn = fminf(v, __half2float(d_k_min[p_off + idx]));
                const float mx = fmaxf(v, __half2float(d_k_max[p_off + idx]));
                d_k_min[p_off + idx] = __float2half(mn);
                d_k_max[p_off + idx] = __float2half(mx);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if (cur_page < n_pages) {
            d_page_valid[cur_page] = 1u;
        }
        if (arg.force_cold != 0u) {
            *d_cache_initialized = 0;
        }
    }
}

// Standalone tiny reset kernel used only during final-prefill D2D seed.
__global__ void flash_kv_sparse_reset_head_max_kernel(
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t n_head_q) {
    for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
        d_head_max[hq] = -INFINITY;
        d_head_sum[hq] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Zero-spill templated GQA-shared vectorized 128-bit Quest scoring.
// Compile-time GQA guarantees acc[GQA] and w_max[GQA] stay 100% in registers
// (eliminating all local-memory spills) and reads each K min/max descriptor ONCE
// via 128-bit uint4 loads across 32 page tiles to saturate all SMs.
// Grid: (n_head_kv, k_score_page_tiles), Block: 256 threads (8 warps).
// Dynamic smem: GQA * D * sizeof(float).
// -----------------------------------------------------------------------------
template <int GQA>
__global__ void flash_kv_sparse_score_pages_gqa_tpl_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ q_cur,
        const half * __restrict__ d_k_min,
        const half * __restrict__ d_k_max,
        const uint8_t * __restrict__ d_page_valid,
        float * __restrict__ d_scores,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t max_n_pages,
        uint32_t n_head_kv,
        uint32_t D) {
    const uint32_t hkv     = blockIdx.x;
    const uint32_t tile_id = blockIdx.y;
    const uint32_t n_tiles = gridDim.y;
    if (hkv >= n_head_kv) {
        return;
    }

    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) {
        return;
    }

    const uint32_t tile_pages = (n_mid + n_tiles - 1u) / n_tiles;
    const uint32_t mi_begin   = tile_id * tile_pages;
    const uint32_t mi_end_raw = mi_begin + tile_pages;
    const uint32_t mi_end     = mi_end_raw < n_mid ? mi_end_raw : n_mid;
    if (mi_begin >= mi_end) {
        return;
    }

    extern __shared__ float smem[];
    __shared__ float s_warp_max[GQA][k_warps_per_blk];
    __shared__ float s_warp_sum[GQA][k_warps_per_blk];

    const uint32_t hq_begin = hkv * (uint32_t) GQA;
    const size_t   total_q  = (size_t) GQA * D;
    const float *  q_grp    = q_cur + (size_t) hq_begin * D;

    if ((D & 3u) == 0u && ((reinterpret_cast<uintptr_t>(q_grp) & 15u) == 0u)) {
        const size_t n_q4 = total_q >> 2;
        float4 * __restrict__ sq4 = reinterpret_cast<float4 *>(smem);
        const float4 * __restrict__ gq4 = reinterpret_cast<const float4 *>(q_grp);
        for (size_t i = threadIdx.x; i < n_q4; i += blockDim.x) {
            sq4[i] = gq4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < total_q; i += blockDim.x) {
            smem[i] = q_grp[i];
        }
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    const size_t   page_el = (size_t) n_head_kv * D;

    float w_max[GQA];
    float w_sum[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        w_max[g] = -INFINITY;
        w_sum[g] = 0.0f;
    }

    const bool use_vec8 = ((D & 7u) == 0u);
    const uint32_t d_octs  = D >> 3;
    const uint32_t d_quads = D >> 2;
    const uint32_t d_pairs = D >> 1;

    for (uint32_t mi = mi_begin + warp_id; mi < mi_end; mi += k_warps_per_blk) {
        const uint32_t p = mid_begin + mi;
        if (d_page_valid[p] == 0u) {
            if (lane == 0u) {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    d_scores[(size_t) (hq_begin + g) * max_n_pages + mi] = -INFINITY;
                }
            }
            continue;
        }
        const size_t base = (size_t) p * page_el + (size_t) hkv * D;
        float acc[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            acc[g] = 0.0f;
        }

        if (use_vec8) {
            // 128-bit coalesced loads (8 halfs = 4 half2s per lane) + 128-bit float4 smem loads!
            const uint4 * __restrict__ kmn8 = reinterpret_cast<const uint4 *>(d_k_min + base);
            const uint4 * __restrict__ kmx8 = reinterpret_cast<const uint4 *>(d_k_max + base);
            const float4 * __restrict__ sq4 = reinterpret_cast<const float4 *>(smem);
            for (uint32_t j = lane; j < d_octs; j += WARP_SIZE) {
                const uint4 mn_raw = kmn8[j];
                const uint4 mx_raw = kmx8[j];
                const half2 * mn_h2 = reinterpret_cast<const half2 *>(&mn_raw);
                const half2 * mx_h2 = reinterpret_cast<const half2 *>(&mx_raw);

                const float2 mn0 = __half22float2(mn_h2[0]);
                const float2 mx0 = __half22float2(mx_h2[0]);
                const float2 mn1 = __half22float2(mn_h2[1]);
                const float2 mx1 = __half22float2(mx_h2[1]);
                const float2 mn2 = __half22float2(mn_h2[2]);
                const float2 mx2 = __half22float2(mx_h2[2]);
                const float2 mn3 = __half22float2(mn_h2[3]);
                const float2 mx3 = __half22float2(mx_h2[3]);

                const float4 mid0 = make_float4(
                        0.5f * (mx0.x + mn0.x), 0.5f * (mx0.y + mn0.y),
                        0.5f * (mx1.x + mn1.x), 0.5f * (mx1.y + mn1.y));
                const float4 spn0 = make_float4(
                        0.25f * (mx0.x - mn0.x), 0.25f * (mx0.y - mn0.y),
                        0.25f * (mx1.x - mn1.x), 0.25f * (mx1.y - mn1.y));
                const float4 mid1 = make_float4(
                        0.5f * (mx2.x + mn2.x), 0.5f * (mx2.y + mn2.y),
                        0.5f * (mx3.x + mn3.x), 0.5f * (mx3.y + mn3.y));
                const float4 spn1 = make_float4(
                        0.25f * (mx2.x - mn2.x), 0.25f * (mx2.y - mn2.y),
                        0.25f * (mx3.x - mn3.x), 0.25f * (mx3.y - mn3.y));

                const uint32_t qidx0 = j << 1;
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const size_t qbase = (size_t) g * d_quads + qidx0;
                    const float4 q0 = sq4[qbase];
                    const float4 q1 = sq4[qbase + 1];
                    float a = acc[g];
                    a = fmaf(q0.x, mid0.x, fmaf(fabsf(q0.x), spn0.x, a));
                    a = fmaf(q0.y, mid0.y, fmaf(fabsf(q0.y), spn0.y, a));
                    a = fmaf(q0.z, mid0.z, fmaf(fabsf(q0.z), spn0.z, a));
                    a = fmaf(q0.w, mid0.w, fmaf(fabsf(q0.w), spn0.w, a));
                    a = fmaf(q1.x, mid1.x, fmaf(fabsf(q1.x), spn1.x, a));
                    a = fmaf(q1.y, mid1.y, fmaf(fabsf(q1.y), spn1.y, a));
                    a = fmaf(q1.z, mid1.z, fmaf(fabsf(q1.z), spn1.z, a));
                    a = fmaf(q1.w, mid1.w, fmaf(fabsf(q1.w), spn1.w, a));
                    acc[g] = a;
                }
            }
        } else if ((D & 1u) == 0u) {
            const half2 * kmn2 = reinterpret_cast<const half2 *>(d_k_min + base);
            const half2 * kmx2 = reinterpret_cast<const half2 *>(d_k_max + base);
            const float2 * sq2 = reinterpret_cast<const float2 *>(smem);
            for (uint32_t j = lane; j < d_pairs; j += WARP_SIZE) {
                const float2 mn = __half22float2(kmn2[j]);
                const float2 mx = __half22float2(kmx2[j]);
                const float mid_x  = 0.5f  * (mx.x + mn.x);
                const float span_x = 0.25f * (mx.x - mn.x);
                const float mid_y  = 0.5f  * (mx.y + mn.y);
                const float span_y = 0.25f * (mx.y - mn.y);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float2 qv = sq2[(size_t) g * d_pairs + j];
                    acc[g] = fmaf(qv.x, mid_x, fmaf(fabsf(qv.x), span_x, acc[g]));
                    acc[g] = fmaf(qv.y, mid_y, fmaf(fabsf(qv.y), span_y, acc[g]));
                }
            }
        } else {
            for (uint32_t d = lane; d < D; d += WARP_SIZE) {
                const float mn   = __half2float(d_k_min[base + d]);
                const float mx   = __half2float(d_k_max[base + d]);
                const float mid  = 0.5f  * (mx + mn);
                const float span = 0.25f * (mx - mn);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float qv = smem[(size_t) g * D + d];
                    acc[g] = fmaf(qv, mid, fmaf(fabsf(qv), span, acc[g]));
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
                d_scores[(size_t) (hq_begin + g) * max_n_pages + mi] = v;
                if (isfinite(v)) {
                    if (v > w_max[g]) w_max[g] = v;
                    w_sum[g] += v;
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

// Generic fallback scoring kernel for non-standard GQA ratios or huge D*GQA > 44 KiB.
__global__ void flash_kv_sparse_score_pages_generic_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        const float * __restrict__ q_cur,
        const half * __restrict__ d_k_min,
        const half * __restrict__ d_k_max,
        const uint8_t * __restrict__ d_page_valid,
        float * __restrict__ d_scores,
        float * __restrict__ d_head_max,
        float * __restrict__ d_head_sum,
        uint32_t max_n_pages,
        uint32_t n_head_q,
        uint32_t n_head_kv,
        uint32_t D) {
    const uint32_t hkv     = blockIdx.x;
    const uint32_t tile_id = blockIdx.y;
    const uint32_t n_tiles = gridDim.y;
    if (hkv >= n_head_kv) return;

    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t mid_begin = arg.sink_pages;
    const uint32_t mid_end   = arg.total_pages > arg.recent_pages ? (arg.total_pages - arg.recent_pages) : mid_begin;
    const uint32_t n_mid     = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;
    if (n_mid == 0u) return;

    const uint32_t gqa      = n_head_q >= n_head_kv ? (n_head_q / n_head_kv) : 1u;
    const uint32_t hq_begin = hkv * gqa;
    const uint32_t hq_end   = (hq_begin + gqa) < n_head_q ? (hq_begin + gqa) : n_head_q;
    const uint32_t my_gqa   = hq_end > hq_begin ? (hq_end - hq_begin) : 0u;
    if (my_gqa == 0u) return;

    const uint32_t tile_pages = (n_mid + n_tiles - 1u) / n_tiles;
    const uint32_t mi_begin   = tile_id * tile_pages;
    const uint32_t mi_end_raw = mi_begin + tile_pages;
    const uint32_t mi_end     = mi_end_raw < n_mid ? mi_end_raw : n_mid;
    if (mi_begin >= mi_end) return;

    extern __shared__ float s_q[];
    __shared__ float s_wmax[k_warps_per_blk];
    __shared__ float s_wsum[k_warps_per_blk];
    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;
    const size_t   page_el = (size_t) n_head_kv * D;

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
            const uint32_t p = mid_begin + mi;
            if (d_page_valid[p] == 0u) {
                if (lane == 0u) d_scores[(size_t) hq * max_n_pages + mi] = -INFINITY;
                continue;
            }
            const size_t base = (size_t) p * page_el + (size_t) hkv * D;
            float acc = 0.0f;
            for (uint32_t d = lane; d < D; d += WARP_SIZE) {
                const float mn   = __half2float(d_k_min[base + d]);
                const float mx   = __half2float(d_k_max[base + d]);
                const float mid  = 0.5f  * (mx + mn);
                const float span = 0.25f * (mx - mn);
                const float qv   = s_q[d];
                acc = fmaf(qv, mid, fmaf(fabsf(qv), span, acc));
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0u) {
                d_scores[(size_t) hq * max_n_pages + mi] = acc;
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

static void launch_score_pages_gqa(
        const flash_kv_sparse_pass_arg * d_arg,
        const float * q_cur,
        const flash_kv_sparse_gpu_layer & ly,
        flash_kv_sparse_dev_scratch & ds,
        cudaStream_t stream) {
    const uint32_t n_hq  = ly.desc.n_head_q;
    const uint32_t n_hkv = ly.desc.n_head_kv;
    const uint32_t D     = ly.desc.head_dim_k;
    const bool exact_div = (n_hkv > 0u) && ((n_hq % n_hkv) == 0u);
    const uint32_t gqa   = exact_div ? (n_hq / n_hkv) : 0u;
    const size_t smem_gqa = (size_t) gqa * D * sizeof(float);
    const dim3 grid(n_hkv, k_score_page_tiles, 1u);

    if (exact_div && smem_gqa <= 44u * 1024u) {
        switch (gqa) {
            case 1u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<1><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 2u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<2><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 4u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<4><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 6u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<6><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 8u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<8><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 12u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<12><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            case 16u:
                flash_kv_sparse_score_pages_gqa_tpl_kernel<16><<<grid, k_block_threads, smem_gqa, stream>>>(
                        d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hkv, D);
                return;
            default:
                break;
        }
    }

    const size_t smem_fb = (size_t) D * sizeof(float);
    flash_kv_sparse_score_pages_generic_kernel<<<grid, k_block_threads, smem_fb, stream>>>(
            d_arg, q_cur, ly.d_k_min, ly.d_k_max, ly.d_page_valid, ds.d_scores, ds.d_head_max, ds.d_head_sum, ds.max_n_pages, n_hq, n_hkv, D);
}

// -----------------------------------------------------------------------------
// Kernel 4: Register-resident peak-normalized aggregation (with peak-protected
// sticky hysteresis) + 16-step register binary-search Top-K + 256-thread parallel
// True-LRU O(1) VRAM page-table hit/miss resolution (~6 us/layer!).
// Grid: 1 block, Block: 256 threads (CUDA Graph safe).
// -----------------------------------------------------------------------------
__global__ void flash_kv_sparse_resolve_cache_kernel(
        const flash_kv_sparse_pass_arg * __restrict__ d_arg,
        float * __restrict__ d_scores,
        const float * __restrict__ d_head_max,
        const float * __restrict__ d_head_sum,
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
        uint32_t max_n_pages,
        uint32_t n_pages,
        uint32_t n_head_q) {
    const flash_kv_sparse_pass_arg arg = *d_arg;
    const uint32_t total_pages    = arg.total_pages;
    const uint32_t sink_pages     = arg.sink_pages;
    const uint32_t recent_pages   = arg.recent_pages;
    const uint32_t top_k_pages    = arg.top_k_pages;
    const uint32_t select_k_pages = arg.select_k_pages;
    const uint32_t mid_begin      = sink_pages;
    const uint32_t mid_end        = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t n_mid          = mid_end > mid_begin ? (mid_end - mid_begin) : 0u;

    __shared__ int32_t  s_cold;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_picked;
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_hits;
    __shared__ float    s_hmax[k_max_shared_hmax];
    __shared__ float    s_hbias[k_max_shared_hmax]; // 0.10 * sharpness_hq = 0.10 * max(head_max - head_mean, 0)
    __shared__ float    s_wmin[k_warps_per_blk];
    __shared__ float    s_wmax[k_warps_per_blk];
    __shared__ uint32_t s_wcnt[k_warps_per_blk];
    __shared__ uint32_t s_wlru[k_warps_per_blk];
    __shared__ int32_t  s_wslot[k_warps_per_blk];
    __shared__ uint32_t s_slot_lu[k_max_shared_pool];
    __shared__ int32_t  s_miss_pages[k_max_shared_pool];
    __shared__ float    s_lo;
    __shared__ float    s_hi;

    // Cache head_max and sharpness bonus (0.10 * (head_max - head_mean)) into shared memory once!
    // Sharp retrieval heads strictly outrank flat/noisy heads (never tying at 0.0 even if take < n_head_q),
    // while keeping every score homogeneous of degree 1 in raw dot scale across all model architectures.
    const bool use_sh_hmax = (n_head_q <= k_max_shared_hmax);
    const float inv_n_mid  = n_mid > 0u ? (1.0f / (float) n_mid) : 0.0f;
    if (use_sh_hmax) {
        for (uint32_t hq = threadIdx.x; hq < n_head_q; hq += blockDim.x) {
            const float mh = d_head_max[hq];
            const float mn = d_head_sum[hq] * inv_n_mid;
            s_hmax[hq]  = mh;
            s_hbias[hq] = (isfinite(mh) && isfinite(mn)) ? (0.10f * fmaxf(mh - mn, 0.0f)) : 0.0f;
        }
    }

    if (threadIdx.x == 0) {
        bool cold = (arg.is_seed != 0u) || (arg.force_cold != 0u) || (*d_cache_initialized == 0);
        if (!cold && sink_pages > 0u && d_slot_to_page[0] != 0) {
            cold = true;
        }
        s_cold   = cold ? 1 : 0;
        s_picked = 0u;
        s_n_miss = 0u;
        s_hits   = 0u;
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
    const uint32_t take       = k_mid < n_mid ? k_mid : n_mid;
    const float sticky_frac   = cold ? 0.0f : arg.sticky_frac;
    const float peak_frac     = arg.peak_frac;

    // Parallel clear of wanted flags (and page tables when cold).
    const uint32_t clear_lim = total_pages < n_pages ? total_pages : n_pages;
    for (uint32_t p = threadIdx.x; p < clear_lim; p += blockDim.x) {
        d_wanted_flags[p] = 0u;
    }
    if (cold) {
        for (uint32_t s = threadIdx.x; s < top_k_pages; s += blockDim.x) {
            d_slot_to_page[s]   = -1;
            d_slot_last_used[s] = 0u;
        }
        for (uint32_t p = threadIdx.x; p < n_pages; p += blockDim.x) {
            d_page_to_slot[p] = -1;
        }
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane    = threadIdx.x % WARP_SIZE;

    // 1) Register-resident per-head peak-normalized aggregation + 16-step binary search Top-K.
    //    For n_mid <= 4096 (64K context), ALL aggregated scores stay in registers (r_agg[16]) —
    //    ZERO global memory traffic across all 16 binary-search passes + Pass A + Pass B!
    if (take > 0u) {
        if (take >= n_mid) {
            for (uint32_t mi = threadIdx.x; mi < n_mid; mi += blockDim.x) {
                const uint32_t p = mid_begin + mi;
                d_wanted_flags[p]  = 1u;
                d_wanted_pages[mi] = (int32_t) p;
            }
            if (threadIdx.x == 0) {
                s_picked = n_mid;
            }
            __syncthreads();
        } else {
            float * agg_g = d_scores; // overflow spill only if n_mid > 4096
            float r_agg[k_resolve_reg_slots];
            uint32_t r_res_mask = 0u; // bit k = 1 iff thread's k-th page is already resident in VRAM
            uint32_t r_cnt = 0u;
            const bool all_in_reg = (n_mid <= k_block_threads * k_resolve_reg_slots);

            float t_min = INFINITY;
            float t_max = -INFINITY;
            for (uint32_t mi = threadIdx.x; mi < n_mid; mi += blockDim.x) {
                float best_norm = -INFINITY;
                for (uint32_t hq = 0; hq < n_head_q; ++hq) {
                    const float mh = use_sh_hmax ? s_hmax[hq] : d_head_max[hq];
                    if (!isfinite(mh)) continue;
                    const float hb = use_sh_hmax
                        ? s_hbias[hq]
                        : (0.10f * fmaxf(mh - d_head_sum[hq] * inv_n_mid, 0.0f));
                    const float diff = (d_scores[(size_t) hq * max_n_pages + mi] - mh) + hb;
                    if (diff > best_norm) best_norm = diff;
                }
                const uint32_t p = mid_begin + mi;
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

            // Warp min/max reduction of unboosted scores -> exact layer-local score span [s_lo, s_hi].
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

            // Apply scale-invariant peak-protected sticky hysteresis in registers (zero extra memory reads!):
            // Works identically across 1/sqrt(D) models (Qwen, Llama) and unit-scale QK-norm models (Gemma-4).
            // Any page in the top `peak_frac` of the score span (including every head's #1 peak at 0.0f)
            // is mathematically guaranteed to outrank boosted resident filler pages.
            if (sticky_frac > 0.0f) {
                const float span = fmaxf(s_hi - s_lo, 1e-4f);
                const float eff_sticky  = sticky_frac * span;
                const float eff_ceiling = s_hi - peak_frac * span;
                for (uint32_t k = 0; k < r_cnt; ++k) {
                    if (((r_res_mask >> k) & 1u) != 0u && isfinite(r_agg[k]) && r_agg[k] < eff_ceiling) {
                        r_agg[k] = fminf(r_agg[k] + eff_sticky, eff_ceiling);
                    }
                }
                if (!all_in_reg) {
                    for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_mid; mi += blockDim.x) {
                        const uint32_t p = mid_begin + mi;
                        const float v = agg_g[mi];
                        if (d_page_to_slot[p] >= 0 && isfinite(v) && v < eff_ceiling) {
                            agg_g[mi] = fminf(v + eff_sticky, eff_ceiling);
                        }
                    }
                }
                __syncthreads();
            }

            // 16-step register-resident binary search (~1.5 us total!).
            for (int iter = 0; iter < 16; ++iter) {
                const float mid = 0.5f * (s_lo + s_hi);
                uint32_t cnt = 0u;
                for (uint32_t k = 0; k < r_cnt; ++k) {
                    if (r_agg[k] > mid) ++cnt;
                }
                if (!all_in_reg) {
                    for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_mid; mi += blockDim.x) {
                        if (agg_g[mi] > mid) ++cnt;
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
                    if (tot >= take) {
                        s_lo = mid;
                    } else {
                        s_hi = mid;
                    }
                }
                __syncthreads();
            }

            // Pass A: collect strictly > s_hi (guaranteed < take).
            const float hi_th = s_hi;
            const float lo_th = s_lo;
            for (uint32_t k = 0; k < r_cnt; ++k) {
                if (r_agg[k] > hi_th) {
                    const uint32_t slot = atomicAdd(&s_picked, 1u);
                    if (slot < take) {
                        const uint32_t p = mid_begin + threadIdx.x + k * blockDim.x;
                        d_wanted_flags[p]    = 1u;
                        d_wanted_pages[slot] = (int32_t) p;
                    }
                }
            }
            if (!all_in_reg) {
                for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_mid; mi += blockDim.x) {
                    if (agg_g[mi] > hi_th) {
                        const uint32_t slot = atomicAdd(&s_picked, 1u);
                        if (slot < take) {
                            const uint32_t p = mid_begin + mi;
                            d_wanted_flags[p]    = 1u;
                            d_wanted_pages[slot] = (int32_t) p;
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0 && s_picked > take) s_picked = take;
            __syncthreads();

            // Pass B: fill boundary ties in [lo_th .. hi_th] up to exact `take`.
            if (s_picked < take) {
                for (uint32_t k = 0; k < r_cnt; ++k) {
                    const float v = r_agg[k];
                    const uint32_t p = mid_begin + threadIdx.x + k * blockDim.x;
                    if (v >= lo_th && v <= hi_th && d_wanted_flags[p] == 0u) {
                        const uint32_t slot = atomicAdd(&s_picked, 1u);
                        if (slot < take) {
                            d_wanted_flags[p]    = 1u;
                            d_wanted_pages[slot] = (int32_t) p;
                        }
                    }
                }
                if (!all_in_reg) {
                    for (uint32_t mi = threadIdx.x + k_resolve_reg_slots * blockDim.x; mi < n_mid; mi += blockDim.x) {
                        const float v = agg_g[mi];
                        const uint32_t p = mid_begin + mi;
                        if (v >= lo_th && v <= hi_th && d_wanted_flags[p] == 0u) {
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

            // Pass C safety net for NaN/degenerate ties.
            if (s_picked < take && threadIdx.x == 0) {
                for (uint32_t mi = 0; mi < n_mid && s_picked < take; ++mi) {
                    const uint32_t p = mid_begin + mi;
                    if (d_wanted_flags[p] == 0u) {
                        d_wanted_flags[p]          = 1u;
                        d_wanted_pages[s_picked++] = (int32_t) p;
                    }
                }
            }
            __syncthreads();
        }
    }

    const uint32_t picked          = s_picked;
    const uint32_t recent_ring_cap = recent_pages > 1u ? (recent_pages - 1u) : 0u;
    const uint32_t mid_slot_begin  = sink_pages + recent_ring_cap;
    const uint32_t open_slot       = top_k_pages - 1u;

    if (cold) {
        // 256-thread parallel cold-start table population & miss list construction!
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
        if (threadIdx.x == 0) {
            *d_cache_initialized = 1;
            *d_n_misses = (int32_t) tot_miss;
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

    // -------------------------------------------------------------------------
    // Warm steady-state: 256-thread parallel hit marking + True-LRU eviction!
    // -------------------------------------------------------------------------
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

    // Warp-reduce middle hits.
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

    // Parallel miss compaction into s_miss_pages (or d_miss_src_page if pool > 1024).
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

    // INSTANT 0-MISS FAST EXIT (95%+ of warm decode steps!).
    if (n_miss_wanted == 0u) {
        if (threadIdx.x == 0) {
            *d_n_misses = 0;
            d_stats[0] += 1ULL;
            d_stats[1] += (unsigned long long) total_pages;
            d_stats[2] += (unsigned long long) eff_budget;
            d_stats[3] += (unsigned long long) s_hits;
            d_stats[4] += 0ULL;
        }
        return;
    }

    // Parallel True-LRU victim selection: each miss finds argmin(lu < step) across 256 threads in ~0.3 us!
    __shared__ int32_t s_emitted_misses;
    if (threadIdx.x == 0) s_emitted_misses = 0;
    __syncthreads();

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
                const int32_t ws = s_wslot[w];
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
                const int32_t out_idx      = s_emitted_misses++;
                d_miss_src_page[out_idx]   = p;
                d_miss_dst_slot[out_idx]   = vs;
                d_miss_n_rows[out_idx]     = (int32_t) page_tokens;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int32_t n_misses = s_emitted_misses;
        *d_n_misses = n_misses;
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) total_pages;
        d_stats[2] += (unsigned long long) eff_budget;
        d_stats[3] += (unsigned long long) s_hits;
        d_stats[4] += (unsigned long long) n_misses;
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
        const size_t src_row0 = (size_t) d_miss_src_page[m] * page_tokens;
        const size_t dst_row0 = (size_t) d_miss_dst_slot[m] * page_tokens;
        const size_t n_rows   = (size_t) d_miss_n_rows[m];
        if (n_rows == 0) {
            continue;
        }
        if (src_k != nullptr && dst_k != nullptr && k_row_bytes > 0) {
            copy_bytes_block(
                    dst_k + dst_row0 * k_row_bytes,
                    src_k + src_row0 * k_row_bytes,
                    n_rows * k_row_bytes);
        }
        if (src_v != nullptr && dst_v != nullptr && v_row_bytes > 0) {
            copy_bytes_block(
                    dst_v + dst_row0 * v_row_bytes,
                    src_v + src_row0 * v_row_bytes,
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
    if (arg.open_slot_row + 1u != page_tokens || arg.recent_pages <= 1u || arg.total_pages == 0u) {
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
        if (ly.d_k_min)             cudaFree(ly.d_k_min);
        if (ly.d_k_max)             cudaFree(ly.d_k_max);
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

        auto & ds = cache->devs[d.device];
        ds.device          = d.device;
        ly.local_idx       = (int32_t) ds.n_layers++;
        ds.max_n_hq        = std::max(ds.max_n_hq, d.n_head_q);
        ds.max_n_pages     = std::max(ds.max_n_pages, d.n_pages);
        ds.max_top_k_pages = std::max(ds.max_top_k_pages, d.top_k_pages);

        const size_t desc_elems = (size_t) d.n_pages * d.n_head_kv * d.head_dim_k;
        const size_t desc_bytes = desc_elems * sizeof(half);

        auto alloc_zero = [&](auto ** ptr, size_t bytes) -> bool {
            if (cudaMalloc((void **) ptr, bytes) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (cudaMemset(*ptr, 0, bytes) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return true;
        };

        if (!alloc_zero(&ly.d_k_min, desc_bytes) ||
            !alloc_zero(&ly.d_k_max, desc_bytes) ||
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
            !alloc_zero(&ly.d_stats, 5u * sizeof(unsigned long long))) {
            cache->layers.push_back(ly);
            ok = false;
            break;
        }
        (void) cudaMemset(ly.d_slot_to_page, 0xff, d.top_k_pages * sizeof(int32_t));
        (void) cudaMemset(ly.d_page_to_slot, 0xff, d.n_pages * sizeof(int32_t));

        cache->descriptor_vram_bytes += 2u * desc_bytes + d.n_pages;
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
                if (cudaMalloc((void **) ptr, std::max<size_t>(bytes, 16u)) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                if (cudaMemset(*ptr, 0, std::max<size_t>(bytes, 16u)) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                return true;
            };
            if (!alloc_buf(&ds.d_scores, (size_t) ds.max_n_hq * ds.max_n_pages * sizeof(float)) ||
                !alloc_buf(&ds.d_head_max, (size_t) ds.max_n_hq * sizeof(float)) ||
                !alloc_buf(&ds.d_head_sum, (size_t) ds.max_n_hq * sizeof(float)) ||
                !alloc_buf(&ds.d_wanted_flags, (size_t) ds.max_n_pages * sizeof(uint8_t)) ||
                !alloc_buf(&ds.d_wanted_pages, (size_t) ds.max_top_k_pages * sizeof(int32_t)) ||
                !alloc_buf(&ds.d_pass_args, (size_t) ds.n_layers * sizeof(flash_kv_sparse_pass_arg))) {
                ok = false;
                break;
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
        CUDA_CHECK(cudaMemset(ly.d_cache_initialized, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ly.d_slot_to_page, 0xff, ly.desc.top_k_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ly.d_page_to_slot, 0xff, ly.desc.n_pages * sizeof(int32_t)));
        ly.host_force_cold = true;
    }
    (void) cudaSetDevice(prev_dev);
}

GGML_CALL void ggml_backend_cuda_flash_kv_sparse_invalidate_vram(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx) {
    if (!cache) return;
    if (layer_idx < 0) {
        for (auto & ly : cache->layers) {
            ly.host_force_cold = true;
        }
    } else if (auto * ly = find_layer(cache, layer_idx)) {
        ly->host_force_cold = true;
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
    const size_t bytes = (size_t) cnt * ly->desc.n_head_kv * ly->desc.head_dim_k * sizeof(half);
    int prev_dev = 0;
    (void) cudaGetDevice(&prev_dev);
    (void) cudaSetDevice(ly->desc.device);
    CUDA_CHECK(cudaMemcpy(ly->d_k_min, k_min_f16, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ly->d_k_max, k_max_f16, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ly->d_page_valid, page_valid, cnt * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ly->d_cache_initialized, 0, sizeof(int32_t)));
    ly->host_force_cold = true;
    (void) cudaSetDevice(prev_dev);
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
        unsigned long long s[5] = {};
        if (cudaMemcpy(s, ly.d_stats, sizeof(s), cudaMemcpyDeviceToHost) == cudaSuccess) {
            out_stats->steps          += s[0];
            out_stats->pages_possible += s[1];
            out_stats->pages_selected += s[2];
            out_stats->cache_hits     += s[3];
            out_stats->cache_misses   += s[4];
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

    // Span-normalized peak-protected sticky hysteresis (automatically scale-invariant across
    // 1/sqrt(D) models like Qwen/Llama AND unit-scale QK-norm models like Gemma-4):
    // - sticky_frac (default 0.25): boosts resident non-peak filler pages by 25% of layer score span.
    // - peak_frac   (default 0.03): protects the top 3% of the score span (including every head's #1
    //   peak at 0.0) so brand-new needles or topic switches always win immediately.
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
        arg.force_cold     = ly->host_force_cold ? 1u : 0u;
        arg.is_seed        = 0u;
        arg.sticky_frac    = sticky_frac;
        arg.peak_frac      = peak_frac;
        ly->host_force_cold = false;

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
    flash_kv_sparse_update_desc_prefill_kernel<<<grid, k_block_threads, 0, stream>>>(
            k_cur_f32,
            stage_k_f16,
            ly->d_k_min,
            ly->d_k_max,
            ly->d_page_valid,
            ly->d_cache_initialized,
            row_start,
            n_tokens,
            ptoks,
            first_page,
            ly->desc.n_pages,
            ly->desc.n_head_kv,
            ly->desc.head_dim_k,
            ly->desc.head_dim_k_alloc);
    ly->host_force_cold = true;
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
    arg.compact_store  = (arg.top_k_pages - 1u) * ptoks + arg.open_slot_row;
    arg.force_cold     = 1u;
    arg.is_seed        = 1u;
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

    // Use the LAST token's post-RoPE query vector from q_cur [D, n_head_q, n_tokens] to seed the pool!
    const size_t q_tok_elems = (size_t) ly->desc.n_head_q * ly->desc.head_dim_k;
    const float * q_last = static_cast<const float *>(step.sparse_q_node->data) +
                           (size_t) (step.gpu_sparse_n_tokens - 1u) * q_tok_elems;

    flash_kv_sparse_reset_head_max_kernel<<<1, 64, 0, stream>>>(ds.d_head_max, ds.d_head_sum, ly->desc.n_head_q);
    launch_score_pages_gqa(d_arg, q_last, *ly, ds, stream);

    flash_kv_sparse_resolve_cache_kernel<<<1, k_block_threads, 0, stream>>>(
            d_arg,
            ds.d_scores,
            ds.d_head_max,
            ds.d_head_sum,
            ds.d_wanted_flags,
            ds.d_wanted_pages,
            ly->d_slot_to_page,
            ly->d_page_to_slot,
            ly->d_slot_last_used,
            ly->d_miss_src_page,
            ly->d_miss_dst_slot,
            ly->d_miss_n_rows,
            ly->d_n_misses,
            ly->d_cache_initialized,
            ly->d_step_counter,
            ly->d_stats,
            ly->desc.page_tokens,
            ds.max_n_pages,
            ly->desc.n_pages,
            ly->desc.n_head_q);

    // VRAM -> VRAM (D2D) copy directly from stage_k/stage_v into compact sparse VRAM cache!
    flash_kv_sparse_gather_misses_uva_kernel<<<k_gather_blocks, k_block_threads, 0, stream>>>(
            static_cast<const char *>(step.stage_k),
            static_cast<char *>(ly->desc.vram_k),
            ly->desc.k_row_bytes,
            static_cast<const char *>(step.stage_v),
            static_cast<char *>(ly->desc.vram_v),
            ly->desc.v_row_bytes,
            ly->d_miss_src_page,
            ly->d_miss_dst_slot,
            ly->d_miss_n_rows,
            ly->d_n_misses,
            ly->desc.page_tokens);

    ly->host_force_cold = false;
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

    // 1) Mirror new K/V row to UVA host RAM + update GPU descriptor + fused reset of d_head_max.
    flash_kv_sparse_decode_commit_row_kernel<<<1, k_block_threads, 0, stream>>>(
            d_arg,
            static_cast<const char *>(ly->desc.vram_k),
            static_cast<char *>(ly->dev_host_k),
            ly->desc.k_row_bytes,
            static_cast<const char *>(ly->desc.vram_v),
            static_cast<char *>(ly->dev_host_v),
            ly->desc.v_row_bytes,
            k_cur_f32,
            k_is_f16,
            ly->d_k_min,
            ly->d_k_max,
            ly->d_page_valid,
            ly->d_cache_initialized,
            ds.d_head_max,
            ds.d_head_sum,
            ly->desc.n_head_q,
            ly->desc.page_tokens,
            ly->desc.n_pages,
            ly->desc.n_head_kv,
            ly->desc.head_dim_k,
            ly->desc.head_dim_k_alloc);

    // 2) Zero-spill templated GQA-shared vectorized 128-bit Quest scoring across 32 page tiles.
    launch_score_pages_gqa(d_arg, static_cast<const float *>(step.sparse_q_node->data), *ly, ds, stream);

    // 3) Register-resident peak-normalized aggregation + 16-step binary-search Top-K + 256-thread True-LRU.
    flash_kv_sparse_resolve_cache_kernel<<<1, k_block_threads, 0, stream>>>(
            d_arg,
            ds.d_scores,
            ds.d_head_max,
            ds.d_head_sum,
            ds.d_wanted_flags,
            ds.d_wanted_pages,
            ly->d_slot_to_page,
            ly->d_page_to_slot,
            ly->d_slot_last_used,
            ly->d_miss_src_page,
            ly->d_miss_dst_slot,
            ly->d_miss_n_rows,
            ly->d_n_misses,
            ly->d_cache_initialized,
            ly->d_step_counter,
            ly->d_stats,
            ly->desc.page_tokens,
            ds.max_n_pages,
            ly->desc.n_pages,
            ly->desc.n_head_q);

    // 4) Vectorized 128-bit UVA direct gather of ONLY cache-miss pages.
    flash_kv_sparse_gather_misses_uva_kernel<<<k_gather_blocks, k_block_threads, 0, stream>>>(
            static_cast<const char *>(ly->dev_host_k),
            static_cast<char *>(ly->desc.vram_k),
            ly->desc.k_row_bytes,
            static_cast<const char *>(ly->dev_host_v),
            static_cast<char *>(ly->desc.vram_v),
            ly->desc.v_row_bytes,
            ly->d_miss_src_page,
            ly->d_miss_dst_slot,
            ly->d_miss_n_rows,
            ly->d_n_misses,
            ly->desc.page_tokens);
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
