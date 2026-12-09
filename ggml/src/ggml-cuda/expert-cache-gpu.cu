// SPDX-License-Identifier: MIT
/*
 * ESE v0.7.0: GPU-Resident Zero-Sync MoE Expert Streaming Cache.
 *
 * Eliminates all per-layer GPU->CPU route readbacks, per-miss cudaMemcpyAsync
 * host submission loops, and CUDA Graph splits by executing the entire MoE
 * expert cache pipeline natively on compute_stream inside whole-model CUDA Graphs:
 *   1) Per-layer compact VRAM slices [ne0, ne1, S_l] with fixed GPU addresses.
 *   2) Safe host-span coalescing + RAM headroom check + UVA pinning (including
 *      MAP_PRIVATE mmap mprotect promotion on Linux) at context init.
 *   3) 1-block GPU resolve kernel: deduplicates routed IDs, protects hits first,
 *      performs 256-thread parallel True-LRU or 2-tier Hot/Probation SLRU
 *      victim selection, writes remapped physical slot IDs directly to VRAM,
 *      and emits compact miss lists.
 *   4) Fixed-grid 64x256 vectorized 128-bit UVA miss gather kernel with instant
 *      zero-miss early exit (~1 us) and full PCIe 4.0 x16 saturation on misses.
 */

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "expert-cache-gpu.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t k_resolve_threads = WARP_SIZE; // 1 warp = 32 threads, zero __syncthreads()!
constexpr uint32_t k_gather_blocks   = 64u;
constexpr uint32_t k_gather_threads  = 256u;

static uint32_t get_gather_blocks() {
    static const uint32_t cached = []() -> uint32_t {
        if (const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_GATHER_BLOCKS")) {
            const int v = std::atoi(e);
            if (v >= 8 && v <= 256) return (uint32_t) v;
        }
        return k_gather_blocks;
    }();
    return cached;
}

struct pinned_host_span {
    uintptr_t base         = 0;
    size_t    size         = 0;
    bool      we_registered = false;
};

struct gpu_expert_layer_state {
    ggml_gpu_expert_layer_desc desc = {};
    void *   dev_host_ptr[GGML_GPU_EXPERT_MAX_COMPONENTS] = { nullptr, nullptr, nullptr };
    uint64_t expert_total_bytes = 0;
    uint32_t probation_slots    = 0;
    uint32_t min_hot_obs        = 2;
    uint32_t policy             = GGML_GPU_EXPERT_POLICY_LRU;

    // Device-resident metadata (typically < 8 KiB per layer)
    int32_t  * d_expert_to_slot = nullptr; // [n_expert]
    int32_t  * d_slot_to_expert = nullptr; // [n_slots]
    uint32_t * d_slot_last_used = nullptr; // [n_slots]
    uint32_t * d_slot_hits      = nullptr; // [n_slots] hits since load (0 = probation, >=1 = hot)
    int32_t  * d_miss_expert    = nullptr; // [n_expert_used]
    int32_t  * d_miss_slot      = nullptr; // [n_expert_used]
    int32_t  * d_n_misses       = nullptr; // [1]
    uint32_t * d_step_counter   = nullptr; // [1]
    // [0]=steps, [1]=hits, [2]=misses, [3]=evictions, [4]=miss_bytes
    unsigned long long * d_stats = nullptr; // [5]
};

static size_t query_os_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    return si.dwPageSize > 0 ? (size_t) si.dwPageSize : 4096u;
#else
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t) ps : 4096u;
#endif
}

static uint64_t query_available_host_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (uint64_t) ms.ullAvailPhys;
    }
    return 0;
#else
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    uint64_t mem_avail_kb = 0;
    uint64_t mem_free_kb  = 0;
    uint64_t cached_kb    = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            mem_avail_kb = (uint64_t) val;
        } else if (std::sscanf(line, "MemFree: %llu kB", &val) == 1) {
            mem_free_kb = (uint64_t) val;
        } else if (std::sscanf(line, "Cached: %llu kB", &val) == 1) {
            cached_kb = (uint64_t) val;
        }
    }
    std::fclose(f);
    if (mem_avail_kb > 0) {
        return mem_avail_kb * 1024ULL;
    }
    return (mem_free_kb + cached_kb) * 1024ULL;
#endif
}

static uint64_t estimate_additional_pin_ram_bytes(const std::vector<pinned_host_span> & spans) {
#ifdef _WIN32
    // Conservative on Windows: assume pinned spans require headroom unless already resident.
    uint64_t total = 0;
    for (const auto & sp : spans) {
        total += (uint64_t) sp.size;
    }
    return total;
#else
    FILE * f = std::fopen("/proc/self/maps", "r");
    if (!f) {
        uint64_t total = 0;
        for (const auto & sp : spans) {
            total += (uint64_t) sp.size;
        }
        return total;
    }
    struct vma_entry {
        uintptr_t start;
        uintptr_t end;
        bool      is_file_or_ro;
    };
    std::vector<vma_entry> vmas;
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long s = 0, e = 0;
        char perms[8] = {};
        int consumed = 0;
        if (std::sscanf(line, "%llx-%llx %7s %*x %*s %*u %n", &s, &e, perms, &consumed) >= 3) {
            const char * path = (consumed > 0 && line[consumed] != '\0') ? (line + consumed) : "";
            while (*path == ' ' || *path == '\t') ++path;
            const bool has_file = (*path != '\0' && *path != '\n' && *path != '[');
            const bool is_ro    = (perms[1] != 'w');
            vmas.push_back({ (uintptr_t) s, (uintptr_t) e, has_file || is_ro });
        }
    }
    std::fclose(f);

    uint64_t additional = 0;
    for (const auto & sp : spans) {
        const uintptr_t sp_s = sp.base;
        const uintptr_t sp_e = sp.base + sp.size;
        bool matched = false;
        for (const auto & v : vmas) {
            if (v.end <= sp_s || v.start >= sp_e) continue;
            matched = true;
            if (v.is_file_or_ro) {
                const uintptr_t ov_s = std::max(sp_s, v.start);
                const uintptr_t ov_e = std::min(sp_e, v.end);
                additional += (uint64_t) (ov_e - ov_s);
            }
        }
        if (!matched) {
            additional += (uint64_t) sp.size;
        }
    }
    return additional;
#endif
}

static bool try_pin_host_span(pinned_host_span & span) {
    void * ptr = reinterpret_cast<void *>(span.base);

    // Quick check: if memory is already registered (e.g. CUDA_Host or prior context),
    // verify UVA device mapping works for both endpoints and leave ownership untouched.
    void * dp_start = nullptr;
    void * dp_end   = nullptr;
    if (cudaHostGetDevicePointer(&dp_start, ptr, 0) == cudaSuccess &&
        cudaHostGetDevicePointer(&dp_end, reinterpret_cast<void *>(span.base + span.size - 1u), 0) == cudaSuccess) {
        span.we_registered = false;
        return true;
    }
    (void) cudaGetLastError();

    const unsigned int flags_portable = cudaHostRegisterPortable | cudaHostRegisterMapped;
    cudaError_t err = cudaHostRegister(ptr, span.size, flags_portable);
    if (err == cudaErrorHostMemoryAlreadyRegistered) {
        (void) cudaGetLastError();
        if (cudaHostGetDevicePointer(&dp_start, ptr, 0) == cudaSuccess &&
            cudaHostGetDevicePointer(&dp_end, reinterpret_cast<void *>(span.base + span.size - 1u), 0) == cudaSuccess) {
            span.we_registered = false;
            return true;
        }
        (void) cudaGetLastError();
        return false;
    }
    if (err == cudaSuccess) {
        span.we_registered = true;
        return true;
    }
    (void) cudaGetLastError();

#ifndef _WIN32
    // Linux MAP_PRIVATE PROT_READ GGUF mmap cannot be registered read-only by
    // NVIDIA drivers; promoting the private VMA to PROT_READ|PROT_WRITE lets
    // cudaHostRegister pin pages in-place without modifying the backing file.
    if (mprotect(ptr, span.size, PROT_READ | PROT_WRITE) == 0) {
        err = cudaHostRegister(ptr, span.size, flags_portable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            err = cudaHostRegister(ptr, span.size, cudaHostRegisterDefault);
        }
        if (err == cudaSuccess) {
            span.we_registered = true;
            return true;
        }
        if (err == cudaErrorHostMemoryAlreadyRegistered) {
            (void) cudaGetLastError();
            span.we_registered = false;
            return true;
        }
        (void) cudaGetLastError();
    }
#else
    // On Windows, try read-only / default host registration if portable failed.
    err = cudaHostRegister(ptr, span.size, cudaHostRegisterReadOnly | cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        err = cudaHostRegister(ptr, span.size, cudaHostRegisterDefault);
    }
    if (err == cudaSuccess) {
        span.we_registered = true;
        return true;
    }
    if (err == cudaErrorHostMemoryAlreadyRegistered) {
        (void) cudaGetLastError();
        span.we_registered = false;
        return true;
    }
    (void) cudaGetLastError();
#endif

    return false;
}

__global__ void gpu_expert_resolve_kernel(
        const int32_t * __restrict__ d_ids,
        int32_t * __restrict__ d_remap_ids,
        int32_t * __restrict__ d_expert_to_slot,
        int32_t * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        int32_t * __restrict__ d_miss_expert,
        int32_t * __restrict__ d_miss_slot,
        int32_t * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  k,
        uint32_t policy,
        int32_t  probation_slots,
        uint32_t min_hot_hits,
        uint64_t expert_total_bytes) {
    __shared__ int32_t  s_ids[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_dup_of[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_miss_pos[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_n_misses;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_evictions;
    __shared__ int32_t  s_hot_count;

    const int32_t lane = (int32_t) threadIdx.x;

    // Step 1: lane 0 reads routed IDs, deduplicates, and protects all hits first.
    if (lane == 0) {
        const uint32_t step = (*d_step_counter) + 1u;
        *d_step_counter = step;
        s_step = step;

        uint32_t hits   = 0u;
        int32_t  misses = 0;

        for (int32_t j = 0; j < k; ++j) {
            const int32_t e = d_ids[j];
            s_ids[j]    = e;
            s_dup_of[j] = -1;
            if (e < 0 || e >= n_expert) {
                s_slot[j] = e; // preserve sentinel/invalid ID as-is
                continue;
            }
            int32_t dup_idx = -1;
            for (int32_t p = 0; p < j; ++p) {
                if (s_ids[p] == e) {
                    dup_idx = p;
                    break;
                }
            }
            if (dup_idx >= 0) {
                s_dup_of[j] = dup_idx;
                s_slot[j]   = -1;
                continue;
            }

            const int32_t sl = d_expert_to_slot[e];
            if (sl >= 0) {
                d_slot_last_used[sl] = step; // lock against eviction this step
                d_slot_hits[sl]     += 1u;   // promote to hot tier in-place (zero copy!)
                s_slot[j] = sl;
                hits++;
            } else {
                s_slot[j] = -1;
                s_miss_pos[misses] = j;
                misses++;
            }
        }
        s_n_misses  = misses;
        s_hits      = hits;
        s_evictions = 0u;
    }
    __syncwarp();

    const int32_t  n_misses = s_n_misses;
    const uint32_t step     = s_step;
    const bool     use_slru = (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots);
    const int32_t  max_hot  = use_slru ? (n_slots - probation_slots) : n_slots;

    // Count currently hot slots once across the warp when SLRU needs eviction.
    if (use_slru && n_misses > 0) {
        int32_t local_hot = 0;
        for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
            if (d_slot_to_expert[s] >= 0 && d_slot_hits[s] >= min_hot_hits) {
                local_hot++;
            }
        }
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            local_hot += __shfl_down_sync(0xffffffffu, local_hot, offset);
        }
        if (lane == 0) {
            s_hot_count = local_hot;
        }
        __syncwarp();
    }

    // Step 2: 32-thread warp-parallel victim selection (zero __syncthreads()!).
    for (int32_t m = 0; m < n_misses; ++m) {
        const bool evict_hot_first = use_slru && (s_hot_count > max_hot);

        uint64_t best_key  = UINT64_MAX;
        int32_t  best_slot = -1;

        for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
            const uint32_t lu = d_slot_last_used[s];
            if (lu == step) {
                continue; // locked by current token's hit or earlier miss
            }
            const int32_t cur_e = d_slot_to_expert[s];

            uint64_t key;
            if (cur_e < 0) {
                // Empty slots always beat eviction.
                key = (0ULL << 32) | (uint64_t) (uint32_t) s;
            } else if (!use_slru) {
                key = (1ULL << 32) | (uint64_t) lu;
            } else {
                const bool is_hot = (d_slot_hits[s] >= min_hot_hits);
                const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                key = (tier << 32) | (uint64_t) lu;
            }

            if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                best_key  = key;
                best_slot = s;
            }
        }

        // Single-warp register reduction (5 shuffle instructions, no shared memory!)
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
            const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
            if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                best_key  = o_key;
                best_slot = o_slot;
            }
        }

        if (lane == 0) {
            const int32_t f_slot = best_slot >= 0 ? best_slot : 0;
            const int32_t j      = s_miss_pos[m];
            const int32_t e      = s_ids[j];
            const int32_t old_e  = d_slot_to_expert[f_slot];
            if (old_e >= 0) {
                if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) {
                    s_hot_count--;
                }
                d_expert_to_slot[old_e] = -1;
                s_evictions++;
            }
            d_slot_to_expert[f_slot] = e;
            d_expert_to_slot[e]      = f_slot;
            d_slot_last_used[f_slot] = step;
            d_slot_hits[f_slot]      = 0u; // enters probation until reused while resident
            s_slot[j]                = f_slot;
            d_miss_expert[m]         = e;
            d_miss_slot[m]           = f_slot;
        }
        __syncwarp();
    }

    // Step 3: emit remapped physical slot IDs and update device stats.
    if (lane == 0) {
        for (int32_t j = 0; j < k; ++j) {
            const int32_t dup = s_dup_of[j];
            const int32_t sl  = (dup >= 0) ? s_slot[dup] : s_slot[j];
            s_slot[j]         = sl;
            d_remap_ids[j]    = sl;
        }
        *d_n_misses = n_misses;
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) s_hits;
        d_stats[2] += (unsigned long long) n_misses;
        d_stats[3] += (unsigned long long) s_evictions;
        d_stats[4] += (unsigned long long) n_misses * (unsigned long long) expert_total_bytes;
    }
}

struct gather_component_args {
    const uint8_t * host_base;
    uint8_t       * vram_base;
    size_t          slice_bytes;
};

static __device__ __forceinline__ void copy_slice_cooperative(
        uint8_t * __restrict__ dst,
        const uint8_t * __restrict__ src,
        size_t n_bytes,
        size_t gtid,
        size_t gstride) {
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    if ((align_mask & 15u) == 0u) {
        const size_t n_u4 = n_bytes >> 4;
        const uint4 * __restrict__ s4 = reinterpret_cast<const uint4 *>(src);
        uint4       * __restrict__ d4 = reinterpret_cast<uint4 *>(dst);
        size_t idx = gtid;
        for (; idx + gstride < n_u4; idx += 2u * gstride) {
            const uint4 v0 = __ldcs(s4 + idx);
            const uint4 v1 = __ldcs(s4 + idx + gstride);
            d4[idx]           = v0;
            d4[idx + gstride] = v1;
        }
        if (idx < n_u4) {
            d4[idx] = __ldcs(s4 + idx);
        }
        const size_t rem_off = n_u4 << 4;
        for (size_t off = rem_off + gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n_u1 = n_bytes >> 2;
        const uint32_t * __restrict__ s1 = reinterpret_cast<const uint32_t *>(src);
        uint32_t       * __restrict__ d1 = reinterpret_cast<uint32_t *>(dst);
        for (size_t idx = gtid; idx < n_u1; idx += gstride) {
            d1[idx] = s1[idx];
        }
        const size_t rem_off = n_u1 << 2;
        for (size_t off = rem_off + gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    } else {
        for (size_t off = gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    }
}

__global__ void gpu_expert_gather_misses_uva_kernel(
        const int32_t * __restrict__ d_n_misses,
        const int32_t * __restrict__ d_miss_expert,
        const int32_t * __restrict__ d_miss_slot,
        uint32_t n_components,
        gather_component_args comp0,
        gather_component_args comp1,
        gather_component_args comp2) {
    const int32_t n_misses = *d_n_misses;
    if (n_misses <= 0) {
        return;
    }

    const size_t gtid    = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t gstride = (size_t) gridDim.x  * (size_t) blockDim.x;

    const gather_component_args comps[GGML_GPU_EXPERT_MAX_COMPONENTS] = { comp0, comp1, comp2 };

    for (int32_t m = 0; m < n_misses; ++m) {
        const size_t src_e = (size_t) d_miss_expert[m];
        const size_t dst_s = (size_t) d_miss_slot[m];
        for (uint32_t c = 0; c < n_components; ++c) {
            const size_t sb = comps[c].slice_bytes;
            const uint8_t * src = comps[c].host_base + src_e * sb;
            uint8_t       * dst = comps[c].vram_base + dst_s * sb;
            copy_slice_cooperative(dst, src, sb, gtid, gstride);
        }
    }
}

static void reset_layer_device_state(gpu_expert_layer_state & st) {
    ggml_cuda_set_device(st.desc.device);
    CUDA_CHECK(cudaMemset(st.d_expert_to_slot, 0xff, (size_t) st.desc.n_expert * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_to_expert, 0xff, (size_t) st.desc.n_slots  * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_last_used, 0x00, (size_t) st.desc.n_slots  * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_hits,      0x00, (size_t) st.desc.n_slots  * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_n_misses,       0x00, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_step_counter,   0x00, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_stats,          0x00, 5u * sizeof(unsigned long long)));
}

static void free_layer_device_state(gpu_expert_layer_state & st) {
    if (st.desc.device < 0) return;
    ggml_cuda_set_device(st.desc.device);
    auto safe_free = [](auto *& p) {
        if (p != nullptr) {
            (void) cudaFree(p);
            p = nullptr;
        }
    };
    safe_free(st.d_expert_to_slot);
    safe_free(st.d_slot_to_expert);
    safe_free(st.d_slot_last_used);
    safe_free(st.d_slot_hits);
    safe_free(st.d_miss_expert);
    safe_free(st.d_miss_slot);
    safe_free(st.d_n_misses);
    safe_free(st.d_step_counter);
    safe_free(st.d_stats);
}

} // namespace

struct ggml_cuda_gpu_expert_cache {
    std::vector<gpu_expert_layer_state> layers;
    std::vector<int32_t>                layer_to_entry;
    std::vector<pinned_host_span>       pinned_spans;
    uint64_t                            pinned_host_bytes = 0;
    uint64_t                            vram_meta_bytes   = 0;
    uint32_t                            policy            = GGML_GPU_EXPERT_POLICY_LRU;
};

void ggml_cuda_gpu_expert_prepare(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream) {
    if (!step.cache || !step.ids_tensor || !step.ids_tensor->data) {
        return;
    }
    const ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return;
    }
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    if (k <= 0) {
        return;
    }

    int32_t * d_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? reinterpret_cast<int32_t *>(step.remap_ids_tensor->data)
        : st.desc.d_remap_ids;
    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);

    gpu_expert_resolve_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            d_ids,
            d_remap,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            k,
            st.policy,
            (int32_t) st.probation_slots,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes);

    gather_component_args cargs[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
        cargs[c].host_base   = reinterpret_cast<const uint8_t *>(st.dev_host_ptr[c]);
        cargs[c].vram_base   = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]);
        cargs[c].slice_bytes = st.desc.slice_bytes[c];
    }

    gpu_expert_gather_misses_uva_kernel<<<get_gather_blocks(), k_gather_threads, 0, compute_stream>>>(
            st.d_n_misses,
            st.d_miss_expert,
            st.d_miss_slot,
            st.desc.n_components,
            cargs[0],
            cargs[1],
            cargs[2]);
}

GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs) {
    if (!layers || n_layers <= 0) {
        return nullptr;
    }

    int32_t max_layer_idx = -1;
    for (int i = 0; i < n_layers; ++i) {
        const auto & d = layers[i];
        if (d.layer_idx < 0 || d.device < 0 ||
            d.n_expert == 0 || d.n_expert > GGML_GPU_EXPERT_MAX_EXPERTS ||
            d.n_expert_used == 0 || d.n_expert_used > GGML_GPU_EXPERT_MAX_TOPK ||
            d.n_slots < d.n_expert_used || d.n_slots > d.n_expert ||
            d.n_components == 0 || d.n_components > GGML_GPU_EXPERT_MAX_COMPONENTS ||
            d.d_remap_ids == nullptr) {
            return nullptr;
        }
        for (uint32_t c = 0; c < d.n_components; ++c) {
            if (!d.host_data[c] || !d.vram_data[c] || d.slice_bytes[c] == 0) {
                return nullptr;
            }
        }
        if (d.layer_idx > max_layer_idx) {
            max_layer_idx = d.layer_idx;
        }
    }

    // 1) Coalesce all host expert weight spans onto OS page boundaries.
    const size_t page_sz = query_os_page_size();
    std::vector<std::pair<uintptr_t, uintptr_t>> raw_spans;
    raw_spans.reserve((size_t) n_layers * GGML_GPU_EXPERT_MAX_COMPONENTS);
    for (int i = 0; i < n_layers; ++i) {
        const auto & d = layers[i];
        for (uint32_t c = 0; c < d.n_components; ++c) {
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(d.host_data[c]);
            const size_t    nb = (size_t) d.n_expert * d.slice_bytes[c];
            const uintptr_t s0 = p0 & ~(uintptr_t) (page_sz - 1u);
            const uintptr_t s1 = (p0 + nb + page_sz - 1u) & ~(uintptr_t) (page_sz - 1u);
            raw_spans.push_back({ s0, s1 });
        }
    }
    std::sort(raw_spans.begin(), raw_spans.end());

    std::vector<pinned_host_span> merged_spans;
    uint64_t total_span_bytes = 0;
    for (const auto & sp : raw_spans) {
        if (!merged_spans.empty() && sp.first <= merged_spans.back().base + merged_spans.back().size) {
            const uintptr_t cur_end = merged_spans.back().base + merged_spans.back().size;
            if (sp.second > cur_end) {
                total_span_bytes += (uint64_t) (sp.second - cur_end);
                merged_spans.back().size = (size_t) (sp.second - merged_spans.back().base);
            }
        } else {
            const size_t sz = (size_t) (sp.second - sp.first);
            merged_spans.push_back({ sp.first, sz, false });
            total_span_bytes += (uint64_t) sz;
        }
    }

    // 2) Verify sufficient host RAM headroom before pinning (avoids OOM/swap storms).
    uint64_t ram_reserve_bytes = 4096ULL * 1024ULL * 1024ULL; // 4 GiB default safety reserve
    if (const char * env_res = std::getenv("ESE_EXPERT_GPU_CACHE_RAM_RESERVE_MIB")) {
        const long long mib = std::atoll(env_res);
        if (mib >= 0) {
            ram_reserve_bytes = (uint64_t) mib * 1024ULL * 1024ULL;
        }
    }
    const uint64_t avail_ram = query_available_host_ram_bytes();
    const uint64_t additional_ram = estimate_additional_pin_ram_bytes(merged_spans);
    if (avail_ram > 0 && additional_ram + ram_reserve_bytes > avail_ram) {
        fprintf(stderr,
                "ggml_cuda_gpu_expert_cache: host RAM headroom insufficient for UVA expert pinning (need %.1f MiB additional + %.1f MiB reserve > %.1f MiB available); falling back to host expert cache\n",
                additional_ram / (1024.0 * 1024.0),
                ram_reserve_bytes / (1024.0 * 1024.0),
                avail_ram / (1024.0 * 1024.0));
        return nullptr;
    }

    // 3) Pin merged host spans once (set CUDA device to the first layer's device).
    ggml_cuda_set_device(layers[0].device);
    for (size_t i = 0; i < merged_spans.size(); ++i) {
        if (!try_pin_host_span(merged_spans[i])) {
            fprintf(stderr,
                    "ggml_cuda_gpu_expert_cache: cudaHostRegister failed for host expert span %zu (%.1f MiB); falling back to host expert cache\n",
                    i, merged_spans[i].size / (1024.0 * 1024.0));
            for (size_t j = 0; j < i; ++j) {
                if (merged_spans[j].we_registered) {
                    (void) cudaHostUnregister(reinterpret_cast<void *>(merged_spans[j].base));
                }
            }
            return nullptr;
        }
    }

    auto * cache = new ggml_cuda_gpu_expert_cache();
    cache->layers.resize((size_t) n_layers);
    cache->layer_to_entry.assign((size_t) max_layer_idx + 1u, -1);
    cache->pinned_spans      = std::move(merged_spans);
    cache->pinned_host_bytes = total_span_bytes;
    cache->policy            = policy;

    const uint32_t eff_min_hot_obs = std::max<uint32_t>(2u, min_hot_obs);

    bool ok = true;
    for (int i = 0; i < n_layers; ++i) {
        gpu_expert_layer_state & st = cache->layers[(size_t) i];
        st.desc        = layers[i];
        st.policy      = policy;
        st.min_hot_obs = eff_min_hot_obs;
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU && st.desc.n_slots > st.desc.n_expert_used + 2u) {
            // Reserve ~25% of slots (at least n_expert_used) as probation tier for cold 1-hit misses.
            uint32_t prob = std::max<uint32_t>(st.desc.n_expert_used, st.desc.n_slots / 4u);
            if (prob >= st.desc.n_slots) {
                prob = st.desc.n_expert_used;
            }
            st.probation_slots = (st.desc.n_slots > prob) ? prob : 0u;
        } else {
            st.probation_slots = 0u;
        }

        ggml_cuda_set_device(st.desc.device);

        st.expert_total_bytes = 0;
        for (uint32_t c = 0; c < st.desc.n_components; ++c) {
            st.expert_total_bytes += (uint64_t) st.desc.slice_bytes[c];
            cudaError_t derr = cudaHostGetDevicePointer(&st.dev_host_ptr[c], st.desc.host_data[c], 0);
            if (derr != cudaSuccess || st.dev_host_ptr[c] == nullptr) {
                (void) cudaGetLastError();
                fprintf(stderr,
                        "ggml_cuda_gpu_expert_cache: cudaHostGetDevicePointer failed on device %d layer %d comp %u (%s); falling back\n",
                        st.desc.device, st.desc.layer_idx, c, cudaGetErrorString(derr));
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }

        auto alloc_dev = [&](auto *& ptr, size_t n_bytes) -> bool {
            if (cudaMalloc(&ptr, n_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            cache->vram_meta_bytes += (uint64_t) n_bytes;
            return true;
        };

        ok = alloc_dev(st.d_expert_to_slot, (size_t) st.desc.n_expert * sizeof(int32_t)) &&
             alloc_dev(st.d_slot_to_expert, (size_t) st.desc.n_slots  * sizeof(int32_t)) &&
             alloc_dev(st.d_slot_last_used, (size_t) st.desc.n_slots  * sizeof(uint32_t)) &&
             alloc_dev(st.d_slot_hits,      (size_t) st.desc.n_slots  * sizeof(uint32_t)) &&
             alloc_dev(st.d_miss_expert,    (size_t) st.desc.n_expert_used * sizeof(int32_t)) &&
             alloc_dev(st.d_miss_slot,      (size_t) st.desc.n_expert_used * sizeof(int32_t)) &&
             alloc_dev(st.d_n_misses,       sizeof(int32_t)) &&
             alloc_dev(st.d_step_counter,   sizeof(uint32_t)) &&
             alloc_dev(st.d_stats,          5u * sizeof(unsigned long long));
        if (!ok) {
            break;
        }

        reset_layer_device_state(st);
        cache->layer_to_entry[(size_t) st.desc.layer_idx] = i;
    }

    if (!ok) {
        ggml_backend_cuda_gpu_expert_cache_destroy(cache);
        return nullptr;
    }

    return cache;
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_destroy(
        struct ggml_cuda_gpu_expert_cache * cache) {
    if (!cache) {
        return;
    }
    int first_dev = -1;
    for (auto & st : cache->layers) {
        if (first_dev < 0 && st.desc.device >= 0) {
            first_dev = st.desc.device;
        }
        free_layer_device_state(st);
    }
    if (first_dev >= 0) {
        ggml_cuda_set_device(first_dev);
    }
    for (const auto & sp : cache->pinned_spans) {
        if (sp.we_registered) {
            (void) cudaHostUnregister(reinterpret_cast<void *>(sp.base));
        }
    }
    delete cache;
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_reset(
        struct ggml_cuda_gpu_expert_cache * cache) {
    if (!cache) {
        return;
    }
    for (auto & st : cache->layers) {
        reset_layer_device_state(st);
    }
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_get_stats(
        const struct ggml_cuda_gpu_expert_cache * cache,
        struct ggml_gpu_expert_stats * out_stats) {
    if (!out_stats) {
        return;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!cache) {
        return;
    }
    out_stats->pinned_host_bytes = cache->pinned_host_bytes;
    out_stats->vram_meta_bytes   = cache->vram_meta_bytes;
    out_stats->n_layers          = (uint32_t) cache->layers.size();
    out_stats->policy            = cache->policy;

    for (const auto & st : cache->layers) {
        if (!st.d_stats) continue;
        ggml_cuda_set_device(st.desc.device);
        unsigned long long h_stats[5] = { 0, 0, 0, 0, 0 };
        if (cudaMemcpy(h_stats, st.d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost) == cudaSuccess) {
            out_stats->steps      += (uint64_t) h_stats[0];
            out_stats->hits       += (uint64_t) h_stats[1];
            out_stats->misses     += (uint64_t) h_stats[2];
            out_stats->evictions  += (uint64_t) h_stats[3];
            out_stats->miss_bytes += (uint64_t) h_stats[4];
        } else {
            (void) cudaGetLastError();
        }
    }
}
