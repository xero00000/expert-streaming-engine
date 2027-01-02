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
#ifdef _MSC_VER
#include <intrin.h>
#endif
#else
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif
#endif

#include "expert-cache-gpu.cuh"
#include "../ggml-qat.h"
#include "../ggml-qat-impl.h"
#include "../iqk/iqk_mul_mat.h"
#include "mmq.cuh"
#include "mmq_id.cuh"
#include "mmvq.cuh"
#include "nvfp4.cuh"
#include "quantize_id.cuh"
#include "unary.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <mma.h>
#include <cstring>
#include <string>
#include <unordered_map>

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define ESE_CUDA_GRAPH_CONDITIONAL 1
using ese_cond_handle_t = cudaGraphConditionalHandle;
#else
#define ESE_CUDA_GRAPH_CONDITIONAL 0
using ese_cond_handle_t = unsigned long long;
#endif

namespace {

struct ese_cond_capture {
    ese_cond_handle_t handle = 0ULL;
    void *            graph  = nullptr;
};

static __device__ __forceinline__ void ese_set_graph_conditional(ese_cond_handle_t handle, unsigned int val) {
#if ESE_CUDA_GRAPH_CONDITIONAL
    if (handle != (cudaGraphConditionalHandle) 0) {
        cudaGraphSetConditional(handle, val);
    }
#else
    (void) handle;
    (void) val;
#endif
}

static bool ese_cuda_graph_conditional_enabled(int device) {
#if ESE_CUDA_GRAPH_CONDITIONAL
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    static std::atomic<int8_t> cached[GGML_CUDA_MAX_DEVICES];
    const int8_t cur = cached[device].load(std::memory_order_relaxed);
    if (cur != 0) {
        return cur > 0;
    }
    bool en_dev = false;
    const char * dis = std::getenv("ESE_DISABLE_GRAPH_CONDITIONAL");
    if (dis == nullptr || std::strcmp(dis, "1") != 0) {
        int driver_ver = 0;
        if (cudaDriverGetVersion(&driver_ver) == cudaSuccess && driver_ver >= 12040) {
            const char * en = std::getenv("ESE_GRAPH_CONDITIONAL");
            if (en != nullptr) {
                en_dev = (std::strcmp(en, "1") == 0);
            } else {
                // On Ampere/Ada (sm_80..89), CUDA Graph conditional sub-graph launch adds ~6-8 us
                // of GPU Front-End dispatch latency, which exceeds our ~1.2 us flat early-exit gather
                // kernel on aux_stream. Default ON for Hopper/Blackwell (sm_90+) and opt-in on sm_8x.
                const auto & info = ggml_cuda_info();
                if (device < info.device_count) {
                    const int cc = info.devices[device].cc;
                    en_dev = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 900;
                }
            }
        }
    }
    cached[device].store(en_dev ? int8_t(1) : int8_t(-1), std::memory_order_relaxed);
    return en_dev;
#else
    (void) device;
    return false;
#endif
}

static ese_cond_capture ese_try_create_stream_cond_handle(cudaStream_t stream, int device) {
    ese_cond_capture out;
#if ESE_CUDA_GRAPH_CONDITIONAL
    if (!ese_cuda_graph_conditional_enabled(device)) {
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
    (void) device;
#endif
    return out;
}

static bool ese_try_add_conditional_kernel_node(
        cudaStream_t stream,
        const ese_cond_capture & cap,
        dim3 grid_dim,
        dim3 block_dim,
        size_t shared_mem_bytes,
        void * kernel_fn,
        void ** kernel_params) {
#if ESE_CUDA_GRAPH_CONDITIONAL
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

} // namespace
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t k_resolve_threads = WARP_SIZE; // 1 warp = 32 threads, zero __syncthreads()!
constexpr uint32_t k_gather_blocks   = 64u;
constexpr uint32_t k_gather_threads  = 256u;
constexpr uint32_t k_stats_len       = 16u;
constexpr int32_t  k_max_pred_k      = 32;

static bool is_lfu_slru_enabled() {
    static const bool enabled = []() -> bool {
        const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_LFU");
        return !(e != nullptr && std::strcmp(e, "1") == 0);
    }();
    return enabled;
}

static int get_lookahead_mode() {
    static const int mode = []() -> int {
        const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD");
        if (e && e[0]) {
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) {
                return 0;
            }
            if (std::strcmp(e, "probe") == 0 || std::strcmp(e, "2") == 0) {
                return 2;
            }
            return 1;
        }
        // Unset = auto mode: graph builders emit PREFETCH_LOOKAHEAD steps only on
        // constrained-cache layers where confidence-gated prefetch is empirically profitable.
        return 1;
    }();
    return mode;
}

static float get_lookahead_conf_thresh() {
    static const float thresh = []() -> float {
        const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_CONF");
        if (!e || !e[0]) {
            return 0.25f;
        }
        const float v = std::strtof(e, nullptr);
        if (v <= 0.0f) return 0.0f;
        if (v >= 0.99f) return 0.99f;
        return v;
    }();
    return thresh;
}

static int32_t get_lookahead_k(int32_t n_expert, int32_t n_expert_used, bool probe_mode) {
    if (probe_mode) {
        return std::min<int32_t>(24, n_expert);
    }
    static const int32_t env_k = []() -> int32_t {
        const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_K");
        if (!e || !e[0]) return 0;
        const int v = std::atoi(e);
        return (v >= 1 && v <= k_max_pred_k) ? (int32_t) v : 0;
    }();
    const int32_t def_k = n_expert_used > 0 ? n_expert_used : 8;
    const int32_t eff_k = env_k > 0 ? env_k : def_k;
    return std::min<int32_t>(std::min<int32_t>(eff_k, k_max_pred_k), n_expert);
}

static int32_t get_lookahead_max_pf(uint64_t expert_total_bytes, uint32_t step_hint) {
    GGML_UNUSED(expert_total_bytes);
    static const int32_t env_max = []() -> int32_t {
        const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_MAX");
        if (!e || !e[0]) return -1;
        const int v = std::atoi(e);
        return (v >= 0 && v <= 16) ? (int32_t) v : -1;
    }();
    if (env_max >= 0) {
        return env_max;
    }
    if (step_hint > 0u) {
        return std::min<int32_t>(12, (int32_t) step_hint);
    }
    return 1;
}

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

// Overlapped UVA gathers on aux_stream (concurrent with Attention / DeltaNet / Shared FFN)
// use far fewer CTAs (default 8 = ~12% of an RTX 3080) so they saturate PCIe 4.0 x16 without
// starving compute_stream's SMs!
static uint32_t get_overlap_gather_blocks() {
    static const uint32_t cached = []() -> uint32_t {
        if (const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_OVERLAP_BLOCKS")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 256) return (uint32_t) v;
        }
        return 8u;
    }();
    return cached;
}

static bool is_l2_exclusive_enabled() {
    static const bool cached = []() -> bool {
        if (const char * e = std::getenv("ESE_EXPERT_L2_EXCLUSIVE")) {
            return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
        }
        return true;
    }();
    return cached;
}

static bool is_l2_unified_enabled() {
    static const bool cached = []() -> bool {
        if (const char * e = std::getenv("ESE_EXPERT_L2_UNIFIED")) {
            return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
        }
        return true;
    }();
    return cached;
}

// 0 = disabled (force hardware DMA bounce), 1 = auto (graphed mailbox when expert <= 2 MiB;
// full-duplex hardware DMA copy engine for huge Q8_0/BF16 experts > 2 MiB), 2 = force graphed mailbox.
static int get_bounce_graph_mode() {
    if (const char * e = std::getenv("ESE_EXPERT_BOUNCE_GRAPH")) {
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0) return 2;
        if (std::strcmp(e, "auto") == 0) return 1;
    }
    return 1;
}

static bool should_enable_bounce_graph(size_t max_expert_bytes) {
    const int mode = get_bounce_graph_mode();
    if (mode == 0) return false;
    if (mode == 2) return true;
    return max_expert_bytes <= (32ULL << 20);
}

// 0 = disabled, 1 = auto (enabled on slow-PCIe GPUs < 8.0 GB/s), 2 = force on all devices.
static int get_hybrid_cpu_mode() {
    static const int cached = []() -> int {
        if (const char * e = std::getenv("ESE_EXPERT_HYBRID_CPU")) {
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
            if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0) return 2;
        }
        return 1;
    }();
    return cached;
}

static uint32_t get_hybrid_promote_freq() {
    static const uint32_t cached = []() -> uint32_t {
        if (const char * e = std::getenv("ESE_EXPERT_HYBRID_PROMOTE_FREQ")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 255) return (uint32_t) v;
        }
        return 4u; // cold misses (freq < 4) compute on CPU with 0 PCIe weight transfer & 0 L1 eviction!
    }();
    return cached;
}

static int32_t get_l2_cross_prefetch_k(size_t max_expert_bytes) {
    if (const char * e = std::getenv("ESE_EXPERT_L2_CROSS_PREFETCH")) {
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) {
            return 0;
        }
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0) {
            if (const char * ke = std::getenv("ESE_EXPERT_L2_CROSS_PREFETCH_K")) {
                const int v = std::atoi(ke);
                if (v >= 1 && v <= 4) return (int32_t) v;
            }
            return 2;
        }
    }
    if (const char * ke = std::getenv("ESE_EXPERT_L2_CROSS_PREFETCH_K")) {
        const int v = std::atoi(ke);
        if (v >= 0 && v <= 4) return (int32_t) v;
    }
    return (max_expert_bytes <= (2ULL << 20)) ? 2 : 1;
}

static double measure_device_h2d_gbps(int dev) {
    ggml_cuda_set_device(dev);
    constexpr size_t k_probe_bytes = 4ULL << 20; // 4 MiB (< 2 ms probe)
    void * h_buf = nullptr;
    void * d_buf = nullptr;
    if (cudaHostAlloc(&h_buf, k_probe_bytes, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return 16.0;
    }
    if (cudaMalloc(&d_buf, k_probe_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(h_buf);
        return 16.0;
    }
    std::memset(h_buf, 0, k_probe_bytes);
    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    double gbps = 16.0;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreate(&ev0) == cudaSuccess &&
        cudaEventCreate(&ev1) == cudaSuccess) {
        (void) cudaMemcpyAsync(d_buf, h_buf, k_probe_bytes, cudaMemcpyHostToDevice, st);
        (void) cudaStreamSynchronize(st);
        (void) cudaEventRecord(ev0, st);
        for (int r = 0; r < 3; ++r) {
            (void) cudaMemcpyAsync(d_buf, h_buf, k_probe_bytes, cudaMemcpyHostToDevice, st);
        }
        (void) cudaEventRecord(ev1, st);
        (void) cudaEventSynchronize(ev1);
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.01f) {
            gbps = ((double) (3ULL * k_probe_bytes) / 1e9) / ((double) ms / 1e3);
        }
    }
    if (ev0) (void) cudaEventDestroy(ev0);
    if (ev1) (void) cudaEventDestroy(ev1);
    if (st)  (void) cudaStreamDestroy(st);
    (void) cudaFree(d_buf);
    (void) cudaFreeHost(h_buf);
    return gbps;
}

// Dynamic CUDA Driver Stream Memory Operation loader (cuStreamWaitValue32_v2).
// Allows the GPU front-end command processor to await a pinned UVA host reply flag
// inside an unbroken CUDA Graph with 0 SM occupancy and 0 kernel-launch latency!
static bool ese_try_stream_wait_value32_eq(cudaStream_t stream, uint64_t dev_addr, uint32_t value) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(__linux__)
    using cu_wait_fn_t = int (*)(void *, uint64_t, uint32_t, unsigned int);
    static cu_wait_fn_t fn = []() -> cu_wait_fn_t {
        if (const char * e = std::getenv("ESE_EXPERT_NO_STREAM_MEMOP")) {
            if (std::strcmp(e, "1") == 0) return nullptr;
        }
        void * sym = ::dlsym(RTLD_DEFAULT, "cuStreamWaitValue32_v2");
        if (!sym) {
            void * h = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (h) {
                sym = ::dlsym(h, "cuStreamWaitValue32_v2");
            }
        }
        return reinterpret_cast<cu_wait_fn_t>(sym);
    }();
    if (!fn || dev_addr == 0ULL) {
        return false;
    }
    constexpr unsigned int k_cu_stream_wait_value_eq = 0x1u;
    const int rc = fn(reinterpret_cast<void *>(stream), dev_addr, value, k_cu_stream_wait_value_eq);
    return rc == 0;
#else
    (void) stream; (void) dev_addr; (void) value;
    return false;
#endif
}

// Minimum relative logit margin for speculative lookahead prefetch of an L3 NVMe expert
// (in 3-tier mode when L2 is active). Default 1.01f = strict L2-only zero-waste lookahead
// so expensive NVMe reads are never wasted on mispredicted experts!
static float get_lookahead_l3_conf_thresh() {
    if (const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_L3_CONF")) {
        if (e[0] != '\0') {
            return (float) std::atof(e);
        }
    }
    return 1.01f;
}

struct pinned_host_span {
    uintptr_t base         = 0;
    size_t    size         = 0;
    bool      we_registered = false;
};

struct gpu_expert_layer_state;

// Unified Global Stride-Bucketed Pinned RAM L2 Pool:
// Layers sharing an identical expert slot_stride share one contiguous pinned slab with
// global LFU-SLRU replacement! Automatically concentrates L2 capacity onto active encoder
// layers during multi-ubatch prefill AND onto high-entropy layers during decode with 0% waste.
struct l2_ram_pool {
    uint32_t              n_slots         = 0;
    uint32_t              used_slots      = 0;
    uint32_t              probation_slots = 0;
    uint32_t              hot_count       = 0;
    uint32_t              step            = 0;
    uint32_t              n_bucket_layers = 0;
    uint64_t              dma_gen         = 1;
    size_t                slot_stride     = 0;
    uint8_t             * h_slab          = nullptr; // cudaHostAllocPortable|Mapped contiguous pinned L2 slab
    uint64_t              dev_slab_ptr    = 0ULL;    // UVA GPU device pointer to h_slab (for zero-copy graphed gather)
    std::vector<int32_t>  slot_to_layer;             // [n_slots], entry index in layers_vec (-1 = empty)
    std::vector<int32_t>  slot_to_expert;            // [n_slots], logical expert ID (-1 = empty)
    std::vector<uint32_t> slot_last_used;            // [n_slots]
    std::vector<uint32_t> slot_hits;                 // [n_slots], 0 = probation, >=1 = hot
    std::vector<int8_t>   slot_dma_dev;              // [n_slots], CUDA device of last DMA (-1 = none/CPU)
    std::vector<int8_t>   slot_dma_sid;              // [n_slots], stream_id 0 or 1
    std::vector<uint64_t> slot_dma_gen;              // [n_slots], generation on (slot_dma_dev, slot_dma_sid)
    std::vector<uint8_t>  slot_dma_is_d2h;           // [n_slots], 1 if last DMA was victim D2H write
    std::vector<uint32_t> slot_cpu_pin;              // [n_slots], >0 while hybrid CPU worker reads slot (protected by mu)
    std::vector<uint8_t>  slot_cross_prefetched;     // [n_slots], 1 if loaded by L->L+1 NVMe->L2 prefetch & not yet hit
    std::atomic<uint64_t> * p_cross_pf_hits = nullptr;
    cudaEvent_t           ev_dma[GGML_CUDA_MAX_DEVICES][2]    = {};
    uint64_t              ev_gen[GGML_CUDA_MAX_DEVICES][2]    = {};
    uint64_t              ev_synced[GGML_CUDA_MAX_DEVICES][2] = {};
    std::vector<uint8_t>  prefill_layer_seen;        // [layers_vec->size()]
    uint32_t              n_prefill_layers_seen = 0;
    std::vector<gpu_expert_layer_state> * layers_vec = nullptr;
    std::mutex            mu;

    bool active() const { return n_slots > 0u && h_slab != nullptr; }

    void poll_events_locked() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            for (int sid = 0; sid < 2; ++sid) {
                if (ev_dma[d][sid] != nullptr && ev_gen[d][sid] > ev_synced[d][sid]) {
                    cudaError_t q = cudaEventQuery(ev_dma[d][sid]);
                    if (q == cudaSuccess) {
                        ev_synced[d][sid] = ev_gen[d][sid];
                    } else if (q != cudaErrorNotReady) {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
    }

    bool slot_dma_idle_locked(uint32_t s) const {
        const int d = (int) slot_dma_dev[s];
        if (d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return true;
        }
        const int sid = (int) slot_dma_sid[s];
        return slot_dma_gen[s] <= ev_synced[d][sid];
    }

    bool ensure_slot_writable_locked(int32_t slot, bool allow_sync, int cur_dev) {
        if (slot < 0 || (uint32_t) slot >= n_slots) {
            return false;
        }
        const int d = (int) slot_dma_dev[(size_t) slot];
        if (d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return true;
        }
        const int sid = (int) slot_dma_sid[(size_t) slot];
        if (slot_dma_gen[(size_t) slot] <= ev_synced[d][sid]) {
            return true;
        }
        if (ev_dma[d][sid] == nullptr) {
            ev_synced[d][sid] = ev_gen[d][sid];
            return true;
        }
        cudaError_t q = cudaEventQuery(ev_dma[d][sid]);
        if (q == cudaSuccess) {
            ev_synced[d][sid] = ev_gen[d][sid];
            return true;
        }
        if (q == cudaErrorNotReady) {
            if (!allow_sync) {
                return false;
            }
            if (cur_dev >= 0 && d != cur_dev) {
                ggml_cuda_set_device(d);
            }
            CUDA_CHECK(cudaEventSynchronize(ev_dma[d][sid]));
            ev_synced[d][sid] = ev_gen[d][sid];
            if (cur_dev >= 0 && d != cur_dev) {
                ggml_cuda_set_device(cur_dev);
            }
            return true;
        }
        (void) cudaGetLastError();
        return false;
    }

    // ESE v3.0 R7a: Compact 64-bit SWAR 4-bit Count-Min Sketch (1024 counters = 512 B)
    // with bit-parallel halving decay every 4096 observations to filter one-shot L2 scan pollution.
    uint64_t cms_sketch[64] = {};
    uint32_t cms_ops        = 0u;

    uint32_t cms_touch_locked(int32_t layer_entry, int32_t expert) {
        if ((++cms_ops & 4095u) == 0u) {
            for (int i = 0; i < 64; ++i) {
                cms_sketch[i] = (cms_sketch[i] >> 1) & 0x7777777777777777ULL;
            }
        }
        const uint32_t h1 = (((uint32_t) layer_entry * 2654435761u) ^ ((uint32_t) expert * 2246822519u)) & 1023u;
        const uint32_t h2 = (((uint32_t) layer_entry * 3266489917u) ^ ((uint32_t) expert * 668265263u))  & 1023u;
        auto inc_nibble = [&](uint32_t h) -> uint32_t {
            uint64_t & w = cms_sketch[h >> 4];
            const uint32_t sh = (h & 15u) << 2;
            uint32_t c = (uint32_t) ((w >> sh) & 0xFULL);
            if (c < 15u) {
                c++;
                w = (w & ~(0xFULL << sh)) | ((uint64_t) c << sh);
            }
            return c;
        };
        const uint32_t c1 = inc_nibble(h1);
        const uint32_t c2 = inc_nibble(h2);
        return c1 < c2 ? c1 : c2;
    }

    uint32_t cms_estimate_locked(int32_t layer_entry, int32_t expert) const {
        const uint32_t h1 = (((uint32_t) layer_entry * 2654435761u) ^ ((uint32_t) expert * 2246822519u)) & 1023u;
        const uint32_t h2 = (((uint32_t) layer_entry * 3266489917u) ^ ((uint32_t) expert * 668265263u))  & 1023u;
        const uint32_t c1 = (uint32_t) ((cms_sketch[h1 >> 4] >> ((h1 & 15u) << 2)) & 0xFULL);
        const uint32_t c2 = (uint32_t) ((cms_sketch[h2 >> 4] >> ((h2 & 15u) << 2)) & 0xFULL);
        return c1 < c2 ? c1 : c2;
    }

    cudaEvent_t ensure_event_locked(int dev, int sid) {
        if (ev_dma[dev][sid] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[dev][sid], cudaEventDisableTiming));
        }
        return ev_dma[dev][sid];
    }

    void cleanup(int first_dev) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            bool set = false;
            for (int sid = 0; sid < 2; ++sid) {
                if (ev_dma[d][sid] != nullptr) {
                    if (!set) {
                        ggml_cuda_set_device(d);
                        set = true;
                    }
                    if (ev_gen[d][sid] > ev_synced[d][sid]) {
                        (void) cudaEventSynchronize(ev_dma[d][sid]);
                        ev_synced[d][sid] = ev_gen[d][sid];
                    }
                    (void) cudaEventDestroy(ev_dma[d][sid]);
                    ev_dma[d][sid] = nullptr;
                }
            }
        }
        if (first_dev >= 0) {
            ggml_cuda_set_device(first_dev);
        }
        if (h_slab != nullptr) {
            (void) cudaFreeHost(h_slab);
            h_slab  = nullptr;
            n_slots = 0u;
        }
    }

    // Defined after gpu_expert_layer_state:
    void detach_slot_locked(int32_t s2);
    int32_t select_victim_locked(bool skip_inflight, int32_t cur_layer_entry, const uint8_t * protect_experts, bool prefill_mode);
    void reset_layer_locked(int32_t layer_entry);
};

struct l2_ram_tier {
    l2_ram_pool         * pool            = nullptr;
    int32_t               layer_entry     = -1;
    uint32_t              n_slots         = 0; // nominal per-layer share (used for initial ubatch-0 quota)
    uint32_t              used_slots      = 0; // live pool slots currently owned by this layer
    size_t                comp_off[GGML_GPU_EXPERT_MAX_COMPONENTS] = { 0, 0, 0 };
    std::vector<int32_t>  expert_to_slot;      // [n_expert], global slot in pool (-1 = not in L2)
    std::vector<uint8_t>  expert_freq;         // [n_expert] decaying access freq (LFU-SLRU)
    uint8_t             * h_present       = nullptr; // cudaHostAllocMapped [n_expert] 1 if in L2
    uint8_t             * d_present       = nullptr; // UVA device ptr to h_present
    std::mutex          * mu              = nullptr; // points to &pool->mu

    bool active() const { return pool != nullptr && pool->active() && mu != nullptr; }

    inline void mark_present(int32_t e, uint8_t v) {
        if (h_present != nullptr && e >= 0 && (size_t) e < expert_to_slot.size()) {
            h_present[(size_t) e] = v;
        }
    }

    void reset_locked() {
        if (pool != nullptr) {
            pool->reset_layer_locked(layer_entry);
        }
        std::fill(expert_to_slot.begin(), expert_to_slot.end(), -1);
        std::fill(expert_freq.begin(),    expert_freq.end(),    uint8_t(0));
        if (h_present != nullptr && !expert_to_slot.empty()) {
            std::memset(h_present, 0, expert_to_slot.size());
        }
        used_slots = 0u;
    }

    void release_slot_after_dma_locked(int32_t s2) {
        if (pool != nullptr) {
            pool->detach_slot_locked(s2);
        }
    }

    void release_expert_locked(int32_t e) {
        if (!active() || e < 0 || (size_t) e >= expert_to_slot.size()) {
            return;
        }
        const int32_t s2 = expert_to_slot[(size_t) e];
        if (s2 >= 0) {
            pool->detach_slot_locked(s2);
        }
    }

    bool try_hit_and_enqueue_locked(
            int32_t e,
            uint32_t dst_vram_slot,
            const ggml_gpu_expert_layer_desc & desc,
            int stream_id,
            cudaStream_t stream,
            bool release_on_hit = false) {
        if (!active() || e < 0 || (uint32_t) e >= desc.n_expert) {
            return false;
        }
        const int32_t s2 = expert_to_slot[(size_t) e];
        if (s2 < 0 || (uint32_t) s2 >= pool->n_slots) {
            return false;
        }
        const int dev = desc.device;
        cudaEvent_t ev = pool->ensure_event_locked(dev, stream_id);
        // If this L2 slot was populated via an async victim D2H on the OTHER stream of this device,
        // wait on that stream's DMA event before reading it (zero CPU stall!).
        if (pool->slot_dma_is_d2h[(size_t) s2] != 0u &&
            pool->slot_dma_dev[(size_t) s2] == dev &&
            pool->slot_dma_sid[(size_t) s2] != stream_id &&
            pool->slot_dma_gen[(size_t) s2] > pool->ev_synced[dev][(int) pool->slot_dma_sid[(size_t) s2]]) {
            cudaEvent_t d2h_ev = pool->ev_dma[dev][(int) pool->slot_dma_sid[(size_t) s2]];
            if (d2h_ev != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, d2h_ev, 0));
            }
        }
        const uint64_t g = ++pool->dma_gen;
        pool->slot_last_used[(size_t) s2]  = ++pool->step;
        pool->slot_dma_dev[(size_t) s2]    = (int8_t) dev;
        pool->slot_dma_sid[(size_t) s2]    = (int8_t) stream_id;
        pool->slot_dma_gen[(size_t) s2]    = g;
        pool->slot_dma_is_d2h[(size_t) s2] = 0u;
        if (pool->slot_hits[(size_t) s2] == 0u) {
            pool->hot_count++;
        }
        if ((size_t) s2 < pool->slot_cross_prefetched.size() && pool->slot_cross_prefetched[(size_t) s2] != 0u) {
            pool->slot_cross_prefetched[(size_t) s2] = 0u;
            if (pool->p_cross_pf_hits != nullptr) {
                pool->p_cross_pf_hits->fetch_add(1u, std::memory_order_relaxed);
            }
        }
        pool->slot_hits[(size_t) s2]++;
        if (expert_freq[(size_t) e] < 255u) {
            expert_freq[(size_t) e]++;
        }
        const uint8_t * slot_base = pool->h_slab + (size_t) s2 * pool->slot_stride;
        for (uint32_t c = 0; c < desc.n_components; ++c) {
            const size_t sb = desc.slice_bytes[c];
            uint8_t * vdst = reinterpret_cast<uint8_t *>(desc.vram_data[c]) + (size_t) dst_vram_slot * sb;
            CUDA_CHECK(cudaMemcpyAsync(vdst, slot_base + comp_off[c], sb, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev, stream));
        pool->ev_gen[dev][stream_id] = g;
        if (release_on_hit) {
            pool->detach_slot_locked(s2);
        }
        return true;
    }

    // Zero-copy UVA mailbox L2 lookup: returns the mapped GPU device pointers for all components
    // without issuing cudaMemcpyAsync (used inside unbroken CUDA Graphs by bounce_mailbox_worker).
    // Caller defers exclusive detach (`pool->detach_slot_locked(out_l2_slot)`) until the GPU's
    // next request on the same device guarantees the UVA gather kernel has finished reading `s2`.
    bool try_hit_uva_devptr_locked(
            int32_t e,
            const ggml_gpu_expert_layer_desc & desc,
            int32_t & out_l2_slot,
            uint64_t out_devptrs[GGML_GPU_EXPERT_MAX_COMPONENTS]) {
        if (!active() || pool->dev_slab_ptr == 0ULL || e < 0 || (uint32_t) e >= desc.n_expert) {
            return false;
        }
        const int32_t s2 = expert_to_slot[(size_t) e];
        if (s2 < 0 || (uint32_t) s2 >= pool->n_slots) {
            return false;
        }
        // If this L2 slot is still receiving a legacy async D2H copy on a non-mailbox path, wait safely.
        if (pool->slot_dma_is_d2h[(size_t) s2] != 0u) {
            const int d = (int) pool->slot_dma_dev[(size_t) s2];
            const int sid = (int) pool->slot_dma_sid[(size_t) s2];
            if (d >= 0 && d < GGML_CUDA_MAX_DEVICES && pool->ev_dma[d][sid] != nullptr &&
                pool->slot_dma_gen[(size_t) s2] > pool->ev_synced[d][sid]) {
                CUDA_CHECK(cudaEventSynchronize(pool->ev_dma[d][sid]));
                pool->ev_synced[d][sid] = pool->ev_gen[d][sid];
            }
            pool->slot_dma_is_d2h[(size_t) s2] = 0u;
        }
        pool->slot_last_used[(size_t) s2] = ++pool->step;
        if (pool->slot_hits[(size_t) s2] == 0u) {
            pool->hot_count++;
        }
        if ((size_t) s2 < pool->slot_cross_prefetched.size() && pool->slot_cross_prefetched[(size_t) s2] != 0u) {
            pool->slot_cross_prefetched[(size_t) s2] = 0u;
            if (pool->p_cross_pf_hits != nullptr) {
                pool->p_cross_pf_hits->fetch_add(1u, std::memory_order_relaxed);
            }
        }
        pool->slot_hits[(size_t) s2]++;
        if (expert_freq[(size_t) e] < 255u) {
            expert_freq[(size_t) e]++;
        }
        const uint64_t slot_dev_base = pool->dev_slab_ptr + (uint64_t) (size_t) s2 * (uint64_t) pool->slot_stride;
        for (uint32_t c = 0; c < desc.n_components; ++c) {
            out_devptrs[c] = slot_dev_base + (uint64_t) comp_off[c];
        }
        out_l2_slot = s2;
        return true;
    }

    bool enqueue_victim_d2h_locked(
            int32_t evicted_e,
            uint32_t src_vram_slot,
            const ggml_gpu_expert_layer_desc & desc,
            int stream_id,
            cudaStream_t stream,
            bool allow_sync,
            const uint8_t * protect_experts = nullptr) {
        if (!active() || evicted_e < 0 || (uint32_t) evicted_e >= desc.n_expert || src_vram_slot >= desc.n_slots) {
            return false;
        }
        if (expert_to_slot[(size_t) evicted_e] >= 0) {
            return false; // already present in L2
        }
        const int dev = desc.device;
        const int32_t vic = pool->select_victim_locked(!allow_sync, layer_entry, protect_experts, /*prefill_mode=*/false);
        if (vic < 0 || !pool->ensure_slot_writable_locked(vic, allow_sync, dev)) {
            return false;
        }
        pool->detach_slot_locked(vic);
        cudaEvent_t ev = pool->ensure_event_locked(dev, stream_id);
        const uint64_t g = ++pool->dma_gen;
        uint8_t * dst_slot = pool->h_slab + (size_t) vic * pool->slot_stride;
        for (uint32_t c = 0; c < desc.n_components; ++c) {
            const size_t sb = desc.slice_bytes[c];
            const uint8_t * vsrc = reinterpret_cast<const uint8_t *>(desc.vram_data[c]) + (size_t) src_vram_slot * sb;
            CUDA_CHECK(cudaMemcpyAsync(dst_slot + comp_off[c], vsrc, sb, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev, stream));
        pool->ev_gen[dev][stream_id]       = g;
        pool->slot_to_layer[(size_t) vic]  = layer_entry;
        pool->slot_to_expert[(size_t) vic] = evicted_e;
        pool->slot_last_used[(size_t) vic] = ++pool->step;
        pool->slot_hits[(size_t) vic]      = 0u;
        pool->slot_dma_dev[(size_t) vic]   = (int8_t) dev;
        pool->slot_dma_sid[(size_t) vic]   = (int8_t) stream_id;
        pool->slot_dma_gen[(size_t) vic]   = g;
        pool->slot_dma_is_d2h[(size_t) vic]= 1u;
        if ((size_t) vic < pool->slot_cross_prefetched.size()) {
            pool->slot_cross_prefetched[(size_t) vic] = 0u;
        }
        pool->used_slots++;
        expert_to_slot[(size_t) evicted_e] = vic;
        used_slots++;
        mark_present(evicted_e, 1u);
        if (expert_freq[(size_t) evicted_e] < 255u) {
            expert_freq[(size_t) evicted_e]++;
        }
        return true;
    }

    bool insert_locked(
            int32_t e,
            const uint8_t * const * comp_ptrs,
            const size_t * slice_bytes,
            uint32_t n_components,
            bool allow_sync,
            int cur_dev = -1,
            const uint8_t * protect_experts = nullptr,
            bool prefill_mode = false) {
        if (!active() || e < 0 || (size_t) e >= expert_to_slot.size() || !comp_ptrs || comp_ptrs[0] == nullptr) {
            return false;
        }
        if (expert_to_slot[(size_t) e] >= 0) {
            return true;
        }
        const uint32_t cand_cms = pool->cms_touch_locked(layer_entry, e);
        const int32_t vic = pool->select_victim_locked(!allow_sync, layer_entry, protect_experts, prefill_mode);
        if (vic < 0 || !pool->ensure_slot_writable_locked(vic, allow_sync, cur_dev)) {
            return false;
        }
        // ESE v3.0 R7a: 2nd-chance SWAR CMS admission filter when L2 pool is full.
        // Prevents cold 1-hit scans from evicting warm multi-hit experts unless cand_cms >= victim_cms.
        if (!prefill_mode && pool->used_slots >= pool->n_slots && pool->slot_to_expert[(size_t) vic] >= 0) {
            static const uint32_t admit_min = []() -> uint32_t {
                const char * ev = std::getenv("ESE_EXPERT_L2_ADMIT_MIN");
                if (ev != nullptr) {
                    const int v = std::atoi(ev);
                    return (v >= 0 && v <= 15) ? (uint32_t) v : 2u;
                }
                return 2u;
            }();
            if (admit_min > 1u && cand_cms < admit_min) {
                const uint32_t vic_cms = pool->cms_estimate_locked(
                        pool->slot_to_layer[(size_t) vic], pool->slot_to_expert[(size_t) vic]);
                if (vic_cms > cand_cms && pool->slot_hits[(size_t) vic] > 0u) {
                    return false;
                }
            }
        }
        pool->detach_slot_locked(vic);
        uint8_t * dst_slot = pool->h_slab + (size_t) vic * pool->slot_stride;
        for (uint32_t c = 0; c < n_components; ++c) {
            std::memcpy(dst_slot + comp_off[c], comp_ptrs[c], slice_bytes[c]);
        }
        pool->slot_to_layer[(size_t) vic]  = layer_entry;
        pool->slot_to_expert[(size_t) vic] = e;
        pool->slot_last_used[(size_t) vic] = ++pool->step;
        pool->slot_hits[(size_t) vic]      = 0u;
        pool->slot_dma_dev[(size_t) vic]   = -1;
        pool->slot_dma_sid[(size_t) vic]   = 0;
        pool->slot_dma_gen[(size_t) vic]   = 0ULL;
        pool->slot_dma_is_d2h[(size_t) vic]= 0u;
        if ((size_t) vic < pool->slot_cross_prefetched.size()) {
            pool->slot_cross_prefetched[(size_t) vic] = 0u;
        }
        pool->used_slots++;
        expert_to_slot[(size_t) e] = vic;
        used_slots++;
        mark_present(e, 1u);
        if (expert_freq[(size_t) e] < 255u) {
            expert_freq[(size_t) e]++;
        }
        return true;
    }

    // Non-disruptive speculative L->L+1 NVMe-to-L2 insert: never evicts hot multi-hit L2 slots
    // or inflight/pinned slots, never inflates CMS frequency, and tags slot for hit telemetry.
    bool insert_prefetch_locked(
            int32_t e,
            const uint8_t * const * comp_ptrs,
            const size_t * slice_bytes,
            uint32_t n_components,
            int cur_dev = -1,
            const uint8_t * protect_experts = nullptr) {
        if (!active() || e < 0 || (size_t) e >= expert_to_slot.size() || !comp_ptrs || comp_ptrs[0] == nullptr) {
            return false;
        }
        if (expert_to_slot[(size_t) e] >= 0) {
            return false; // already resident in L2
        }
        const int32_t vic = pool->select_victim_locked(/*skip_inflight=*/true, layer_entry, protect_experts, /*prefill_mode=*/false);
        if (vic < 0 || !pool->ensure_slot_writable_locked(vic, /*allow_sync=*/false, cur_dev)) {
            return false;
        }
        if (pool->used_slots >= pool->n_slots &&
            pool->slot_to_expert[(size_t) vic] >= 0 &&
            pool->slot_hits[(size_t) vic] > 0u) {
            return false; // never evict a proven hot L2 expert for a speculative prefetch
        }
        pool->detach_slot_locked(vic);
        uint8_t * dst_slot = pool->h_slab + (size_t) vic * pool->slot_stride;
        for (uint32_t c = 0; c < n_components; ++c) {
            std::memcpy(dst_slot + comp_off[c], comp_ptrs[c], slice_bytes[c]);
        }
        pool->slot_to_layer[(size_t) vic]  = layer_entry;
        pool->slot_to_expert[(size_t) vic] = e;
        pool->slot_last_used[(size_t) vic] = ++pool->step;
        pool->slot_hits[(size_t) vic]      = 0u;
        pool->slot_dma_dev[(size_t) vic]   = -1;
        pool->slot_dma_sid[(size_t) vic]   = 0;
        pool->slot_dma_gen[(size_t) vic]   = 0ULL;
        pool->slot_dma_is_d2h[(size_t) vic]= 0u;
        if ((size_t) vic < pool->slot_cross_prefetched.size()) {
            pool->slot_cross_prefetched[(size_t) vic] = 1u;
        }
        pool->used_slots++;
        expert_to_slot[(size_t) e] = vic;
        used_slots++;
        mark_present(e, 1u);
        return true;
    }
};

struct gpu_expert_layer_state {
    ggml_gpu_expert_layer_desc desc = {};
    void *   dev_host_ptr[GGML_GPU_EXPERT_MAX_COMPONENTS] = { nullptr, nullptr, nullptr };
    uint64_t expert_total_bytes = 0;
    uint32_t probation_slots    = 0;
    uint32_t min_hot_obs        = 2;
    uint32_t policy             = GGML_GPU_EXPERT_POLICY_LRU;

    // GPU-streamed double-buffered prefill state (per-layer events enable zero-bubble lookahead!)
    uint32_t prefill_R                = 0;
    uint32_t prefill_B                = 0;
    uint32_t prefill_n_stream_chunks  = 0;
    uint32_t prefill_ubatch_seen      = 0;
    uint32_t prefill_prefetched_pp    = 0; // 0, 1, or 2 ping-pong chunks already in flight/done on copy_stream
    bool     prefill_layout_ready     = false;
    bool     prefill_resident_valid   = false;
    bool     prefill_res_in_flight     = false;
    bool     prefill_freq_promoted     = false;
    bool     prefill_freq_d2h_inflight = false;
    bool     cache_dirty_from_prefill  = false;
    bool     vram_preloaded_full       = false;
    bool     last_step_used_hybrid     = false;

    std::vector<int32_t> prefill_res_experts;    // [R], sorted ascending
    std::vector<int32_t> prefill_stream_experts; // [E - R], sorted ascending
    std::vector<int32_t> prefill_slot_map_host;  // [n_slots], logical expert currently in each VRAM slot (-1 = empty)

    cudaEvent_t ev_res_h2d      = nullptr;
    cudaEvent_t ev_pp_h2d[2]    = { nullptr, nullptr };
    cudaEvent_t ev_pp_comp[2]   = { nullptr, nullptr };
    cudaEvent_t ev_prefill_freq = nullptr;
    uint32_t  * h_prefill_freq_pinned = nullptr; // [n_expert] pinned host buffer for zero-sync ubatch 0->1 promotion

    // Device-resident metadata (typically < 10 KiB per layer)
    int32_t  * d_expert_to_slot  = nullptr; // [n_expert]
    int32_t  * d_slot_to_expert  = nullptr; // [n_slots]
    uint32_t * d_slot_last_used  = nullptr; // [n_slots]
    uint32_t * d_slot_hits       = nullptr; // [n_slots] hits since load (0 = probation, >=1 = hot)
    uint8_t  * d_expert_freq     = nullptr; // [n_expert] decaying access frequency (LFU-SLRU tie-breaker)
    uint8_t  * d_slot_prefetched = nullptr; // [n_slots] 1 if loaded by lookahead prefetch & not yet consumed
    int32_t  * d_pred_ids        = nullptr; // [k_max_pred_k] latest lookahead predicted Top-K expert IDs
    int32_t  * d_miss_expert     = nullptr; // [n_slots]
    int32_t  * d_miss_slot       = nullptr; // [n_slots]
    int32_t  * d_miss_evicted    = nullptr; // [n_slots] previous expert ID in d_miss_slot (-1 if empty)
    int32_t  * d_remap_misses    = nullptr; // [GGML_GPU_EXPERT_MAX_TOPK] Pass-2 / Wave miss-only remap IDs (-2 = preserve)
    int32_t  * d_trans_orig_ids  = nullptr; // [GGML_GPU_EXPERT_MAX_TOPK] Snapshot of remaining transient route IDs (-1 = done)
    int32_t  * d_trans_miss_experts = nullptr; // [GGML_GPU_EXPERT_MAX_TOPK] Deduplicated transient miss experts
    int32_t  * d_trans_n_misses  = nullptr; // [1] Total deduplicated transient misses across waves
    int32_t  * d_n_misses        = nullptr; // [1]
    uint32_t * d_step_counter    = nullptr; // [1]
    uint32_t * d_prefill_freq    = nullptr; // [n_expert] prefill routing histogram for warm seeding
    int32_t  * d_prefill_e2chunk = nullptr; // [n_expert] 0=resident, 1..K=stream chunk
    int32_t  * d_prefill_e2local = nullptr; // [n_expert] local slot within chunk
    int32_t  * d_prefill_slot_e  = nullptr; // [n_slots]  logical expert per VRAM slot for instant adopt
    // [0]=steps, [1]=hits, [2]=misses, [3]=evictions, [4]=miss_bytes, [5]=seeded_experts,
    // [6]=pf_issued, [7]=pf_hits, [8]=pf_bytes, [9]=probe_misses, [10..13]=probe_hit_k{8,12,16,24},
    // [14]=p2p_hits, [15]=p2p_bytes
    unsigned long long * d_stats = nullptr; // [k_stats_len]

    // ESE v3.0 R9: N-GPU Dynamic Peer VRAM Directory (up to 4 P2P donor GPUs per layer!).
    // Packed slot format in d_peer_expert_to_slot / h_peer_expert_to_slot:
    //   -1 = not resident on any peer; otherwise (peer_idx << 24) | peer_slot.
    static constexpr int32_t k_max_peers = 4;
    struct peer_entry {
        int32_t  device  = -1;
        uint32_t n_slots = 0;
        void   * vram_data[GGML_GPU_EXPERT_MAX_COMPONENTS] = { nullptr, nullptr, nullptr };
    };
    uint32_t             n_peers = 0;
    peer_entry           peers[k_max_peers];
    int32_t            * d_peer_expert_to_slot = nullptr; // [n_expert] on st.desc.device, -1 = not on peer
    std::vector<int32_t> h_peer_expert_to_slot;           // host mirror for prefill/bounce P2P copies

    static inline bool decode_peer_packed(int32_t packed, const peer_entry * peers, uint32_t n_peers,
                                          int32_t & out_pidx, int32_t & out_slot) {
        if (packed < 0) return false;
        const int32_t pidx = packed >> 24;
        const int32_t ps   = packed & 0x00FFFFFF;
        if (pidx < 0 || (uint32_t) pidx >= n_peers || peers[pidx].device < 0 || (uint32_t) ps >= peers[pidx].n_slots) {
            return false;
        }
        out_pidx = pidx;
        out_slot = ps;
        return true;
    }

    // Optional Direct io_uring O_DIRECT backing file index & base byte offset per component
    int32_t              direct_file_idx[GGML_GPU_EXPERT_MAX_COMPONENTS] = { -1, -1, -1 };
    uint64_t             direct_file_off[GGML_GPU_EXPERT_MAX_COMPONENTS] = { 0, 0, 0 };

    // ESE v2.3.0 R1: Optional contiguous 4 KiB slot-packed .ese-expert-store backing
    // (1 single aligned READ_FIXED SQE per expert instead of 2-3 scattered GGUF seeks).
    int32_t              store_file_idx      = -1;
    uint64_t             store_layer_off     = 0;
    size_t               store_expert_stride = 0;
    size_t               store_comp_off[GGML_GPU_EXPERT_MAX_COMPONENTS] = { 0, 0, 0 };

    // Optional Bounded Pinned RAM L2 Tier (VRAM L1 -> Unified Global Pinned RAM L2 -> io_uring O_DIRECT NVMe L3)
    l2_ram_tier          l2;
    std::vector<uint8_t> l2_prefill_allow;
    bool                 l2_prefill_allow_valid = false;
    bool                 l2_prefill_expanded    = false;
};

inline void l2_ram_pool::detach_slot_locked(int32_t s2) {
    if (s2 < 0 || (uint32_t) s2 >= n_slots) {
        return;
    }
    const int32_t old_l = slot_to_layer[(size_t) s2];
    const int32_t old_e = slot_to_expert[(size_t) s2];
    if (old_e >= 0) {
        if (slot_hits[(size_t) s2] >= 1u && hot_count > 0u) {
            hot_count--;
        }
        if (layers_vec != nullptr && old_l >= 0 && (size_t) old_l < layers_vec->size()) {
            auto & old_st = (*layers_vec)[(size_t) old_l];
            if ((size_t) old_e < old_st.l2.expert_to_slot.size() && old_st.l2.expert_to_slot[(size_t) old_e] == s2) {
                old_st.l2.expert_to_slot[(size_t) old_e] = -1;
                old_st.l2.mark_present(old_e, 0u);
            }
            if (old_st.l2.used_slots > 0u) {
                old_st.l2.used_slots--;
            }
        }
        slot_to_layer[(size_t) s2]  = -1;
        slot_to_expert[(size_t) s2] = -1;
        slot_hits[(size_t) s2]      = 0u;
        if ((size_t) s2 < slot_cross_prefetched.size()) {
            slot_cross_prefetched[(size_t) s2] = 0u;
        }
        if (used_slots > 0u) {
            used_slots--;
        }
    }
}

inline void l2_ram_pool::reset_layer_locked(int32_t layer_entry) {
    for (uint32_t s = 0; s < n_slots; ++s) {
        if (slot_to_layer[s] == layer_entry) {
            detach_slot_locked((int32_t) s);
        }
    }
}

inline int32_t l2_ram_pool::select_victim_locked(
        bool skip_inflight,
        int32_t cur_layer_entry,
        const uint8_t * protect_experts,
        bool prefill_mode) {
    poll_events_locked();
    const bool use_slru = (probation_slots > 0u && probation_slots < n_slots);
    const uint32_t max_hot = use_slru ? (n_slots - probation_slots) : n_slots;
    const bool evict_hot_first = use_slru && (hot_count > max_hot);
    uint64_t best_key  = UINT64_MAX;
    int32_t  best_slot = -1;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const int32_t cur_l = slot_to_layer[s];
        const int32_t cur_e = slot_to_expert[s];
        if (cur_e >= 0 && cur_l == cur_layer_entry && protect_experts != nullptr &&
            protect_experts[(size_t) cur_e] != 0u) {
            continue;
        }
        if (cur_e >= 0 && slot_cpu_pin.size() > s && slot_cpu_pin[s] > 0u) {
            continue; // pinned by concurrent hybrid CPU miss-compute worker
        }
        const bool inflight = !slot_dma_idle_locked(s);
        if (inflight && skip_inflight) {
            continue;
        }
        if (cur_e < 0 && !inflight) {
            return (int32_t) s; // O(1) fast path for idle empty slot!
        }
        uint64_t key;
        const uint64_t busy_bias = inflight ? 8ULL : 0ULL;
        if (cur_e < 0) {
            key = ((0ULL + busy_bias) << 48) | (uint64_t) s;
        } else {
            // During prefill, strongly prefer evicting slots NOT in any active layer's l2_prefill_allow!
            bool prefill_protected = false;
            uint64_t f_bucket = 0ULL;
            if (layers_vec != nullptr && cur_l >= 0 && (size_t) cur_l < layers_vec->size()) {
                const auto & cst = (*layers_vec)[(size_t) cur_l];
                if ((size_t) cur_e < cst.l2.expert_freq.size()) {
                    f_bucket = (uint64_t) cst.l2.expert_freq[(size_t) cur_e];
                }
                if (prefill_mode && cst.l2_prefill_allow_valid &&
                    (size_t) cur_e < cst.l2_prefill_allow.size() &&
                    cst.l2_prefill_allow[(size_t) cur_e] != 0u) {
                    prefill_protected = true;
                }
            }
            const int32_t n_layers_tot = (layers_vec != nullptr && !layers_vec->empty()) ? (int32_t) layers_vec->size() : 1;
            int32_t fwd_dist = (cur_l >= 0 && cur_layer_entry >= 0)
                ? ((cur_l - cur_layer_entry + n_layers_tot) % n_layers_tot)
                : n_layers_tot;
            if (fwd_dist == 0) {
                fwd_dist = n_layers_tot; // just-finished layer won't be needed for a full cycle
            }
            // Belady-approx cyclic distance (LCNU): next-up layers (small fwd_dist) get higher
            // inv_cyc -> protected; farthest layers (large fwd_dist) get inv_cyc=0 -> evicted first!
            const uint64_t inv_cyc = (uint64_t) std::max<int32_t>(0, std::min<int32_t>(255, n_layers_tot - fwd_dist));
            uint64_t f_class = 0ULL;
            if (f_bucket > 0ULL) {
                uint64_t v = f_bucket;
                while (v >>= 1u) f_class++;
                f_class += 1ULL; // 1..8
            }
            if (prefill_mode && !prefill_protected) {
                key = ((1ULL + busy_bias) << 48) | (f_class << 40) | (inv_cyc << 32) | (uint64_t) slot_last_used[s];
            } else if (!use_slru) {
                key = ((2ULL + busy_bias) << 48) | (inv_cyc << 32) | (uint64_t) slot_last_used[s];
            } else {
                const bool is_hot = (slot_hits[s] >= 1u);
                const uint64_t tier = (evict_hot_first ? (is_hot ? 2ULL : 3ULL) : (is_hot ? 3ULL : 2ULL)) + busy_bias;
                key = (tier << 48) | (f_class << 40) | (inv_cyc << 32) | (uint64_t) slot_last_used[s];
            }
        }
        if (key < best_key) {
            best_key  = key;
            best_slot = (int32_t) s;
        }
    }
    return best_slot;
}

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

static void ese_advise_hugepage(void * ptr, size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool enabled = []() {
        const char * e = std::getenv("ESE_NO_HUGEPAGE");
        return !(e != nullptr && std::strcmp(e, "1") == 0);
    }();
    constexpr size_t k_thp_min_bytes = 2ULL << 20;
    if (!enabled || ptr == nullptr || size < k_thp_min_bytes) {
        return;
    }
    const size_t page_sz = query_os_page_size();
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t a0 = (p0 + page_sz - 1u) & ~(uintptr_t) (page_sz - 1u);
    const uintptr_t a1 = (p0 + size) & ~(uintptr_t) (page_sz - 1u);
    if (a1 > a0 && (a1 - a0) >= k_thp_min_bytes) {
        (void) ::madvise(reinterpret_cast<void *>(a0), (size_t) (a1 - a0), MADV_HUGEPAGE);
    }
#else
    (void) ptr;
    (void) size;
#endif
}

static void query_host_ram_bytes(uint64_t * out_avail, uint64_t * out_total) {
    if (out_avail) *out_avail = 0;
    if (out_total) *out_total = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        if (out_avail) *out_avail = (uint64_t) ms.ullAvailPhys;
        if (out_total) *out_total = (uint64_t) ms.ullTotalPhys;
    }
#else
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return;
    }
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    uint64_t mem_free_kb  = 0;
    uint64_t cached_kb    = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &val) == 1) {
            mem_total_kb = (uint64_t) val;
        } else if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            mem_avail_kb = (uint64_t) val;
        } else if (std::sscanf(line, "MemFree: %llu kB", &val) == 1) {
            mem_free_kb = (uint64_t) val;
        } else if (std::sscanf(line, "Cached: %llu kB", &val) == 1) {
            cached_kb = (uint64_t) val;
        }
    }
    std::fclose(f);
    if (out_total) *out_total = mem_total_kb * 1024ULL;
    if (out_avail) *out_avail = (mem_avail_kb > 0 ? mem_avail_kb : (mem_free_kb + cached_kb)) * 1024ULL;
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

    // Quick check: if memory is already registered as pinned host memory (e.g. CUDA_Host
    // or prior context), verify attr.type == cudaMemoryTypeHost on both endpoints and
    // leave ownership untouched. On Linux 6.x + CUDA 12/13 HMM-capable GPUs,
    // cudaHostGetDevicePointer() succeeds even on unregistered/unpinned mmap VMAs,
    // which would skip cudaHostRegister and trigger slow HMM GPU replayable page faults.
    void * dp_start = nullptr;
    void * dp_end   = nullptr;
    cudaPointerAttributes attr_start = {};
    cudaPointerAttributes attr_end   = {};
    if (cudaPointerGetAttributes(&attr_start, ptr) == cudaSuccess &&
        cudaPointerGetAttributes(&attr_end, reinterpret_cast<void *>(span.base + span.size - 1u)) == cudaSuccess &&
        attr_start.type == cudaMemoryTypeHost &&
        attr_end.type   == cudaMemoryTypeHost &&
        attr_start.devicePointer != nullptr &&
        attr_end.devicePointer   != nullptr) {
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
    const size_t page_sz = query_os_page_size();
    const uintptr_t mp_s = span.base & ~(uintptr_t) (page_sz - 1u);
    const uintptr_t mp_e = (span.base + span.size + page_sz - 1u) & ~(uintptr_t) (page_sz - 1u);
    if (mprotect(reinterpret_cast<void *>(mp_s), (size_t) (mp_e - mp_s), PROT_READ | PROT_WRITE) == 0) {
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
        int32_t * __restrict__ d_remap_misses,
        int32_t * __restrict__ d_expert_to_slot,
        int32_t * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_expert_freq,
        uint8_t  * __restrict__ d_slot_prefetched,
        const int32_t * __restrict__ d_pred_ids,
        int32_t * __restrict__ d_miss_expert,
        int32_t * __restrict__ d_miss_slot,
        int32_t * __restrict__ d_miss_evicted,
        int32_t * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  n_expert_used,
        int32_t  n_tokens,
        int32_t  ids_row_stride,
        uint32_t policy,
        int32_t  probation_slots,
        uint32_t min_hot_hits,
        uint64_t expert_total_bytes,
        int32_t  use_lfu,
        int32_t  probe_mode,
        int32_t  policy_d_max_misses,
        ese_cond_handle_t cond_handle,
        int32_t  tok_begin = 0,
        int32_t  tok_end   = -1,
        const int32_t * __restrict__ d_vram_draft_only = nullptr) {
    __shared__ int32_t  s_ids[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_dup_of[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ uint8_t  s_is_miss[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_miss_pos[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int16_t  s_seen_first[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t  s_n_misses;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_pf_hits;
    __shared__ uint32_t s_evictions;
    __shared__ int32_t  s_hot_count;
    __shared__ uint32_t s_probe_m;
    __shared__ uint32_t s_probe_k8;
    __shared__ uint32_t s_probe_k12;
    __shared__ uint32_t s_probe_k16;
    __shared__ uint32_t s_probe_k24;

    const int32_t eff_tok_end = (tok_end < 0 || tok_end > n_tokens) ? n_tokens : tok_end;
    const bool    full_batch  = (tok_begin <= 0 && eff_tok_end >= n_tokens);
    const int32_t lane    = (int32_t) threadIdx.x;
    const int32_t total_k = n_tokens * n_expert_used;

    // CacheSpec-MoE read-only L1-VRAM draft fast path (CUDA Graph safe, zero re-capture):
    // Remap resident L1 hits -> slot, misses -> -1 (skipped as 0 in mmvq/iqk_mmvq),
    // Pass-2 remap -> -2 (preserve Pass 1), *d_n_misses = 0, zero eviction/stats mutation.
    if (d_vram_draft_only != nullptr) {
        int32_t vd = 0;
        if (lane == 0) {
            vd = __ldcg(d_vram_draft_only);
        }
        vd = __shfl_sync(0xffffffffu, vd, 0);
        if (vd != 0) {
            for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
                const int32_t tok = j / n_expert_used;
                const int32_t k   = j - tok * n_expert_used;
                int32_t sl = -1;
                if (tok >= tok_begin && tok < eff_tok_end) {
                    const int32_t e = d_ids[tok * ids_row_stride + k];
                    if (e >= 0 && e < n_expert) {
                        sl = d_expert_to_slot[e];
                    }
                }
                d_remap_ids[j] = sl;
                if (d_remap_misses != nullptr) {
                    d_remap_misses[j] = -2;
                }
            }
            if (lane == 0) {
                *d_n_misses = 0;
                ese_set_graph_conditional(cond_handle, 0u);
            }
            return;
        }
    }
    const bool    fast_decode_step1 = (full_batch && n_tokens == 1 && total_k <= WARP_SIZE && probe_mode == 0 && policy_d_max_misses <= 0);
    const bool    use_o1_dedup = (!fast_decode_step1 && n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS);

    if (lane == 0) {
        const uint32_t step = (*d_step_counter) + 1u;
        *d_step_counter = step;
        s_step = step;
    }
    if (use_o1_dedup) {
        for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
            s_seen_first[e] = -1;
        }
    }
    __syncwarp();

    const uint32_t step = s_step;
    if ((step & 63u) == 0u) {
        if (use_lfu) {
            // Persistent ClassLRU decay (75% retained every 64 steps -> ~180-step half-life):
            // adapts cleanly to topic shifts while preserving multi-turn frequency across evictions.
            for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
                const uint32_t f = (uint32_t) d_expert_freq[e];
                if (f > 1u) {
                    d_expert_freq[e] = (uint8_t) ((f * 3u) >> 2);
                }
            }
        }
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots) {
            const uint32_t stale_window = (uint32_t) (n_slots * 2);
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                if (d_slot_hits[s] > 0u && (step - d_slot_last_used[s]) > stale_window) {
                    d_slot_hits[s] >>= 1;
                }
            }
        }
        __syncwarp();
    }

    // Step 1: Resolve routed IDs across [n_tokens, n_expert_used], deduplicate, and lock resident hits.
    if (fast_decode_step1) {
        // Warp-parallel single-token decode fast path: all k_used lanes lookup & lock hits concurrently!
        int32_t e = -1;
        if (lane < total_k) {
            e = d_ids[lane];
            s_ids[lane] = e;
        }
        __syncwarp();

        bool is_hit    = false;
        bool is_pf_hit = false;
        bool is_miss   = false;
        if (lane < total_k) {
            int32_t dup_idx = -1;
            if (e >= 0 && e < n_expert) {
                for (int32_t p = 0; p < lane; ++p) {
                    if (s_ids[p] == e) {
                        dup_idx = p;
                        break;
                    }
                }
            }
            s_dup_of[lane] = dup_idx;
            if (e < 0 || e >= n_expert) {
                s_slot[lane] = e;
            } else if (dup_idx >= 0) {
                s_slot[lane] = -1;
            } else {
                if (use_lfu) {
                    const uint8_t f = d_expert_freq[e];
                    if (f < 255u) {
                        d_expert_freq[e] = (uint8_t) (f + 1u);
                    }
                }
                const int32_t sl = d_expert_to_slot[e];
                if (sl >= 0) {
                    d_slot_last_used[sl] = step;
                    if (d_slot_prefetched[sl] != 0u) {
                        d_slot_prefetched[sl] = 0u;
                        is_pf_hit = true;
                    }
                    d_slot_hits[sl] += 1u;
                    s_slot[lane] = sl;
                    is_hit = true;
                } else {
                    s_slot[lane] = -1;
                    is_miss = true;
                }
            }
            s_is_miss[lane] = is_miss ? 1u : 0u;
        }
        const uint32_t hit_mask  = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t pf_mask   = __ballot_sync(0xffffffffu, is_pf_hit);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
        if (is_miss) {
            const uint32_t rank = (uint32_t) __popc(miss_mask & ((1u << lane) - 1u));
            s_miss_pos[rank] = lane;
        }
        if (lane == 0) {
            s_n_misses  = __popc(miss_mask);
            s_hits      = (uint32_t) __popc(hit_mask);
            s_pf_hits   = (uint32_t) __popc(pf_mask);
            s_evictions = 0u;
            s_probe_m   = 0u;
            s_probe_k8  = 0u;
            s_probe_k12 = 0u;
            s_probe_k16 = 0u;
            s_probe_k24 = 0u;
        }
        __syncwarp();
    } else if (lane == 0) {
        uint32_t hits      = 0u;
        uint32_t pf_hits   = 0u;
        int32_t  misses    = 0;
        uint32_t probe_m   = 0u;
        uint32_t probe_k8  = 0u;
        uint32_t probe_k12 = 0u;
        uint32_t probe_k16 = 0u;
        uint32_t probe_k24 = 0u;

        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t * row_ids = d_ids + (size_t) t * (size_t) ids_row_stride;
            const int32_t   j_base  = t * n_expert_used;
            if (t < tok_begin || t >= eff_tok_end) {
                const int32_t mask_id = (t < tok_begin || tok_begin > 0) ? -2 : -1;
                for (int32_t r = 0; r < n_expert_used; ++r) {
                    const int32_t j = j_base + r;
                    s_ids[j]     = -1;
                    s_dup_of[j]  = -1;
                    s_is_miss[j] = 0u;
                    s_slot[j]    = mask_id;
                }
                continue;
            }
            int32_t tok_misses = 0;
            for (int32_t r = 0; r < n_expert_used; ++r) {
                const int32_t j = j_base + r;
                const int32_t e = row_ids[r];
                s_ids[j]    = e;
                s_dup_of[j] = -1;
                s_is_miss[j] = 0u;
                if (e < 0 || e >= n_expert) {
                    s_slot[j] = e; // preserve sentinel/invalid ID as-is
                    continue;
                }
                int32_t dup_idx = -1;
                if (use_o1_dedup) {
                    const int16_t prev = s_seen_first[e];
                    if (prev >= 0) {
                        dup_idx = (int32_t) prev;
                    } else {
                        s_seen_first[e] = (int16_t) j;
                    }
                } else {
                    for (int32_t p = 0; p < j; ++p) {
                        if (s_ids[p] == e) {
                            dup_idx = p;
                            break;
                        }
                    }
                }
                if (dup_idx >= 0) {
                    s_dup_of[j] = dup_idx;
                    s_slot[j]   = -1;
                    if (n_tokens > 1) {
                        hits++; // cross-token batch reuse hit
                    }
                    continue;
                }

                if (use_lfu) {
                    const uint8_t f = d_expert_freq[e];
                    if (f < 255u) {
                        d_expert_freq[e] = (uint8_t) (f + 1u);
                    }
                }

                const int32_t sl = d_expert_to_slot[e];
                if (sl >= 0) {
                    d_slot_last_used[sl] = step; // lock against eviction this step
                    if (d_slot_prefetched[sl] != 0u) {
                        d_slot_prefetched[sl] = 0u;
                        pf_hits++;
                        d_slot_hits[sl] += 1u; // consumed lookahead prefetch counts toward Hot-tier promotion
                    } else {
                        d_slot_hits[sl] += 1u; // promote to hot tier in-place (zero copy!)
                    }
                    s_slot[j] = sl;
                    hits++;
                } else {
                    if (policy_d_max_misses > 0 && tok_misses >= policy_d_max_misses) {
                        // ESE v2.3.0 Policy-D tail-miss dropping (opt-in via ESE_EXPERT_POLICY_D_MAX_MISSES):
                        // Skip lowest-ranked tail misses beyond the per-token latency SLO cap with
                        // zero L1 eviction and zero PCIe/NVMe fetch (emits -1 sentinel -> zero contribution).
                        s_slot[j]    = -1;
                        s_is_miss[j] = 0u;
                        continue;
                    }
                    tok_misses++;
                    s_slot[j] = -1;
                    s_is_miss[j] = 1u;
                    s_miss_pos[misses] = j;
                    misses++;
                    if (probe_mode && n_tokens == 1) {
                        probe_m++;
                        const int32_t lim = n_expert < 24 ? n_expert : 24;
                        for (int32_t p = 0; p < lim; ++p) {
                            if (d_pred_ids[p] == e) {
                                if (p < 8)  probe_k8++;
                                if (p < 12) probe_k12++;
                                if (p < 16) probe_k16++;
                                probe_k24++;
                                break;
                            }
                        }
                    }
                }
            }
        }
        s_n_misses  = misses;
        s_hits      = hits;
        s_pf_hits   = pf_hits;
        s_evictions = 0u;
        s_probe_m   = probe_m;
        s_probe_k8  = probe_k8;
        s_probe_k12 = probe_k12;
        s_probe_k16 = probe_k16;
        s_probe_k24 = probe_k24;
    }
    __syncwarp();

    const int32_t  n_misses = s_n_misses;
    const bool     use_slru = (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots);
    const int32_t  max_hot  = use_slru ? (n_slots - probation_slots) : n_slots;
    int32_t        actual_misses = 0;

    // Step 2: Single-pass register-cached warp-parallel victim selection for n_slots <= 256!
    // Eliminates the separate local_hot scan AND (n_misses - 1) redundant global scans.
    constexpr int32_t k_reg_slot_cap = 8; // 8 * 32 = 256 slots cached directly in registers
    if (n_misses > 0 && n_slots <= k_reg_slot_cap * WARP_SIZE) {
        uint64_t r_base_key[k_reg_slot_cap];
        uint8_t  r_flags[k_reg_slot_cap]; // bit0: locked, bit1: empty, bit2: is_hot
        int32_t  r_cnt     = 0;
        int32_t  local_hot = 0;

        for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
            const uint32_t lu    = d_slot_last_used[s];
            const int32_t  cur_e = d_slot_to_expert[s];
            const bool     locked = (lu == step);
            const bool     empty  = (cur_e < 0);
            const bool     is_hot = (use_slru && !empty && d_slot_hits[s] >= min_hot_hits);
            if (is_hot) {
                local_hot++;
            }
            uint64_t base_key;
            if (empty) {
                base_key = (uint64_t) (uint32_t) s;
            } else if (!use_slru) {
                base_key = (uint64_t) lu;
            } else {
                const uint64_t f_bucket = use_lfu ? (uint64_t) d_expert_freq[cur_e] : 0ULL;
                base_key = (f_bucket << 32) | (uint64_t) lu;
            }
            r_base_key[r_cnt] = base_key;
            r_flags[r_cnt]    = (uint8_t) ((locked ? 1u : 0u) | (empty ? 2u : 0u) | (is_hot ? 4u : 0u));
            r_cnt++;
        }

        if (use_slru) {
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_hot += __shfl_down_sync(0xffffffffu, local_hot, offset);
            }
            if (lane == 0) {
                s_hot_count = local_hot;
            }
            __syncwarp();
        }

        for (int32_t m = 0; m < n_misses; ++m) {
            const int32_t e_m = s_ids[s_miss_pos[m]];
            const bool warm_miss = (n_tokens <= 1 || !use_lfu || (e_m >= 0 && e_m < n_expert && d_expert_freq[e_m] >= 3u));
            const bool evict_hot_first = use_slru && (s_hot_count > max_hot) && warm_miss;

            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;

            for (int32_t k = 0; k < r_cnt; ++k) {
                const uint8_t fl = r_flags[k];
                if (fl & 1u) {
                    continue; // locked by current batch's hit or earlier miss
                }
                const int32_t s = lane + k * WARP_SIZE;
                uint64_t key;
                if (fl & 2u) {
                    key = (0ULL << 48) | r_base_key[k];
                } else if (!use_slru) {
                    key = (1ULL << 48) | r_base_key[k];
                } else {
                    const bool is_hot = (fl & 4u) != 0u;
                    const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                    key = (tier << 48) | r_base_key[k];
                }
                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }

            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
                const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
                if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                    best_key  = o_key;
                    best_slot = o_slot;
                }
            }

            const int32_t f_slot = __shfl_sync(0xffffffffu, best_slot, 0);
            if (f_slot < 0) {
                // All n_slots are already locked by this batch; never alias/corrupt slot 0!
                if (lane == 0) {
                    const int32_t j = s_miss_pos[m];
                    s_slot[j]       = -1;
                    s_is_miss[j]    = 0u;
                }
                __syncwarp();
                continue;
            }

            if ((f_slot & (WARP_SIZE - 1)) == lane) {
                const int32_t k = f_slot >> 5;
                if (k < r_cnt) {
                    r_flags[k] |= 1u; // lock victim in registers for remaining misses!
                }
            }

            if (lane == 0) {
                const int32_t j     = s_miss_pos[m];
                const int32_t e     = s_ids[j];
                const int32_t old_e = d_slot_to_expert[f_slot];
                if (old_e >= 0) {
                    if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) {
                        s_hot_count--;
                    }
                    d_expert_to_slot[old_e] = -1;
                    s_evictions++;
                }
                d_slot_to_expert[f_slot]  = e;
                d_expert_to_slot[e]       = f_slot;
                d_slot_last_used[f_slot]  = step;
                d_slot_hits[f_slot]       = 0u;
                d_slot_prefetched[f_slot] = 0u;
                s_slot[j]                 = f_slot;
                d_miss_expert[actual_misses] = e;
                d_miss_slot[actual_misses]   = f_slot;
                if (d_miss_evicted != nullptr) {
                    d_miss_evicted[actual_misses] = old_e;
                }
                actual_misses++;
            }
            __syncwarp();
        }
    } else if (n_misses > 0) {
        // Fallback for very large caches (> 256 slots/layer).
        if (use_slru) {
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

        for (int32_t m = 0; m < n_misses; ++m) {
            const int32_t e_m = s_ids[s_miss_pos[m]];
            const bool warm_miss = (n_tokens <= 1 || !use_lfu || (e_m >= 0 && e_m < n_expert && d_expert_freq[e_m] >= 3u));
            const bool evict_hot_first = use_slru && (s_hot_count > max_hot) && warm_miss;

            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;

            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                const uint32_t lu = d_slot_last_used[s];
                if (lu == step) {
                    continue;
                }
                const int32_t cur_e = d_slot_to_expert[s];

                uint64_t key;
                if (cur_e < 0) {
                    key = (0ULL << 48) | (uint64_t) (uint32_t) s;
                } else if (!use_slru) {
                    key = (1ULL << 48) | (uint64_t) lu;
                } else {
                    const bool is_hot = (d_slot_hits[s] >= min_hot_hits);
                    const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                    const uint64_t f_bucket = use_lfu
                        ? (uint64_t) d_expert_freq[cur_e]
                        : 0ULL;
                    key = (tier << 48) | (f_bucket << 32) | (uint64_t) lu;
                }

                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }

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
                const int32_t j = s_miss_pos[m];
                if (best_slot < 0) {
                    // All n_slots are already locked by this batch; never alias/corrupt slot 0!
                    s_slot[j]    = -1;
                    s_is_miss[j] = 0u;
                } else {
                    const int32_t f_slot = best_slot;
                    const int32_t e      = s_ids[j];
                    const int32_t old_e  = d_slot_to_expert[f_slot];
                    if (old_e >= 0) {
                        if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) {
                            s_hot_count--;
                        }
                        d_expert_to_slot[old_e] = -1;
                        s_evictions++;
                    }
                    d_slot_to_expert[f_slot]     = e;
                    d_expert_to_slot[e]          = f_slot;
                    d_slot_last_used[f_slot]     = step;
                    d_slot_hits[f_slot]          = 0u;
                    d_slot_prefetched[f_slot]    = 0u;
                    s_slot[j]                    = f_slot;
                    d_miss_expert[actual_misses] = e;
                    d_miss_slot[actual_misses]   = f_slot;
                    if (d_miss_evicted != nullptr) {
                        d_miss_evicted[actual_misses] = old_e;
                    }
                    actual_misses++;
                }
            }
            __syncwarp();
        }
    }

    // Step 3: emit remapped physical slot IDs in parallel across the warp and update stats.
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t dup  = s_dup_of[j];
        const int32_t root = (dup >= 0) ? dup : j;
        const int32_t sl   = s_slot[root];
        if (d_remap_misses != nullptr) {
            const bool missed = (s_is_miss[root] != 0u);
            d_remap_ids[j]    = missed ? -1 : sl;
            d_remap_misses[j] = missed ? sl : -2;
        } else {
            d_remap_ids[j]    = sl;
        }
    }
    if (lane == 0) {
        *d_n_misses = actual_misses;
        ese_set_graph_conditional(cond_handle, actual_misses > 0 ? 1u : 0u);
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) s_hits;
        d_stats[2] += (unsigned long long) actual_misses;
        d_stats[3] += (unsigned long long) s_evictions;
        d_stats[4] += (unsigned long long) actual_misses * (unsigned long long) expert_total_bytes;
        d_stats[7] += (unsigned long long) s_pf_hits;
        if (probe_mode && n_tokens == 1 && s_probe_m > 0u) {
            d_stats[9]  += (unsigned long long) s_probe_m;
            d_stats[10] += (unsigned long long) s_probe_k8;
            d_stats[11] += (unsigned long long) s_probe_k12;
            d_stats[12] += (unsigned long long) s_probe_k16;
            d_stats[13] += (unsigned long long) s_probe_k24;
        }
    }
}

// Fast O(1) identity remap for 100%-resident layers (vram_preloaded_full && n_slots >= n_expert):
// zero directory lookups, zero miss gather, works for arbitrary batch sizes inside CUDA Graphs.
__global__ void gpu_expert_identity_remap_kernel(
        const int32_t      * __restrict__ d_ids,
        int32_t            * __restrict__ d_remap_ids,
        unsigned long long * __restrict__ d_stats,
        int32_t n_expert,
        int32_t n_expert_used,
        int32_t n_tokens,
        int32_t ids_row_stride) {
    const int32_t total_k = n_tokens * n_expert_used;
    const int32_t tid     = (int32_t) blockIdx.x * (int32_t) blockDim.x + (int32_t) threadIdx.x;
    const int32_t stride  = (int32_t) gridDim.x  * (int32_t) blockDim.x;
    for (int32_t j = tid; j < total_k; j += stride) {
        const int32_t t  = j / n_expert_used;
        const int32_t kp = j - t * n_expert_used;
        const int32_t e  = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) kp];
        d_remap_ids[j]   = (e >= 0 && e < n_expert) ? e : (e < 0 ? e : -1);
    }
    if (tid == 0 && d_stats != nullptr) {
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) total_k;
    }
}

// Split Hot-Pinned L1 [0..s_hot-1] + Transient Miss-Stream Scratchpad [s_hot..n_slots-1]:
// Wave 0 planner kernel (1 warp = 32 threads, ~12.3 KiB shared memory).
// Guarantees:
//   1) Pass 0 (compute_stream) reads ONLY locked Hot-L1 hits in [0..s_hot-1].
//   2) Wave 0 (aux_stream) writes ONLY unlocked [0..s_hot-1] (empty fill or <=2 warm promotions)
//      and cleared transient slots [s_hot..n_slots-1] -> ZERO data race with Pass 0!
//   3) Cold batches at -np 8..64 NEVER evict Hot-L1 experts; overflow misses stream cleanly
//      through [s_hot..n_slots-1] in Waves 1..max_waves-1 with 100% exact parity!
__global__ void gpu_expert_transient_plan_and_wave0_kernel(
        const int32_t  * __restrict__ d_ids,
        int32_t        * __restrict__ d_remap_ids,
        int32_t        * __restrict__ d_remap_misses,
        int32_t        * __restrict__ d_trans_orig_ids,
        int32_t        * __restrict__ d_trans_miss_experts,
        int32_t        * __restrict__ d_trans_n_misses,
        int32_t        * __restrict__ d_expert_to_slot,
        int32_t        * __restrict__ d_slot_to_expert,
        uint32_t       * __restrict__ d_slot_last_used,
        uint32_t       * __restrict__ d_slot_hits,
        uint8_t        * __restrict__ d_expert_freq,
        uint8_t        * __restrict__ d_slot_prefetched,
        int32_t        * __restrict__ d_miss_expert,
        int32_t        * __restrict__ d_miss_slot,
        int32_t        * __restrict__ d_miss_evicted,
        int32_t        * __restrict__ d_n_misses,
        uint32_t       * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  s_hot,
        int32_t  w_trans,
        int32_t  n_expert_used,
        int32_t  n_tokens,
        int32_t  ids_row_stride,
        int32_t  policy,
        uint32_t min_hot_hits,
        uint64_t expert_total_bytes,
        int32_t  use_lfu,
        ese_cond_handle_t cond_handle) {
    __shared__ int32_t  s_ids[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_wave0_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_dup_of[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_miss_pos[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int16_t  s_seen_first[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t  s_n_misses;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_pf_hits;
    __shared__ uint32_t s_evictions;

    const int32_t lane    = (int32_t) threadIdx.x;
    const int32_t total_k = n_tokens * n_expert_used;
    const bool    use_o1  = (n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS);

    if (lane == 0) {
        const uint32_t step = (*d_step_counter) + 1u;
        *d_step_counter = step;
        s_step          = step;
        s_hits          = 0u;
        s_pf_hits       = 0u;
        s_evictions     = 0u;
        s_n_misses      = 0;
    }
    if (use_o1) {
        for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
            s_seen_first[e] = -1;
        }
    }
    // Clear transient window [s_hot..n_slots-1] from L1 directory BEFORE hit lookup so Pass 0
    // NEVER aliases a transient slot being overwritten asynchronously by Wave 0!
    for (int32_t s = s_hot + lane; s < n_slots; s += WARP_SIZE) {
        const int32_t old_e = d_slot_to_expert[s];
        if (old_e >= 0 && old_e < n_expert && d_expert_to_slot[old_e] == s) {
            d_expert_to_slot[old_e] = -1;
        }
        d_slot_to_expert[s]  = -1;
        d_slot_last_used[s]  = 0u;
        d_slot_hits[s]       = 0u;
        d_slot_prefetched[s] = 0u;
    }
    __syncwarp();

    const uint32_t step = s_step;
    if ((step & 63u) == 0u) {
        if (use_lfu) {
            for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
                const uint32_t f = (uint32_t) d_expert_freq[e];
                if (f > 1u) {
                    d_expert_freq[e] = (uint8_t) ((f * 3u) >> 2);
                }
            }
        }
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU) {
            const uint32_t stale_window = (uint32_t) (s_hot * 2);
            for (int32_t s = lane; s < s_hot; s += WARP_SIZE) {
                if (d_slot_hits[s] > 0u && (step - d_slot_last_used[s]) > stale_window) {
                    d_slot_hits[s] >>= 1;
                }
            }
        }
        __syncwarp();
    }

    // Load all routed IDs across [n_tokens, n_expert_used] in parallel.
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t t  = j / n_expert_used;
        const int32_t kp = j - t * n_expert_used;
        s_ids[j]         = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) kp];
        s_dup_of[j]      = -1;
        s_slot[j]        = -1;
        s_wave0_slot[j]  = -2;
    }
    __syncwarp();

    // Step 1: Deduplicate routes and lock all Hot-L1 hits in [0..s_hot-1].
    if (lane == 0) {
        uint32_t hits    = 0u;
        uint32_t pf_hits = 0u;
        int32_t  misses  = 0;
        for (int32_t j = 0; j < total_k; ++j) {
            const int32_t e = s_ids[j];
            if (e < 0 || e >= n_expert) {
                s_slot[j]       = (e < 0) ? e : -1;
                s_wave0_slot[j] = -2;
                continue;
            }
            int32_t dup_idx = -1;
            if (use_o1) {
                const int16_t prev = s_seen_first[e];
                if (prev >= 0) {
                    dup_idx = (int32_t) prev;
                } else {
                    s_seen_first[e] = (int16_t) j;
                }
            } else {
                for (int32_t p = 0; p < j; ++p) {
                    if (s_ids[p] == e) {
                        dup_idx = p;
                        break;
                    }
                }
            }
            if (dup_idx >= 0) {
                s_dup_of[j] = dup_idx;
                hits++;
                continue;
            }
            if (use_lfu) {
                const uint8_t f = d_expert_freq[e];
                if (f < 255u) {
                    d_expert_freq[e] = (uint8_t) (f + 1u);
                }
            }
            const int32_t sl = d_expert_to_slot[e];
            if (sl >= 0 && sl < s_hot) {
                d_slot_last_used[sl] = step; // locked for Pass 0
                if (d_slot_prefetched[sl] != 0u) {
                    d_slot_prefetched[sl] = 0u;
                    pf_hits++;
                }
                d_slot_hits[sl] += 1u;
                s_slot[j]        = sl;
                s_wave0_slot[j]  = -2;
                hits++;
            } else {
                s_slot[j]            = -1;
                s_wave0_slot[j]      = -2;
                s_miss_pos[misses++] = j;
            }
        }
        s_hits     = hits;
        s_pf_hits  = pf_hits;
        s_n_misses = misses;
    }
    __syncwarp();

    // Step 2: Assign unique misses to:
    //   (a) Empty Hot-L1 slots [0..s_hot-1] (warm-up) or up to max_promote=2 unlocked Hot-L1
    //       slots for proven warm misses (freq >= 3), computed in Wave 0;
    //   (b) Transient Miss-Stream Scratchpad [s_hot..n_slots-1] in Waves 0..max_waves-1,
    //       with ZERO Hot-L1 eviction!
    const int32_t n_misses    = s_n_misses;
    constexpr int32_t k_max_promote = 2;
    int32_t w0_misses         = 0;
    int32_t n_trans           = 0;
    int32_t promoted_victims  = 0;
    int32_t has_empty_hot     = 1;

    for (int32_t m = 0; m < n_misses; ++m) {
        const int32_t j = s_miss_pos[m];
        const int32_t e = s_ids[j];
        int32_t scan_mode = 0; // 0 = skip scan (transient), 1 = empty-only, 2 = empty or warm promote
        if (lane == 0) {
            const bool warm_ok = (!use_lfu || d_expert_freq[e] >= 3u);
            if (warm_ok && promoted_victims < k_max_promote) {
                scan_mode = 2;
            } else if (has_empty_hot != 0) {
                scan_mode = 1;
            }
        }
        scan_mode = __shfl_sync(0xffffffffu, scan_mode, 0);

        int32_t chosen_hot = -1;
        if (scan_mode > 0) {
            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;
            for (int32_t s = lane; s < s_hot; s += WARP_SIZE) {
                const uint32_t lu = d_slot_last_used[s];
                if (lu == step) {
                    continue; // locked by Pass 0 hit or earlier Wave 0 promotion
                }
                const int32_t cur_e = d_slot_to_expert[s];
                if (scan_mode == 1 && cur_e >= 0) {
                    continue;
                }
                uint64_t key;
                if (cur_e < 0) {
                    key = (0ULL << 48) | (uint64_t) (uint32_t) s;
                } else {
                    const bool is_hot = (policy == GGML_GPU_EXPERT_POLICY_SLRU && d_slot_hits[s] >= min_hot_hits);
                    const uint64_t tier = is_hot ? 2ULL : 1ULL;
                    const uint64_t f_bucket = use_lfu ? (uint64_t) d_expert_freq[cur_e] : 0ULL;
                    key = (tier << 48) | (f_bucket << 32) | (uint64_t) lu;
                }
                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
                const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
                if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                    best_key  = o_key;
                    best_slot = o_slot;
                }
            }
            chosen_hot = __shfl_sync(0xffffffffu, best_slot, 0);
        }

        if (lane == 0) {
            if (chosen_hot >= 0) {
                const int32_t old_e = d_slot_to_expert[chosen_hot];
                if (old_e >= 0) {
                    d_expert_to_slot[old_e] = -1;
                    s_evictions++;
                    promoted_victims++;
                    has_empty_hot = 0; // empty slots have tier 0, so none remain if we evicted a live slot
                }
                d_slot_to_expert[chosen_hot]  = e;
                d_expert_to_slot[e]           = chosen_hot;
                d_slot_last_used[chosen_hot]  = step;
                d_slot_hits[chosen_hot]       = 0u;
                d_slot_prefetched[chosen_hot] = 0u;
                s_wave0_slot[j]               = chosen_hot;
                d_miss_expert[w0_misses]      = e;
                d_miss_slot[w0_misses]        = chosen_hot;
                if (d_miss_evicted != nullptr) {
                    d_miss_evicted[w0_misses] = old_e;
                }
                w0_misses++;
            } else {
                if (scan_mode == 1) {
                    has_empty_hot = 0;
                }
                const int32_t t_idx = n_trans++;
                d_trans_miss_experts[t_idx] = e;
                if (t_idx < w_trans) {
                    const int32_t t_slot = s_hot + t_idx;
                    s_wave0_slot[j]          = t_slot;
                    d_miss_expert[w0_misses] = e;
                    d_miss_slot[w0_misses]   = t_slot;
                    if (d_miss_evicted != nullptr) {
                        d_miss_evicted[w0_misses] = -1;
                    }
                    w0_misses++;
                } else {
                    s_wave0_slot[j] = -2; // deferred to Wave (t_idx / w_trans) >= 1
                }
            }
        }
        __syncwarp();
    }

    // Step 3: Emit Pass 0 remap (Hot-L1 hits), Wave 0 remap, and snapshot remaining wave routes.
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t dup   = s_dup_of[j];
        const int32_t root  = (dup >= 0) ? dup : j;
        const int32_t p0_sl = s_slot[root];
        const int32_t w0_sl = s_wave0_slot[root];
        const int32_t re    = s_ids[root];
        d_remap_ids[j]      = p0_sl;
        d_remap_misses[j]   = w0_sl;
        d_trans_orig_ids[j] = (p0_sl < 0 && w0_sl == -2 && re >= 0 && re < n_expert) ? re : -1;
    }
    if (lane == 0) {
        *d_n_misses       = w0_misses;
        *d_trans_n_misses = n_trans;
        ese_set_graph_conditional(cond_handle, w0_misses > 0 ? 1u : 0u);
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) s_hits;
        d_stats[2] += (unsigned long long) w0_misses;
        d_stats[3] += (unsigned long long) s_evictions;
        d_stats[4] += (unsigned long long) w0_misses * (unsigned long long) expert_total_bytes;
        d_stats[7] += (unsigned long long) s_pf_hits;
    }
}

// Split Hot-Pinned L1 + Transient Miss-Stream Scratchpad: Wave w >= 1 kernel (1 warp, ~4.1 KiB smem).
// Instant <0.5 us early exit when wave_idx * w_trans >= n_trans; otherwise loads w_cnt <= w_trans
// misses strictly into transient slots [s_hot..s_hot+w_cnt-1] with ZERO Hot-L1 eviction!
__global__ void gpu_expert_transient_wave_kernel(
        const int32_t * __restrict__ d_trans_orig_ids,
        const int32_t * __restrict__ d_trans_miss_experts,
        const int32_t * __restrict__ d_trans_n_misses,
        int32_t       * __restrict__ d_remap_misses,
        int32_t       * __restrict__ d_miss_expert,
        int32_t       * __restrict__ d_miss_slot,
        int32_t       * __restrict__ d_miss_evicted,
        int32_t       * __restrict__ d_n_misses,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  s_hot,
        int32_t  w_trans,
        int32_t  wave_idx,
        int32_t  total_k,
        uint64_t expert_total_bytes,
        ese_cond_handle_t cond_handle) {
    __shared__ int16_t s_wave_slot[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t s_wave_exp[GGML_GPU_EXPERT_MAX_TOPK];

    const int32_t lane    = (int32_t) threadIdx.x;
    const int32_t n_trans = *d_trans_n_misses;
    const int32_t w_start = wave_idx * w_trans;
    const int32_t rem     = n_trans - w_start;
    const int32_t w_cnt   = (rem > 0) ? (rem < w_trans ? rem : w_trans) : 0;

    if (w_cnt <= 0) {
        for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
            d_remap_misses[j] = -2;
        }
        if (lane == 0) {
            *d_n_misses = 0;
            ese_set_graph_conditional(cond_handle, 0u);
        }
        return;
    }

    const bool use_o1 = (n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS);
    if (use_o1) {
        for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
            s_wave_slot[e] = -2;
        }
        __syncwarp();
    }

    for (int32_t k = lane; k < w_cnt; k += WARP_SIZE) {
        const int32_t e  = d_trans_miss_experts[w_start + k];
        const int32_t sl = s_hot + k;
        d_miss_expert[k] = e;
        d_miss_slot[k]   = sl;
        if (d_miss_evicted != nullptr) {
            d_miss_evicted[k] = -1;
        }
        if (use_o1) {
            if (e >= 0 && e < n_expert) {
                s_wave_slot[e] = (int16_t) sl;
            }
        } else if (k < GGML_GPU_EXPERT_MAX_TOPK) {
            s_wave_exp[k] = e;
        }
    }
    __syncwarp();

    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t e = d_trans_orig_ids[j];
        int32_t out_sl = -2;
        if (e >= 0 && e < n_expert) {
            if (use_o1) {
                out_sl = (int32_t) s_wave_slot[e];
            } else {
                const int32_t lim = w_cnt < GGML_GPU_EXPERT_MAX_TOPK ? w_cnt : GGML_GPU_EXPERT_MAX_TOPK;
                for (int32_t k = 0; k < lim; ++k) {
                    if (s_wave_exp[k] == e) {
                        out_sl = s_hot + k;
                        break;
                    }
                }
            }
        }
        d_remap_misses[j] = out_sl;
    }

    if (lane == 0) {
        *d_n_misses = w_cnt;
        ese_set_graph_conditional(cond_handle, 1u);
        d_stats[2] += (unsigned long long) w_cnt;
        d_stats[4] += (unsigned long long) w_cnt * (unsigned long long) expert_total_bytes;
    }
}

// 1-warp pre-attention lookahead predictor + Probation-only victim selector (< 1.5 us).
// Consumes F32 `d_pred_logits` [n_expert] on compute_stream immediately after the lookahead
// router GEMV so gallocr can safely reuse `d_pred_logits`, writes Top-K IDs to `d_pred_ids`,
// and (in live mode) admits up to `max_pf` predicted misses into empty or non-protected
// Probation slots (NEVER evicting Hot slots!) for overlapped UVA gather on aux_stream.
__global__ void gpu_expert_prefetch_lookahead_kernel(
        const float * __restrict__ d_pred_logits,
        int32_t  * __restrict__ d_pred_ids,
        int32_t  * __restrict__ d_expert_to_slot,
        int32_t  * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_slot_prefetched,
        const uint8_t * __restrict__ d_expert_freq,
        const uint8_t * __restrict__ d_l2_present,
        int32_t  * __restrict__ d_miss_expert,
        int32_t  * __restrict__ d_miss_slot,
        int32_t  * __restrict__ d_miss_evicted,
        int32_t  * __restrict__ d_n_misses,
        const uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  n_tok,
        int32_t  pred_k,
        int32_t  max_pf,
        float    conf_thresh,
        float    l3_conf_thresh,
        uint32_t min_hot_hits,
        uint64_t expert_total_bytes,
        int32_t  use_lfu,
        int32_t  probe_only,
        ese_cond_handle_t cond_handle,
        const int32_t * __restrict__ d_vram_draft_only = nullptr) {
    __shared__ float    s_logits[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t  s_pred[k_max_pred_k];
    __shared__ float    s_pred_val[k_max_pred_k];
    __shared__ float    s_cutoff_val;
    __shared__ int32_t  s_pf_exp[k_max_pred_k];
    __shared__ uint32_t s_protect[GGML_GPU_EXPERT_MAX_EXPERTS / 32];
    __shared__ int32_t  s_n_pf;
    __shared__ uint32_t s_cur_step;

    const int32_t lane   = (int32_t) threadIdx.x;
    if (d_vram_draft_only != nullptr) {
        int32_t vd = 0;
        if (lane == 0) {
            vd = __ldcg(d_vram_draft_only);
        }
        vd = __shfl_sync(0xffffffffu, vd, 0);
        if (vd != 0) {
            if (lane == 0) {
                *d_n_misses = 0;
                ese_set_graph_conditional(cond_handle, 0u);
            }
            return;
        }
    }
    const int32_t eff_ne = n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS ? n_expert : GGML_GPU_EXPERT_MAX_EXPERTS;
    const int32_t eff_k  = pred_k <= k_max_pred_k ? (pred_k <= eff_ne ? pred_k : eff_ne) : k_max_pred_k;
    const int32_t scan_k = (eff_k < eff_ne) ? (eff_k + 1) : eff_k;

    for (int32_t e = lane; e < eff_ne; e += WARP_SIZE) {
        float best_t = d_pred_logits[e];
        for (int32_t t = 1; t < n_tok; ++t) {
            const float vt = d_pred_logits[(int64_t) t * (int64_t) n_expert + e];
            if (vt > best_t) {
                best_t = vt;
            }
        }
        s_logits[e] = best_t;
    }
    s_protect[lane] = 0u;
    if (lane == 0) {
        s_cutoff_val = -INFINITY;
    }
    __syncwarp();

    for (int32_t k = 0; k < scan_k; ++k) {
        float   best_v = -INFINITY;
        int32_t best_e = -1;
        for (int32_t e = lane; e < eff_ne; e += WARP_SIZE) {
            const float v = s_logits[e];
            if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, best_v, offset);
            const int32_t oe = __shfl_down_sync(0xffffffffu, best_e, offset);
            if (ov > best_v || (ov == best_v && oe >= 0 && (best_e < 0 || oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            if (best_e >= 0) {
                s_logits[best_e] = -FLT_MAX;
            }
            if (k < eff_k) {
                s_pred[k]     = best_e;
                s_pred_val[k] = best_v;
                d_pred_ids[k] = best_e;
            } else {
                s_cutoff_val = best_v;
            }
        }
        __syncwarp();
    }

    if (probe_only != 0 || max_pf <= 0) {
        if (lane == 0) {
            *d_n_misses = 0;
            ese_set_graph_conditional(cond_handle, 0u);
        }
        return;
    }

    if (lane == 0) {
        s_cur_step = *d_step_counter;
        const float cutoff = isfinite(s_cutoff_val) ? s_cutoff_val : (eff_k > 0 ? s_pred_val[eff_k - 1] : 0.0f);
        const float top0   = eff_k > 0 ? s_pred_val[0] : cutoff;
        const float spread = fmaxf(top0 - cutoff, 1e-6f);
        int32_t n_pf = 0;
        for (int32_t k = 0; k < eff_k; ++k) {
            const int32_t e = s_pred[k];
            if (e < 0 || e >= n_expert) continue;
            const int32_t sl = d_expert_to_slot[e];
            if (sl >= 0 && sl < n_slots) {
                s_protect[sl >> 5] |= (1u << (sl & 31));
            } else if (n_pf < max_pf) {
                const float rel_margin = (s_pred_val[k] - cutoff) / spread;
                const bool fast_tier = (d_l2_present == nullptr) || (d_l2_present[e] != 0u);
                const float req_conf = fast_tier ? conf_thresh : l3_conf_thresh;
                if (req_conf <= 0.0f || rel_margin >= req_conf) {
                    s_pf_exp[n_pf++] = e;
                }
            }
        }
        s_n_pf = n_pf;
    }
    __syncwarp();

    const int32_t n_pf = s_n_pf;
    int32_t n_actual   = 0;

    for (int32_t m = 0; m < n_pf; ++m) {
        uint64_t best_key  = UINT64_MAX;
        int32_t  best_slot = -1;

        for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
            if ((s_protect[s >> 5] >> (s & 31)) & 1u) {
                continue;
            }
            const int32_t cur_e = d_slot_to_expert[s];
            uint64_t key;
            if (cur_e < 0) {
                key = (0ULL << 48) | (uint64_t) (uint32_t) s;
            } else {
                if (d_slot_hits[s] >= min_hot_hits) {
                    continue; // NEVER evict Hot slots for speculative prefetch!
                }
                const uint64_t f_bucket = use_lfu
                    ? (uint64_t) d_expert_freq[cur_e]
                    : 0ULL;
                key = (1ULL << 48) | (f_bucket << 32) | (uint64_t) d_slot_last_used[s];
            }
            if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                best_key  = key;
                best_slot = s;
            }
        }

        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
            const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
            if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                best_key  = o_key;
                best_slot = o_slot;
            }
        }

        const int32_t chosen = __shfl_sync(0xffffffffu, best_slot, 0);
        if (chosen < 0) {
            break; // no empty or unprotected Probation slot available
        }

        if (lane == 0) {
            const int32_t e     = s_pf_exp[m];
            const int32_t old_e = d_slot_to_expert[chosen];
            if (old_e >= 0) {
                d_expert_to_slot[old_e] = -1;
            }
            d_slot_to_expert[chosen]  = e;
            d_expert_to_slot[e]       = chosen;
            d_slot_last_used[chosen]  = s_cur_step;
            d_slot_hits[chosen]       = 0u;
            d_slot_prefetched[chosen] = 1u;
            s_protect[chosen >> 5]   |= (1u << (chosen & 31));
            d_miss_expert[n_actual]   = e;
            d_miss_slot[n_actual]     = chosen;
            if (d_miss_evicted != nullptr) {
                d_miss_evicted[n_actual] = old_e;
            }
            n_actual++;
        }
        __syncwarp();
    }

    if (lane == 0) {
        *d_n_misses = n_actual;
        ese_set_graph_conditional(cond_handle, n_actual > 0 ? 1u : 0u);
        if (n_actual > 0) {
            d_stats[6] += (unsigned long long) n_actual;
            d_stats[8] += (unsigned long long) n_actual * (unsigned long long) expert_total_bytes;
        }
    }
}

// Instant (< 1 us, 0 PCIe bytes) handoff from GPU-streamed prefill to decode:
// Adopts all n_slots experts ALREADY residing in VRAM (described by d_prefill_slot_e[0..n_slots-1],
// including the Top-R frequency-pinned resident experts!), using d_prefill_freq to promote hot
// experts into SLRU Hot tier and place cold ones in Probation for immediate decode replacement!
__global__ void gpu_expert_adopt_prefill_slots_kernel(
        uint32_t * __restrict__ d_prefill_freq,
        const int32_t * __restrict__ d_prefill_slot_e,
        int32_t  * __restrict__ d_expert_to_slot,
        int32_t  * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_expert_freq,
        uint8_t  * __restrict__ d_slot_prefetched,
        int32_t  * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  r_count,
        uint32_t min_hot_hits) {
    __shared__ uint32_t s_freq[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ uint64_t s_sum_freq;
    __shared__ uint32_t s_cnt_nz;
    __shared__ uint32_t s_max_freq;
    __shared__ uint32_t s_adopted;

    const int32_t tid    = (int32_t) threadIdx.x;
    const int32_t eff_ne = n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS ? n_expert : GGML_GPU_EXPERT_MAX_EXPERTS;

    if (tid == 0) {
        s_sum_freq = 0ULL;
        s_cnt_nz   = 0u;
        s_max_freq = 0u;
        s_adopted  = 0u;
    }
    __syncthreads();

    for (int32_t e = tid; e < n_expert; e += (int32_t) blockDim.x) {
        const uint32_t f = d_prefill_freq[e];
        d_prefill_freq[e]   = 0u;
        d_expert_to_slot[e] = -1;
        d_expert_freq[e]    = 0u;
        if (e < eff_ne) {
            s_freq[e] = f;
        }
        if (f > 0u) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&s_sum_freq), (unsigned long long) f);
            atomicAdd(&s_cnt_nz, 1u);
            atomicMax(&s_max_freq, f);
        }
    }
    for (int32_t s = tid; s < n_slots; s += (int32_t) blockDim.x) {
        d_slot_to_expert[s]  = -1;
        d_slot_last_used[s]  = 0u;
        d_slot_hits[s]       = 0u;
        d_slot_prefetched[s] = 0u;
    }
    __syncthreads();

    const uint32_t max_f      = s_max_freq;
    const uint32_t mean_f     = (s_cnt_nz > 0u) ? (uint32_t) (s_sum_freq / (uint64_t) s_cnt_nz) : 1u;
    const uint32_t hot_thresh = mean_f > 1u ? mean_f : 1u;

    if (max_f > 0u) {
        for (int32_t e = tid; e < eff_ne; e += (int32_t) blockDim.x) {
            const uint32_t f = s_freq[e];
            if (f > 0u) {
                uint32_t scaled = (uint32_t) (((uint64_t) f * 8ULL + (uint64_t) max_f / 2ULL) / (uint64_t) max_f);
                if (scaled < 1u) scaled = 1u;
                if (scaled > 8u) scaled = 8u;
                d_expert_freq[e] = (uint8_t) scaled;
            }
        }
    }

    for (int32_t s = tid; s < n_slots; s += (int32_t) blockDim.x) {
        const int32_t e = d_prefill_slot_e[s];
        if (e >= 0 && e < n_expert) {
            const uint32_t f = (e < eff_ne) ? s_freq[e] : 0u;
            const bool is_hot = (s < r_count && f >= hot_thresh) || (f >= hot_thresh * 2u);
            d_slot_to_expert[s] = e;
            d_expert_to_slot[e] = s;
            d_slot_last_used[s] = is_hot ? 2u : 1u;
            d_slot_hits[s]      = is_hot ? min_hot_hits : 0u;
            atomicAdd(&s_adopted, 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        *d_n_misses     = 0;
        *d_step_counter = 2u;
        d_stats[5] += (unsigned long long) s_adopted;
    }
}

// Fast device-side cache metadata invalidation (preserves d_prefill_freq & d_stats).
// Called after GPU-streamed chunked prefill overwrites VRAM slabs, right before decode/seeding.
__global__ void gpu_expert_invalidate_cache_meta_kernel(
        int32_t * __restrict__ d_expert_to_slot,
        int32_t * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_expert_freq,
        uint8_t  * __restrict__ d_slot_prefetched,
        int32_t * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        int32_t n_expert,
        int32_t n_slots) {
    for (int32_t e = (int32_t) threadIdx.x; e < n_expert; e += (int32_t) blockDim.x) {
        d_expert_to_slot[e] = -1;
        d_expert_freq[e]    = 0u;
    }
    for (int32_t s = (int32_t) threadIdx.x; s < n_slots; s += (int32_t) blockDim.x) {
        d_slot_to_expert[s]  = -1;
        d_slot_last_used[s]  = 0u;
        d_slot_hits[s]       = 0u;
        d_slot_prefetched[s] = 0u;
    }
    if (threadIdx.x == 0) {
        *d_n_misses     = 0;
        *d_step_counter = 0u;
    }
}

// Remap global expert IDs [k_used, n_tokens] (possibly strided) via lookup tables into
// chunk-local [0..cnt-1] for target_chunk, or -1 for all other chunks.
__global__ void gpu_expert_chunk_remap_ids_mapped_kernel(
        const int32_t * __restrict__ d_ids,
        const int32_t * __restrict__ d_e2chunk,
        const int32_t * __restrict__ d_e2local,
        int32_t * __restrict__ d_chunk_ids,
        int32_t n_expert,
        int32_t n_tokens,
        int32_t k_used,
        int32_t ids_row_stride,
        int32_t target_chunk) {
    const int32_t total = n_tokens * k_used;
    const int32_t tid   = (int32_t) blockIdx.x * (int32_t) blockDim.x + (int32_t) threadIdx.x;
    const int32_t str   = (int32_t) gridDim.x  * (int32_t) blockDim.x;
    for (int32_t idx = tid; idx < total; idx += str) {
        const int32_t t = idx / k_used;
        const int32_t r = idx - t * k_used;
        const int32_t e = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) r];
        d_chunk_ids[idx] = (e >= 0 && e < n_expert && d_e2chunk[e] == target_chunk) ? d_e2local[e] : -1;
    }
}

// Single-pass Q8_1 quantization of all n_tokens rows of src1 ONCE per layer before the
// prefill chunk loop (eliminates 10x-32x redundant FP32 reads & reductions across chunks).
template <mmq_q8_1_ds_layout ds_layout>
static __global__ void gpu_expert_quantize_src1_q8_1_mmq_kernel(
        const float * __restrict__ x,
        block_q8_1_mmq * __restrict__ y_tokens,
        int64_t ne00,
        int64_t stride_token,
        int64_t ne0_padded,
        int32_t n_tokens) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0_padded) {
        return;
    }

    const int32_t tok = (int32_t) blockIdx.x;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const float4 xi = (i0 < ne00)
        ? x4[((int64_t) tok * stride_token + i0) / 4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    float d = d_inv > 0.0f ? (1.0f / d_inv) : 0.0f;
    const char4 q = make_char4(
            (int8_t) roundf(xi.x * d_inv), (int8_t) roundf(xi.y * d_inv),
            (int8_t) roundf(xi.z * d_inv), (int8_t) roundf(xi.w * d_inv));

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, offset, WARP_SIZE);
        }
        sum = d * sum_q;
    }

    const int64_t block = i0 / (4 * QK8_1);
    const int64_t iqs   = i0 % (4 * QK8_1);
    const int64_t ib    = block * (int64_t) n_tokens + (int64_t) tok;
    reinterpret_cast<char4 *>(y_tokens[ib].qs)[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y_tokens[ib].d2s6[2 + iqs / 16] = sum;
        }
        if (iqs % 64 == 0) {
            y_tokens[ib].d2s6[iqs / 64] = d;
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            d   = fmaxf(-65504.0f, fminf(65504.0f, d));
            sum = fmaxf(-65504.0f, fminf(65504.0f, sum));
            y_tokens[ib].ds4[iqs / 32] = make_half2(d, sum);
        } else {
            y_tokens[ib].d4[iqs / 32] = d;
        }
    }
}

// Active-only L2-cached warp-per-block gather of pre-quantized Q8_1 token blocks for chunk rows [0..expert_bounds[cnt]).
// 1 warp (32 lanes) copies one 144-byte block_q8_1_mmq (36 x uint32):
//   lanes 0..31 copy bytes 0..127 (1 exact 128-byte coalesced transaction),
//   lanes 0..3  copy bytes 128..143 (remaining 16 bytes).
// Zero 64-bit divisions in the inner loop!
static __global__ void gpu_expert_gather_q8_1_mmq_kernel(
        const block_q8_1_mmq * __restrict__ src_tokens,
        block_q8_1_mmq       * __restrict__ dst_compact,
        const int32_t        * __restrict__ ids_dst,
        const int32_t        * __restrict__ expert_bounds,
        int32_t cnt,
        int32_t k_used,
        int32_t n_tokens,
        int32_t ne_rows,
        int32_t n_blocks_k) {
    static_assert(sizeof(block_q8_1_mmq) == 36 * sizeof(uint32_t), "expected 144-byte block_q8_1_mmq");
    const int32_t total_active = expert_bounds[cnt];
    if (total_active <= 0) {
        return;
    }
    const int32_t lane          = (int32_t) (threadIdx.x & 31);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t) (blockDim.x >> 5);
    const int32_t total_warps   = total_active * n_blocks_k;
    const int32_t warp_stride   = (int32_t) gridDim.x * warps_per_blk;

    for (int32_t w = (int32_t) blockIdx.x * warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m = w / n_blocks_k;
        const int32_t b = w - m * n_blocks_k;
        int32_t tok = 0;
        if (lane == 0) {
            tok = ids_dst[m] / k_used;
        }
        tok = __shfl_sync(0xFFFFFFFF, tok, 0);
        const uint32_t * src32 = reinterpret_cast<const uint32_t *>(&src_tokens[(size_t) b * (size_t) n_tokens + (size_t) tok]);
        uint32_t       * dst32 = reinterpret_cast<uint32_t *>(&dst_compact[(size_t) b * (size_t) ne_rows + (size_t) m]);
        dst32[lane] = src32[lane];
        if (lane < 4) {
            dst32[32 + lane] = src32[32 + lane];
        }
    }
}

// Fused activation (SILU/GELU/SWIGLU_OAI) + direct active-only Q8_1 quantization for w_down.
// Eliminates writing par_node, copying ids_dst->ids_src1, and quantizing all ne_rows per chunk!
// 1 warp (32 lanes x 4 floats = 128 elems) produces 1 exact block_q8_1_mmq.
template <bool TWO_COMP, int UNARY_KIND, mmq_q8_1_ds_layout ds_layout>
static __global__ void gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel(
        const float    * __restrict__ src_gate_or_ug,
        const float    * __restrict__ src_up_or_null,
        block_q8_1_mmq * __restrict__ dst_q8_1,
        const int32_t  * __restrict__ ids_dst,
        const int32_t  * __restrict__ expert_bounds,
        int32_t cnt,
        int32_t n_ff,
        int32_t n_blocks_ff,
        int32_t ne_rows,
        float   limit) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;
    constexpr float GELU_COEF_A    = 0.044715f;
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

    const int32_t total_active = expert_bounds[cnt];
    if (total_active <= 0) {
        return;
    }

    const bool has_limit = (limit >= 1e-6f);
    const int32_t lane          = (int32_t) (threadIdx.x & 31);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t) (blockDim.x >> 5);
    const int64_t total_warps   = (int64_t) total_active * (int64_t) n_blocks_ff;
    const int64_t warp_stride   = (int64_t) gridDim.x * (int64_t) warps_per_blk;

    auto apply_act = [&](float xg, float xu) -> float {
        if constexpr (UNARY_KIND == 0) { // SILU
            if (has_limit) {
                const float g = fminf(xg / (1.0f + expf(-xg)), limit);
                return fmaxf(-limit, fminf(limit, xu)) * g;
            }
            return xg * xu / (1.0f + expf(-xg));
        } else if constexpr (UNARY_KIND == 1) { // GELU
            return 0.5f * xg * xu * (1.0f + tanhf(SQRT_2_OVER_PI * xg * (1.0f + GELU_COEF_A * xg * xg)));
        } else if constexpr (UNARY_KIND == 2) { // SWIGLU_OAI (alpha=1.702, limit=7.0)
            const float g = fminf(xg, 7.0f);
            const float u = fmaxf(-7.0f, fminf(7.0f, xu));
            return (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
        } else { // RELU_SQR with optional tanh soft-cap (NemoChonk)
            const float v = has_limit ? (limit * tanhf(xg / limit)) : xg;
            return v > 0.0f ? (v * v) : 0.0f;
        }
    };

    for (int64_t w = (int64_t) blockIdx.x * (int64_t) warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m   = (int32_t) (w / n_blocks_ff);
        const int32_t b   = (int32_t) (w - (int64_t) m * n_blocks_ff);
        const int32_t row = ids_dst[m];
        const int32_t i0  = b * (4 * QK8_1) + lane * 4;

        float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i0 < n_ff) {
            if constexpr (UNARY_KIND == 3) {
                const float * g_row = src_gate_or_ug + (size_t) row * (size_t) n_ff;
                const float4 g4 = reinterpret_cast<const float4 *>(g_row)[i0 / 4];
                xi.x = apply_act(g4.x, 0.0f);
                xi.y = apply_act(g4.y, 0.0f);
                xi.z = apply_act(g4.z, 0.0f);
                xi.w = apply_act(g4.w, 0.0f);
            } else {
                const float * g_row = TWO_COMP
                    ? (src_gate_or_ug + (size_t) row * (size_t) (2 * n_ff))
                    : (src_gate_or_ug + (size_t) row * (size_t) n_ff);
                const float * u_row = TWO_COMP
                    ? (g_row + n_ff)
                    : (src_up_or_null + (size_t) row * (size_t) n_ff);
                const float4 g4 = reinterpret_cast<const float4 *>(g_row)[i0 / 4];
                const float4 u4 = reinterpret_cast<const float4 *>(u_row)[i0 / 4];
                xi.x = apply_act(g4.x, u4.x);
                xi.y = apply_act(g4.y, u4.y);
                xi.z = apply_act(g4.z, u4.z);
                xi.w = apply_act(g4.w, u4.w);
            }
        }

        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }

        float sum = 0.0f;
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
            }
        }

        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        float d = d_inv > 0.0f ? (1.0f / d_inv) : 0.0f;
        const char4 q = make_char4(
                (int8_t) roundf(xi.x * d_inv), (int8_t) roundf(xi.y * d_inv),
                (int8_t) roundf(xi.z * d_inv), (int8_t) roundf(xi.w * d_inv));

        const int64_t ib  = (int64_t) b * (int64_t) ne_rows + (int64_t) m;
        const int32_t iqs = lane * 4;
        reinterpret_cast<char4 *>(dst_q8_1[ib].qs)[lane] = q;

        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                dst_q8_1[ib].d2s6[2 + iqs / 16] = sum;
            }
            if (iqs % 64 == 0) {
                dst_q8_1[ib].d2s6[iqs / 64] = d;
            }
        } else if (iqs % 32 == 0) {
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                d   = fmaxf(-65504.0f, fminf(65504.0f, d));
                sum = fmaxf(-65504.0f, fminf(65504.0f, sum));
                dst_q8_1[ib].ds4[iqs / 32] = make_half2(d, sum);
            } else {
                dst_q8_1[ib].d4[iqs / 32] = d;
            }
        }
    }
}

// Fused DeepSeek-V4.1 MoE prefill activation + routing-weight scale + BF16 rounding +
// 32-element FP8_E8M0 QAT + direct active-only block_q8_1_mmq quantization for w_down.
// Each warp (32 lanes x 4 floats = 128 elems) spans 4 exact 32-element QAT groups (8 lanes/group),
// performing the exact DeepSeek-V4.1 math in registers with zero intermediate HBM traffic.
template <mmq_q8_1_ds_layout ds_layout>
static __global__ void gpu_expert_fused_dsv41_to_q8_1_mmq_kernel(
        const float    * __restrict__ src_gate,
        const float    * __restrict__ src_up,
        const float    * __restrict__ src_weights,
        block_q8_1_mmq * __restrict__ dst_q8_1,
        const int32_t  * __restrict__ ids_dst,
        const int32_t  * __restrict__ expert_bounds,
        int32_t cnt,
        int32_t n_ff,
        int32_t n_blocks_ff,
        int32_t ne_rows,
        float   limit) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int32_t total_active = expert_bounds[cnt];
    if (total_active <= 0) {
        return;
    }

    const int32_t lane          = (int32_t) (threadIdx.x & 31);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t) (blockDim.x >> 5);
    const int64_t total_warps   = (int64_t) total_active * (int64_t) n_blocks_ff;
    const int64_t warp_stride   = (int64_t) gridDim.x * (int64_t) warps_per_blk;
    const unsigned grp_mask     = 0xFFu << (lane & ~7);

    auto apply_dsv41 = [&](float xg, float xu, float w) -> float {
        float u = ggml_qat_round_bf16(xu);
        u = fmaxf(-limit, fminf(limit, u));
        float g = ggml_qat_round_bf16(xg);
        g = fminf(limit, g);
        return ggml_qat_round_bf16((g / (1.0f + expf(-g))) * u * w);
    };

    for (int64_t w = (int64_t) blockIdx.x * (int64_t) warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m   = (int32_t) (w / n_blocks_ff);
        const int32_t b   = (int32_t) (w - (int64_t) m * n_blocks_ff);
        const int32_t row = ids_dst[m];
        const int32_t i0  = b * (4 * QK8_1) + lane * 4;
        const bool in_bounds = (i0 < n_ff);

        float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (in_bounds) {
            const float rw = src_weights[row];
            const float * g_row = src_gate + (size_t) row * (size_t) n_ff;
            const float * u_row = src_up   + (size_t) row * (size_t) n_ff;
            const float4 g4 = reinterpret_cast<const float4 *>(g_row)[i0 / 4];
            const float4 u4 = reinterpret_cast<const float4 *>(u_row)[i0 / 4];
            xi.x = apply_dsv41(g4.x, u4.x, rw);
            xi.y = apply_dsv41(g4.y, u4.y, rw);
            xi.z = apply_dsv41(g4.z, u4.z, rw);
            xi.w = apply_dsv41(g4.w, u4.w, rw);
        }

        // Exact 32-element FP8_E8M0 QAT per 8-lane sub-warp group.
        float qmax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
        const unsigned bad = __ballot_sync(0xFFFFFFFF,
                in_bounds && (!isfinite(xi.x) || !isfinite(xi.y) || !isfinite(xi.z) || !isfinite(xi.w)));
        const bool grp_invalid = (bad & grp_mask) != 0u;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFF, qmax, offset, WARP_SIZE));
        }
        if (in_bounds) {
            if (grp_invalid) {
                xi = make_float4(NAN, NAN, NAN, NAN);
            } else {
                const float qscale = ggml_qat_group_scale(qmax, GGML_QAT_FP8_E8M0);
                xi.x = ggml_qat_value(xi.x, qscale, GGML_QAT_FP8_E8M0);
                xi.y = ggml_qat_value(xi.y, qscale, GGML_QAT_FP8_E8M0);
                xi.z = ggml_qat_value(xi.z, qscale, GGML_QAT_FP8_E8M0);
                xi.w = ggml_qat_value(xi.w, qscale, GGML_QAT_FP8_E8M0);
            }
        }

        // Direct block_q8_1_mmq quantization for w_down MMQ_ID.
        float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
        for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }

        float sum = 0.0f;
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
            }
        }

        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        float d = d_inv > 0.0f ? (1.0f / d_inv) : 0.0f;
        const char4 q = make_char4(
                (int8_t) roundf(xi.x * d_inv), (int8_t) roundf(xi.y * d_inv),
                (int8_t) roundf(xi.z * d_inv), (int8_t) roundf(xi.w * d_inv));

        const int64_t ib  = (int64_t) b * (int64_t) ne_rows + (int64_t) m;
        const int32_t iqs = lane * 4;
        reinterpret_cast<char4 *>(dst_q8_1[ib].qs)[lane] = q;

        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                dst_q8_1[ib].d2s6[2 + iqs / 16] = sum;
            }
            if (iqs % 64 == 0) {
                dst_q8_1[ib].d2s6[iqs / 64] = d;
            }
        } else if (iqs % 32 == 0) {
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                d   = fmaxf(-65504.0f, fminf(65504.0f, d));
                sum = fmaxf(-65504.0f, fminf(65504.0f, sum));
                dst_q8_1[ib].ds4[iqs / 32] = make_half2(d, sum);
            } else {
                dst_q8_1[ib].d4[iqs / 32] = d;
            }
        }
    }
}

// Fallback sparse-indexed DeepSeek-V4.1 activation + QAT kernel when writing F32 par_node.
static __global__ void gpu_expert_fused_dsv41_indexed_kernel(
        const float   * __restrict__ src_gate,
        const float   * __restrict__ src_up,
        const float   * __restrict__ src_weights,
        float         * __restrict__ dst_par,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        int32_t cnt,
        int32_t n_ff,
        float   limit) {
    const int32_t total_active = expert_bounds[cnt];
    if (total_active <= 0) {
        return;
    }
    const int32_t groups_per_row = n_ff / 32;
    const int32_t lane          = (int32_t) (threadIdx.x & 31);
    const int32_t warp_in_blk   = (int32_t) (threadIdx.x >> 5);
    const int32_t warps_per_blk = (int32_t) (blockDim.x >> 5);
    const int64_t total_warps   = (int64_t) total_active * (int64_t) groups_per_row;
    const int64_t warp_stride   = (int64_t) gridDim.x * (int64_t) warps_per_blk;

    for (int64_t w = (int64_t) blockIdx.x * (int64_t) warps_per_blk + warp_in_blk;
         w < total_warps;
         w += warp_stride) {
        const int32_t m   = (int32_t) (w / groups_per_row);
        const int32_t g   = (int32_t) (w - (int64_t) m * groups_per_row);
        const int32_t row = ids_dst[m];
        const int64_t idx = (int64_t) row * (int64_t) n_ff + (int64_t) g * 32 + lane;

        float u = ggml_qat_round_bf16(src_up[idx]);
        u = fmaxf(-limit, fminf(limit, u));
        float gv = ggml_qat_round_bf16(src_gate[idx]);
        gv = fminf(limit, gv);
        const float h = ggml_qat_round_bf16((gv / (1.0f + expf(-gv))) * u * src_weights[row]);

        float maximum = fabsf(h);
        const unsigned invalid = __ballot_sync(0xFFFFFFFF, !isfinite(h));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFF, maximum, offset, WARP_SIZE));
        }
        const float scale = ggml_qat_group_scale(maximum, GGML_QAT_FP8_E8M0);
        dst_par[idx] = invalid ? NAN : ggml_qat_value(h, scale, GGML_QAT_FP8_E8M0);
    }
}

// Sparse-indexed fused_mul_unary kernel: processes ONLY the active rows ids_dst[0 .. expert_bounds[cnt]-1]
// for the current chunk instead of scanning all n_tokens*k_used rows (~10x less activation HBM traffic!).
// Bit-exact with ggml/src/ggml-cuda/unary.cu for SILU (with/without limit) and GELU, both 2-comp and 3-comp.
template <bool TWO_COMP, int UNARY_KIND>
__global__ void gpu_expert_fused_mul_unary_indexed_kernel(
        const float   * __restrict__ src_gate_or_ug,
        const float   * __restrict__ src_up_or_null,
        float         * __restrict__ dst_par,
        const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds,
        int32_t cnt,
        int32_t n_ff,
        float   limit) {
    const int32_t total_active = expert_bounds[cnt];
    if (total_active <= 0) {
        return;
    }
    constexpr float GELU_COEF_A    = 0.044715f;
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    const bool has_limit = (limit >= 1e-6f);

    for (int32_t m = (int32_t) blockIdx.x; m < total_active; m += (int32_t) gridDim.x) {
        const int32_t row = ids_dst[m];
        float * out_row = dst_par + (size_t) row * (size_t) n_ff;
        const float * g_row = (TWO_COMP && UNARY_KIND != 3)
            ? (src_gate_or_ug + (size_t) row * (size_t) (2 * n_ff))
            : (src_gate_or_ug + (size_t) row * (size_t) n_ff);
        const float * u_row = (UNARY_KIND == 3)
            ? nullptr
            : (TWO_COMP ? (g_row + n_ff) : (src_up_or_null + (size_t) row * (size_t) n_ff));

        for (int32_t j = (int32_t) threadIdx.x; j < n_ff; j += (int32_t) blockDim.x) {
            const float xg = g_row[j];
            if constexpr (UNARY_KIND == 3) { // RELU_SQR with optional tanh soft-cap
                const float v = has_limit ? (limit * tanhf(xg / limit)) : xg;
                out_row[j] = v > 0.0f ? (v * v) : 0.0f;
            } else {
                const float xu = u_row[j];
                if constexpr (UNARY_KIND == 0) { // SILU
                    if (has_limit) {
                        float g = fminf(xg / (1.0f + expf(-xg)), limit);
                        out_row[j] = fmaxf(-limit, fminf(limit, xu)) * g;
                    } else {
                        out_row[j] = xg * xu / (1.0f + expf(-xg));
                    }
                } else { // GELU
                    out_row[j] = 0.5f * xg * xu * (1.0f + tanhf(SQRT_2_OVER_PI * xg * (1.0f + GELU_COEF_A * xg * xg)));
                }
            }
        }
    }
}

static __device__ __forceinline__ uint16_t gpu_expert_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ uint16_t gpu_expert_f32_to_f16_bits(float f) {
    const __half h = __float2half(f);
    return *reinterpret_cast<const uint16_t *>(&h);
}

// Gather F32 input rows selected by ids_src1[0..total_rows-1] and cast directly to BF16/F16.
// If d_total_rows != nullptr, reads total_rows directly on GPU (zero host sync!).
template <bool IS_BF16>
__global__ void gpu_expert_gather_cast_f32_to_half_kernel(
        const char    * __restrict__ src1_base,
        size_t          src1_nb1,
        const int32_t * __restrict__ ids_src1,
        uint16_t      * __restrict__ dst_half,
        int32_t         total_rows,
        int32_t         ne0,
        const int32_t * __restrict__ d_total_rows = nullptr) {
    if (d_total_rows != nullptr) {
        total_rows = *d_total_rows;
    }
    for (int32_t r = (int32_t) blockIdx.x; r < total_rows; r += (int32_t) gridDim.x) {
        const int32_t src_row = ids_src1[r];
        const float * in_row = reinterpret_cast<const float *>(src1_base + (size_t) src_row * src1_nb1);
        uint16_t * out_row = dst_half + (size_t) r * (size_t) ne0;
        for (int32_t j = (int32_t) threadIdx.x; j < ne0; j += (int32_t) blockDim.x) {
            const float v = in_row[j];
            out_row[j] = IS_BF16 ? gpu_expert_f32_to_bf16_rne(v) : gpu_expert_f32_to_f16_bits(v);
        }
    }
}

// Fused contiguous activation + BF16/F16 cast directly from F32 up/gate outputs into par_half.
// UNARY_KIND: 0 = SILU, 1 = GELU, 2 = SWIGLU_OAI.
template <bool TWO_COMP, int UNARY_KIND, bool IS_BF16>
__global__ void gpu_expert_fused_mul_unary_to_half_kernel(
        const float   * __restrict__ src_gate_or_ug,
        const float   * __restrict__ src_up_or_null,
        uint16_t      * __restrict__ dst_par_half,
        int32_t         total_rows,
        int32_t         n_ff,
        float           limit,
        const int32_t * __restrict__ d_total_rows = nullptr) {
    if (d_total_rows != nullptr) {
        total_rows = *d_total_rows;
    }
    constexpr float GELU_COEF_A    = 0.044715f;
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    const bool has_limit = (limit >= 1e-6f);

    for (int32_t r = (int32_t) blockIdx.x; r < total_rows; r += (int32_t) gridDim.x) {
        const float * g_row = (TWO_COMP && UNARY_KIND != 3)
            ? (src_gate_or_ug + (size_t) r * (size_t) (2 * n_ff))
            : (src_gate_or_ug + (size_t) r * (size_t) n_ff);
        const float * u_row = (UNARY_KIND == 3)
            ? nullptr
            : (TWO_COMP ? (g_row + n_ff) : (src_up_or_null + (size_t) r * (size_t) n_ff));
        uint16_t * out_row = dst_par_half + (size_t) r * (size_t) n_ff;

        for (int32_t j = (int32_t) threadIdx.x; j < n_ff; j += (int32_t) blockDim.x) {
            const float xg = g_row[j];
            float out = 0.0f;
            if constexpr (UNARY_KIND == 3) { // RELU_SQR with optional tanh soft-cap
                const float v = has_limit ? (limit * tanhf(xg / limit)) : xg;
                out = v > 0.0f ? (v * v) : 0.0f;
            } else {
                const float xu = u_row[j];
                if constexpr (UNARY_KIND == 0) { // SILU
                    if (has_limit) {
                        const float g = fminf(xg / (1.0f + expf(-xg)), limit);
                        out = fmaxf(-limit, fminf(limit, xu)) * g;
                    } else {
                        out = xg * xu / (1.0f + expf(-xg));
                    }
                } else if constexpr (UNARY_KIND == 1) { // GELU
                    out = 0.5f * xg * xu * (1.0f + tanhf(SQRT_2_OVER_PI * xg * (1.0f + GELU_COEF_A * xg * xg)));
                } else { // SWIGLU_OAI (alpha=1.702, limit=7.0)
                    const float g = fminf(xg, 7.0f);
                    const float u = fmaxf(-7.0f, fminf(7.0f, xu));
                    out = (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
                }
            }
            out_row[j] = IS_BF16 ? gpu_expert_f32_to_bf16_rne(out) : gpu_expert_f32_to_f16_bits(out);
        }
    }
}

// Scatter contiguous F32 down outputs back to down_node rows via ids_dst[0..total_rows-1].
__global__ void gpu_expert_scatter_f32_kernel(
        const float   * __restrict__ src_contig,
        float         * __restrict__ dst_base,
        const int32_t * __restrict__ ids_dst,
        int32_t         total_rows,
        int32_t         ne0,
        const int32_t * __restrict__ d_total_rows = nullptr) {
    if (d_total_rows != nullptr) {
        total_rows = *d_total_rows;
    }
    for (int32_t r = (int32_t) blockIdx.x; r < total_rows; r += (int32_t) gridDim.x) {
        const int32_t dst_row = ids_dst[r];
        const float * in_row  = src_contig + (size_t) r * (size_t) ne0;
        float       * out_row = dst_base   + (size_t) dst_row * (size_t) ne0;
        for (int32_t j = (int32_t) threadIdx.x; j < ne0; j += (int32_t) blockDim.x) {
            out_row[j] = in_row[j];
        }
    }
}

// ESE v3.0 R5c: Zero-Sync Device-Side Persistent Tensor Core (WMMA) Grouped GEMM for BF16/F16 MoE Prefill.
// Eliminates per-chunk D2H expert_bounds + cudaStreamSynchronize + serial cublasGemmEx host loop!
// Computes Y[b..b+n_e, 0..N-1] = X[b..b+n_e, 0..K-1] @ W[slot_base+e, 0..N-1, 0..K-1]^T (F32 acc).
// Block: 128 threads (4 warps = 2x2 grid of 16x16 WMMA tiles -> 32x32 output tile per CTA).
template <bool IS_BF16>
__global__ void gpu_expert_grouped_gemm_wmma_kernel(
        const uint16_t * __restrict__ X_base,
        const char     * __restrict__ W_base,
        size_t                        W_nb2,
        float          * __restrict__ Y_base,
        const int32_t  * __restrict__ d_bounds,
        int32_t                       cnt,
        int32_t                       slot_base,
        int32_t                       N,
        int32_t                       K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if constexpr (IS_BF16) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
        return;
#endif
    }
    using namespace nvcuda;
    using half_elem_t = typename std::conditional<IS_BF16, __nv_bfloat16, __half>::type;

    alignas(16) __shared__ int32_t  s_bounds[260];
    alignas(16) __shared__ int32_t  s_tile_prefix[260];
    alignas(16) __shared__ uint16_t sX[32][24];   // 32 rows x 16 cols (padded stride 24 = 48 B -> 16B aligned & bank-conflict free)
    alignas(16) __shared__ uint16_t sW[32][24];   // 32 rows x 16 cols
    alignas(16) __shared__ float    sC[32][36];   // 32 x 32 F32 staging (16B aligned) for safe ragged edge stores

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int wy   = warp >> 1; // 0 or 1 (M half)
    const int wx   = warp & 1;  // 0 or 1 (N half)

    for (int i = tid; i <= cnt; i += 128) {
        s_bounds[i] = d_bounds[i];
    }
    __syncthreads();
    if (tid == 0) {
        int32_t acc = 0;
        s_tile_prefix[0] = 0;
        for (int e = 0; e < cnt; ++e) {
            const int32_t n_e = s_bounds[e + 1] - s_bounds[e];
            acc += (n_e > 0) ? ((n_e + 31) >> 5) : 0;
            s_tile_prefix[e + 1] = acc;
        }
    }
    __syncthreads();

    const int32_t total_m_tiles = s_tile_prefix[cnt];
    if (total_m_tiles <= 0) {
        return;
    }
    const int32_t n_tiles     = (N + 31) >> 5;
    const int32_t total_tiles = total_m_tiles * n_tiles;

    for (int32_t tile = (int32_t) blockIdx.x; tile < total_tiles; tile += (int32_t) gridDim.x) {
        const int32_t m_tile_global = tile / n_tiles;
        const int32_t n_tile        = tile - m_tile_global * n_tiles;

        // Binary search expert e such that s_tile_prefix[e] <= m_tile_global < s_tile_prefix[e + 1].
        int32_t lo = 0, hi = cnt;
        while (lo + 1 < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (s_tile_prefix[mid] <= m_tile_global) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int32_t e   = lo;
        const int32_t b   = s_bounds[e];
        const int32_t n_e = s_bounds[e + 1] - b;
        const int32_t m0  = (m_tile_global - s_tile_prefix[e]) << 5;
        const int32_t n0  = n_tile << 5;

        const uint16_t * X_e = X_base + (size_t) b * (size_t) K;
        const uint16_t * W_e = reinterpret_cast<const uint16_t *>(W_base + (size_t) (slot_base + e) * W_nb2);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        using wmma_a_t = typename std::conditional<IS_BF16,
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>,
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,        wmma::row_major>>::type;
        using wmma_b_t = typename std::conditional<IS_BF16,
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>,
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,        wmma::col_major>>::type;
#else
        using wmma_a_t = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
        using wmma_b_t = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
#endif
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int32_t k0 = 0; k0 < K; k0 += 16) {
            // Cooperative vectorized load: 128 threads load 32x16 = 512 u16 (4 u16 / thread = 8B each).
            const int r = tid >> 2;          // 0..31
            const int c = (tid & 3) << 2;    // 0, 4, 8, 12
            if (m0 + r < n_e) {
                const uint64_t v = *reinterpret_cast<const uint64_t *>(X_e + (size_t) (m0 + r) * (size_t) K + (size_t) (k0 + c));
                *reinterpret_cast<uint64_t *>(&sX[r][c]) = v;
            } else {
                *reinterpret_cast<uint64_t *>(&sX[r][c]) = 0ULL;
            }
            if (n0 + r < N) {
                const uint64_t v = *reinterpret_cast<const uint64_t *>(W_e + (size_t) (n0 + r) * (size_t) K + (size_t) (k0 + c));
                *reinterpret_cast<uint64_t *>(&sW[r][c]) = v;
            } else {
                *reinterpret_cast<uint64_t *>(&sW[r][c]) = 0ULL;
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            wmma_a_t a_frag;
            wmma_b_t b_frag;
            wmma::load_matrix_sync(a_frag, reinterpret_cast<const half_elem_t *>(&sX[wy * 16][0]), 24);
            wmma::load_matrix_sync(b_frag, reinterpret_cast<const half_elem_t *>(&sW[wx * 16][0]), 24);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
#else
            if constexpr (!IS_BF16) {
                wmma_a_t a_frag;
                wmma_b_t b_frag;
                wmma::load_matrix_sync(a_frag, reinterpret_cast<const __half *>(&sX[wy * 16][0]), 24);
                wmma::load_matrix_sync(b_frag, reinterpret_cast<const __half *>(&sW[wx * 16][0]), 24);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
#endif
            __syncthreads();
        }

        wmma::store_matrix_sync(&sC[wy * 16][wx * 16], c_frag, 36, wmma::mem_row_major);
        __syncthreads();

        float * Y_e = Y_base + (size_t) b * (size_t) N;
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (m0 + r < n_e && n0 + c < N) {
                Y_e[(size_t) (m0 + r) * (size_t) N + (size_t) (n0 + c)] = sC[r][c];
            }
        }
        __syncthreads();
    }
#else
    (void) X_base; (void) W_base; (void) W_nb2; (void) Y_base;
    (void) d_bounds; (void) cnt; (void) slot_base; (void) N; (void) K;
#endif
}

// Prefill routing frequency observation (1 block x 256 threads, < 1.5 us/layer).
__global__ void gpu_expert_observe_prefill_kernel(
        const int32_t * __restrict__ d_ids,
        uint32_t * __restrict__ d_prefill_freq,
        int32_t n_expert,
        int32_t n_expert_used,
        int32_t n_tokens,
        int32_t ids_row_stride) {
    const int32_t total = n_tokens * n_expert_used;
    for (int32_t idx = (int32_t) threadIdx.x; idx < total; idx += (int32_t) blockDim.x) {
        const int32_t t = idx / n_expert_used;
        const int32_t r = idx - t * n_expert_used;
        const int32_t e = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) r];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&d_prefill_freq[e], 1u);
        }
    }
}

// Count exact routed tokens per expert [0..n_expert-1] in the current ubatch (< 1 us).
__global__ void gpu_expert_count_ubatch_kernel(
        const int32_t * __restrict__ d_ids,
        uint32_t * __restrict__ d_counts,
        int32_t n_expert,
        int32_t n_expert_used,
        int32_t n_tokens,
        int32_t ids_row_stride) {
    __shared__ uint32_t s_cnt[GGML_GPU_EXPERT_MAX_EXPERTS];
    for (int32_t e = (int32_t) threadIdx.x; e < n_expert; e += (int32_t) blockDim.x) {
        s_cnt[e] = 0u;
    }
    __syncthreads();
    const int32_t total = n_tokens * n_expert_used;
    for (int32_t idx = (int32_t) threadIdx.x; idx < total; idx += (int32_t) blockDim.x) {
        const int32_t t = idx / n_expert_used;
        const int32_t r = idx - t * n_expert_used;
        const int32_t e = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) r];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();
    for (int32_t e = (int32_t) threadIdx.x; e < n_expert; e += (int32_t) blockDim.x) {
        d_counts[e] = s_cnt[e];
    }
}

// Final-prefill warm seeding: selects top-frequency experts from d_prefill_freq into
// empty VRAM slots (full bulk-seed on cold start; non-destructive empty-slot fill +
// resident hot promotion on multi-turn follow-ups), then clears d_prefill_freq.
__global__ void gpu_expert_seed_from_freq_kernel(
        uint32_t * __restrict__ d_prefill_freq,
        int32_t * __restrict__ d_expert_to_slot,
        int32_t * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_expert_freq,
        uint8_t  * __restrict__ d_slot_prefetched,
        int32_t * __restrict__ d_miss_expert,
        int32_t * __restrict__ d_miss_slot,
        int32_t * __restrict__ d_miss_evicted,
        int32_t * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        uint32_t policy,
        int32_t  probation_slots,
        uint32_t min_hot_hits) {
    __shared__ uint32_t s_freq[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ uint32_t s_raw_freq[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ uint32_t s_wval[8];
    __shared__ int32_t  s_widx[8];
    __shared__ int32_t  s_best_e;
    __shared__ uint32_t s_best_f;
    __shared__ uint32_t s_max_f;
    __shared__ int32_t  s_empty_slots[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t  s_n_empty;
    __shared__ uint32_t s_base_step;

    const int32_t tid     = (int32_t) threadIdx.x;
    const int32_t warp_id = tid / WARP_SIZE;
    const int32_t lane    = tid % WARP_SIZE;
    const int32_t eff_ne  = n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS ? n_expert : GGML_GPU_EXPERT_MAX_EXPERTS;

    if (tid == 0) {
        s_n_empty   = 0;
        s_max_f     = 0u;
        s_base_step = *d_step_counter;
    }
    __syncthreads();

    // Load frequency table into shared memory, promote already-resident experts, and clear global freq.
    for (int32_t e = tid; e < eff_ne; e += (int32_t) blockDim.x) {
        uint32_t f = d_prefill_freq[e];
        d_prefill_freq[e] = 0u;
        s_raw_freq[e]     = f;
        if (f > 0u) {
            atomicMax(&s_max_f, f);
            const int32_t sl = d_expert_to_slot[e];
            if (sl >= 0) {
                d_slot_hits[sl] += 1u;
                f = 0u; // already cached; no gather needed
            }
        }
        s_freq[e] = f;
    }
    for (int32_t e = eff_ne + tid; e < n_expert; e += (int32_t) blockDim.x) {
        d_prefill_freq[e] = 0u;
    }

    // Collect currently empty slots in deterministic order.
    if (tid == 0) {
        int32_t ne_empty = 0;
        const int32_t cap = n_slots <= GGML_GPU_EXPERT_MAX_EXPERTS ? n_slots : GGML_GPU_EXPERT_MAX_EXPERTS;
        for (int32_t s = 0; s < cap; ++s) {
            if (d_slot_to_expert[s] < 0) {
                s_empty_slots[ne_empty++] = s;
            }
        }
        s_n_empty = ne_empty;
    }
    __syncthreads();

    // Softly seed decayed LFU frequency table (1..8) from prefill routing histogram.
    if (s_max_f > 0u) {
        const uint32_t mf = s_max_f;
        for (int32_t e = tid; e < eff_ne; e += (int32_t) blockDim.x) {
            const uint32_t rf = s_raw_freq[e];
            if (rf > 0u) {
                uint32_t scaled = (uint32_t) (((uint64_t) rf * 8ULL + (uint64_t) mf / 2ULL) / (uint64_t) mf);
                if (scaled < 1u) scaled = 1u;
                if (scaled > 8u) scaled = 8u;
                const uint8_t cur_f = d_expert_freq[e];
                if (scaled > (uint32_t) cur_f) {
                    d_expert_freq[e] = (uint8_t) scaled;
                }
            }
        }
    }
    __syncthreads();

    const int32_t n_empty = s_n_empty;
    if (n_empty <= 0) {
        if (tid == 0) {
            *d_n_misses = 0;
        }
        return;
    }

    const bool    use_slru = (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots);
    const int32_t max_hot  = use_slru ? (n_slots - probation_slots) : n_slots;
    const bool    was_cold = (s_base_step == 0u);
    int32_t n_seeded = 0;

    for (int32_t m = 0; m < n_empty; ++m) {
        uint32_t best_f = 0u;
        int32_t  best_e = -1;
        for (int32_t e = tid; e < eff_ne; e += (int32_t) blockDim.x) {
            const uint32_t f = s_freq[e];
            if (f > best_f || (f > 0u && f == best_f && (best_e < 0 || e < best_e))) {
                best_f = f;
                best_e = e;
            }
        }
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t of = __shfl_down_sync(0xffffffffu, best_f, offset);
            const int32_t  oe = __shfl_down_sync(0xffffffffu, best_e, offset);
            if (of > best_f || (of > 0u && of == best_f && oe >= 0 && (best_e < 0 || oe < best_e))) {
                best_f = of;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_wval[warp_id] = best_f;
            s_widx[warp_id] = best_e;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t gf = 0u;
            int32_t  ge = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_wval[w] > gf || (s_wval[w] > 0u && s_wval[w] == gf && s_widx[w] >= 0 && (ge < 0 || s_widx[w] < ge))) {
                    gf = s_wval[w];
                    ge = s_widx[w];
                }
            }
            s_best_f = gf;
            s_best_e = ge;
            if (gf > 0u && ge >= 0) {
                s_freq[ge] = 0u;
                const int32_t sl = s_empty_slots[m];
                d_slot_to_expert[sl]  = ge;
                d_expert_to_slot[ge]  = sl;
                // Highest-frequency seeded experts get newest timestamps and enter Hot tier immediately.
                const uint32_t lu = s_base_step + (uint32_t) (n_empty - m);
                d_slot_last_used[sl]  = lu;
                d_slot_hits[sl]       = (was_cold && use_slru && m < max_hot) ? min_hot_hits : 0u;
                d_slot_prefetched[sl] = 0u;
                d_miss_expert[m]      = ge;
                d_miss_slot[m]        = sl;
                if (d_miss_evicted != nullptr) {
                    d_miss_evicted[m] = -1;
                }
            }
        }
        __syncthreads();
        if (s_best_f == 0u || s_best_e < 0) {
            break;
        }
        n_seeded = m + 1;
    }

    if (tid == 0) {
        if (n_seeded > 0) {
            *d_step_counter = s_base_step + (uint32_t) n_empty;
        }
        *d_n_misses = n_seeded;
        d_stats[5] += (unsigned long long) n_seeded;
    }
}

struct gather_component_args {
    const uint8_t * host_base;
    const uint8_t * peer_bases[gpu_expert_layer_state::k_max_peers];
    uint8_t       * vram_base;
    size_t          slice_bytes;
};

static __device__ __forceinline__ uint4 ese_ld_global_noalloc_u4(const uint4 * ptr) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldcs(ptr);
#endif
}

static __device__ __forceinline__ void ese_st_global_noalloc_u4(uint4 * ptr, uint4 v) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *ptr = v;
#endif
}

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
        for (; idx + 3u * gstride < n_u4; idx += 4u * gstride) {
            const uint4 v0 = ese_ld_global_noalloc_u4(s4 + idx);
            const uint4 v1 = ese_ld_global_noalloc_u4(s4 + idx + gstride);
            const uint4 v2 = ese_ld_global_noalloc_u4(s4 + idx + 2u * gstride);
            const uint4 v3 = ese_ld_global_noalloc_u4(s4 + idx + 3u * gstride);
            ese_st_global_noalloc_u4(d4 + idx,                v0);
            ese_st_global_noalloc_u4(d4 + idx + gstride,      v1);
            ese_st_global_noalloc_u4(d4 + idx + 2u * gstride, v2);
            ese_st_global_noalloc_u4(d4 + idx + 3u * gstride, v3);
        }
        for (; idx < n_u4; idx += gstride) {
            ese_st_global_noalloc_u4(d4 + idx, ese_ld_global_noalloc_u4(s4 + idx));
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
        const int32_t * __restrict__ d_peer_expert_to_slot,
        unsigned long long * __restrict__ d_stats,
        uint64_t expert_total_bytes,
        uint32_t comp_begin,
        uint32_t comp_end,
        gather_component_args comp0,
        gather_component_args comp1,
        gather_component_args comp2) {
    const int32_t n_misses = *d_n_misses;
    if (n_misses <= 0 || comp_begin >= comp_end) {
        return;
    }

    const size_t gtid    = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t gstride = (size_t) gridDim.x  * (size_t) blockDim.x;

    const gather_component_args comps[GGML_GPU_EXPERT_MAX_COMPONENTS] = { comp0, comp1, comp2 };

    for (int32_t m = 0; m < n_misses; ++m) {
        const size_t  src_e    = (size_t) d_miss_expert[m];
        const size_t  dst_s    = (size_t) d_miss_slot[m];
        const int32_t packed   = (d_peer_expert_to_slot != nullptr) ? d_peer_expert_to_slot[src_e] : -1;
        const int32_t pidx     = (packed >= 0) ? (packed >> 24) : -1;
        const int32_t peer_s   = (packed >= 0) ? (packed & 0x00FFFFFF) : -1;
        const bool    use_peer = (pidx >= 0 && pidx < gpu_expert_layer_state::k_max_peers &&
                                  peer_s >= 0 && comps[0].peer_bases[pidx] != nullptr);
        if (use_peer && comp_begin == 0u && gtid == 0 && d_stats != nullptr) {
            d_stats[14] += 1ULL;
            d_stats[15] += (unsigned long long) expert_total_bytes;
        }
        for (uint32_t c = comp_begin; c < comp_end; ++c) {
            const size_t sb = comps[c].slice_bytes;
            const uint8_t * src = use_peer
                ? (comps[c].peer_bases[pidx] + (size_t) peer_s * sb)
                : (comps[c].host_base + src_e * sb);
            uint8_t       * dst = comps[c].vram_base + dst_s * sb;
            copy_slice_cooperative(dst, src, sb, gtid, gstride);
        }
    }
}

static void reset_layer_device_state(gpu_expert_layer_state & st) {
    ggml_cuda_set_device(st.desc.device);
    const size_t slot_cap = std::max<size_t>(st.desc.n_expert, st.desc.n_slots);
    CUDA_CHECK(cudaMemset(st.d_expert_to_slot,  0xff, (size_t) st.desc.n_expert * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_to_expert,  0xff, slot_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_last_used,  0x00, slot_cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_hits,       0x00, slot_cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_expert_freq,     0x00, (size_t) st.desc.n_expert * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(st.d_slot_prefetched, 0x00, slot_cap * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(st.d_pred_ids,        0xff, (size_t) k_max_pred_k     * sizeof(int32_t)));
    if (st.d_trans_n_misses != nullptr) {
        CUDA_CHECK(cudaMemset(st.d_trans_n_misses, 0x00, sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMemset(st.d_n_misses,        0x00, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_step_counter,    0x00, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_prefill_freq,    0x00, (size_t) st.desc.n_expert * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.d_prefill_e2chunk, 0xff, (size_t) st.desc.n_expert * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_prefill_e2local, 0xff, (size_t) st.desc.n_expert * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_prefill_slot_e,  0xff, slot_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(st.d_stats,           0x00, k_stats_len * sizeof(unsigned long long)));
    st.prefill_R                = 0;
    st.prefill_B                = 0;
    st.prefill_n_stream_chunks  = 0;
    st.prefill_ubatch_seen      = 0;
    st.prefill_prefetched_pp    = 0;
    st.prefill_layout_ready     = false;
    st.prefill_resident_valid   = false;
    st.prefill_res_in_flight     = false;
    st.prefill_freq_promoted     = false;
    st.prefill_freq_d2h_inflight = false;
    st.cache_dirty_from_prefill  = false;
    st.prefill_res_experts.clear();
    st.prefill_stream_experts.clear();
    st.prefill_slot_map_host.assign((size_t) st.desc.n_slots, -1);
    if (st.l2.active() && st.l2.mu) {
        std::lock_guard<std::mutex> lk(*st.l2.mu);
        st.l2.reset_locked();
    }
    if (st.desc.n_slots >= st.desc.n_expert && st.desc.n_expert > 0u) {
        if (!st.vram_preloaded_full) {
            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                CUDA_CHECK(cudaMemcpy(
                        st.desc.vram_data[c],
                        st.desc.host_data[c],
                        (size_t) st.desc.n_expert * st.desc.slice_bytes[c],
                        cudaMemcpyHostToDevice));
            }
            st.vram_preloaded_full = true;
        }
        std::vector<int32_t> id_map((size_t) st.desc.n_expert);
        std::vector<int32_t> zero_chunk((size_t) st.desc.n_expert, 0);
        for (uint32_t e = 0; e < st.desc.n_expert; ++e) {
            id_map[e] = (int32_t) e;
        }
        CUDA_CHECK(cudaMemcpy(st.d_expert_to_slot, id_map.data(),
                (size_t) st.desc.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(st.d_slot_to_expert, id_map.data(),
                (size_t) st.desc.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(st.d_prefill_e2chunk, zero_chunk.data(),
                (size_t) st.desc.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(st.d_prefill_e2local, id_map.data(),
                (size_t) st.desc.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
        st.prefill_R               = st.desc.n_expert;
        st.prefill_B               = 0u;
        st.prefill_n_stream_chunks = 0u;
        st.prefill_res_experts     = id_map;
        st.prefill_stream_experts.clear();
        st.prefill_slot_map_host.assign((size_t) st.desc.n_slots, -1);
        for (uint32_t e = 0; e < st.desc.n_expert; ++e) {
            st.prefill_slot_map_host[e] = (int32_t) e;
        }
        st.prefill_layout_ready   = true;
        st.prefill_resident_valid = true;
    }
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
    auto safe_ev = [](cudaEvent_t & ev) {
        if (ev != nullptr) {
            (void) cudaEventDestroy(ev);
            ev = nullptr;
        }
    };
    safe_ev(st.ev_res_h2d);
    safe_ev(st.ev_pp_h2d[0]);
    safe_ev(st.ev_pp_h2d[1]);
    safe_ev(st.ev_pp_comp[0]);
    safe_ev(st.ev_pp_comp[1]);
    safe_ev(st.ev_prefill_freq);
    if (st.h_prefill_freq_pinned != nullptr) {
        (void) cudaFreeHost(st.h_prefill_freq_pinned);
        st.h_prefill_freq_pinned = nullptr;
    }
    if (st.l2.h_present != nullptr) {
        (void) cudaFreeHost(st.l2.h_present);
        st.l2.h_present = nullptr;
        st.l2.d_present = nullptr;
    }
    st.l2.pool = nullptr;
    st.l2.mu   = nullptr;
    st.l2.n_slots = 0u;
    st.l2.used_slots = 0u;
    safe_free(st.d_expert_to_slot);
    safe_free(st.d_slot_to_expert);
    safe_free(st.d_slot_last_used);
    safe_free(st.d_slot_hits);
    safe_free(st.d_expert_freq);
    safe_free(st.d_slot_prefetched);
    safe_free(st.d_pred_ids);
    safe_free(st.d_miss_expert);
    safe_free(st.d_miss_slot);
    safe_free(st.d_miss_evicted);
    safe_free(st.d_remap_misses);
    safe_free(st.d_trans_orig_ids);
    safe_free(st.d_trans_miss_experts);
    safe_free(st.d_trans_n_misses);
    safe_free(st.d_n_misses);
    safe_free(st.d_step_counter);
    safe_free(st.d_prefill_freq);
    safe_free(st.d_prefill_e2chunk);
    safe_free(st.d_prefill_e2local);
    safe_free(st.d_prefill_slot_e);
    safe_free(st.d_stats);
    safe_free(st.d_peer_expert_to_slot);
    st.n_peers = 0u;
    for (int32_t p = 0; p < gpu_expert_layer_state::k_max_peers; ++p) {
        st.peers[p] = {};
    }
    st.h_peer_expert_to_slot.clear();
}

struct bounce_copy_task {
    uint8_t       * dst;
    const uint8_t * src;
    size_t          nbytes;
};

// Persistent lightweight copy worker pool used ONLY in 3-tier Over-RAM Bounce-Buffer mode
// to saturate multi-channel host RAM bandwidth (~30+ GB/s) and overlap disk page faults.
struct bounce_copy_pool {
    std::vector<std::thread>        workers;
    std::mutex                      mu;
    std::condition_variable         cv_start;
    std::condition_variable         cv_done;
    const bounce_copy_task        * cur_tasks = nullptr;
    size_t                          cur_count = 0;
    std::atomic<size_t>             next_idx{0};
    uint64_t                        gen       = 0;
    size_t                          active    = 0;
    bool                            stop      = false;

    explicit bounce_copy_pool(size_t n_threads = 6u) {
        const unsigned hw = std::thread::hardware_concurrency();
        size_t n = n_threads;
        if (hw > 0u) {
            n = std::min<size_t>(n, std::max<size_t>(1u, (size_t) hw / 2u));
        }
        if (n <= 1u) {
            return;
        }
        // Main thread participates as 1 worker, so spawn n - 1 background threads.
        workers.reserve(n - 1u);
        for (size_t i = 0; i + 1u < n; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~bounce_copy_pool() {
        if (workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            gen++;
        }
        cv_start.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return gen != my_gen; });
                if (stop) {
                    return;
                }
                my_gen = gen;
            }
            drain_tasks();
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--active == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void drain_tasks() {
        const bounce_copy_task * tasks = cur_tasks;
        const size_t count = cur_count;
        for (;;) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) {
                break;
            }
            std::memcpy(tasks[idx].dst, tasks[idx].src, tasks[idx].nbytes);
        }
    }

    void run(const std::vector<bounce_copy_task> & tasks) {
        if (tasks.empty()) {
            return;
        }
        if (workers.empty() || tasks.size() == 1u) {
            for (const auto & tk : tasks) {
                std::memcpy(tk.dst, tk.src, tk.nbytes);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_tasks = tasks.data();
            cur_count = tasks.size();
            next_idx.store(0u, std::memory_order_relaxed);
            active    = workers.size();
            gen++;
        }
        cv_start.notify_all();
        drain_tasks();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active == 0u; });
        }
    }
};

static void append_striped_copy_tasks(
        std::vector<bounce_copy_task> & tasks,
        uint8_t * dst,
        const uint8_t * src,
        size_t nbytes) {
    constexpr size_t k_stripe = 256ULL * 1024ULL; // 256 KiB stripes saturate 6-core DDR4/5
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min<size_t>(k_stripe, nbytes - off);
        tasks.push_back({ dst + off, src + off, chunk });
        off += chunk;
    }
}

constexpr size_t k_dio_align = 4096ULL;

struct direct_io_req {
    int      file_idx;
    uint64_t aligned_off;
    uint32_t aligned_len;
    uint32_t min_bytes;
    void   * aligned_buf;
    int      buf_index = -1;
};

static inline void append_split_dio_reqs(
        std::vector<direct_io_req> & reqs,
        int file_idx,
        uint64_t aoff,
        size_t alen,
        size_t min_bytes,
        uint8_t * abuf,
        int buf_index = -1) {
    constexpr size_t k_dio_max_sqe = 1ULL << 20; // 1 MiB aligned SQEs maximize NVMe flash channel parallelism
    size_t sub = 0;
    while (sub < alen) {
        const size_t slen = std::min<size_t>(k_dio_max_sqe, alen - sub);
        const size_t smin = (sub < min_bytes) ? std::min<size_t>(slen, min_bytes - sub) : 0u;
        reqs.push_back({ file_idx, aoff + sub, (uint32_t) slen, (uint32_t) smin, abuf + sub, buf_index });
        sub += slen;
    }
}

struct bounce_h2d_span {
    uint8_t       * vdst;
    const uint8_t * hsrc;
    size_t          nbytes;
};

#ifdef __linux__
struct direct_io_uring_ctx {
    int              ring_fd             = -1;
    void           * sq_ring             = MAP_FAILED;
    void           * cq_ring             = MAP_FAILED;
    io_uring_sqe   * sqes                = nullptr;
    size_t           sq_ring_size        = 0;
    size_t           cq_ring_size        = 0;
    size_t           sqes_size           = 0;
    bool             single_ring_mapping = false;
    bool             fixed_files_reg     = false;
    bool             fixed_bufs_reg      = false;
    bool             sqpoll_active       = false;
    unsigned         ring_entries        = 0;

    unsigned       * sq_head             = nullptr;
    unsigned       * sq_tail             = nullptr;
    unsigned       * sq_mask             = nullptr;
    unsigned       * sq_flags            = nullptr;
    unsigned       * sq_array            = nullptr;
    unsigned       * cq_head             = nullptr;
    unsigned       * cq_tail             = nullptr;
    unsigned       * cq_mask             = nullptr;
    io_uring_cqe   * cqes                = nullptr;

    std::vector<int> fds;

    bool init(const std::vector<int> & open_fds, unsigned entries = 128u, bool single_issuer = false) {
        if (open_fds.empty()) {
            return false;
        }
        fds = open_fds;
        io_uring_params params = {};
        const char * sqpoll_env = std::getenv("ESE_EXPERT_DIRECT_IO_SQPOLL");
        const bool want_sqpoll  = sqpoll_env != nullptr && std::strcmp(sqpoll_env, "1") == 0;
#ifdef IORING_SETUP_SQPOLL
        if (want_sqpoll) {
            params.flags          = IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 2000;
            ring_fd = (int) ::syscall(__NR_io_uring_setup, entries, &params);
            if (ring_fd >= 0) {
                sqpoll_active = true;
            }
        }
#else
        (void) want_sqpoll;
#endif
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
        if (ring_fd < 0 && single_issuer) {
            params       = {};
            params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
            ring_fd      = (int) ::syscall(__NR_io_uring_setup, entries, &params);
        }
#else
        (void) single_issuer;
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
        if (ring_fd < 0) {
            params       = {};
            params.flags = IORING_SETUP_COOP_TASKRUN;
            ring_fd      = (int) ::syscall(__NR_io_uring_setup, entries, &params);
        }
#endif
        if (ring_fd < 0) {
            params  = {};
            ring_fd = (int) ::syscall(__NR_io_uring_setup, entries, &params);
        }
        if (ring_fd < 0) {
            return false;
        }

        sq_ring_size = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_ring_size = params.cq_off.cqes  + params.cq_entries * sizeof(io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            single_ring_mapping = true;
            sq_ring_size = cq_ring_size = std::max(sq_ring_size, cq_ring_size);
        }
        sq_ring = ::mmap(nullptr, sq_ring_size, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            cleanup();
            return false;
        }
        if (single_ring_mapping) {
            cq_ring = sq_ring;
        } else {
            cq_ring = ::mmap(nullptr, cq_ring_size, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cleanup();
                return false;
            }
        }
        sqes_size = params.sq_entries * sizeof(io_uring_sqe);
        void * sqe_map = ::mmap(nullptr, sqes_size, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            cleanup();
            return false;
        }
        sqes         = static_cast<io_uring_sqe *>(sqe_map);
        ring_entries = params.sq_entries;

        auto * sq = static_cast<uint8_t *>(sq_ring);
        auto * cq = static_cast<uint8_t *>(cq_ring);
        sq_head  = reinterpret_cast<unsigned *>(sq + params.sq_off.head);
        sq_tail  = reinterpret_cast<unsigned *>(sq + params.sq_off.tail);
        sq_mask  = reinterpret_cast<unsigned *>(sq + params.sq_off.ring_mask);
        sq_flags = reinterpret_cast<unsigned *>(sq + params.sq_off.flags);
        sq_array = reinterpret_cast<unsigned *>(sq + params.sq_off.array);
        cq_head  = reinterpret_cast<unsigned *>(cq + params.cq_off.head);
        cq_tail  = reinterpret_cast<unsigned *>(cq + params.cq_off.tail);
        cq_mask  = reinterpret_cast<unsigned *>(cq + params.cq_off.ring_mask);
        cqes     = reinterpret_cast<io_uring_cqe *>(cq + params.cq_off.cqes);

        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES,
                fds.data(), (unsigned) fds.size()) == 0) {
            fixed_files_reg = true;
        }
        return true;
    }

    bool register_buffers(const std::vector<struct iovec> & bufs) {
        if (ring_fd < 0 || bufs.empty()) {
            return false;
        }
        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS,
                bufs.data(), (unsigned) bufs.size()) == 0) {
            fixed_bufs_reg = true;
            return true;
        }
        return false;
    }

    template <typename OverlapFn>
    bool read_batch_with_overlap(const direct_io_req * reqs, size_t n_reqs, OverlapFn && overlap_fn) {
        if (ring_fd < 0 || !reqs || n_reqs == 0) {
            overlap_fn();
            return n_reqs == 0;
        }
        const unsigned smask = *sq_mask;
        const unsigned cmask = *cq_mask;
        size_t pos = 0;
        bool ran_overlap = false;
        while (pos < n_reqs) {
            const size_t chunk = std::min<size_t>(n_reqs - pos, (size_t) ring_entries);
            unsigned tail = *sq_tail;
            for (size_t i = 0; i < chunk; ++i) {
                const direct_io_req & r = reqs[pos + i];
                if (r.file_idx < 0 || (size_t) r.file_idx >= fds.size() || fds[(size_t) r.file_idx] < 0) {
                    if (!ran_overlap) { overlap_fn(); ran_overlap = true; }
                    return false;
                }
                const unsigned slot = tail & smask;
                io_uring_sqe & sqe  = sqes[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                const bool use_fixed_buf = fixed_bufs_reg && r.buf_index >= 0;
                sqe.opcode    = use_fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.flags     = fixed_files_reg ? IOSQE_FIXED_FILE : 0;
                sqe.fd        = fixed_files_reg ? r.file_idx : fds[(size_t) r.file_idx];
                sqe.off       = r.aligned_off;
                sqe.addr      = (uint64_t) reinterpret_cast<uintptr_t>(r.aligned_buf);
                sqe.len       = r.aligned_len;
                sqe.buf_index = use_fixed_buf ? (uint16_t) r.buf_index : 0u;
                sqe.user_data = (uint64_t) (pos + i);
                sq_array[slot] = slot;
                tail++;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail;
            if (sqpoll_active) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }

            unsigned to_submit = sqpoll_active ? 0u : (unsigned) chunk;
            if (!ran_overlap) {
                // Submit SQEs to NVMe hardware first (min_complete=0), then run overlap_fn()
                // (e.g., absorbing evicted L1 victims into L2 RAM) concurrently with NVMe DMA!
                if (to_submit > 0) {
                    long sret = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, 0u, 0u, nullptr, 0);
                    if (sret > 0) {
                        to_submit = ((unsigned) sret < to_submit) ? (to_submit - (unsigned) sret) : 0u;
                    }
                }
                overlap_fn();
                ran_overlap = true;
            }

            size_t completed = 0;
            bool ok = true;
            while (completed < chunk) {
                unsigned chead = *cq_head;
                unsigned ctail = *cq_tail;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (chead == ctail || to_submit > 0) {
                    unsigned enter_flags = IORING_ENTER_GETEVENTS;
#ifdef IORING_SQ_NEED_WAKEUP
                    if (sqpoll_active && ((*sq_flags) & IORING_SQ_NEED_WAKEUP)) {
                        enter_flags |= IORING_ENTER_SQ_WAKEUP;
                    }
#endif
                    const unsigned min_comp = (unsigned) (chunk - completed);
                    long ret = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_comp,
                            enter_flags, nullptr, 0);
                    if (ret < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        return false;
                    }
                    if (ret > 0 && to_submit > 0) {
                        to_submit = ((unsigned) ret < to_submit) ? (to_submit - (unsigned) ret) : 0u;
                    }
                    chead = *cq_head;
                    ctail = *cq_tail;
                    std::atomic_thread_fence(std::memory_order_acquire);
                }
                while (chead != ctail) {
                    const io_uring_cqe & cqe = cqes[chead & cmask];
                    const size_t ridx = (size_t) cqe.user_data;
                    if (cqe.res < 0 || ridx >= n_reqs || (uint32_t) cqe.res < reqs[ridx].min_bytes) {
                        ok = false;
                    }
                    chead++;
                    completed++;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
            }
            if (!ok) {
                return false;
            }
            pos += chunk;
        }
        return true;
    }

    bool read_batch(const direct_io_req * reqs, size_t n_reqs) {
        return read_batch_with_overlap(reqs, n_reqs, []() {});
    }

    // Non-blocking async submission for overlapped L->L+1 NVMe-to-L2 prefetch.
    // Caller must reap via poll_or_wait_async(..., /*wait=*/true) before issuing read_batch().
    size_t async_inflight  = 0;
    size_t async_completed = 0;
    bool   async_ok        = true;

    bool submit_async(const direct_io_req * reqs, size_t n_reqs) {
        if (ring_fd < 0 || !reqs || n_reqs == 0 || n_reqs > (size_t) ring_entries || async_inflight > 0) {
            return false;
        }
        const unsigned smask = *sq_mask;
        unsigned tail = *sq_tail;
        for (size_t i = 0; i < n_reqs; ++i) {
            const direct_io_req & r = reqs[i];
            if (r.file_idx < 0 || (size_t) r.file_idx >= fds.size() || fds[(size_t) r.file_idx] < 0) {
                return false;
            }
            const unsigned slot = tail & smask;
            io_uring_sqe & sqe  = sqes[slot];
            std::memset(&sqe, 0, sizeof(sqe));
            const bool use_fixed_buf = fixed_bufs_reg && r.buf_index >= 0;
            sqe.opcode    = use_fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.flags     = fixed_files_reg ? IOSQE_FIXED_FILE : 0;
            sqe.fd        = fixed_files_reg ? r.file_idx : fds[(size_t) r.file_idx];
            sqe.off       = r.aligned_off;
            sqe.addr      = (uint64_t) reinterpret_cast<uintptr_t>(r.aligned_buf);
            sqe.len       = r.aligned_len;
            sqe.buf_index = use_fixed_buf ? (uint16_t) r.buf_index : 0u;
            sqe.user_data = (uint64_t) i;
            sq_array[slot] = slot;
            tail++;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail = tail;
        if (sqpoll_active) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        unsigned to_submit = sqpoll_active ? 0u : (unsigned) n_reqs;
        while (to_submit > 0u) {
            long sret = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, 0u, 0u, nullptr, 0);
            if (sret < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            to_submit = ((unsigned) sret < to_submit) ? (to_submit - (unsigned) sret) : 0u;
        }
        async_inflight  = n_reqs;
        async_completed = 0;
        async_ok        = true;
        return true;
    }

    // Returns true once all in-flight async SQEs are reaped (sets out_ok).
    bool poll_or_wait_async(const direct_io_req * reqs, size_t n_reqs, bool wait, bool & out_ok) {
        if (async_inflight == 0) {
            out_ok = async_ok;
            return true;
        }
        const unsigned cmask = *cq_mask;
        for (;;) {
            unsigned chead = *cq_head;
            unsigned ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            while (chead != ctail && async_completed < async_inflight) {
                const io_uring_cqe & cqe = cqes[chead & cmask];
                const size_t ridx = (size_t) cqe.user_data;
                if (cqe.res < 0 || ridx >= n_reqs || (uint32_t) cqe.res < reqs[ridx].min_bytes) {
                    async_ok = false;
                }
                chead++;
                async_completed++;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *cq_head = chead;
            if (async_completed >= async_inflight) {
                out_ok          = async_ok;
                async_inflight  = 0;
                async_completed = 0;
                return true;
            }
            if (!wait) {
                return false;
            }
            unsigned enter_flags = IORING_ENTER_GETEVENTS;
#ifdef IORING_SQ_NEED_WAKEUP
            if (sqpoll_active && ((*sq_flags) & IORING_SQ_NEED_WAKEUP)) {
                enter_flags |= IORING_ENTER_SQ_WAKEUP;
            }
#endif
            const unsigned min_comp = (unsigned) (async_inflight - async_completed);
            long ret = ::syscall(__NR_io_uring_enter, ring_fd, 0u, min_comp, enter_flags, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR) continue;
                async_ok        = false;
                async_inflight  = 0;
                async_completed = 0;
                out_ok          = false;
                return true;
            }
        }
    }

    void cleanup() {
        if (sqes != nullptr) {
            ::munmap(sqes, sqes_size);
            sqes = nullptr;
        }
        if (cq_ring != MAP_FAILED && !single_ring_mapping) {
            ::munmap(cq_ring, cq_ring_size);
        }
        cq_ring = MAP_FAILED;
        if (sq_ring != MAP_FAILED) {
            ::munmap(sq_ring, sq_ring_size);
            sq_ring = MAP_FAILED;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
        fixed_files_reg = false;
        fixed_bufs_reg  = false;
        ring_entries    = 0;
    }

    ~direct_io_uring_ctx() {
        cleanup();
    }
};
#endif // __linux__

// ============================================================================
// ESE v2.2.0 Pillar 2: Cross-Layer Online Predictive NVMe-to-L2 Prefetch (L -> L+1)
// ============================================================================
// Compact 4-way Space-Saving online co-activation Markov table (< 256 KiB RAM,
// 0 VRAM) that learns L -> L+1 cold-expert transitions during decode and issues
// non-blocking io_uring O_DIRECT reads into L+1's L2 Pinned RAM strictly AFTER
// releasing the GPU for layer L (overlapped with layer L FFN + L+1 Attention).
// ============================================================================
struct cross_layer_l2_predictor {
    static constexpr int32_t k_succ_ways = 4;
    static constexpr int32_t k_max_prev  = 16;

    struct succ_entry {
        int16_t  expert = -1;
        uint16_t weight = 0;
    };
    struct exp_succ {
        succ_entry ways[k_succ_ways];
    };

    int32_t               n_layers   = 0;
    int32_t               max_expert = 0;
    int32_t               prev_layer = -1;
    int32_t               prev_cnt   = 0;
    int32_t               prev_exps[k_max_prev] = {};
    uint32_t              update_ops = 0u;
    std::vector<exp_succ> table;

    void init(int32_t nl, int32_t me) {
        n_layers   = nl;
        max_expert = me;
        prev_layer = -1;
        prev_cnt   = 0;
        update_ops = 0u;
        if (nl > 1 && me > 0 && me <= (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS) {
            table.assign((size_t) nl * (size_t) me, exp_succ{});
        } else {
            table.clear();
        }
    }

    void reset() {
        prev_layer = -1;
        prev_cnt   = 0;
        update_ops = 0u;
        std::fill(table.begin(), table.end(), exp_succ{});
    }

    void observe_and_predict(
            int32_t cur_layer,
            const int32_t * cur_exps,
            int32_t cur_cnt,
            int32_t max_k,
            uint16_t min_weight,
            const gpu_expert_layer_state * next_st,
            int32_t * out_exps,
            int32_t & out_cnt) {
        out_cnt = 0;
        if (table.empty() || cur_layer < 0 || cur_layer >= n_layers || cur_cnt <= 0 || !cur_exps) {
            prev_layer = cur_layer;
            prev_cnt   = 0;
            return;
        }
        const int32_t cap_cur = std::min<int32_t>(cur_cnt, k_max_prev);

        // 1) Learn L-1 -> L co-activation weights with 4-way Space-Saving replacement.
        if (prev_layer == cur_layer - 1 && prev_cnt > 0) {
            const int32_t lp = std::min<int32_t>(prev_cnt, 8);
            const int32_t lc = std::min<int32_t>(cap_cur, 8);
            const size_t base_off = (size_t) prev_layer * (size_t) max_expert;
            for (int32_t i = 0; i < lp; ++i) {
                const int32_t ep = prev_exps[i];
                if (ep < 0 || ep >= max_expert) continue;
                exp_succ & row = table[base_off + (size_t) ep];
                for (int32_t j = 0; j < lc; ++j) {
                    const int32_t ec = cur_exps[j];
                    if (ec < 0 || ec >= max_expert) continue;
                    int32_t hit = -1, empty = -1, min_idx = 0;
                    uint16_t min_w = UINT16_MAX;
                    for (int32_t w = 0; w < k_succ_ways; ++w) {
                        if (row.ways[w].expert == (int16_t) ec) { hit = w; break; }
                        if (row.ways[w].expert < 0 && empty < 0) empty = w;
                        if (row.ways[w].weight < min_w) { min_w = row.ways[w].weight; min_idx = w; }
                    }
                    if (hit >= 0) {
                        if (row.ways[hit].weight < 65000u) row.ways[hit].weight++;
                    } else if (empty >= 0) {
                        row.ways[empty].expert = (int16_t) ec;
                        row.ways[empty].weight = 1u;
                    } else if (min_w <= 1u) {
                        row.ways[min_idx].expert = (int16_t) ec;
                        row.ways[min_idx].weight = 1u;
                    } else {
                        row.ways[min_idx].weight--;
                    }
                }
            }
            if ((++update_ops & 4095u) == 0u) {
                for (auto & row : table) {
                    for (int32_t w = 0; w < k_succ_ways; ++w) {
                        row.ways[w].weight >>= 1;
                        if (row.ways[w].weight == 0u) row.ways[w].expert = -1;
                    }
                }
            }
        }

        // 2) Predict top-K cold L3 experts for L+1 not already resident in L2 or Peer VRAM.
        if (max_k > 0 && next_st != nullptr && cur_layer + 1 < n_layers && next_st->l2.active()) {
            struct cand_t { int32_t e; uint32_t score; };
            cand_t cands[32];
            int32_t n_cands = 0;
            const size_t base_off = (size_t) cur_layer * (size_t) max_expert;
            const int32_t ps = std::min<int32_t>(cap_cur, 8);
            for (int32_t i = 0; i < ps; ++i) {
                const int32_t ec = cur_exps[i];
                if (ec < 0 || ec >= max_expert) continue;
                const exp_succ & row = table[base_off + (size_t) ec];
                for (int32_t w = 0; w < k_succ_ways; ++w) {
                    const int32_t en = (int32_t) row.ways[w].expert;
                    const uint16_t wt = row.ways[w].weight;
                    if (en < 0 || en >= (int32_t) next_st->desc.n_expert || wt < min_weight) continue;
                    int32_t found = -1;
                    for (int32_t k = 0; k < n_cands; ++k) {
                        if (cands[k].e == en) { found = k; break; }
                    }
                    if (found >= 0) {
                        cands[found].score += (uint32_t) wt;
                    } else if (n_cands < 32) {
                        cands[n_cands++] = { en, (uint32_t) wt };
                    }
                }
            }
            if (n_cands > 0) {
                const bool next_has_peer = (next_st->n_peers > 0u && !next_st->h_peer_expert_to_slot.empty());
                uint8_t in_l2[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
                {
                    std::lock_guard<std::mutex> lk(*next_st->l2.mu);
                    for (int32_t k = 0; k < n_cands; ++k) {
                        const int32_t en = cands[k].e;
                        if (en >= 0 && (size_t) en < next_st->l2.expert_to_slot.size() &&
                            next_st->l2.expert_to_slot[(size_t) en] >= 0) {
                            in_l2[en] = 1u;
                        }
                    }
                }
                for (int32_t pick = 0; pick < max_k; ++pick) {
                    int32_t best_idx = -1;
                    uint32_t best_sc = 0u;
                    for (int32_t k = 0; k < n_cands; ++k) {
                        const int32_t en = cands[k].e;
                        if (cands[k].score == 0u || in_l2[en]) continue;
                        if (next_has_peer && next_st->h_peer_expert_to_slot[(size_t) en] >= 0) continue;
                        if (cands[k].score > best_sc) {
                            best_sc  = cands[k].score;
                            best_idx = k;
                        }
                    }
                    if (best_idx < 0) break;
                    out_exps[out_cnt++] = cands[best_idx].e;
                    cands[best_idx].score = 0u;
                }
            }
        }

        prev_layer = cur_layer;
        prev_cnt   = cap_cur;
        for (int32_t i = 0; i < cap_cur; ++i) {
            prev_exps[i] = cur_exps[i];
        }
    }
};

struct cross_layer_l2_engine {
    static constexpr int32_t k_max_pf = 4;

    cross_layer_l2_predictor              predictor;
    std::vector<gpu_expert_layer_state> * layers_vec       = nullptr;
    uint8_t                             * h_pf_buf         = nullptr;
    size_t                                pf_buf_bytes     = 0;
    size_t                                max_exp_bytes    = 0;
    int32_t                               k_limit          = 0;
    int                                   reg_buf_index    = -1;
    bool                                  direct_io_on     = false;
    uint64_t                              step_counter     = 0;
    std::atomic<uint64_t>               * p_dio_reads      = nullptr;
    std::atomic<uint64_t>               * p_dio_bytes      = nullptr;
    std::atomic<uint64_t>               * p_cross_pf       = nullptr;
    std::atomic<uint64_t>               * p_cross_pf_hits  = nullptr;

    // Pending async prefetch state (owned exclusively by the worker thread)
    bool                                  pending_active   = false;
    int32_t                               pending_entry    = -1;
    int                                   pending_dev      = -1;
    int32_t                               pending_cnt      = 0;
    int32_t                               pending_exps[k_max_pf] = {};
    const uint8_t                       * pending_ptrs[k_max_pf][GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
    std::vector<direct_io_req>            pending_reqs;

    bool init(
            std::vector<gpu_expert_layer_state> * layers_ptr,
            int32_t max_n_expert,
            size_t max_expert_bytes,
            bool dio_on,
            std::atomic<uint64_t> * dio_r,
            std::atomic<uint64_t> * dio_b,
            std::atomic<uint64_t> * cross_pf,
            std::atomic<uint64_t> * cross_pf_hits) {
        layers_vec      = layers_ptr;
        max_exp_bytes   = max_expert_bytes;
        direct_io_on    = dio_on;
        p_dio_reads     = dio_r;
        p_dio_bytes     = dio_b;
        p_cross_pf      = cross_pf;
        p_cross_pf_hits = cross_pf_hits;
        k_limit         = get_l2_cross_prefetch_k(max_expert_bytes);
        if (k_limit <= 0 || !layers_vec || layers_vec->size() < 2u || max_expert_bytes == 0) {
            k_limit = 0;
            return false;
        }
        int32_t max_e = max_n_expert;
        for (const auto & st : *layers_vec) {
            if ((int32_t) st.desc.n_expert > max_e) max_e = (int32_t) st.desc.n_expert;
        }
        predictor.init((int32_t) layers_vec->size(), max_e);
        if (predictor.table.empty()) {
            k_limit = 0;
            return false;
        }
        const size_t per_e = max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align;
        const size_t want  = ((size_t) k_limit * per_e + k_dio_align - 1u) & ~(k_dio_align - 1u);
        if (cudaHostAlloc(&h_pf_buf, want, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            h_pf_buf = nullptr;
            k_limit  = 0;
            return false;
        }
        pf_buf_bytes = want;
        return true;
    }

    void reset() {
        predictor.reset();
        step_counter = 0;
    }

    void try_finish(
#ifdef __linux__
            direct_io_uring_ctx * dio_ring,
#else
            void * dio_ring,
#endif
            bool wait) {
        if (!pending_active) {
            return;
        }
        bool ok = true;
#ifdef __linux__
        if (dio_ring != nullptr && !pending_reqs.empty()) {
            if (!dio_ring->poll_or_wait_async(pending_reqs.data(), pending_reqs.size(), wait, ok)) {
                return; // still running in NVMe hardware
            }
            if (ok) {
                if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) pending_reqs.size(), std::memory_order_relaxed);
            }
        }
#else
        (void) dio_ring; (void) wait;
#endif
        if (ok && layers_vec != nullptr && pending_entry >= 0 && (size_t) pending_entry < layers_vec->size()) {
            gpu_expert_layer_state & dst_st = (*layers_vec)[(size_t) pending_entry];
            if (dst_st.l2.active() && dst_st.l2.mu != nullptr) {
                uint64_t inserted = 0;
                {
                    std::lock_guard<std::mutex> lk(*dst_st.l2.mu);
                    for (int32_t j = 0; j < pending_cnt; ++j) {
                        if (dst_st.l2.insert_prefetch_locked(
                                pending_exps[j], pending_ptrs[j], dst_st.desc.slice_bytes,
                                dst_st.desc.n_components, pending_dev, nullptr)) {
                            inserted++;
                        }
                    }
                }
                if (inserted > 0) {
                    if (p_dio_bytes && direct_io_on) {
                        p_dio_bytes->fetch_add(inserted * dst_st.expert_total_bytes, std::memory_order_relaxed);
                    }
                    if (p_cross_pf) {
                        p_cross_pf->fetch_add(inserted, std::memory_order_relaxed);
                    }
                }
            }
        }
        pending_active = false;
        pending_cnt    = 0;
        pending_reqs.clear();
    }

    void maybe_launch(
#ifdef __linux__
            direct_io_uring_ctx * dio_ring,
#else
            void * dio_ring,
#endif
            int32_t cur_entry,
            const int32_t * cur_exps,
            int32_t cur_cnt,
            int cur_dev) {
        if (k_limit <= 0 || !layers_vec || cur_entry < 0 || (size_t) cur_entry >= layers_vec->size()) {
            return;
        }
        if (pending_active) {
            try_finish(dio_ring, /*wait=*/false);
            if (pending_active) {
                return; // previous async prefetch still completing
            }
        }
        const int32_t next_entry = cur_entry + 1;
        const gpu_expert_layer_state * next_st =
            ((size_t) next_entry < layers_vec->size()) ? &(*layers_vec)[(size_t) next_entry] : nullptr;

        // Adaptive precision guardrail: raise confidence threshold automatically if hit rate is low
        // so we never waste slow-SSD / NVMe IOPS on low-correlation workloads.
        uint16_t min_w = (max_exp_bytes > (2ULL << 20)) ? 3u : 2u;
        int32_t eff_k = k_limit;
        const uint64_t issued = p_cross_pf ? p_cross_pf->load(std::memory_order_relaxed) : 0u;
        const uint64_t hits   = p_cross_pf_hits ? p_cross_pf_hits->load(std::memory_order_relaxed) : 0u;
        if (issued >= 32u && hits * 100u < issued * 15u) {
            min_w = (uint16_t) (min_w + 2u);
            eff_k = 1;
            if (issued >= 128u && hits * 100u < issued * 5u && ((++step_counter) & 3u) != 0u) {
                eff_k = 0; // still observe & learn, throttle launches 4x
            }
        }

        int32_t pred_exps[k_max_pf] = {};
        int32_t pred_cnt = 0;
        predictor.observe_and_predict(cur_entry, cur_exps, cur_cnt, eff_k, min_w, next_st, pred_exps, pred_cnt);
        if (pred_cnt <= 0 || !next_st || !next_st->l2.active() ||
            next_st->desc.n_slots >= next_st->desc.n_expert) {
            return;
        }

#ifdef __linux__
        if (direct_io_on && dio_ring != nullptr && h_pf_buf != nullptr &&
            (next_st->store_file_idx >= 0 || next_st->direct_file_idx[0] >= 0)) {
            pending_reqs.clear();
            size_t off = 0;
            int32_t staged = 0;
            for (int32_t j = 0; j < pred_cnt && staged < k_max_pf; ++j) {
                const int32_t e = pred_exps[j];
                if (next_st->store_file_idx >= 0 && next_st->store_expert_stride > 0) {
                    const size_t alen = next_st->store_expert_stride;
                    if (off + alen > pf_buf_bytes) break;
                    const uint64_t aoff = next_st->store_layer_off + (uint64_t) e * (uint64_t) alen;
                    pending_exps[staged] = e;
                    append_split_dio_reqs(pending_reqs, next_st->store_file_idx, aoff, alen, alen,
                                          h_pf_buf + off, reg_buf_index);
                    for (uint32_t c = 0; c < next_st->desc.n_components; ++c) {
                        pending_ptrs[staged][c] = h_pf_buf + off + next_st->store_comp_off[c];
                    }
                    off += alen;
                    staged++;
                    continue;
                }
                size_t probe = off;
                bool fits = true;
                for (uint32_t c = 0; c < next_st->desc.n_components; ++c) {
                    if (next_st->direct_file_idx[c] < 0) { fits = false; break; }
                    const size_t   sb   = next_st->desc.slice_bytes[c];
                    const uint64_t foff = next_st->direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                    const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                    const size_t   lead = (size_t) (foff - aoff);
                    const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    if (probe + alen > pf_buf_bytes) { fits = false; break; }
                    probe += alen;
                }
                if (!fits) break;
                pending_exps[staged] = e;
                for (uint32_t c = 0; c < next_st->desc.n_components; ++c) {
                    const size_t   sb   = next_st->desc.slice_bytes[c];
                    const uint64_t foff = next_st->direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                    const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                    const size_t   lead = (size_t) (foff - aoff);
                    const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    append_split_dio_reqs(pending_reqs, next_st->direct_file_idx[c], aoff, alen, lead + sb,
                                          h_pf_buf + off, reg_buf_index);
                    pending_ptrs[staged][c] = h_pf_buf + off + lead;
                    off += alen;
                }
                staged++;
            }
            if (staged > 0 && !pending_reqs.empty() && dio_ring->submit_async(pending_reqs.data(), pending_reqs.size())) {
                pending_active = true;
                pending_entry  = next_entry;
                pending_dev    = cur_dev;
                pending_cnt    = staged;
                return;
            }
            pending_reqs.clear();
            return;
        }
#else
        (void) dio_ring;
#endif
        // Non-O_DIRECT fallback (synthetic/in-memory 3-tier cache or non-Linux): directly stage
        // small predicted experts into L+1's L2 without blocking the GPU (already released!).
        if (!direct_io_on && max_exp_bytes <= (2ULL << 20) && next_st->desc.host_data[0] != nullptr) {
            gpu_expert_layer_state & dst_st = (*layers_vec)[(size_t) next_entry];
            uint64_t inserted = 0;
            {
                std::lock_guard<std::mutex> lk(*dst_st.l2.mu);
                for (int32_t j = 0; j < pred_cnt; ++j) {
                    const int32_t e = pred_exps[j];
                    const uint8_t * ptrs[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
                    for (uint32_t c = 0; c < dst_st.desc.n_components; ++c) {
                        ptrs[c] = reinterpret_cast<const uint8_t *>(dst_st.desc.host_data[c]) + (size_t) e * dst_st.desc.slice_bytes[c];
                    }
                    if (dst_st.l2.insert_prefetch_locked(
                            e, ptrs, dst_st.desc.slice_bytes, dst_st.desc.n_components, cur_dev, nullptr)) {
                        inserted++;
                    }
                }
            }
            if (inserted > 0 && p_cross_pf) {
                p_cross_pf->fetch_add(inserted, std::memory_order_relaxed);
            }
        }
    }

    void cleanup() {
        if (h_pf_buf != nullptr) {
            (void) cudaFreeHost(h_pf_buf);
            h_pf_buf     = nullptr;
            pf_buf_bytes = 0;
        }
    }
};

struct bounce_prefetch_job {
    gpu_expert_layer_state       * st         = nullptr;
    cudaStream_t                   aux_stream = nullptr;
    cudaEvent_t                    done_event = nullptr;
    cudaEvent_t                    ev_ug_done = nullptr; // optional Stage-0 (Up+Gate) event for matrix pipelining
    int32_t                        max_pf     = 0;
    bool                           is_demand  = false;
};

struct bounce_prefetch_worker {
    uint8_t                      * h_pf_buf      = nullptr;
    size_t                         pf_buf_bytes  = 0;
    int32_t                      * h_pf_meta     = nullptr; // [1 + 3 * GGML_GPU_EXPERT_MAX_EXPERTS]
    cudaEvent_t                    ev_pf_meta[GGML_CUDA_MAX_DEVICES] = {};
    cudaEvent_t                    ev_pf_h2d[GGML_CUDA_MAX_DEVICES]  = {};
    int                            h2d_owner_dev = -1;
    bool                           h2d_in_flight = false;
    std::atomic<uint64_t>        * p_dio_reads   = nullptr;
    std::atomic<uint64_t>        * p_dio_bytes   = nullptr;
    std::atomic<uint64_t>        * p_p2p_hits    = nullptr;
    std::atomic<uint64_t>        * p_p2p_bytes   = nullptr;
    std::atomic<uint64_t>        * p_l2_hits     = nullptr;
    std::atomic<uint64_t>        * p_l2_hit_bytes= nullptr;
    std::atomic<uint64_t>        * p_l2_misses   = nullptr;
    std::atomic<uint64_t>        * p_l2_victims  = nullptr;
    std::atomic<uint64_t>        * p_l2_vbytes   = nullptr;
    bool                           direct_io_on  = false;
    bool                           exclusive_l2  = true;
    std::vector<gpu_expert_layer_state> * layers_vec = nullptr;
    cross_layer_l2_engine          cross_pf;
#ifdef __linux__
    std::unique_ptr<direct_io_uring_ctx> dio_ring;
#endif
    std::vector<direct_io_req>     dio_reqs;
    std::vector<bounce_h2d_span>   h2d_spans;
    std::vector<int32_t>           host_e;
    std::vector<int32_t>           host_s;
    std::vector<std::array<const uint8_t *, GGML_GPU_EXPERT_MAX_COMPONENTS>> l2_src_ptrs;

    std::thread                    worker;
    std::mutex                     mu;
    std::condition_variable        cv_job;
    std::condition_variable        cv_done;
    std::condition_variable        cv_ug;
    bounce_prefetch_job            cur_job;
    bool                           has_job  = false;
    bool                           ug_ready = true;
    bool                           stop     = false;

    bool init(size_t max_expert_bytes, int32_t max_n_expert, int first_dev, bool use_dio,
              std::vector<gpu_expert_layer_state> * layers_ptr,
              const std::vector<int> * open_fds,
              std::atomic<uint64_t> * dio_reads,
              std::atomic<uint64_t> * dio_bytes,
              std::atomic<uint64_t> * p2p_hits,
              std::atomic<uint64_t> * p2p_bytes,
              std::atomic<uint64_t> * l2_hits,
              std::atomic<uint64_t> * l2_hit_bytes,
              std::atomic<uint64_t> * l2_misses,
              std::atomic<uint64_t> * l2_victims,
              std::atomic<uint64_t> * l2_vbytes,
              std::atomic<uint64_t> * cross_pf_cnt,
              std::atomic<uint64_t> * cross_pf_hits) {
        layers_vec    = layers_ptr;
        p_dio_reads   = dio_reads;
        p_dio_bytes   = dio_bytes;
        p_p2p_hits    = p2p_hits;
        p_p2p_bytes   = p2p_bytes;
        p_l2_hits     = l2_hits;
        p_l2_hit_bytes= l2_hit_bytes;
        p_l2_misses   = l2_misses;
        p_l2_victims  = l2_victims;
        p_l2_vbytes   = l2_vbytes;
        direct_io_on  = use_dio;
        exclusive_l2  = is_l2_exclusive_enabled();
        ggml_cuda_set_device(first_dev);
        const size_t need_bytes = std::max<size_t>(
                (max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align) * 8u,
                8ULL << 20);
        pf_buf_bytes = std::min<size_t>(need_bytes, 96ULL << 20);
        if (cudaHostAlloc(&h_pf_buf, pf_buf_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t meta_elems = 1u + 3u * (size_t) GGML_GPU_EXPERT_MAX_EXPERTS;
        if (cudaHostAlloc(&h_pf_meta, meta_elems * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cross_pf.init(layers_vec, max_n_expert, max_expert_bytes, direct_io_on,
                             dio_reads, dio_bytes, cross_pf_cnt, cross_pf_hits);
#ifdef __linux__
        if (use_dio && open_fds != nullptr && !open_fds->empty()) {
            auto r = std::make_unique<direct_io_uring_ctx>();
            if (r->init(*open_fds, 128u)) {
                dio_ring = std::move(r);
            }
        }
#else
        (void) open_fds;
#endif
        worker = std::thread([this]() { run_loop(); });
        return true;
    }

    cudaEvent_t ensure_meta_event(int dev) {
        if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return nullptr;
        if (ev_pf_meta[dev] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_meta[dev], cudaEventDisableTiming));
        }
        return ev_pf_meta[dev];
    }

    void submit(const bounce_prefetch_job & job) {
        wait_idle();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_job  = job;
            has_job  = true;
            ug_ready = (job.ev_ug_done == nullptr);
        }
        cv_job.notify_one();
    }

    void wait_ug_ready() {
        std::unique_lock<std::mutex> lk(mu);
        cv_ug.wait(lk, [&]() { return ug_ready || !has_job; });
    }

    void signal_ug_ready() {
        {
            std::lock_guard<std::mutex> lk(mu);
            ug_ready = true;
        }
        cv_ug.notify_all();
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !has_job; });
    }

    void sync_h2d_if_inflight(int cur_dev) {
        if (h2d_in_flight && h2d_owner_dev >= 0 && h2d_owner_dev < GGML_CUDA_MAX_DEVICES &&
            ev_pf_h2d[h2d_owner_dev] != nullptr) {
            const int prev_dev = h2d_owner_dev;
            if (prev_dev != cur_dev) {
                ggml_cuda_set_device(prev_dev);
            }
            CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d[prev_dev]));
            h2d_in_flight = false;
            h2d_owner_dev = -1;
            if (prev_dev != cur_dev) {
                ggml_cuda_set_device(cur_dev);
            }
        }
    }

    void execute_job(const bounce_prefetch_job & job) {
        if (!job.st || !job.aux_stream || !job.done_event) {
            return;
        }
        gpu_expert_layer_state & st = *job.st;
        const int dev = st.desc.device;
        ggml_cuda_set_device(dev);

        if (ev_pf_meta[dev] != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(ev_pf_meta[dev]));
        }
        // Commit any in-flight L-1 -> L cross-layer NVMe->L2 prefetch BEFORE Pass 2 checks L2!
#ifdef __linux__
        cross_pf.try_finish(dio_ring.get(), /*wait=*/true);
#else
        cross_pf.try_finish(nullptr, /*wait=*/true);
#endif
        const int32_t raw_n = h_pf_meta[0];
        const int32_t n_pf  = std::max<int32_t>(0, std::min<int32_t>(raw_n, job.max_pf));
        int32_t miss_snap[cross_layer_l2_predictor::k_max_prev] = {};
        int32_t miss_snap_cnt = 0;
        if (n_pf > 0) {
            const int32_t * pf_e_tmp = h_pf_meta + 1;
            if (job.is_demand) {
                miss_snap_cnt = std::min<int32_t>(n_pf, cross_layer_l2_predictor::k_max_prev);
                for (int32_t mi = 0; mi < miss_snap_cnt; ++mi) miss_snap[mi] = pf_e_tmp[mi];
            }
            if (ev_pf_h2d[dev] == nullptr) {
                CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d[dev], cudaEventDisableTiming));
            }

            const int32_t * pf_e  = h_pf_meta + 1;
            const int32_t * pf_s  = h_pf_meta + 1 + GGML_GPU_EXPERT_MAX_EXPERTS;
            const int32_t * pf_ev = h_pf_meta + 1 + 2 * GGML_GPU_EXPERT_MAX_EXPERTS;
            const bool has_peer   = (st.n_peers > 0u && !st.h_peer_expert_to_slot.empty());
            const bool has_l2     = st.l2.active() && st.l2.mu != nullptr;

            host_e.clear();
            host_s.clear();

            // Exclusive L1->L2 Victim Cache Pass 1:
            // Protect all target experts in this miss batch, then queue async full-duplex
            // PCIe D2H writebacks of evicted L1 VRAM experts into L2 BEFORE any H2D overwrites
            // their VRAM slots! Overlaps 100% with subsequent L2 H2D and NVMe io_uring reads!
            if (has_l2 && exclusive_l2) {
                uint8_t protect_e[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
                for (int32_t m = 0; m < n_pf; ++m) {
                    const int32_t em = pf_e[m];
                    if (em >= 0 && em < (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS) {
                        protect_e[em] = 1u;
                    }
                }
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                for (int32_t m = 0; m < n_pf; ++m) {
                    const int32_t e  = pf_e[m];
                    const int32_t sl = pf_s[m];
                    const int32_t ev = pf_ev[m];
                    if (e < 0 || e >= (int32_t) st.desc.n_expert || sl < 0 || sl >= (int32_t) st.desc.n_slots) {
                        continue;
                    }
                    if (ev < 0 || ev >= (int32_t) st.desc.n_expert) {
                        continue;
                    }
                    if (has_peer && st.h_peer_expert_to_slot[(size_t) ev] >= 0) {
                        continue; // already permanent in peer VRAM
                    }
                    if (st.l2.enqueue_victim_d2h_locked(ev, (uint32_t) sl, st.desc, /*stream_id=*/1,
                                                        job.aux_stream, /*allow_sync=*/false, protect_e)) {
                        if (p_l2_victims) p_l2_victims->fetch_add(1u, std::memory_order_relaxed);
                        if (p_l2_vbytes)  p_l2_vbytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                    }
                }
            }

            // Pass 2: Service peer-resident misses via P2P/D2D and L2-resident misses via direct PCIe H2D.
            for (int32_t m = 0; m < n_pf; ++m) {
                const int32_t e  = pf_e[m];
                const int32_t sl = pf_s[m];
                if (e < 0 || e >= (int32_t) st.desc.n_expert || sl < 0 || sl >= (int32_t) st.desc.n_slots) {
                    continue;
                }
                int32_t pidx = -1, peer_s = -1;
                if (has_peer && gpu_expert_layer_state::decode_peer_packed(
                        st.h_peer_expert_to_slot[(size_t) e], st.peers, st.n_peers, pidx, peer_s)) {
                    const auto & pe = st.peers[pidx];
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        const size_t sb = st.desc.slice_bytes[c];
                        uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                        const uint8_t * psrc = reinterpret_cast<const uint8_t *>(pe.vram_data[c]) + (size_t) peer_s * sb;
                        if (pe.device == dev) {
                            CUDA_CHECK(cudaMemcpyAsync(vdst, psrc, sb, cudaMemcpyDeviceToDevice, job.aux_stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyPeerAsync(vdst, dev, psrc, pe.device, sb, job.aux_stream));
                        }
                    }
                    if (p_p2p_hits)  p_p2p_hits->fetch_add(1u, std::memory_order_relaxed);
                    if (p_p2p_bytes) p_p2p_bytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                    continue;
                }
                if (has_l2) {
                    std::lock_guard<std::mutex> lk(*st.l2.mu);
                    if (st.l2.try_hit_and_enqueue_locked(e, (uint32_t) sl, st.desc, /*stream_id=*/1,
                                                         job.aux_stream, /*release_on_hit=*/exclusive_l2)) {
                        if (p_l2_hits)      p_l2_hits->fetch_add(1u, std::memory_order_relaxed);
                        if (p_l2_hit_bytes) p_l2_hit_bytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                        continue;
                    }
                    if (p_l2_misses) p_l2_misses->fetch_add(1u, std::memory_order_relaxed);
                }
                host_e.push_back(e);
                host_s.push_back(sl);
            }

            // Pass 3: Service remaining L3 NVMe / mmap misses in batches fitting pf_buf_bytes.
            const int32_t host_cnt = (int32_t) host_e.size();
            bool ug_signaled = false;
            const bool do_matrix_pipe = (job.ev_ug_done != nullptr && job.is_demand &&
                                         host_cnt > 0 && st.desc.n_components >= 2u &&
                                         direct_io_on && st.store_file_idx < 0);
            if (host_cnt > 0 && do_matrix_pipe) {
                // ESE v2.3.0 R1 Matrix-Granularity (GATE+UP -> DOWN) Pipelined 3-Tier Streaming:
                // Stage 0 reads & DMAs Up+Gate (c = 0..n_comp-2) and immediately signals ev_ug_done
                // so GPU Pass-2 Up+Gate+SwiGLU runs CONCURRENTLY with Stage 1 Down NVMe read + DMA!
                auto run_comp_stage = [&](uint32_t c_begin, uint32_t c_end, bool record_ug) {
                    const size_t per_exp_stage = [&]() {
                        size_t s = 0;
                        for (uint32_t c = c_begin; c < c_end; ++c) {
                            s += st.desc.slice_bytes[c] + 2u * k_dio_align;
                        }
                        return s;
                    }();
                    const int32_t stage_cap = (per_exp_stage > 0)
                        ? std::max<int32_t>(1, (int32_t) (pf_buf_bytes / per_exp_stage))
                        : 1;
                    for (int32_t m0 = 0; m0 < host_cnt; m0 += stage_cap) {
                        const int32_t cnt = std::min<int32_t>(stage_cap, host_cnt - m0);
                        sync_h2d_if_inflight(dev);
                        bool dio_ok = false;
#ifdef __linux__
                        if (direct_io_on && dio_ring != nullptr) {
                            dio_reqs.clear();
                            h2d_spans.clear();
                            size_t buf_off = 0;
                            bool can_dio = true;
                            for (int32_t j = 0; j < cnt && can_dio; ++j) {
                                const int32_t e  = host_e[(size_t) (m0 + j)];
                                const int32_t sl = host_s[(size_t) (m0 + j)];
                                for (uint32_t c = c_begin; c < c_end; ++c) {
                                    if (st.direct_file_idx[c] < 0) { can_dio = false; break; }
                                    const size_t   sb   = st.desc.slice_bytes[c];
                                    const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                                    const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                                    const size_t   lead = (size_t) (foff - aoff);
                                    const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                                    if (buf_off + alen > pf_buf_bytes) { can_dio = false; break; }
                                    append_split_dio_reqs(dio_reqs, st.direct_file_idx[c], aoff, alen, lead + sb, h_pf_buf + buf_off);
                                    uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                                    h2d_spans.push_back({ vdst, h_pf_buf + buf_off + lead, sb });
                                    buf_off += alen;
                                }
                            }
                            if (can_dio && !dio_reqs.empty() && dio_ring->read_batch(dio_reqs.data(), dio_reqs.size())) {
                                uint64_t bytes_sum = 0;
                                for (const auto & sp : h2d_spans) {
                                    CUDA_CHECK(cudaMemcpyAsync(sp.vdst, sp.hsrc, sp.nbytes, cudaMemcpyHostToDevice, job.aux_stream));
                                    bytes_sum += sp.nbytes;
                                }
                                if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) dio_reqs.size(), std::memory_order_relaxed);
                                if (p_dio_bytes) p_dio_bytes->fetch_add(bytes_sum, std::memory_order_relaxed);
                                dio_ok = true;
                            }
                        }
#endif
                        if (!dio_ok) {
                            size_t off = 0;
                            for (int32_t j = 0; j < cnt; ++j) {
                                const int32_t e  = host_e[(size_t) (m0 + j)];
                                const int32_t sl = host_s[(size_t) (m0 + j)];
                                for (uint32_t c = c_begin; c < c_end; ++c) {
                                    const size_t sb = st.desc.slice_bytes[c];
                                    if (off + sb > pf_buf_bytes) break;
                                    const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e * sb;
                                    uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                                    std::memcpy(h_pf_buf + off, hsrc, sb);
                                    CUDA_CHECK(cudaMemcpyAsync(vdst, h_pf_buf + off, sb, cudaMemcpyHostToDevice, job.aux_stream));
                                    off += sb;
                                }
                            }
                        }
                        CUDA_CHECK(cudaEventRecord(ev_pf_h2d[dev], job.aux_stream));
                        h2d_in_flight = true;
                        h2d_owner_dev = dev;
                    }
                    if (record_ug && job.ev_ug_done != nullptr) {
                        CUDA_CHECK(cudaEventRecord(job.ev_ug_done, job.aux_stream));
                        signal_ug_ready();
                        ug_signaled = true;
                    }
                };
                run_comp_stage(0u, st.desc.n_components - 1u, /*record_ug=*/true);
                run_comp_stage(st.desc.n_components - 1u, st.desc.n_components, /*record_ug=*/false);
            } else if (host_cnt > 0) {
                const size_t per_exp_budget = (direct_io_on && st.store_file_idx >= 0 && st.store_expert_stride > 0)
                    ? st.store_expert_stride
                    : (direct_io_on
                        ? (st.expert_total_bytes + (size_t) st.desc.n_components * 2u * k_dio_align)
                        : st.expert_total_bytes);
                const int32_t batch_cap = (per_exp_budget > 0)
                    ? std::max<int32_t>(1, (int32_t) (pf_buf_bytes / per_exp_budget))
                    : 1;
                for (int32_t m0 = 0; m0 < host_cnt; m0 += batch_cap) {
                    const int32_t cnt = std::min<int32_t>(batch_cap, host_cnt - m0);
                    sync_h2d_if_inflight(dev);
                    bool dio_ok = false;
                    const bool want_inclusive_l2 = has_l2 && !exclusive_l2;
                    if (want_inclusive_l2) {
                        l2_src_ptrs.assign((size_t) cnt, { nullptr, nullptr, nullptr });
                    }
#ifdef __linux__
                    if (direct_io_on && dio_ring != nullptr) {
                        dio_reqs.clear();
                        h2d_spans.clear();
                        size_t buf_off = 0;
                        bool can_dio = true;
                        for (int32_t j = 0; j < cnt && can_dio; ++j) {
                            const int32_t e  = host_e[(size_t) (m0 + j)];
                            const int32_t sl = host_s[(size_t) (m0 + j)];
                            if (st.store_file_idx >= 0 && st.store_expert_stride > 0) {
                                const size_t alen = st.store_expert_stride;
                                if (buf_off + alen > pf_buf_bytes) { can_dio = false; break; }
                                const uint64_t aoff = st.store_layer_off + (uint64_t) e * (uint64_t) alen;
                                append_split_dio_reqs(dio_reqs, st.store_file_idx, aoff, alen, alen, h_pf_buf + buf_off);
                                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                                    const size_t sb = st.desc.slice_bytes[c];
                                    uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                                    const uint8_t * psrc = h_pf_buf + buf_off + st.store_comp_off[c];
                                    h2d_spans.push_back({ vdst, psrc, sb });
                                    if (want_inclusive_l2) l2_src_ptrs[(size_t) j][c] = psrc;
                                }
                                buf_off += alen;
                                continue;
                            }
                            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                                if (st.direct_file_idx[c] < 0) {
                                    can_dio = false;
                                    break;
                                }
                                const size_t   sb   = st.desc.slice_bytes[c];
                                const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                                const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                                const size_t   lead = (size_t) (foff - aoff);
                                const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                                if (buf_off + alen > pf_buf_bytes) {
                                    can_dio = false;
                                    break;
                                }
                                append_split_dio_reqs(dio_reqs, st.direct_file_idx[c], aoff, alen, lead + sb, h_pf_buf + buf_off);
                                uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                                const uint8_t * psrc = h_pf_buf + buf_off + lead;
                                h2d_spans.push_back({ vdst, psrc, sb });
                                if (want_inclusive_l2) {
                                    l2_src_ptrs[(size_t) j][c] = psrc;
                                }
                                buf_off += alen;
                            }
                        }
                        if (can_dio && !dio_reqs.empty() && dio_ring->read_batch(dio_reqs.data(), dio_reqs.size())) {
                            uint64_t bytes_sum = 0;
                            for (const auto & sp : h2d_spans) {
                                CUDA_CHECK(cudaMemcpyAsync(sp.vdst, sp.hsrc, sp.nbytes, cudaMemcpyHostToDevice, job.aux_stream));
                                bytes_sum += sp.nbytes;
                            }
                            if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) dio_reqs.size(), std::memory_order_relaxed);
                            if (p_dio_bytes) p_dio_bytes->fetch_add(bytes_sum, std::memory_order_relaxed);
                            dio_ok = true;
                        }
                    }
#endif
                    if (!dio_ok) {
                        size_t off = 0;
                        for (int32_t j = 0; j < cnt; ++j) {
                            const int32_t e  = host_e[(size_t) (m0 + j)];
                            const int32_t sl = host_s[(size_t) (m0 + j)];
                            if (off + st.expert_total_bytes > pf_buf_bytes) {
                                break;
                            }
                            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                                const size_t sb = st.desc.slice_bytes[c];
                                const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e * sb;
                                uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                                std::memcpy(h_pf_buf + off, hsrc, sb);
                                CUDA_CHECK(cudaMemcpyAsync(vdst, h_pf_buf + off, sb, cudaMemcpyHostToDevice, job.aux_stream));
                                if (want_inclusive_l2) {
                                    l2_src_ptrs[(size_t) j][c] = h_pf_buf + off;
                                }
                                off += sb;
                            }
                        }
                    }
                    CUDA_CHECK(cudaEventRecord(ev_pf_h2d[dev], job.aux_stream));
                    h2d_in_flight = true;
                    h2d_owner_dev = dev;

                    // Inclusive L2 fallback (only when ESE_EXPERT_L2_EXCLUSIVE=0)
                    if (want_inclusive_l2) {
                        std::lock_guard<std::mutex> lk(*st.l2.mu);
                        for (int32_t j = 0; j < cnt; ++j) {
                            if (l2_src_ptrs[(size_t) j][0] == nullptr) continue;
                            (void) st.l2.insert_locked(host_e[(size_t) (m0 + j)], l2_src_ptrs[(size_t) j].data(),
                                                       st.desc.slice_bytes, st.desc.n_components, /*allow_sync=*/false);
                        }
                    }
                }
            }
            if (job.ev_ug_done != nullptr && !ug_signaled) {
                CUDA_CHECK(cudaEventRecord(job.ev_ug_done, job.aux_stream));
                signal_ug_ready();
            }
        } else if (job.ev_ug_done != nullptr) {
            CUDA_CHECK(cudaEventRecord(job.ev_ug_done, job.aux_stream));
            signal_ug_ready();
        }

        CUDA_CHECK(cudaEventRecord(job.done_event, job.aux_stream));

        // Launch non-blocking L -> L+1 NVMe->L2 prefetch AFTER releasing the GPU!
        if (job.is_demand && miss_snap_cnt > 0 && layers_vec != nullptr && !layers_vec->empty()) {
            const ptrdiff_t cur_entry = &st - layers_vec->data();
            if (cur_entry >= 0 && (size_t) cur_entry < layers_vec->size()) {
#ifdef __linux__
                cross_pf.maybe_launch(dio_ring.get(), (int32_t) cur_entry, miss_snap, miss_snap_cnt, dev);
#else
                cross_pf.maybe_launch(nullptr, (int32_t) cur_entry, miss_snap, miss_snap_cnt, dev);
#endif
            }
        }
    }

    void run_loop() {
        for (;;) {
            bounce_prefetch_job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_job.wait(lk, [&]() { return stop || has_job; });
                if (stop && !has_job) {
                    return;
                }
                job = cur_job;
            }
            execute_job(job);
            {
                std::lock_guard<std::mutex> lk(mu);
                has_job = false;
            }
            cv_done.notify_all();
        }
    }

    ~bounce_prefetch_worker() {
        if (worker.joinable()) {
            wait_idle();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_job.notify_one();
            worker.join();
        }
#ifdef __linux__
        cross_pf.try_finish(dio_ring.get(), /*wait=*/true);
#else
        cross_pf.try_finish(nullptr, /*wait=*/true);
#endif
        cross_pf.cleanup();
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (ev_pf_meta[d] != nullptr || ev_pf_h2d[d] != nullptr) {
                ggml_cuda_set_device(d);
                if (ev_pf_h2d[d] != nullptr) {
                    if (h2d_in_flight && h2d_owner_dev == d) {
                        (void) cudaEventSynchronize(ev_pf_h2d[d]);
                        h2d_in_flight = false;
                    }
                    (void) cudaEventDestroy(ev_pf_h2d[d]);
                    ev_pf_h2d[d] = nullptr;
                }
                if (ev_pf_meta[d] != nullptr) {
                    (void) cudaEventDestroy(ev_pf_meta[d]);
                    ev_pf_meta[d] = nullptr;
                }
            }
        }
        if (h_pf_buf != nullptr) {
            (void) cudaFreeHost(h_pf_buf);
            h_pf_buf = nullptr;
        }
        if (h_pf_meta != nullptr) {
            (void) cudaFreeHost(h_pf_meta);
            h_pf_meta = nullptr;
        }
    }
};

// ============================================================================
// ESE v3.0 Redesign #1: Zero-SM-Occupancy Graphed 3-Tier Expert Mailbox
// ============================================================================
// Enables 100% unbroken CUDA Graphs in 3-Tier Over-RAM mode (L1 VRAM <->
// Exclusive L2 Pinned RAM <-> io_uring O_DIRECT Fixed-Buffer NVMe L3) by
// replacing per-layer cudaStreamSynchronize + host cudaMemcpyAsync with:
//   1) GPU evict-to-staging (non-temporal L1::no_allocate, early-exit on 0 misses)
//   2) Lock-free UVA mailbox doorbell (zero host wakeup on all-hit layers!)
//   3) Zero-SM-occupancy cuStreamWaitValue32_v2 (fallback: 1-thread __nanosleep)
//   4) SM-throttled non-temporal UVA gather from P2P / L2 RAM / fixed L3 staging
// ============================================================================

static constexpr int32_t k_mailbox_max_evict = 64;

struct alignas(64) bounce_mailbox_slot {
    // GPU -> Host doorbell
    volatile uint32_t req_seq;
    volatile uint32_t evict_done_seq;
    int32_t           n_misses;
    int32_t           layer_entry;
    int32_t           evict_count;
    uint32_t          want_matrix_pipe;
    int32_t           miss_expert[GGML_GPU_EXPERT_MAX_TOPK];
    int32_t           miss_slot[GGML_GPU_EXPERT_MAX_TOPK];
    int32_t           miss_evicted[GGML_GPU_EXPERT_MAX_TOPK];
    int32_t           evict_expert[k_mailbox_max_evict];
    int32_t           evict_slot[k_mailbox_max_evict];

    // Host -> GPU reply (separate cache line to prevent false sharing)
    alignas(64) volatile uint32_t done_flag; // 0 = pending, 1 = all ready
    volatile uint32_t ug_done_flag;          // 0 = pending, 1 = up+gate ready (Stage 0)
    volatile uint32_t evict_consumed_seq;    // Host -> GPU ack once h_evict_staging has been absorbed into L2
    volatile uint32_t l2_full;               // 1 when L2 is full with hot slots (skip cold-probation D2H!)
    volatile uint32_t ug_ready_all;          // 1 if Stage 0 already carries all components (e.g. multi-chunk)
    volatile uint32_t chunk_seq;             // monotonic chunk generation for multi-chunk overflow
    volatile uint32_t has_more;              // 0 = final chunk (99.99%), 1 = more chunks follow
    volatile uint32_t chunk_ack;             // GPU -> Host ack when multi-chunk overflow finishes a chunk
    uint32_t          gather_count;
    int32_t           gather_slot[GGML_GPU_EXPERT_MAX_TOPK];
    uint64_t          gather_src_devptr[GGML_GPU_EXPERT_MAX_TOPK][GGML_GPU_EXPERT_MAX_COMPONENTS];
};

struct mailbox_vram_args {
    uint8_t * vram_base[GGML_GPU_EXPERT_MAX_COMPONENTS];
    size_t    slice_bytes[GGML_GPU_EXPERT_MAX_COMPONENTS];
    size_t    comp_off[GGML_GPU_EXPERT_MAX_COMPONENTS];
    uint32_t  n_components;
};

__global__ void gpu_expert_evict_to_staging_kernel(
        const bounce_mailbox_slot * __restrict__ slot,
        uint8_t                   * __restrict__ d_evict_staging,
        int32_t                                  n_slots,
        int32_t                                  evict_cap,
        size_t                                   evict_stride,
        mailbox_vram_args                        vargs) {
    const int32_t ev_cnt = slot->evict_count;
    if (ev_cnt <= 0 || d_evict_staging == nullptr || evict_cap <= 0) {
        return;
    }
    const int32_t capped = ev_cnt < evict_cap ? ev_cnt : evict_cap;
    const size_t  gtid   = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t  gstride= (size_t) gridDim.x  * (size_t) blockDim.x;

    for (int32_t v = 0; v < capped; ++v) {
        const int32_t sl = slot->evict_slot[v];
        if (sl < 0 || sl >= n_slots) {
            continue;
        }
        uint8_t * dst_base = d_evict_staging + (size_t) v * evict_stride;
        for (uint32_t c = 0; c < vargs.n_components; ++c) {
            const size_t sb = vargs.slice_bytes[c];
            const uint8_t * src = vargs.vram_base[c] + (size_t) sl * sb;
            copy_slice_cooperative(dst_base + vargs.comp_off[c], src, sb, gtid, gstride);
        }
    }
}

__global__ void gpu_expert_mailbox_ring_kernel(
        const int32_t       * __restrict__ d_n_misses,
        const int32_t       * __restrict__ d_miss_expert,
        const int32_t       * __restrict__ d_miss_slot,
        const int32_t       * __restrict__ d_miss_evicted,
        const uint8_t       * __restrict__ d_expert_freq,
        uint32_t            * __restrict__ d_req_seq,
        bounce_mailbox_slot * __restrict__ slot,
        int32_t                            layer_entry,
        int32_t                            n_expert,
        int32_t                            n_slots,
        int32_t                            evict_cap,
        uint32_t                           want_matrix_pipe) {
    const int32_t lane = (int32_t) threadIdx.x;
    int32_t n_m = 0;
    if (lane == 0) {
        n_m = *d_n_misses;
        if (n_m > GGML_GPU_EXPERT_MAX_TOPK) {
            n_m = GGML_GPU_EXPERT_MAX_TOPK;
        }
    }
    n_m = __shfl_sync(0xffffffffu, n_m, 0);

    // All-hit fast path: zero host wakeup, immediate cuStreamWaitValue32 pass-through!
    if (n_m <= 0) {
        if (lane == 0) {
            slot->n_misses     = 0;
            slot->evict_count  = 0;
            slot->gather_count = 0u;
            slot->has_more     = 0u;
            slot->ug_ready_all = 1u;
            __threadfence_system();
            slot->ug_done_flag = 1u;
            slot->done_flag    = 1u;
            __threadfence_system();
        }
        return;
    }

    for (int32_t m = lane; m < n_m; m += WARP_SIZE) {
        slot->miss_expert[m]  = d_miss_expert[m];
        slot->miss_slot[m]    = d_miss_slot[m];
        slot->miss_evicted[m] = d_miss_evicted != nullptr ? d_miss_evicted[m] : -1;
    }
    __syncwarp();

    if (lane == 0) {
        if (evict_cap > 0) {
            const uint32_t prev_seq = *d_req_seq;
            while (slot->evict_consumed_seq != prev_seq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(200);
#endif
            }
            __threadfence_system();
        }
        const bool l2_full = (slot->l2_full != 0u);
        int32_t v_cnt = 0;
        if (evict_cap > 0 && d_miss_evicted != nullptr) {
            for (int32_t m = 0; m < n_m && v_cnt < evict_cap; ++m) {
                const int32_t ev = slot->miss_evicted[m];
                const int32_t sl = slot->miss_slot[m];
                if (ev < 0 || ev >= n_expert || sl < 0 || sl >= n_slots) {
                    continue;
                }
                // Drop cold 1-hit probation D2H once L2 is full of proven hot experts:
                // CMS admission filter (admit_min=2) would reject these anyway, so skipping
                // avoids wasted D2H PCIe bandwidth and evict_consumed_seq stalls!
                if (l2_full && d_expert_freq != nullptr && d_expert_freq[ev] < 2u) {
                    continue;
                }
                slot->evict_expert[v_cnt] = ev;
                slot->evict_slot[v_cnt]   = sl;
                v_cnt++;
            }
        }
        slot->layer_entry      = layer_entry;
        slot->n_misses         = n_m;
        slot->evict_count      = v_cnt;
        slot->want_matrix_pipe = want_matrix_pipe;
        slot->ug_ready_all     = 0u;
        slot->ug_done_flag     = 0u;
        slot->done_flag        = 0u;
        __threadfence_system();
        const uint32_t next_seq = (*d_req_seq) + 1u;
        *d_req_seq    = next_seq;
        slot->req_seq = next_seq;
        __threadfence_system();
    }
}

__global__ void gpu_expert_evict_done_kernel(
        bounce_mailbox_slot * __restrict__ slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (slot->n_misses > 0 && slot->evict_count > 0) {
            __threadfence_system();
            slot->evict_done_seq = slot->req_seq;
            __threadfence_system();
        }
    }
}

__global__ void gpu_expert_mailbox_await_ug_fallback_kernel(
        bounce_mailbox_slot * __restrict__ slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (slot->ug_done_flag == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(500);
#endif
        }
        __threadfence_system();
    }
}

__global__ void gpu_expert_mailbox_await_fallback_kernel(
        bounce_mailbox_slot * __restrict__ slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (slot->done_flag == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(500);
#endif
        }
        __threadfence_system();
    }
}

__global__ void gpu_expert_gather_mailbox_uva_kernel(
        bounce_mailbox_slot * __restrict__ slot,
        uint32_t            * __restrict__ d_gather_barrier,
        mailbox_vram_args                  vargs,
        uint32_t                           comp_begin,
        uint32_t                           comp_end,
        uint32_t                           stage_idx) {
    __shared__ uint32_t s_gather_count;
    __shared__ uint32_t s_has_more;
    __shared__ uint32_t s_cur_chunk;
    __shared__ uint32_t s_ug_ready_all;
    __shared__ int32_t  s_dst_slot;
    __shared__ uint64_t s_src_ptrs[GGML_GPU_EXPERT_MAX_COMPONENTS];

    const size_t gtid    = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t gstride = (size_t) gridDim.x  * (size_t) blockDim.x;

    for (;;) {
        if (threadIdx.x == 0) {
            s_gather_count = slot->gather_count;
            s_has_more     = slot->has_more;
            s_cur_chunk    = slot->chunk_seq;
            s_ug_ready_all = slot->ug_ready_all;
        }
        __syncthreads();
        const uint32_t n_gather = s_gather_count;
        if (stage_idx != 0u && (s_ug_ready_all != 0u || n_gather == 0u)) {
            return;
        }
        const uint32_t c0 = (stage_idx == 0u && s_ug_ready_all != 0u) ? 0u : comp_begin;
        const uint32_t c1 = (stage_idx == 0u && s_ug_ready_all != 0u) ? vargs.n_components : comp_end;

        for (uint32_t m = 0; m < n_gather; ++m) {
            if (threadIdx.x == 0) {
                s_dst_slot = slot->gather_slot[m];
                for (uint32_t c = c0; c < c1; ++c) {
                    s_src_ptrs[c] = slot->gather_src_devptr[m][c];
                }
            }
            __syncthreads();
            const int32_t dst_s = s_dst_slot;
            if (dst_s < 0) {
                continue;
            }
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t * src = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(s_src_ptrs[c]));
                if (!src) continue;
                const size_t sb = vargs.slice_bytes[c];
                uint8_t * dst = vargs.vram_base[c] + (size_t) dst_s * sb;
                copy_slice_cooperative(dst, src, sb, gtid, gstride);
            }
            __syncthreads();
        }

        // Common path (99.99%): single chunk or Stage 1 down-only -> immediate return!
        if (stage_idx != 0u || s_has_more == 0u) {
            return;
        }

        // Rare multi-chunk overflow: lock-free GPU->CPU chunk_ack handshake (ZERO CUDA API calls on host worker!).
        __threadfence();
        if (threadIdx.x == 0) {
            const uint32_t done = atomicAdd(d_gather_barrier, 1u) + 1u;
            if (done == gridDim.x) {
                *d_gather_barrier = 0u;
                slot->ug_done_flag = 0u;
                slot->done_flag = 0u;
                __threadfence_system();
                slot->chunk_ack = s_cur_chunk;
                __threadfence_system();
            }
            while (slot->chunk_seq == s_cur_chunk || slot->done_flag == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(200);
#endif
            }
            __threadfence_system();
        }
        __syncthreads();
    }
}

static inline void ese_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

static inline uint32_t ese_atomic_load_u32_acquire(const volatile uint32_t * p) {
#if defined(_MSC_VER)
    const uint32_t v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void ese_atomic_store_u32_release(volatile uint32_t * p, uint32_t v) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    _InterlockedExchange(reinterpret_cast<volatile long *>(p), static_cast<long>(v));
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

struct bounce_mailbox_worker {
    struct deferred_l2_release {
        l2_ram_pool * pool             = nullptr;
        int32_t       slot             = -1;
        int32_t       expert           = -1;
        bool          exclusive_detach = false;
    };

    struct dev_state {
        bool                  active            = false;
        int                   device            = -1;
        bounce_mailbox_slot * h_slot               = nullptr;
        uint64_t              dev_slot_ptr         = 0ULL;
        uint64_t              dev_done_flag_ptr    = 0ULL;
        uint64_t              dev_ug_done_flag_ptr = 0ULL;
        uint32_t            * d_req_seq         = nullptr;
        uint32_t            * d_gather_barrier  = nullptr;
        uint8_t             * h_l3_staging      = nullptr;
        uint64_t              dev_l3_staging    = 0ULL;
        size_t                l3_staging_bytes  = 0;
        int                   l3_buf_index      = -1;
        uint8_t             * h_evict_staging   = nullptr;
        uint64_t              dev_evict_staging = 0ULL;
        size_t                evict_stride      = 0;
        int32_t               evict_cap         = 0;
        uint32_t              last_seq          = 0u;
        uint32_t              chunk_seq         = 0u;
        std::vector<deferred_l2_release> pending_l2_releases;
    };

    dev_state                             devs[GGML_CUDA_MAX_DEVICES];
    std::vector<int>                      active_devs;
    std::vector<gpu_expert_layer_state> * layers_vec      = nullptr;
    std::atomic<uint64_t>               * p_dio_reads     = nullptr;
    std::atomic<uint64_t>               * p_dio_bytes     = nullptr;
    std::atomic<uint64_t>               * p_p2p_hits      = nullptr;
    std::atomic<uint64_t>               * p_p2p_bytes     = nullptr;
    std::atomic<uint64_t>               * p_l2_hits       = nullptr;
    std::atomic<uint64_t>               * p_l2_hit_bytes  = nullptr;
    std::atomic<uint64_t>               * p_l2_misses     = nullptr;
    std::atomic<uint64_t>               * p_l2_victims    = nullptr;
    std::atomic<uint64_t>               * p_l2_vbytes     = nullptr;
    bool                                  direct_io_on    = false;
    bool                                  exclusive_l2    = true;
    uint64_t                              pinned_bytes    = 0;
    std::atomic<bool>                     stop{false};
    std::atomic<bool>                     worker_ready{false};
    std::mutex                            pending_mu;
    std::thread                           worker;
    cross_layer_l2_engine                 cross_pf;
#ifdef __linux__
    std::vector<int>                      worker_dio_fds;
    std::vector<struct iovec>             worker_reg_iovs;
    std::unique_ptr<direct_io_uring_ctx>  dio_ring;
#endif
    std::vector<direct_io_req>            dio_reqs;
    std::vector<direct_io_req>            dio_reqs_down;

    bool init(
            const std::vector<int> & devices_used,
            size_t max_expert_bytes,
            int32_t max_n_expert,
            std::vector<gpu_expert_layer_state> * layers_ptr,
            bool dio_on,
            const std::vector<int> * dio_fds,
            std::atomic<uint64_t> * dio_r,
            std::atomic<uint64_t> * dio_b,
            std::atomic<uint64_t> * p2p_h,
            std::atomic<uint64_t> * p2p_b,
            std::atomic<uint64_t> * l2_h,
            std::atomic<uint64_t> * l2_hb,
            std::atomic<uint64_t> * l2_m,
            std::atomic<uint64_t> * l2_v,
            std::atomic<uint64_t> * l2_vb,
            std::atomic<uint64_t> * cross_pf_cnt,
            std::atomic<uint64_t> * cross_pf_hits) {
        if (devices_used.empty() || !layers_ptr || max_expert_bytes == 0) {
            return false;
        }
        layers_vec     = layers_ptr;
        direct_io_on   = dio_on;
        exclusive_l2   = is_l2_exclusive_enabled();
        p_dio_reads    = dio_r;
        p_dio_bytes    = dio_b;
        p_p2p_hits     = p2p_h;
        p_p2p_bytes    = p2p_b;
        p_l2_hits      = l2_h;
        p_l2_hit_bytes = l2_hb;
        p_l2_misses    = l2_m;
        p_l2_victims   = l2_v;
        p_l2_vbytes    = l2_vb;

        const size_t per_exp_l3 = max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align;
        const size_t l3_sz = std::min<size_t>(
                std::max<size_t>(per_exp_l3 * 16u, 16ULL << 20),
                std::max<size_t>(per_exp_l3 * 2u,  48ULL << 20));
        const size_t l3_aligned = (l3_sz + k_dio_align - 1u) & ~(k_dio_align - 1u);

        const size_t ev_stride = (max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 64u + 63u) & ~(size_t) 63u;
        const int32_t ev_cap = exclusive_l2
            ? std::max<int32_t>(1, std::min<int32_t>(k_mailbox_max_evict, (int32_t) ((32ULL << 20) / std::max<size_t>(ev_stride, 1u))))
            : 0;
        const size_t ev_sz = (size_t) ev_cap * ev_stride;

#ifdef __linux__
        std::vector<struct iovec> reg_iovs;
#endif
        for (int dev : devices_used) {
            if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || devs[dev].active) continue;
            ggml_cuda_set_device(dev);
            dev_state & ds = devs[dev];
            ds.device = dev;

            void * slot_raw = nullptr;
            if (cudaHostAlloc(&slot_raw, sizeof(bounce_mailbox_slot), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            std::memset(slot_raw, 0, sizeof(bounce_mailbox_slot));
            ds.h_slot = reinterpret_cast<bounce_mailbox_slot *>(slot_raw);
            ds.h_slot->done_flag    = 1u;
            ds.h_slot->ug_done_flag = 1u;
            void * d_slot = nullptr;
            if (cudaHostGetDevicePointer(&d_slot, slot_raw, 0) != cudaSuccess || !d_slot) {
                (void) cudaGetLastError();
                return false;
            }
            ds.dev_slot_ptr         = (uint64_t) reinterpret_cast<uintptr_t>(d_slot);
            ds.dev_done_flag_ptr    = ds.dev_slot_ptr + (uint64_t) offsetof(bounce_mailbox_slot, done_flag);
            ds.dev_ug_done_flag_ptr = ds.dev_slot_ptr + (uint64_t) offsetof(bounce_mailbox_slot, ug_done_flag);
            pinned_bytes += sizeof(bounce_mailbox_slot);

            if (cudaMalloc(&ds.d_req_seq, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            CUDA_CHECK(cudaMemset(ds.d_req_seq, 0, sizeof(uint32_t)));
            if (cudaMalloc(&ds.d_gather_barrier, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            CUDA_CHECK(cudaMemset(ds.d_gather_barrier, 0, sizeof(uint32_t)));

            void * l3_raw = nullptr;
            if (cudaHostAlloc(&l3_raw, l3_aligned, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            void * d_l3 = nullptr;
            if (cudaHostGetDevicePointer(&d_l3, l3_raw, 0) != cudaSuccess || !d_l3) {
                (void) cudaGetLastError();
                (void) cudaFreeHost(l3_raw);
                return false;
            }
            ds.h_l3_staging     = reinterpret_cast<uint8_t *>(l3_raw);
            ds.dev_l3_staging   = (uint64_t) reinterpret_cast<uintptr_t>(d_l3);
            ds.l3_staging_bytes = l3_aligned;
            pinned_bytes += l3_aligned;
#ifdef __linux__
            ds.l3_buf_index = (int) reg_iovs.size();
            reg_iovs.push_back({ ds.h_l3_staging, ds.l3_staging_bytes });
#endif

            if (ev_cap > 0 && ev_sz > 0) {
                void * ev_raw = nullptr;
                if (cudaHostAlloc(&ev_raw, ev_sz, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
                    void * d_ev = nullptr;
                    if (cudaHostGetDevicePointer(&d_ev, ev_raw, 0) == cudaSuccess && d_ev != nullptr) {
                        ds.h_evict_staging   = reinterpret_cast<uint8_t *>(ev_raw);
                        ds.dev_evict_staging = (uint64_t) reinterpret_cast<uintptr_t>(d_ev);
                        ds.evict_stride      = ev_stride;
                        ds.evict_cap         = ev_cap;
                        pinned_bytes += ev_sz;
                    } else {
                        (void) cudaGetLastError();
                        (void) cudaFreeHost(ev_raw);
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }

            ds.active = true;
            active_devs.push_back(dev);
        }

#ifdef __linux__
        if (direct_io_on && dio_fds != nullptr && !dio_fds->empty()) {
            worker_dio_fds  = *dio_fds;
            if (cross_pf.init(layers_vec, max_n_expert, max_expert_bytes, true,
                              dio_r, dio_b, cross_pf_cnt, cross_pf_hits)) {
                cross_pf.reg_buf_index = (int) reg_iovs.size();
                reg_iovs.push_back({ cross_pf.h_pf_buf, cross_pf.pf_buf_bytes });
                pinned_bytes += cross_pf.pf_buf_bytes;
            }
            worker_reg_iovs = reg_iovs;
        } else {
            direct_io_on = false;
            if (cross_pf.init(layers_vec, max_n_expert, max_expert_bytes, false,
                              dio_r, dio_b, cross_pf_cnt, cross_pf_hits)) {
                pinned_bytes += cross_pf.pf_buf_bytes;
            }
        }
#else
        (void) dio_fds;
        if (cross_pf.init(layers_vec, max_n_expert, max_expert_bytes, false,
                          dio_r, dio_b, cross_pf_cnt, cross_pf_hits)) {
            pinned_bytes += cross_pf.pf_buf_bytes;
        }
#endif
        stop.store(false, std::memory_order_release);
        worker_ready.store(false, std::memory_order_release);
        worker = std::thread(&bounce_mailbox_worker::run_loop, this);
        while (!worker_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        return true;
    }

    void clear_pending_releases() {
        std::vector<deferred_l2_release> rels;
        {
            std::lock_guard<std::mutex> lk(pending_mu);
            for (int dev : active_devs) {
                auto & v = devs[dev].pending_l2_releases;
                rels.insert(rels.end(), v.begin(), v.end());
                v.clear();
            }
        }
        for (const auto & r : rels) {
            if (!r.pool || r.slot < 0) continue;
            std::lock_guard<std::mutex> plk(r.pool->mu);
            if ((uint32_t) r.slot < r.pool->slot_cpu_pin.size() && r.pool->slot_cpu_pin[(size_t) r.slot] > 0u) {
                r.pool->slot_cpu_pin[(size_t) r.slot]--;
            }
        }
    }

    void flush_pending_releases_for_dev(dev_state & ds) {
        std::vector<deferred_l2_release> rels;
        {
            std::lock_guard<std::mutex> lk(pending_mu);
            if (ds.pending_l2_releases.empty()) return;
            rels.swap(ds.pending_l2_releases);
        }
        for (const auto & r : rels) {
            if (!r.pool || r.slot < 0) continue;
            std::lock_guard<std::mutex> plk(r.pool->mu);
            if ((uint32_t) r.slot < r.pool->slot_cpu_pin.size() && r.pool->slot_cpu_pin[(size_t) r.slot] > 0u) {
                r.pool->slot_cpu_pin[(size_t) r.slot]--;
            }
            if (r.exclusive_detach &&
                (uint32_t) r.slot < r.pool->n_slots &&
                r.pool->slot_to_expert[(size_t) r.slot] == r.expert &&
                ((uint32_t) r.slot >= r.pool->slot_cpu_pin.size() || r.pool->slot_cpu_pin[(size_t) r.slot] == 0u)) {
                r.pool->detach_slot_locked(r.slot);
            }
        }
    }

    void service_request(dev_state & ds) {
        bounce_mailbox_slot * slot = ds.h_slot;
        const int32_t entry = slot->layer_entry;
        const int32_t n_m   = std::min<int32_t>(slot->n_misses, (int32_t) GGML_GPU_EXPERT_MAX_TOPK);
        if (n_m <= 0 || entry < 0 || !layers_vec || (size_t) entry >= layers_vec->size()) {
            slot->gather_count = 0u;
            slot->has_more     = 0u;
            slot->ug_ready_all = 1u;
            std::atomic_thread_fence(std::memory_order_release);
            ese_atomic_store_u32_release(&slot->evict_consumed_seq, ds.last_seq);
            ese_atomic_store_u32_release(&slot->ug_done_flag, 1u);
            ese_atomic_store_u32_release(&slot->done_flag, 1u);
            return;
        }

        // Previous gather on this device has 100% completed because compute_stream waited on
        // done_event before advancing to this layer: safe to release deferred exclusive L2 slots!
        flush_pending_releases_for_dev(ds);

        // Commit any in-flight L-1 -> L cross-layer NVMe->L2 prefetch BEFORE checking L2,
        // only blocking when a real demand miss matches a pending prefetched expert!
        bool need_wait_cross_pf = false;
        if (cross_pf.pending_active && cross_pf.pending_entry == entry && cross_pf.pending_cnt > 0) {
            for (int32_t m = 0; m < n_m && !need_wait_cross_pf; ++m) {
                const int32_t em = slot->miss_expert[m];
                for (int32_t p = 0; p < cross_pf.pending_cnt; ++p) {
                    if (cross_pf.pending_exps[p] == em) {
                        need_wait_cross_pf = true;
                        break;
                    }
                }
            }
        }
#ifdef __linux__
        cross_pf.try_finish(dio_ring.get(), /*wait=*/need_wait_cross_pf);
#else
        cross_pf.try_finish(nullptr, /*wait=*/need_wait_cross_pf);
#endif

        int32_t miss_snap[cross_layer_l2_predictor::k_max_prev] = {};
        const int32_t miss_snap_cnt = std::min<int32_t>(n_m, cross_layer_l2_predictor::k_max_prev);
        for (int32_t m = 0; m < miss_snap_cnt; ++m) {
            miss_snap[m] = slot->miss_expert[m];
        }

        gpu_expert_layer_state & st = (*layers_vec)[(size_t) entry];
        const bool has_peer = (st.n_peers > 0u && !st.h_peer_expert_to_slot.empty());
        const bool has_l2   = st.l2.active() && st.l2.mu != nullptr && st.l2.pool != nullptr && st.l2.pool->dev_slab_ptr != 0ULL;
        const bool excl_l2  = has_l2 && exclusive_l2;

        uint8_t protect_e[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
        for (int32_t m = 0; m < n_m; ++m) {
            const int32_t em = slot->miss_expert[m];
            if (em >= 0 && em < (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS) {
                protect_e[em] = 1u;
            }
        }

        uint32_t g_cnt = 0u;
        struct l3_item {
            int32_t e;
            int32_t sl;
        };
        l3_item l3_items[GGML_GPU_EXPERT_MAX_TOPK];
        int32_t l3_cnt = 0;

        for (int32_t m = 0; m < n_m; ++m) {
            const int32_t e  = slot->miss_expert[m];
            const int32_t sl = slot->miss_slot[m];
            if (e < 0 || e >= (int32_t) st.desc.n_expert || sl < 0 || sl >= (int32_t) st.desc.n_slots) {
                continue;
            }
            int32_t pidx = -1, peer_s = -1;
            if (has_peer && gpu_expert_layer_state::decode_peer_packed(
                    st.h_peer_expert_to_slot[(size_t) e], st.peers, st.n_peers, pidx, peer_s)) {
                const auto & pe = st.peers[pidx];
                slot->gather_slot[g_cnt] = sl;
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    const uint8_t * psrc = reinterpret_cast<const uint8_t *>(pe.vram_data[c]) + (size_t) peer_s * sb;
                    slot->gather_src_devptr[g_cnt][c] = (uint64_t) reinterpret_cast<uintptr_t>(psrc);
                }
                g_cnt++;
                if (p_p2p_hits)  p_p2p_hits->fetch_add(1u, std::memory_order_relaxed);
                if (p_p2p_bytes) p_p2p_bytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                continue;
            }
            if (has_l2) {
                int32_t  l2_s = -1;
                uint64_t devptrs[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
                bool hit = false;
                {
                    std::lock_guard<std::mutex> lk(*st.l2.mu);
                    hit = st.l2.try_hit_uva_devptr_locked(e, st.desc, l2_s, devptrs);
                    if (hit && l2_s >= 0 && (uint32_t) l2_s < st.l2.pool->slot_cpu_pin.size()) {
                        st.l2.pool->slot_cpu_pin[(size_t) l2_s]++;
                    }
                }
                if (hit) {
                    slot->gather_slot[g_cnt] = sl;
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        slot->gather_src_devptr[g_cnt][c] = devptrs[c];
                    }
                    g_cnt++;
                    if (l2_s >= 0) {
                        std::lock_guard<std::mutex> plk(pending_mu);
                        ds.pending_l2_releases.push_back({ st.l2.pool, l2_s, e, excl_l2 });
                    }
                    if (p_l2_hits)      p_l2_hits->fetch_add(1u, std::memory_order_relaxed);
                    if (p_l2_hit_bytes) p_l2_hit_bytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                    continue;
                }
                if (p_l2_misses) p_l2_misses->fetch_add(1u, std::memory_order_relaxed);
            }
            l3_items[l3_cnt++] = { e, sl };
        }

        // Overlap-ready exclusive L1->L2 victim absorber (copies from GPU-populated h_evict_staging -> L2 slab).
        const int32_t ev_cnt = std::min<int32_t>(slot->evict_count, ds.evict_cap);
        const uint32_t cur_req_seq = ds.last_seq;
        int32_t evict_expert_snap[k_mailbox_max_evict];
        for (int32_t v = 0; v < ev_cnt; ++v) {
            evict_expert_snap[v] = slot->evict_expert[v];
        }
        auto absorb_victims = [&]() {
            if (!excl_l2 || ev_cnt <= 0 || ds.h_evict_staging == nullptr) {
                ese_atomic_store_u32_release(&slot->evict_consumed_seq, cur_req_seq);
                return;
            }
            // Wait for GPU's overlapped evict_to_staging kernel (launched right after doorbell!)
            // to finish writing victims into h_evict_staging (~40-50 us, already overlapped with NVMe I/O!).
            while (ese_atomic_load_u32_acquire(&slot->evict_done_seq) != cur_req_seq) {
                if (stop.load(std::memory_order_acquire)) {
                    ese_atomic_store_u32_release(&slot->evict_consumed_seq, cur_req_seq);
                    return;
                }
                ese_cpu_pause();
            }
            size_t comp_off[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
            size_t cur_off = 0;
            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                cur_off = (cur_off + 63u) & ~(size_t) 63u;
                comp_off[c] = cur_off;
                cur_off += st.desc.slice_bytes[c];
            }
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            for (int32_t v = 0; v < ev_cnt; ++v) {
                const int32_t ev = evict_expert_snap[v];
                if (ev < 0 || ev >= (int32_t) st.desc.n_expert) continue;
                if (has_peer && st.h_peer_expert_to_slot[(size_t) ev] >= 0) continue;
                const uint8_t * vbase = ds.h_evict_staging + (size_t) v * ds.evict_stride;
                const uint8_t * ptrs[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    ptrs[c] = vbase + comp_off[c];
                }
                if (st.l2.insert_locked(ev, ptrs, st.desc.slice_bytes, st.desc.n_components,
                                        /*allow_sync=*/false, ds.device, protect_e, /*prefill_mode=*/false)) {
                    if (p_l2_victims) p_l2_victims->fetch_add(1u, std::memory_order_relaxed);
                    if (p_l2_vbytes)  p_l2_vbytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            ese_atomic_store_u32_release(&slot->evict_consumed_seq, cur_req_seq);
        };

        const bool req_mp = (slot->want_matrix_pipe != 0u && st.desc.n_components >= 2u);
        auto update_l2_full_hint = [&]() {
            if (has_l2) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                slot->l2_full = (st.l2.pool->used_slots >= st.l2.pool->n_slots && st.l2.pool->hot_count > 0u) ? 1u : 0u;
            } else {
                slot->l2_full = 0u;
            }
        };

        if (l3_cnt == 0) {
            // L2/P2P-hit fast path: release GPU gather immediately, then absorb victims into L2 in parallel!
            slot->gather_count = g_cnt;
            slot->has_more     = 0u;
            slot->ug_ready_all = req_mp ? 0u : 1u;
            std::atomic_thread_fence(std::memory_order_release);
            ese_atomic_store_u32_release(&slot->ug_done_flag, 1u);
            ese_atomic_store_u32_release(&slot->done_flag, 1u);
            absorb_victims();
            update_l2_full_hint();
            if (miss_snap_cnt > 0) {
#ifdef __linux__
                cross_pf.maybe_launch(dio_ring.get(), entry, miss_snap, miss_snap_cnt, ds.device);
#else
                cross_pf.maybe_launch(nullptr, entry, miss_snap, miss_snap_cnt, ds.device);
#endif
            }
            return;
        }

        // Pack L3 misses into fixed-buffer registered h_l3_staging; multi-chunk overflow uses
        // lock-free GPU<->CPU chunk_ack handshake with ZERO CUDA API calls on this worker thread!
        bool victims_absorbed = false;
        int32_t m_idx = 0;
        bool first_batch = true;
        while (m_idx < l3_cnt) {
            if (!first_batch) {
                g_cnt = 0u;
            }
            dio_reqs.clear();
            dio_reqs_down.clear();
            size_t buf_off = 0;
            int32_t batch_end = m_idx;
            bool can_dio = direct_io_on;
#ifdef __linux__
            if (can_dio && dio_ring == nullptr) can_dio = false;
#else
            can_dio = false;
#endif
            const bool split_dio_mp = req_mp && first_batch && can_dio && st.store_file_idx < 0 && st.desc.n_components >= 2u;
            struct staged_exp {
                int32_t e;
                int32_t sl;
                const uint8_t * hptrs[GGML_GPU_EXPERT_MAX_COMPONENTS];
                uint64_t        dptrs[GGML_GPU_EXPERT_MAX_COMPONENTS];
            };
            staged_exp staged[GGML_GPU_EXPERT_MAX_TOPK];
            int32_t s_cnt = 0;

            for (; batch_end < l3_cnt; ++batch_end) {
                const int32_t e  = l3_items[batch_end].e;
                const int32_t sl = l3_items[batch_end].sl;
                if (can_dio && st.store_file_idx >= 0 && st.store_expert_stride > 0) {
                    const size_t alen = st.store_expert_stride;
                    if (buf_off + alen > ds.l3_staging_bytes) {
                        if (s_cnt == 0) break;
                        break;
                    }
                    staged_exp & se = staged[s_cnt++];
                    se.e  = e;
                    se.sl = sl;
                    const uint64_t aoff = st.store_layer_off + (uint64_t) e * (uint64_t) alen;
                    append_split_dio_reqs(dio_reqs, st.store_file_idx, aoff, alen, alen,
                                          ds.h_l3_staging + buf_off, ds.l3_buf_index);
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        se.hptrs[c] = ds.h_l3_staging + buf_off + st.store_comp_off[c];
                        se.dptrs[c] = ds.dev_l3_staging + (uint64_t) (buf_off + st.store_comp_off[c]);
                    }
                    buf_off += alen;
                    continue;
                }
                size_t probe_off = buf_off;
                bool fits = true;
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    if (can_dio && st.direct_file_idx[c] >= 0) {
                        const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                        const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                        const size_t   lead = (size_t) (foff - aoff);
                        const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                        if (probe_off + alen > ds.l3_staging_bytes) { fits = false; break; }
                        probe_off += alen;
                    } else {
                        can_dio = false;
                        probe_off = (probe_off + 63u) & ~(size_t) 63u;
                        if (probe_off + sb > ds.l3_staging_bytes) { fits = false; break; }
                        probe_off += sb;
                    }
                }
                if (!fits) {
                    if (s_cnt == 0) {
                        // Single expert larger than staging buffer (unreachable in practice)
                        break;
                    }
                    break;
                }
                staged_exp & se = staged[s_cnt++];
                se.e  = e;
                se.sl = sl;
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    if (can_dio && st.direct_file_idx[c] >= 0) {
                        const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                        const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                        const size_t   lead = (size_t) (foff - aoff);
                        const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                        auto & req_vec = (split_dio_mp && c + 1u == st.desc.n_components) ? dio_reqs_down : dio_reqs;
                        append_split_dio_reqs(req_vec, st.direct_file_idx[c], aoff, alen, lead + sb,
                                              ds.h_l3_staging + buf_off, ds.l3_buf_index);
                        se.hptrs[c] = ds.h_l3_staging + buf_off + lead;
                        se.dptrs[c] = ds.dev_l3_staging + (uint64_t) (buf_off + lead);
                        buf_off += alen;
                    } else {
                        buf_off = (buf_off + 63u) & ~(size_t) 63u;
                        se.hptrs[c] = ds.h_l3_staging + buf_off;
                        se.dptrs[c] = ds.dev_l3_staging + (uint64_t) buf_off;
                        buf_off += sb;
                    }
                }
            }
            if (s_cnt == 0) {
                if (!victims_absorbed) {
                    absorb_victims();
                    victims_absorbed = true;
                }
                slot->gather_count = first_batch ? g_cnt : 0u;
                slot->has_more     = 0u;
                slot->ug_ready_all = 1u;
                std::atomic_thread_fence(std::memory_order_release);
                ese_atomic_store_u32_release(&slot->ug_done_flag, 1u);
                ese_atomic_store_u32_release(&slot->done_flag, 1u);
                break;
            }

            const bool has_more_batches = (batch_end < l3_cnt);
            const bool do_two_stage_mp  = split_dio_mp && can_dio && !has_more_batches &&
                                          !dio_reqs.empty() && !dio_reqs_down.empty();
            if (do_two_stage_mp) {
#ifdef __linux__
                auto ov_fn = [&]() {
                    if (!victims_absorbed) {
                        absorb_victims();
                        victims_absorbed = true;
                    }
                };
                bool ug_ok = dio_ring->read_batch_with_overlap(dio_reqs.data(), dio_reqs.size(), ov_fn);
                if (!ug_ok) {
                    for (int32_t j = 0; j < s_cnt; ++j) {
                        for (uint32_t c = 0; c + 1u < st.desc.n_components; ++c) {
                            const size_t sb = st.desc.slice_bytes[c];
                            const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) staged[j].e * sb;
                            std::memcpy(const_cast<uint8_t *>(staged[j].hptrs[c]), hsrc, sb);
                        }
                    }
                }
                if (!victims_absorbed) {
                    absorb_victims();
                    victims_absorbed = true;
                }
                for (int32_t j = 0; j < s_cnt; ++j) {
                    slot->gather_slot[g_cnt] = staged[j].sl;
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        slot->gather_src_devptr[g_cnt][c] = staged[j].dptrs[c];
                    }
                    g_cnt++;
                }
                const uint32_t this_chunk = ++ds.chunk_seq;
                slot->gather_count = g_cnt;
                slot->has_more     = 0u;
                slot->ug_ready_all = 0u;
                slot->chunk_seq    = this_chunk;
                std::atomic_thread_fence(std::memory_order_release);
                // Stage 0 ready: GPU gathers up+gate & immediately runs Pass-2 up+gate while down reads from NVMe!
                ese_atomic_store_u32_release(&slot->ug_done_flag, 1u);

                const bool down_ok = dio_ring->read_batch(dio_reqs_down.data(), dio_reqs_down.size());
                if (!down_ok) {
                    const uint32_t dc = st.desc.n_components - 1u;
                    const size_t sb = st.desc.slice_bytes[dc];
                    for (int32_t j = 0; j < s_cnt; ++j) {
                        const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[dc]) + (size_t) staged[j].e * sb;
                        std::memcpy(const_cast<uint8_t *>(staged[j].hptrs[dc]), hsrc, sb);
                    }
                }
                if (ug_ok && down_ok) {
                    uint64_t bsum = (uint64_t) s_cnt * st.expert_total_bytes;
                    if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) (dio_reqs.size() + dio_reqs_down.size()), std::memory_order_relaxed);
                    if (p_dio_bytes) p_dio_bytes->fetch_add(bsum, std::memory_order_relaxed);
                }
                if (has_l2 && !excl_l2) {
                    std::lock_guard<std::mutex> lk(*st.l2.mu);
                    for (int32_t j = 0; j < s_cnt; ++j) {
                        (void) st.l2.insert_locked(staged[j].e, staged[j].hptrs, st.desc.slice_bytes,
                                                   st.desc.n_components, /*allow_sync=*/false, ds.device, protect_e, false);
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
                ese_atomic_store_u32_release(&slot->done_flag, 1u);
                m_idx = batch_end;
                first_batch = false;
                break;
#endif
            }

            // Recombine any split dio_reqs_down if multi-chunk overflow occurred
            if (!dio_reqs_down.empty()) {
                dio_reqs.insert(dio_reqs.end(), dio_reqs_down.begin(), dio_reqs_down.end());
            }

            bool dio_ok = false;
#ifdef __linux__
            if (can_dio && dio_ring != nullptr && !dio_reqs.empty()) {
                auto ov_fn = [&]() {
                    if (!victims_absorbed) {
                        absorb_victims();
                        victims_absorbed = true;
                    }
                };
                if (dio_ring->read_batch_with_overlap(dio_reqs.data(), dio_reqs.size(), ov_fn)) {
                    uint64_t bsum = (uint64_t) s_cnt * st.expert_total_bytes;
                    if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) dio_reqs.size(), std::memory_order_relaxed);
                    if (p_dio_bytes) p_dio_bytes->fetch_add(bsum, std::memory_order_relaxed);
                    dio_ok = true;
                }
            }
#endif
            if (!dio_ok) {
                for (int32_t j = 0; j < s_cnt; ++j) {
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        const size_t sb = st.desc.slice_bytes[c];
                        const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) staged[j].e * sb;
                        std::memcpy(const_cast<uint8_t *>(staged[j].hptrs[c]), hsrc, sb);
                    }
                }
                if (!victims_absorbed) {
                    absorb_victims();
                    victims_absorbed = true;
                }
            }

            // Inclusive L2 fallback (only when ESE_EXPERT_L2_EXCLUSIVE=0)
            if (has_l2 && !excl_l2) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                for (int32_t j = 0; j < s_cnt; ++j) {
                    (void) st.l2.insert_locked(staged[j].e, staged[j].hptrs, st.desc.slice_bytes,
                                               st.desc.n_components, /*allow_sync=*/false, ds.device, protect_e, false);
                }
            }

            if (!victims_absorbed) {
                absorb_victims();
                victims_absorbed = true;
            }
            for (int32_t j = 0; j < s_cnt; ++j) {
                slot->gather_slot[g_cnt] = staged[j].sl;
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    slot->gather_src_devptr[g_cnt][c] = staged[j].dptrs[c];
                }
                g_cnt++;
            }
            const uint32_t this_chunk = ++ds.chunk_seq;
            slot->gather_count = g_cnt;
            slot->has_more     = has_more_batches ? 1u : 0u;
            slot->ug_ready_all = (has_more_batches || !req_mp) ? 1u : 0u;
            slot->chunk_seq    = this_chunk;
            std::atomic_thread_fence(std::memory_order_release);
            ese_atomic_store_u32_release(&slot->ug_done_flag, 1u);
            ese_atomic_store_u32_release(&slot->done_flag, 1u);

            if (has_more_batches) {
                // Wait for GPU gather kernel to finish reading this staging chunk before refilling!
                while (ese_atomic_load_u32_acquire(&slot->chunk_ack) != this_chunk) {
                    if (stop.load(std::memory_order_acquire)) return;
                    ese_cpu_pause();
                }
            }
            m_idx = batch_end;
            first_batch = false;
        }
        update_l2_full_hint();
        // Launch non-blocking L -> L+1 NVMe->L2 prefetch strictly AFTER releasing the GPU!
        if (miss_snap_cnt > 0) {
#ifdef __linux__
            cross_pf.maybe_launch(dio_ring.get(), entry, miss_snap, miss_snap_cnt, ds.device);
#else
            cross_pf.maybe_launch(nullptr, entry, miss_snap, miss_snap_cnt, ds.device);
#endif
        }
    }

    void run_loop() {
#ifdef __linux__
        (void) ::prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        // Create SINGLE_ISSUER | DEFER_TASKRUN io_uring ON this worker thread so every
        // IORING_OP_READ_FIXED submission runs on the exact owning issuer thread!
        if (direct_io_on && !worker_dio_fds.empty()) {
            auto r = std::make_unique<direct_io_uring_ctx>();
            if (r->init(worker_dio_fds, 128u, /*single_issuer=*/true)) {
                (void) r->register_buffers(worker_reg_iovs);
                dio_ring = std::move(r);
            } else {
                direct_io_on = false;
            }
        }
#endif
        worker_ready.store(true, std::memory_order_release);
        int idle_spins = 0;
        while (!stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            for (int dev : active_devs) {
                dev_state & ds = devs[dev];
                const uint32_t cur_seq = ese_atomic_load_u32_acquire(&ds.h_slot->req_seq);
                if (cur_seq != ds.last_seq) {
                    ds.last_seq = cur_seq;
                    service_request(ds);
                    did_work = true;
                }
            }
            if (did_work) {
                idle_spins = 0;
            } else {
                if (cross_pf.pending_active) {
#ifdef __linux__
                    cross_pf.try_finish(dio_ring.get(), /*wait=*/false);
#else
                    cross_pf.try_finish(nullptr, /*wait=*/false);
#endif
                }
                idle_spins++;
                if (idle_spins < 4000) {
                    // ~200 us hot spin during active token generation for <2 us doorbell latency
                    ese_cpu_pause();
                } else if (idle_spins < 6000) {
#ifdef __linux__
                    ::sched_yield();
#else
                    std::this_thread::yield();
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
        // Drain any in-flight async io_uring prefetch on the owning SINGLE_ISSUER thread before exit.
#ifdef __linux__
        cross_pf.try_finish(dio_ring.get(), /*wait=*/true);
#else
        cross_pf.try_finish(nullptr, /*wait=*/true);
#endif
    }

    ~bounce_mailbox_worker() {
        stop.store(true, std::memory_order_release);
        if (worker.joinable()) {
            worker.join();
        }
#ifdef __linux__
        dio_ring.reset();
#endif
        cross_pf.cleanup();
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
            dev_state & ds = devs[dev];
            if (ds.device < 0) continue;
            ggml_cuda_set_device(ds.device);
            if (ds.d_gather_barrier != nullptr) {
                (void) cudaFree(ds.d_gather_barrier);
                ds.d_gather_barrier = nullptr;
            }
            if (ds.d_req_seq != nullptr) {
                (void) cudaFree(ds.d_req_seq);
                ds.d_req_seq = nullptr;
            }
            if (ds.h_evict_staging != nullptr) {
                (void) cudaFreeHost(ds.h_evict_staging);
                ds.h_evict_staging = nullptr;
            }
            if (ds.h_l3_staging != nullptr) {
                (void) cudaFreeHost(ds.h_l3_staging);
                ds.h_l3_staging = nullptr;
            }
            if (ds.h_slot != nullptr) {
                (void) cudaFreeHost(ds.h_slot);
                ds.h_slot = nullptr;
            }
        }
    }
};

// ============================================================================
// ESE v3.0 Redesign #2: Zero-Repack Hybrid GPU + CPU Miss-Compute Crossover
// ============================================================================
// On slow-PCIe GPUs (e.g. RTX 3060 Ti 2.84 GB/s, RTX 2080 SUPER 0.75 GB/s),
// cold batch=1 expert misses execute directly on a persistent AVX2+FMA+F16C
// CPU thread pool against stock unrepacked GGUF weights (0 extra host RAM,
// 0 PCIe weight transfer, 0 L1 VRAM eviction!) concurrently with GPU L1-hit
// experts & Shared FFN — 100% inside unbroken CUDA Graphs via cuStreamWaitValue32_v2!
// ============================================================================

static constexpr int32_t k_hybrid_max_batch  = 8;
static constexpr int32_t k_hybrid_max_k      = 32;
static constexpr int32_t k_hybrid_max_routes = 64;
static constexpr int32_t k_hybrid_max_embd   = 16384;

struct alignas(64) hybrid_cpu_slot {
    volatile uint32_t req_seq;
    int32_t           layer_entry;
    int32_t           n_tokens;
    int32_t           n_cpu_unique;
    int32_t           n_cpu_routes;
    uint32_t          active_tok_mask;
    int32_t           cpu_expert[k_hybrid_max_routes];
    uint8_t           cpu_tok_mask[k_hybrid_max_routes];
    uint8_t           route_tok[k_hybrid_max_routes];
    uint8_t           route_k_pos[k_hybrid_max_routes];
    uint8_t           route_unique_idx[k_hybrid_max_routes];
    int32_t           n_embd;
    int32_t           n_ff;
    int32_t           unary_op;
    float             swiglu_limit;
    uint32_t          up_type;
    uint32_t          gate_type;
    uint32_t          down_type;
    uint32_t          is_fused_up_gate;

    alignas(64) float x_in[k_hybrid_max_batch * k_hybrid_max_embd];

    alignas(64) volatile uint32_t done_flag; // 0 = computing on CPU, 1 = ready to scatter
    alignas(64) float y_out[k_hybrid_max_routes * k_hybrid_max_embd];
};

__global__ void gpu_expert_hybrid_resolve_and_ring_kernel(
        const int32_t   * __restrict__ d_ids,
        const float     * __restrict__ d_x_in,
        int32_t         * __restrict__ d_remap_ids,
        int32_t         * __restrict__ d_remap_misses,
        int32_t         * __restrict__ d_expert_to_slot,
        int32_t         * __restrict__ d_slot_to_expert,
        uint32_t        * __restrict__ d_slot_last_used,
        uint32_t        * __restrict__ d_slot_hits,
        uint8_t         * __restrict__ d_expert_freq,
        uint8_t         * __restrict__ d_slot_prefetched,
        int32_t         * __restrict__ d_miss_expert,
        int32_t         * __restrict__ d_miss_slot,
        int32_t         * __restrict__ d_miss_evicted,
        int32_t         * __restrict__ d_n_misses,
        uint32_t        * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        uint32_t        * __restrict__ d_hybrid_req_seq,
        hybrid_cpu_slot * __restrict__ hslot,
        int32_t                        layer_entry,
        int32_t                        n_expert,
        int32_t                        n_slots,
        int32_t                        n_expert_used,
        int32_t                        n_tokens,
        int32_t                        ids_row_stride,
        int64_t                        x_in_tok_stride_floats,
        uint32_t                       policy,
        int32_t                        probation_slots,
        uint32_t                       min_hot_hits,
        uint64_t                       expert_total_bytes,
        int32_t                        use_lfu,
        uint32_t                       promote_freq_thresh,
        int32_t                        n_embd,
        int32_t                        n_ff,
        int32_t                        unary_op,
        float                          swiglu_limit,
        uint32_t                       up_type,
        uint32_t                       gate_type,
        uint32_t                       down_type,
        uint32_t                       is_fused_up_gate,
        int32_t                        is_spec_verify = 0,
        const int32_t * __restrict__   d_vram_draft_only = nullptr) {
    __shared__ int32_t  s_ids[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_dup_of[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int16_t  s_cpu_uid[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_gpu_miss_pos[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ uint8_t  s_is_gpu_miss[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_n_gpu_misses;
    __shared__ int32_t  s_n_cpu_unique;
    __shared__ int32_t  s_n_cpu_routes;
    __shared__ uint32_t s_active_tok_mask;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_evictions;
    __shared__ int32_t  s_hot_count;

    const int32_t lane    = (int32_t) threadIdx.x;
    const int32_t total_k = n_tokens * n_expert_used;

    if (d_vram_draft_only != nullptr) {
        int32_t vd = 0;
        if (lane == 0) {
            vd = __ldcg(d_vram_draft_only);
        }
        vd = __shfl_sync(0xffffffffu, vd, 0);
        if (vd != 0) {
            for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
                const int32_t tok = j / n_expert_used;
                const int32_t k   = j - tok * n_expert_used;
                const int32_t e   = d_ids[tok * ids_row_stride + k];
                const int32_t sl  = (e >= 0 && e < n_expert) ? d_expert_to_slot[e] : -1;
                d_remap_ids[j] = sl;
                if (d_remap_misses != nullptr) {
                    d_remap_misses[j] = -2;
                }
            }
            if (lane == 0) {
                *d_n_misses = 0;
                hslot->n_cpu_routes = 0;
                hslot->done_flag = 1u;
                __threadfence_system();
            }
            return;
        }
    }

    if (lane == 0) {
        const uint32_t step = (*d_step_counter) + 1u;
        *d_step_counter   = step;
        s_step            = step;
        s_hits            = 0u;
        s_evictions       = 0u;
        s_n_gpu_misses    = 0;
        s_n_cpu_unique    = 0;
        s_n_cpu_routes    = 0;
        s_active_tok_mask = 0u;
    }
    __syncwarp();
    const uint32_t step = s_step;

    if ((step & 63u) == 0u) {
        if (use_lfu) {
            for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
                const uint32_t f = (uint32_t) d_expert_freq[e];
                if (f > 1u) d_expert_freq[e] = (uint8_t) ((f * 3u) >> 2);
            }
        }
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots) {
            const uint32_t stale_window = (uint32_t) (n_slots * 2);
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                if (d_slot_hits[s] > 0u && (step - d_slot_last_used[s]) > stale_window) {
                    d_slot_hits[s] >>= 1;
                }
            }
        }
        __syncwarp();
    }

    // Load all routed IDs for tokens 0..n_tokens-1 into shared memory in parallel.
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t t  = j / n_expert_used;
        const int32_t kp = j - t * n_expert_used;
        s_ids[j]         = d_ids[t * ids_row_stride + kp];
        s_dup_of[j]      = -1;
        s_cpu_uid[j]     = -1;
        s_is_gpu_miss[j] = 0u;
    }
    __syncwarp();

    // Step 1: Resolve all n_tokens * k_used routes; deduplicate unique experts across the
    // verify batch and split cold misses -> batched CPU AVX2 vs hot misses -> L1 VRAM.
    if (lane == 0) {
        int32_t  gpu_m       = 0;
        int32_t  cpu_u       = 0;
        int32_t  cpu_r       = 0;
        uint32_t hits        = 0u;
        uint32_t active_mask = 0u;
        for (int32_t j = 0; j < total_k; ++j) {
            const int32_t e = s_ids[j];
            if (e < 0) {
                s_slot[j] = e;
                continue;
            }
            if (e >= n_expert) {
                s_slot[j] = -1;
                continue;
            }
            int32_t dup = -1;
            for (int32_t p = 0; p < j; ++p) {
                if (s_ids[p] == e) { dup = p; break; }
            }
            if (dup >= 0) {
                s_dup_of[j] = dup;
                s_slot[j]   = -1;
                if (s_cpu_uid[dup] >= 0) {
                    const int32_t u  = (int32_t) s_cpu_uid[dup];
                    const int32_t t  = j / n_expert_used;
                    const int32_t kp = j - t * n_expert_used;
                    hslot->cpu_tok_mask[u]       |= (uint8_t) (1u << t);
                    hslot->route_tok[cpu_r]       = (uint8_t) t;
                    hslot->route_k_pos[cpu_r]     = (uint8_t) kp;
                    hslot->route_unique_idx[cpu_r]= (uint8_t) u;
                    active_mask                  |= (1u << t);
                    cpu_r++;
                }
                continue;
            }
            uint32_t f = (uint32_t) d_expert_freq[e];
            if (f < 255u) {
                f += 1u;
                d_expert_freq[e] = (uint8_t) f;
            }
            const int32_t sl = d_expert_to_slot[e];
            if (sl >= 0) {
                d_slot_last_used[sl]  = step;
                d_slot_prefetched[sl] = 0u;
                d_slot_hits[sl]      += 1u;
                s_slot[j]             = sl;
                hits++;
            } else {
                // Count total occurrences of expert `e` across the entire verify batch so all
                // tokens routed to `e` execute together on CPU (1 weight read -> multi-token GEMM)
                // or promote together to GPU L1 with zero partial assignment.
                // Also detect draft-only misses (n_tokens > 1 and expert only routed by tokens t >= 1):
                // route draft-only misses to CPU without inflating freq so rejected draft tokens
                // never evict hot target L1 experts!
                const int32_t t0_j = j / n_expert_used;
                bool touched_tok0 = (t0_j == 0);
                int32_t occ = 1;
                for (int32_t q = j + 1; q < total_k; ++q) {
                    if (s_ids[q] == e) {
                        occ++;
                        if ((q / n_expert_used) == 0) touched_tok0 = true;
                    }
                }
                const bool draft_only_miss = (is_spec_verify != 0 && n_tokens > 1 && !touched_tok0);
                if (draft_only_miss && f > 1u) {
                    // Undo the speculative freq increment above so rejected drafts don't pollute LFU
                    f -= 1u;
                    d_expert_freq[e] = (uint8_t) f;
                }
                if ((draft_only_miss || f < promote_freq_thresh) &&
                    cpu_u < k_hybrid_max_routes && (cpu_r + occ) <= k_hybrid_max_routes) {
                    const int32_t t  = j / n_expert_used;
                    const int32_t kp = j - t * n_expert_used;
                    s_slot[j]                      = -1;
                    s_cpu_uid[j]                   = (int16_t) cpu_u;
                    hslot->cpu_expert[cpu_u]       = e;
                    hslot->cpu_tok_mask[cpu_u]     = (uint8_t) (1u << t);
                    hslot->route_tok[cpu_r]        = (uint8_t) t;
                    hslot->route_k_pos[cpu_r]      = (uint8_t) kp;
                    hslot->route_unique_idx[cpu_r] = (uint8_t) cpu_u;
                    active_mask                   |= (1u << t);
                    cpu_u++;
                    cpu_r++;
                } else {
                    // Warm/hot recurring miss (or CPU route cap reached): promote to L1 VRAM!
                    s_slot[j] = -1;
                    s_gpu_miss_pos[gpu_m++] = j;
                }
            }
        }
        s_hits            = hits;
        s_n_gpu_misses    = gpu_m;
        s_n_cpu_unique    = cpu_u;
        s_n_cpu_routes    = cpu_r;
        s_active_tok_mask = active_mask;
    }
    __syncwarp();

    // Step 2: Copy ONLY active tokens' tiny [n_embd] F32 inputs into mapped pinned x_in & ring
    // CPU worker FIRST so batched AVX2 compute overlaps with L1 eviction + Shared FFN + GPU hits!
    const int32_t  n_cpu_routes = s_n_cpu_routes;
    const uint32_t active_mask  = s_active_tok_mask;
    if (n_cpu_routes > 0) {
        const int32_t n4 = n_embd >> 2;
        for (int32_t t = 0; t < n_tokens; ++t) {
            if ((active_mask & (1u << t)) == 0u) continue;
            const float  * src_t = d_x_in + (size_t) t * (size_t) x_in_tok_stride_floats;
            float        * dst_t = hslot->x_in + (size_t) t * (size_t) n_embd;
            const float4 * x4    = reinterpret_cast<const float4 *>(src_t);
            float4       * o4    = reinterpret_cast<float4 *>(dst_t);
            for (int32_t idx = lane; idx < n4; idx += WARP_SIZE) {
                o4[idx] = x4[idx];
            }
            for (int32_t idx = (n4 << 2) + lane; idx < n_embd; idx += WARP_SIZE) {
                dst_t[idx] = src_t[idx];
            }
        }
        __syncwarp();
        if (lane == 0) {
            hslot->layer_entry      = layer_entry;
            hslot->n_tokens         = n_tokens;
            hslot->n_cpu_unique     = s_n_cpu_unique;
            hslot->n_cpu_routes     = n_cpu_routes;
            hslot->active_tok_mask  = active_mask;
            hslot->n_embd           = n_embd;
            hslot->n_ff             = n_ff;
            hslot->unary_op         = unary_op;
            hslot->swiglu_limit     = swiglu_limit;
            hslot->up_type          = up_type;
            hslot->gate_type        = gate_type;
            hslot->down_type        = down_type;
            hslot->is_fused_up_gate = is_fused_up_gate;
            hslot->done_flag        = 0u;
            __threadfence_system();
            const uint32_t next_seq = (*d_hybrid_req_seq) + 1u;
            *d_hybrid_req_seq = next_seq;
            hslot->req_seq    = next_seq;
            __threadfence_system();
        }
    } else if (lane == 0) {
        hslot->n_tokens        = n_tokens;
        hslot->n_cpu_unique    = 0;
        hslot->n_cpu_routes    = 0;
        hslot->active_tok_mask = 0u;
        __threadfence_system();
        hslot->done_flag       = 1u;
        __threadfence_system();
    }
    __syncwarp();

    // Step 3: Allocate L1 victim slots ONLY for hot promoted misses (s_n_gpu_misses).
    const int32_t n_gm = s_n_gpu_misses;
    const bool use_slru = (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots);
    const int32_t max_hot = use_slru ? (n_slots - probation_slots) : n_slots;
    int32_t actual_gm = 0;
    if (n_gm > 0) {
        if (use_slru) {
            int32_t local_hot = 0;
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                if (d_slot_to_expert[s] >= 0 && d_slot_hits[s] >= min_hot_hits) local_hot++;
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_hot += __shfl_down_sync(0xffffffffu, local_hot, offset);
            }
            if (lane == 0) s_hot_count = local_hot;
            __syncwarp();
        }
        for (int32_t m = 0; m < n_gm; ++m) {
            const bool evict_hot_first = use_slru && (s_hot_count > max_hot);
            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                const uint32_t lu = d_slot_last_used[s];
                if (lu == step) continue;
                const int32_t cur_e = d_slot_to_expert[s];
                uint64_t key;
                if (cur_e < 0) {
                    key = (0ULL << 48) | (uint64_t) (uint32_t) s;
                } else if (!use_slru) {
                    key = (1ULL << 48) | (uint64_t) lu;
                } else {
                    const bool is_hot = (d_slot_hits[s] >= min_hot_hits);
                    const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                    const uint64_t f_bucket = use_lfu ? (uint64_t) d_expert_freq[cur_e] : 0ULL;
                    key = (tier << 48) | (f_bucket << 32) | (uint64_t) lu;
                }
                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }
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
                const int32_t j = s_gpu_miss_pos[m];
                if (best_slot < 0) {
                    // All n_slots already locked; never alias/corrupt slot 0!
                    s_slot[j]        = -1;
                    s_is_gpu_miss[j] = 0u;
                } else {
                    const int32_t f_slot = best_slot;
                    const int32_t e      = s_ids[j];
                    const int32_t old_e  = d_slot_to_expert[f_slot];
                    if (old_e >= 0) {
                        if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) s_hot_count--;
                        d_expert_to_slot[old_e] = -1;
                        s_evictions++;
                    }
                    d_slot_to_expert[f_slot]     = e;
                    d_expert_to_slot[e]          = f_slot;
                    d_slot_last_used[f_slot]     = step;
                    d_slot_hits[f_slot]          = 0u;
                    d_slot_prefetched[f_slot]    = 0u;
                    s_slot[j]                    = f_slot;
                    s_is_gpu_miss[j]             = 1u;
                    d_miss_expert[actual_gm]     = e;
                    d_miss_slot[actual_gm]       = f_slot;
                    if (d_miss_evicted != nullptr) d_miss_evicted[actual_gm] = old_e;
                    actual_gm++;
                }
            }
            __syncwarp();
        }
    }

    // Step 4: Write d_remap_ids (-1 for CPU-computed cold misses and Pass-2 hot misses!).
    // When d_remap_misses != nullptr (3-Way Hybrid + 2-Pass Overlap):
    //   - L1 hits:       d_remap_ids = slot, d_remap_misses = -2 (preserve Pass 1)
    //   - Cold CPU miss: d_remap_ids = -1,   d_remap_misses = -2 (CPU scatter writes after Pass 2)
    //   - Hot GPU miss:  d_remap_ids = -1,   d_remap_misses = slot (compute in Pass 2 after DMA!)
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t dup  = s_dup_of[j];
        const int32_t root = (dup >= 0) ? dup : j;
        const int32_t sl   = s_slot[root];
        if (d_remap_misses != nullptr) {
            if (s_is_gpu_miss[root] != 0u) {
                d_remap_ids[j]    = -1;
                d_remap_misses[j] = sl;
            } else {
                d_remap_ids[j]    = sl;
                d_remap_misses[j] = -2;
            }
        } else {
            d_remap_ids[j] = sl;
        }
    }
    if (lane == 0) {
        *d_n_misses = actual_gm;
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) s_hits;
        d_stats[2] += (unsigned long long) actual_gm;
        d_stats[3] += (unsigned long long) s_evictions;
        d_stats[4] += (unsigned long long) actual_gm * (unsigned long long) expert_total_bytes;
    }
}

__global__ void gpu_expert_hybrid_await_fallback_kernel(
        hybrid_cpu_slot * __restrict__ hslot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (hslot->done_flag == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(500);
#endif
        }
        __threadfence_system();
    }
}

__global__ void gpu_expert_hybrid_scatter_kernel(
        const hybrid_cpu_slot * __restrict__ hslot,
        float                 * __restrict__ down_dst,
        int64_t                              down_row_stride_floats,
        int64_t                              down_tok_stride_floats) {
    __shared__ int32_t s_n_routes;
    __shared__ int32_t s_n_embd;
    __shared__ uint8_t s_tok[k_hybrid_max_routes];
    __shared__ uint8_t s_kpos[k_hybrid_max_routes];
    if (threadIdx.x == 0) {
        s_n_routes = hslot->n_cpu_routes;
        s_n_embd   = hslot->n_embd;
    }
    __syncthreads();
    const int32_t n_routes = s_n_routes;
    if (n_routes <= 0) {
        return;
    }
    if ((int32_t) threadIdx.x < n_routes) {
        s_tok[threadIdx.x]  = hslot->route_tok[threadIdx.x];
        s_kpos[threadIdx.x] = hslot->route_k_pos[threadIdx.x];
    }
    __syncthreads();
    const int32_t n_embd = s_n_embd;
    const int32_t n4     = n_embd >> 2;
    for (int32_t r = (int32_t) blockIdx.x; r < n_routes; r += (int32_t) gridDim.x) {
        const float * src = hslot->y_out + (size_t) r * (size_t) n_embd;
        float       * dst = down_dst
            + (size_t) s_tok[r]  * (size_t) down_tok_stride_floats
            + (size_t) s_kpos[r] * (size_t) down_row_stride_floats;
        const float4 * s4 = reinterpret_cast<const float4 *>(src);
        float4       * d4 = reinterpret_cast<float4 *>(dst);
        for (int32_t idx = (int32_t) threadIdx.x; idx < n4; idx += (int32_t) blockDim.x) {
            d4[idx] = s4[idx];
        }
        for (int32_t idx = (n4 << 2) + (int32_t) threadIdx.x; idx < n_embd; idx += (int32_t) blockDim.x) {
            dst[idx] = src[idx];
        }
    }
}

struct hybrid_cpu_worker {
    struct dev_state {
        bool              active            = false; // decode hybrid active (slow PCIe or forced)
        bool              prefill_active    = false; // prefill Zipf hybrid active (all partial-cache GPUs)
        int               device            = -1;
        double            h2d_gbps          = 16.0;
        hybrid_cpu_slot * h_slot            = nullptr;
        uint64_t          dev_slot_ptr      = 0ULL;
        uint64_t          dev_done_flag_ptr = 0ULL;
        uint32_t        * d_req_seq         = nullptr;
        uint32_t          last_seq          = 0u;
        cudaEvent_t       ev_pf_h2d_done    = nullptr;
        bool              pf_h2d_recorded   = false;
    };

    struct prefill_exp_item {
        int32_t         expert      = -1;
        int32_t         l2_slot     = -1;
        const uint8_t * comp[GGML_GPU_EXPERT_MAX_COMPONENTS] = { nullptr, nullptr, nullptr };
        uint32_t        route_begin = 0u;
        uint32_t        route_count = 0u;
    };

    struct prefill_job_t {
        const float * h_src1             = nullptr;
        int32_t       n_tokens           = 0;
        int32_t       src1_stride_tok    = 0;
        int32_t       n_embd             = 0;
        int32_t       n_ff               = 0;
        int32_t       n_embd_down        = 0;
        ggml_type     up_t               = GGML_TYPE_F32;
        ggml_type     gate_t             = GGML_TYPE_F32;
        ggml_type     down_t             = GGML_TYPE_F32;
        bool          fused_ug           = false;
        bool          unary_only         = false;
        int32_t       unary_op           = 0;
        float         limit              = 1e20f;
        uint32_t      max_m              = 0u;
        uint64_t      expert_total_bytes = 0u;
        float       * h_out_rows         = nullptr;
        std::vector<prefill_exp_item> items;
        std::vector<int32_t>          route_toks;
        std::vector<int32_t>          route_dst_idx;
    };

    struct thread_pf_scratch {
        std::vector<uint8_t> bx_up;
        std::vector<uint8_t> bx_gate;
        std::vector<float>   buf_up;
        std::vector<float>   buf_gate;
        std::vector<float>   buf_par;
        std::vector<uint8_t> bq_par;
    };
    std::vector<thread_pf_scratch>        pf_scratch;

    std::atomic<prefill_job_t *>          prefill_job{nullptr};
    std::atomic<bool>                     prefill_done{true};
    float                               * h_pf_src1        = nullptr;
    size_t                                h_pf_src1_cap    = 0;
    int32_t                             * h_pf_ids         = nullptr;
    size_t                                h_pf_ids_cap     = 0;
    float                               * h_pf_out         = nullptr;
    size_t                                h_pf_out_cap     = 0;
    int32_t                             * h_pf_dst_idx     = nullptr;
    size_t                                h_pf_dst_idx_cap = 0;

    bool ensure_prefill_pinned(size_t need_src1_f, size_t need_ids, size_t need_out_f, size_t need_dst) {
        auto grow_pinned = [](auto *& ptr, size_t & cap, size_t need) -> bool {
            if (need <= cap && ptr != nullptr) return true;
            if (ptr != nullptr) {
                (void) cudaFreeHost(ptr);
                ptr = nullptr;
                cap = 0;
            }
            const size_t alloc_n = std::max<size_t>(need, std::max<size_t>(cap * 2u, 1024u));
            void * raw = nullptr;
            if (cudaHostAlloc(&raw, alloc_n * sizeof(*ptr), cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            ptr = reinterpret_cast<decltype(ptr)>(raw);
            cap = alloc_n;
            return true;
        };
        return grow_pinned(h_pf_src1, h_pf_src1_cap, need_src1_f) &&
               grow_pinned(h_pf_ids, h_pf_ids_cap, need_ids) &&
               grow_pinned(h_pf_out, h_pf_out_cap, need_out_f) &&
               grow_pinned(h_pf_dst_idx, h_pf_dst_idx_cap, need_dst);
    }

    void submit_prefill(prefill_job_t * pj) {
        prefill_done.store(false, std::memory_order_release);
        prefill_job.store(pj, std::memory_order_release);
    }

    void wait_prefill() {
        while (!prefill_done.load(std::memory_order_acquire)) {
            ese_cpu_pause();
        }
    }

    void service_prefill(const prefill_job_t & pj) {
        const uint32_t n_items = (uint32_t) pj.items.size();
        if (n_items == 0u || pj.route_toks.empty()) {
            return;
        }
        const int32_t n_tokens    = pj.n_tokens;
        const int32_t n_embd      = pj.n_embd;
        const int32_t n_ff        = pj.n_ff;
        const int32_t n_embd_down = pj.n_embd_down;
        const ggml_type up_t      = pj.up_t;
        const ggml_type gate_t    = pj.gate_t;
        const ggml_type down_t    = pj.down_t;
        const bool fused_ug       = pj.fused_ug;
        const bool unary_only     = pj.unary_only;
        const int32_t uop         = pj.unary_op;
        const float limit         = pj.limit;

        const ggml_type typeB_up   = ggml_internal_get_type_traits(up_t).vec_dot_type;
        const ggml_type typeB_gate = ggml_internal_get_type_traits(gate_t).vec_dot_type;
        const ggml_type typeB_down = ggml_internal_get_type_traits(down_t).vec_dot_type;

        const size_t qx_up_stride   = ggml_row_size(typeB_up,   n_embd);
        const size_t qx_gate_stride = ggml_row_size(typeB_gate, n_embd);
        const size_t qpar_stride    = ggml_row_size(typeB_down, n_ff);
        const size_t up_stride      = ggml_row_size(up_t,       n_embd);
        const size_t gate_stride    = ggml_row_size(gate_t,     n_embd);
        const size_t down_stride    = ggml_row_size(down_t,     n_ff);

        if (q_x_up.size() < (size_t) n_tokens * qx_up_stride) {
            q_x_up.resize((size_t) n_tokens * qx_up_stride);
        }
        if (typeB_gate != typeB_up && q_x_gate.size() < (size_t) n_tokens * qx_gate_stride) {
            q_x_gate.resize((size_t) n_tokens * qx_gate_stride);
        }

        // 1) Quantize all unique active tokens once across all CPU threads.
        std::vector<uint8_t> tok_used((size_t) n_tokens, 0u);
        std::vector<int32_t> active_toks;
        active_toks.reserve((size_t) n_tokens);
        for (int32_t t : pj.route_toks) {
            if (t >= 0 && t < n_tokens && !tok_used[(size_t) t]) {
                tok_used[(size_t) t] = 1u;
                active_toks.push_back(t);
            }
        }
        const int32_t n_active_toks = (int32_t) active_toks.size();
        if (n_active_toks > 0) {
            run_parallel([&](int ith, int nth) {
                for (int32_t ai = ith; ai < n_active_toks; ai += nth) {
                    const int32_t t = active_toks[(size_t) ai];
                    const float * xt = pj.h_src1 + (size_t) t * (size_t) pj.src1_stride_tok;
                    quantize_f32_into(xt, n_embd, typeB_up, q_x_up.data() + (size_t) t * qx_up_stride);
                    if (typeB_gate != typeB_up) {
                        quantize_f32_into(xt, n_embd, typeB_gate, q_x_gate.data() + (size_t) t * qx_gate_stride);
                    }
                }
            });
        }

        // 2) Lock-free dynamic work-stealing across experts: 1 whole expert per core -> 0 barriers, 100% L2 locality!
        //    Reuse persistent per-thread scratch across layers/ubatches (zero per-layer malloc/page-fault churn!).
        if ((int) pf_scratch.size() < n_threads) {
            pf_scratch.resize((size_t) n_threads);
        }
        std::atomic<uint32_t> next_item{0u};
        const size_t max_m = std::max<size_t>(1u, (size_t) pj.max_m);
        run_parallel([&](int ith, int /*nth*/) {
            thread_pf_scratch & sc = pf_scratch[(size_t) ith];
            if (sc.bx_up.size() < max_m * qx_up_stride) sc.bx_up.resize(max_m * qx_up_stride);
            if (typeB_gate != typeB_up && sc.bx_gate.size() < max_m * qx_gate_stride) sc.bx_gate.resize(max_m * qx_gate_stride);
            if (sc.buf_up.size() < max_m * (size_t) n_ff) sc.buf_up.resize(max_m * (size_t) n_ff);
            if (!unary_only && sc.buf_gate.size() < max_m * (size_t) n_ff) sc.buf_gate.resize(max_m * (size_t) n_ff);
            if (sc.buf_par.size() < max_m * (size_t) n_ff) sc.buf_par.resize(max_m * (size_t) n_ff);
            if (sc.bq_par.size() < max_m * qpar_stride) sc.bq_par.resize(max_m * qpar_stride);
            auto & bx_up    = sc.bx_up;
            auto & bx_gate  = sc.bx_gate;
            auto & buf_up   = sc.buf_up;
            auto & buf_gate = sc.buf_gate;
            auto & buf_par  = sc.buf_par;
            auto & bq_par   = sc.bq_par;

            while (true) {
                const uint32_t idx = next_item.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_items) break;
                const prefill_exp_item & it = pj.items[idx];
                const int32_t m = (int32_t) it.route_count;
                if (m <= 0 || it.comp[0] == nullptr) continue;

                for (int32_t r = 0; r < m; ++r) {
                    const int32_t t = pj.route_toks[it.route_begin + (uint32_t) r];
                    std::memcpy(bx_up.data() + (size_t) r * qx_up_stride,
                                q_x_up.data() + (size_t) t * qx_up_stride, qx_up_stride);
                    if (typeB_gate != typeB_up) {
                        std::memcpy(bx_gate.data() + (size_t) r * qx_gate_stride,
                                    q_x_gate.data() + (size_t) t * qx_gate_stride, qx_gate_stride);
                    }
                }

                const uint8_t * ptr_up   = unary_only
                    ? it.comp[0]
                    : (fused_ug ? (it.comp[0] + (size_t) n_ff * gate_stride) : it.comp[0]);
                const uint8_t * ptr_gate = unary_only
                    ? nullptr
                    : (fused_ug ? it.comp[0] : it.comp[1]);
                const uint8_t * ptr_down = fused_ug ? it.comp[1] : it.comp[2];
                const uint8_t * bx_g_ptr = (typeB_gate != typeB_up) ? bx_gate.data() : bx_up.data();

                bool used_fused_ug = false;
                if (!unary_only && up_t == gate_t && typeB_up == typeB_gate &&
                    (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
                     uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_SWIGLU_OAI)) {
                    used_fused_ug = iqk_moe_fused_up_gate(
                        n_ff, m, n_embd, 1, (int) uop,
                        (int) up_t, ptr_up, ptr_gate, (long) up_stride,
                        (int) typeB_up, bx_up.data(), (long) qx_up_stride,
                        nullptr, nullptr,
                        buf_par.data(), (long) ((size_t) n_ff * sizeof(float)), 0,
                        nullptr, limit, 0.0f, 0.0f, 0, 1);
                }
                if (!used_fused_ug) {
                    cpu_gemm_row_range(n_ff, m, n_embd, up_t, ptr_up, up_stride,
                                       typeB_up, bx_up.data(), qx_up_stride, buf_up.data(), n_ff, 0, 1);
                    if (!unary_only) {
                        cpu_gemm_row_range(n_ff, m, n_embd, gate_t, ptr_gate, gate_stride,
                                           typeB_gate, bx_g_ptr, qx_gate_stride, buf_gate.data(), n_ff, 0, 1);
                    }

                    for (int32_t r = 0; r < m; ++r) {
                        const size_t base_f = (size_t) r * (size_t) n_ff;
                        for (int32_t k = 0; k < n_ff; ++k) {
                            const size_t o = base_f + (size_t) k;
                            float v = buf_up[o];
                            float res = 0.0f;
                            if (unary_only) {
                                if (limit >= 1e-6f && limit < 1e20f) {
                                    v = limit * std::tanh(v / limit);
                                }
                                res = v > 0.0f ? (v * v) : 0.0f;
                            } else {
                                float g = buf_gate[o];
                                if (uop == GGML_UNARY_OP_SILU) {
                                    g = g / (1.0f + std::exp(-g));
                                    g = std::min(g, limit);
                                    res = std::max(-limit, std::min(limit, v)) * g;
                                } else if (uop == GGML_UNARY_OP_GELU) {
                                    constexpr float GELU_COEF_A    = 0.044715f;
                                    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                                    res = 0.5f * g * v * (1.0f + std::tanh(SQRT_2_OVER_PI * g * (1.0f + GELU_COEF_A * g * g)));
                                } else if (uop == GGML_UNARY_OP_RELU) {
                                    res = std::max(g, 0.0f) * v;
                                } else { // GGML_UNARY_OP_SWIGLU_OAI
                                    constexpr float alpha = 1.702f;
                                    constexpr float oai_l = 7.0f;
                                    g = std::min(g, oai_l);
                                    v = std::max(std::min(v, oai_l), -oai_l);
                                    res = g / (1.0f + std::exp(-g * alpha)) * (1.0f + v);
                                }
                            }
                            buf_par[o] = res;
                        }
                    }
                }
                for (int32_t r = 0; r < m; ++r) {
                    const size_t base_f = (size_t) r * (size_t) n_ff;
                    quantize_f32_into(buf_par.data() + base_f, n_ff, typeB_down,
                                      bq_par.data() + (size_t) r * qpar_stride);
                }

                float * dst_y = pj.h_out_rows + (size_t) it.route_begin * (size_t) n_embd_down;
                cpu_gemm_row_range(n_embd_down, m, n_ff, down_t, ptr_down, down_stride,
                                   typeB_down, bq_par.data(), qpar_stride, dst_y, n_embd_down, 0, 1);
            }
        });

        cpu_experts_run.fetch_add((uint64_t) n_items, std::memory_order_relaxed);
        cpu_routes_run.fetch_add((uint64_t) pj.route_toks.size(), std::memory_order_relaxed);
        cpu_bytes_saved.fetch_add((uint64_t) n_items * pj.expert_total_bytes, std::memory_order_relaxed);
    }

    dev_state                             devs[GGML_CUDA_MAX_DEVICES];
    std::vector<int>                      active_devs;
    std::vector<gpu_expert_layer_state> * layers_vec     = nullptr;
    bool                                  uva_mode       = false;
    bool                                  direct_io_on   = false;
    uint32_t                              promote_freq   = 4u;
    uint64_t                              pinned_bytes   = 0;
    std::atomic<uint64_t>                 cpu_experts_run{0};
    std::atomic<uint64_t>                 cpu_routes_run{0};
    std::atomic<uint64_t>                 cpu_bytes_saved{0};
    std::atomic<uint64_t>               * p_dio_reads    = nullptr;
    std::atomic<uint64_t>               * p_dio_bytes    = nullptr;
    std::atomic<uint64_t>               * p_l2_hits      = nullptr;
    std::atomic<uint64_t>               * p_l2_hit_bytes = nullptr;
    std::atomic<uint64_t>               * p_l2_misses    = nullptr;

    // Lightweight persistent multi-thread AVX2+FMA+F16C pool for zero-repack GEMV
    int                                   n_threads      = 1;
    double                                host_bw_gbps   = 30.0;
    bool                                  host_bw_probed = false;
    size_t                                n_decode_devs  = 0;
    std::vector<std::thread>              pool_threads;
    std::atomic<bool>                     stop{false};
    std::atomic<bool>                     master_ready{false};
    alignas(64) std::atomic<uint64_t>     pool_gen{0};
    alignas(64) std::atomic<int>          pool_done{0};
    alignas(64) std::function<void(int, int)> pool_fn;
    std::thread                           master_thread;

#ifdef __linux__
    std::vector<int>                      worker_dio_fds;
    std::unique_ptr<direct_io_uring_ctx>  dio_ring;
#endif
    uint8_t                             * h_l3_buf      = nullptr;
    size_t                                l3_buf_bytes  = 0;
    std::vector<direct_io_req>            dio_reqs;
    std::vector<direct_io_req>            dio_reqs_down;

    // Scratch buffers owned by master thread
    std::vector<uint8_t>                  q_x_up;
    std::vector<uint8_t>                  q_x_gate;
    std::vector<uint8_t>                  batch_qx_up;
    std::vector<uint8_t>                  batch_qx_gate;
    std::vector<uint8_t>                  q_par;
    std::vector<float>                    tmp_up;
    std::vector<float>                    tmp_gate;
    std::vector<float>                    tmp_par;
    std::vector<float>                    tmp_y;

    static void cpu_gemm_row_range(
            long Nx, long Ny, long ne00,
            ggml_type typeA, const void * A, size_t strideA,
            ggml_type typeB, const void * B, size_t strideB,
            float * C, long strideC, int ith, int nth) {
        if (iqk_mul_mat(Nx, Ny, ne00, (int) typeA, A, (long) strideA,
                        (int) typeB, B, (long) strideB, C, strideC, ith, nth)) {
            return;
        }
        // Fallback for any type not handled by iqk_mul_mat: direct vec_dot across rows & batch cols!
        const ggml_type_traits_t tt = ggml_internal_get_type_traits(typeA);
        const long rows_per = (Nx + nth - 1) / nth;
        const long r0 = (long) ith * rows_per;
        const long r1 = std::min<long>(Nx, r0 + rows_per);
        for (long j = 0; j < Ny; ++j) {
            const uint8_t * bj = reinterpret_cast<const uint8_t *>(B) + (size_t) j * strideB;
            float         * cj = C + (size_t) j * (size_t) strideC;
            for (long r = r0; r < r1; ++r) {
                tt.vec_dot((int) ne00, &cj[r], 0,
                           reinterpret_cast<const uint8_t *>(A) + (size_t) r * strideA, 0,
                           bj, 0, 1);
            }
        }
    }

    void run_parallel(std::function<void(int, int)> fn) {
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }
        pool_fn = std::move(fn);
        pool_done.store(0, std::memory_order_relaxed);
        pool_gen.fetch_add(1u, std::memory_order_release);
        // Master executes slice 0 while helpers execute slices 1..n_threads-1!
        pool_fn(0, n_threads);
        while (pool_done.load(std::memory_order_acquire) < n_threads - 1) {
            ese_cpu_pause();
        }
    }

    std::vector<int> phys_cpu_ids;

    static void pin_current_thread_to_cpu(int cpu_id) {
#ifdef __linux__
        if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu_id, &set);
            (void) ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set);
        }
#else
        (void) cpu_id;
#endif
    }

    static std::vector<int> discover_physical_cpus() {
        std::vector<int> cpus;
#ifdef __linux__
        std::set<std::pair<int, int>> seen_cores;
        std::map<std::pair<int, int>, std::vector<int>> l3_domains;
        const unsigned max_c = std::min<unsigned>(256u, std::max<unsigned>(1u, std::thread::hardware_concurrency() * 2u));
        for (unsigned c = 0; c < max_c; ++c) {
            char p_pkg[128], p_core[128], p_l3[128];
            std::snprintf(p_pkg,  sizeof(p_pkg),  "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", c);
            std::snprintf(p_core, sizeof(p_core), "/sys/devices/system/cpu/cpu%u/topology/core_id", c);
            std::snprintf(p_l3,   sizeof(p_l3),   "/sys/devices/system/cpu/cpu%u/cache/index3/id", c);
            FILE * f1 = std::fopen(p_pkg, "r");
            FILE * f2 = std::fopen(p_core, "r");
            FILE * f3 = std::fopen(p_l3, "r");
            int pkg = 0, core = -1, l3_id = 0;
            if (f1) { (void) std::fscanf(f1, "%d", &pkg);   std::fclose(f1); }
            if (f2) { (void) std::fscanf(f2, "%d", &core);  std::fclose(f2); }
            if (f3) { (void) std::fscanf(f3, "%d", &l3_id); std::fclose(f3); }
            if (core >= 0 && seen_cores.insert({pkg, core}).second) {
                l3_domains[{pkg, l3_id}].push_back((int) c);
            }
        }
        // Keep contiguous CCD-local physical core order when using all/almost all physical cores
        // (avoids cross-CCD Infinity Fabric ping-pong in hybrid GEMV), and only round-robin across
        // L3/CCD domains when a caller explicitly uses a smaller subset of cores.
        for (const auto & kv : l3_domains) {
            for (int c : kv.second) {
                cpus.push_back(c);
            }
        }
#endif
        return cpus;
    }

    void helper_loop(int tid) {
#ifdef __linux__
        (void) ::prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        if (tid >= 0 && (size_t) tid < phys_cpu_ids.size()) {
            pin_current_thread_to_cpu(phys_cpu_ids[(size_t) tid]);
        }
#endif
        uint64_t seen = 0u;
        int idle = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t g = pool_gen.load(std::memory_order_acquire);
            if (g != seen) {
                seen = g;
                idle = 0;
                pool_fn(tid, n_threads);
                pool_done.fetch_add(1, std::memory_order_release);
            } else {
                idle++;
                if (idle < 80000) {
                    ese_cpu_pause();
                } else if (idle < 100000) {
#ifdef __linux__
                    ::sched_yield();
#else
                    std::this_thread::yield();
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    void probe_host_gather_bw_gbps() {
        if (const char * env_skip = std::getenv("ESE_EXPERT_SKIP_HOST_BW_PROBE")) {
            if (std::strcmp(env_skip, "1") == 0) {
                host_bw_gbps   = 30.0;
                host_bw_probed = false;
                return;
            }
        }
        if (const char * env_bw = std::getenv("ESE_EXPERT_HOST_BW_GBPS")) {
            const double v = std::atof(env_bw);
            if (v > 0.0) {
                host_bw_gbps   = std::max(5.0, std::min(500.0, v));
                host_bw_probed = true;
                return;
            }
        }

        static std::mutex probe_mu;
        static bool       probe_cached    = false;
        static int        probe_cached_nt = 0;
        static double     probe_cached_bw = 30.0;
        {
            std::lock_guard<std::mutex> lk(probe_mu);
            if (probe_cached && probe_cached_nt == n_threads) {
                host_bw_gbps   = probe_cached_bw;
                host_bw_probed = true;
                return;
            }
        }

        uint64_t avail_ram = 0, total_ram = 0;
        query_host_ram_bytes(&avail_ram, &total_ram);
        size_t buf_bytes = (n_threads > 8) ? (128ULL << 20) : (64ULL << 20);
        if (n_threads > 24 && (avail_ram == 0 || avail_ram > (16ULL << 30))) {
            // Exceed 256 MiB aggregate L3 on 64-core workstations while keeping probe < 20 ms.
            buf_bytes = 320ULL << 20;
        } else if (avail_ram > 0 && avail_ram < (2ULL << 30)) {
            buf_bytes = 32ULL << 20;
        }
        buf_bytes &= ~(size_t) 4095u;

        uint8_t * buf = nullptr;
        bool used_mmap = false;
#ifdef __linux__
        void * mp = ::mmap(nullptr, buf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp != MAP_FAILED) {
            buf = reinterpret_cast<uint8_t *>(mp);
            used_mmap = true;
            ese_advise_hugepage(buf, buf_bytes);
        }
#endif
        if (buf == nullptr) {
            buf = reinterpret_cast<uint8_t *>(std::malloc(buf_bytes));
            if (buf == nullptr) {
                host_bw_gbps   = 30.0;
                host_bw_probed = false;
                return;
            }
        }

        const size_t n_u64 = buf_bytes / sizeof(uint64_t);
        uint64_t * words = reinterpret_cast<uint64_t *>(buf);

        // Parallel first-touch initialization across the pool so pages are populated non-zero across NUMA/CCDs.
        run_parallel([&](int ith, int nth) {
            const size_t per = (n_u64 + (size_t) nth - 1u) / (size_t) nth;
            const size_t s0  = (size_t) ith * per;
            const size_t s1  = std::min<size_t>(n_u64, s0 + per);
            for (size_t i = s0; i < s1; i += 8u) {
                words[i] = 0x9e3779b97f4a7c15ULL ^ (uint64_t) i;
            }
        });

        constexpr int k_passes = 2;
        std::atomic<uint64_t> sink_acc{0ULL};
        const auto t0 = std::chrono::steady_clock::now();
        for (int pass = 0; pass < k_passes; ++pass) {
            run_parallel([&](int ith, int nth) {
                // Rotate slice ownership across passes to defeat core-local L1/L2/CCD-L3 hits.
                const size_t slice_idx = (size_t) ((ith + pass + 1) % nth);
                const size_t per = (n_u64 + (size_t) nth - 1u) / (size_t) nth;
                const size_t s0  = slice_idx * per;
                const size_t s1  = std::min<size_t>(n_u64, s0 + per);
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                size_t i = s0;
                for (; i + 4u <= s1; i += 4u) {
                    a0 += words[i + 0u];
                    a1 += words[i + 1u];
                    a2 += words[i + 2u];
                    a3 += words[i + 3u];
                }
                for (; i < s1; ++i) {
                    a0 += words[i];
                }
                sink_acc.fetch_xor(a0 ^ a1 ^ a2 ^ a3, std::memory_order_relaxed);
            });
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ns = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        (void) sink_acc.load(std::memory_order_relaxed);

#ifdef __linux__
        if (used_mmap) {
            (void) ::munmap(buf, buf_bytes);
        } else {
            std::free(buf);
        }
#else
        (void) used_mmap;
        std::free(buf);
#endif

        double measured = 30.0;
        if (elapsed_ns > 1.0) {
            measured = ((double) k_passes * (double) buf_bytes) / elapsed_ns; // bytes / ns == GB/s
        }
        measured = std::max(5.0, std::min(500.0, measured));
        host_bw_gbps   = measured;
        host_bw_probed = true;
        {
            std::lock_guard<std::mutex> lk(probe_mu);
            probe_cached    = true;
            probe_cached_nt = n_threads;
            probe_cached_bw = measured;
        }
    }

    bool init(
            const std::vector<int> & all_partial_devs,
            int hybrid_mode,
            const double * dev_gbps,
            size_t max_expert_bytes,
            std::vector<gpu_expert_layer_state> * layers_ptr,
            bool is_uva,
            bool dio_on,
            const std::vector<int> * dio_fds,
            std::atomic<uint64_t> * dio_r,
            std::atomic<uint64_t> * dio_b,
            std::atomic<uint64_t> * l2_h,
            std::atomic<uint64_t> * l2_hb,
            std::atomic<uint64_t> * l2_m) {
        if (all_partial_devs.empty() || !layers_ptr || max_expert_bytes == 0) {
            return false;
        }
        layers_vec     = layers_ptr;
        uva_mode       = is_uva;
        direct_io_on   = dio_on && !is_uva;
        promote_freq   = get_hybrid_promote_freq();
        p_dio_reads    = dio_r;
        p_dio_bytes    = dio_b;
        p_l2_hits      = l2_h;
        p_l2_hit_bytes = l2_hb;
        p_l2_misses    = l2_m;
        n_decode_devs  = 0;

        phys_cpu_ids = discover_physical_cpus();
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned n_phys = !phys_cpu_ids.empty()
            ? (unsigned) phys_cpu_ids.size()
            : (hw > 2u ? hw / 2u : 4u);
        // Pin 1 worker per physical core across all CCDs (reserve 1 core for CUDA/OS when >= 8 physical cores,
        // scaling cleanly from 8-16 core desktops up to 64-core WRX80/EPYC workstations).
        const unsigned default_nt = n_phys >= 8u ? std::min<unsigned>(63u, n_phys - 1u) : std::max<unsigned>(4u, n_phys);
        n_threads = (int) default_nt;
        if (const char * e = std::getenv("ESE_EXPERT_HYBRID_THREADS")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 128) n_threads = v;
        }

        // Launch pinned helper threads first so the startup host-gather bandwidth probe measures
        // true sustained multi-CCD DRAM bandwidth on the exact worker topology.
        stop.store(false, std::memory_order_release);
        master_ready.store(false, std::memory_order_release);
        for (int t = 1; t < n_threads; ++t) {
            pool_threads.emplace_back(&hybrid_cpu_worker::helper_loop, this, t);
        }
        probe_host_gather_bw_gbps();

        for (int dev : all_partial_devs) {
            if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || devs[dev].prefill_active) continue;
            ggml_cuda_set_device(dev);
            dev_state & ds = devs[dev];
            ds.device         = dev;
            ds.h2d_gbps       = dev_gbps ? dev_gbps[dev] : 4.0;
            ds.prefill_active = true;
            CUDA_CHECK(cudaEventCreateWithFlags(&ds.ev_pf_h2d_done, cudaEventDisableTiming));
            ds.pf_h2d_recorded = false;

            const bool auto_bw_win = (max_expert_bytes >= 262144u && host_bw_gbps > ds.h2d_gbps * 1.15);
            const bool dec_on = (hybrid_mode == 2) || (ds.h2d_gbps < 8.0) || auto_bw_win;
            if (dec_on) {
                void * raw = nullptr;
                if (cudaHostAlloc(&raw, sizeof(hybrid_cpu_slot), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                std::memset(raw, 0, sizeof(hybrid_cpu_slot));
                ds.h_slot = reinterpret_cast<hybrid_cpu_slot *>(raw);
                ds.h_slot->done_flag = 1u;
                void * dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, raw, 0) != cudaSuccess || !dptr) {
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(raw);
                    ds.h_slot = nullptr;
                    return false;
                }
                ds.dev_slot_ptr      = (uint64_t) reinterpret_cast<uintptr_t>(dptr);
                ds.dev_done_flag_ptr = ds.dev_slot_ptr + (uint64_t) offsetof(hybrid_cpu_slot, done_flag);
                pinned_bytes += sizeof(hybrid_cpu_slot);
                if (cudaMalloc(&ds.d_req_seq, sizeof(uint32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                CUDA_CHECK(cudaMemset(ds.d_req_seq, 0, sizeof(uint32_t)));
                ds.active = true;
                active_devs.push_back(dev);
                n_decode_devs++;
            }
        }

#ifdef __linux__
        if (direct_io_on && dio_fds != nullptr && !dio_fds->empty()) {
            const size_t per_e = max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align;
            l3_buf_bytes = (std::max<size_t>(per_e * 16u, 24ULL << 20) + k_dio_align - 1u) & ~(k_dio_align - 1u);
            if (posix_memalign(reinterpret_cast<void **>(&h_l3_buf), k_dio_align, l3_buf_bytes) != 0) {
                h_l3_buf = nullptr;
                direct_io_on = false;
            }
            if (direct_io_on) {
                ese_advise_hugepage(h_l3_buf, l3_buf_bytes);
                worker_dio_fds = *dio_fds;
            }
        } else {
            direct_io_on = false;
        }
#else
        (void) dio_fds;
        direct_io_on = false;
#endif

        master_thread = std::thread(&hybrid_cpu_worker::master_loop, this);
        while (!master_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        return true;
    }

    static void quantize_f32_into(const float * src, int32_t n, ggml_type dst_t, uint8_t * dst) {
        if (dst_t == GGML_TYPE_F32) {
            std::memcpy(dst, src, (size_t) n * sizeof(float));
        } else {
            const ggml_type_traits_t tt = ggml_internal_get_type_traits(dst_t);
            GGML_ASSERT(tt.from_float != nullptr);
            tt.from_float(src, dst, n);
        }
    }

    void service_hybrid(dev_state & ds) {
        hybrid_cpu_slot * slot = ds.h_slot;
        const int32_t n_tokens     = std::max<int32_t>(1, std::min<int32_t>(slot->n_tokens, k_hybrid_max_batch));
        const int32_t n_cpu_unique = std::min<int32_t>(slot->n_cpu_unique, k_hybrid_max_routes);
        const int32_t n_cpu_routes = std::min<int32_t>(slot->n_cpu_routes, k_hybrid_max_routes);
        const int32_t entry        = slot->layer_entry;
        if (n_cpu_unique <= 0 || n_cpu_routes <= 0 || entry < 0 || !layers_vec || (size_t) entry >= layers_vec->size()) {
            std::atomic_thread_fence(std::memory_order_release);
            ese_atomic_store_u32_release(&slot->done_flag, 1u);
            return;
        }

        gpu_expert_layer_state & st = (*layers_vec)[(size_t) entry];
        const int32_t n_embd   = slot->n_embd;
        const int32_t n_ff     = slot->n_ff;
        const ggml_type up_t   = (ggml_type) slot->up_type;
        const ggml_type gate_t = (ggml_type) slot->gate_type;
        const ggml_type down_t = (ggml_type) slot->down_type;
        const bool fused_ug    = (slot->is_fused_up_gate != 0u);
        const uint32_t active_mask = slot->active_tok_mask;

        const ggml_type typeB_up   = ggml_internal_get_type_traits(up_t).vec_dot_type;
        const ggml_type typeB_gate = ggml_internal_get_type_traits(gate_t).vec_dot_type;
        const ggml_type typeB_down = ggml_internal_get_type_traits(down_t).vec_dot_type;

        const size_t qx_up_stride   = ggml_row_size(typeB_up,   n_embd);
        const size_t qx_gate_stride = ggml_row_size(typeB_gate, n_embd);
        const size_t qpar_stride    = ggml_row_size(typeB_down, n_ff);
        const size_t up_stride      = ggml_row_size(up_t,       n_embd);
        const size_t gate_stride    = ggml_row_size(gate_t,     n_embd);
        const size_t down_stride    = ggml_row_size(down_t,     n_ff);

        if (q_x_up.size() < (size_t) n_tokens * qx_up_stride) {
            q_x_up.resize((size_t) n_tokens * qx_up_stride);
        }
        if (typeB_gate != typeB_up && q_x_gate.size() < (size_t) n_tokens * qx_gate_stride) {
            q_x_gate.resize((size_t) n_tokens * qx_gate_stride);
        }
        int32_t active_toks[k_hybrid_max_batch];
        int32_t n_active_toks = 0;
        for (int32_t t = 0; t < n_tokens; ++t) {
            if ((active_mask & (1u << t)) != 0u) {
                active_toks[n_active_toks++] = t;
            }
        }
        const int32_t blck_up   = (typeB_up   == GGML_TYPE_F32) ? 32 : (int32_t) ggml_blck_size(typeB_up);
        const int32_t blck_gate = (typeB_gate == GGML_TYPE_F32) ? 32 : (int32_t) ggml_blck_size(typeB_gate);
        const size_t  ts_up     = (typeB_up   == GGML_TYPE_F32) ? (32u * sizeof(float)) : ggml_type_size(typeB_up);
        const size_t  ts_gate   = (typeB_gate == GGML_TYPE_F32) ? (32u * sizeof(float)) : ggml_type_size(typeB_gate);
        if (n_active_toks == 1) {
            const int32_t t = active_toks[0];
            const float * xt = slot->x_in + (size_t) t * (size_t) n_embd;
            quantize_f32_into(xt, n_embd, typeB_up, q_x_up.data() + (size_t) t * qx_up_stride);
            if (typeB_gate != typeB_up) {
                quantize_f32_into(xt, n_embd, typeB_gate, q_x_gate.data() + (size_t) t * qx_gate_stride);
            }
        } else if (n_active_toks > 1) {
            run_parallel([&](int ith, int nth) {
                for (int32_t ai = ith; ai < n_active_toks; ai += nth) {
                    const int32_t t = active_toks[ai];
                    const float * xt = slot->x_in + (size_t) t * (size_t) n_embd;
                    quantize_f32_into(xt, n_embd, typeB_up, q_x_up.data() + (size_t) t * qx_up_stride);
                    if (typeB_gate != typeB_up) {
                        quantize_f32_into(xt, n_embd, typeB_gate, q_x_gate.data() + (size_t) t * qx_gate_stride);
                    }
                }
            });
        }
        (void) blck_up; (void) blck_gate; (void) ts_up; (void) ts_gate;

        if (tmp_up.size()   < (size_t) n_tokens * (size_t) n_ff)   tmp_up.resize((size_t) n_tokens * (size_t) n_ff);
        if (tmp_gate.size() < (size_t) n_tokens * (size_t) n_ff)   tmp_gate.resize((size_t) n_tokens * (size_t) n_ff);
        if (tmp_par.size()  < (size_t) n_tokens * (size_t) n_ff)   tmp_par.resize((size_t) n_tokens * (size_t) n_ff);
        if (tmp_y.size()    < (size_t) n_tokens * (size_t) n_embd) tmp_y.resize((size_t) n_tokens * (size_t) n_embd);
        if (q_par.size()    < (size_t) n_tokens * qpar_stride)     q_par.resize((size_t) n_tokens * qpar_stride);
        if (n_tokens > 1) {
            if (batch_qx_up.size() < (size_t) n_tokens * qx_up_stride) {
                batch_qx_up.resize((size_t) n_tokens * qx_up_stride);
            }
            if (typeB_gate != typeB_up && batch_qx_gate.size() < (size_t) n_tokens * qx_gate_stride) {
                batch_qx_gate.resize((size_t) n_tokens * qx_gate_stride);
            }
        }

        // 1) Resolve every UNIQUE cold expert ONCE from L2 pinned RAM or batch-read L3 via O_DIRECT io_uring!
        struct exp_ptrs {
            const uint8_t * comp[GGML_GPU_EXPERT_MAX_COMPONENTS] = { nullptr, nullptr, nullptr };
            int32_t         l2_pinned_slot = -1;
            bool            from_l3        = false;
        };
        exp_ptrs eptrs[k_hybrid_max_routes];
        const bool has_l2 = !uva_mode && st.l2.active() && st.l2.mu != nullptr && st.l2.pool != nullptr;

        dio_reqs.clear();
        size_t l3_off = 0;
        bool need_dio = false;
        for (int32_t u = 0; u < n_cpu_unique; ++u) {
            const int32_t e = slot->cpu_expert[u];
            if (e < 0 || e >= (int32_t) st.desc.n_expert) continue;
            if (has_l2) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                const int32_t s2 = st.l2.expert_to_slot[(size_t) e];
                if (s2 >= 0 && (uint32_t) s2 < st.l2.pool->n_slots) {
                    st.l2.pool->slot_cpu_pin[(size_t) s2]++;
                    st.l2.pool->slot_last_used[(size_t) s2] = ++st.l2.pool->step;
                    if ((size_t) s2 < st.l2.pool->slot_cross_prefetched.size() && st.l2.pool->slot_cross_prefetched[(size_t) s2] != 0u) {
                        st.l2.pool->slot_cross_prefetched[(size_t) s2] = 0u;
                        if (st.l2.pool->p_cross_pf_hits != nullptr) {
                            st.l2.pool->p_cross_pf_hits->fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                    st.l2.pool->slot_hits[(size_t) s2]++;
                    if (st.l2.expert_freq[(size_t) e] < 255u) st.l2.expert_freq[(size_t) e]++;
                    const uint8_t * sbase = st.l2.pool->h_slab + (size_t) s2 * st.l2.pool->slot_stride;
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        eptrs[u].comp[c] = sbase + st.l2.comp_off[c];
                    }
                    eptrs[u].l2_pinned_slot = s2;
                    if (p_l2_hits)      p_l2_hits->fetch_add(1u, std::memory_order_relaxed);
                    if (p_l2_hit_bytes) p_l2_hit_bytes->fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                    continue;
                }
                if (p_l2_misses) p_l2_misses->fetch_add(1u, std::memory_order_relaxed);
            }
#ifdef __linux__
            if (direct_io_on && dio_ring != nullptr && h_l3_buf != nullptr &&
                (st.store_file_idx >= 0 || st.direct_file_idx[0] >= 0)) {
                if (st.store_file_idx >= 0 && st.store_expert_stride > 0 &&
                    l3_off + st.store_expert_stride <= l3_buf_bytes) {
                    const size_t alen = st.store_expert_stride;
                    const uint64_t aoff = st.store_layer_off + (uint64_t) e * (uint64_t) alen;
                    append_split_dio_reqs(dio_reqs, st.store_file_idx, aoff, alen, alen, h_l3_buf + l3_off, 0);
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        eptrs[u].comp[c] = h_l3_buf + l3_off + st.store_comp_off[c];
                    }
                    l3_off += alen;
                    eptrs[u].from_l3 = true;
                    need_dio = true;
                    continue;
                }
                size_t probe = l3_off;
                bool fits = true;
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    if (st.direct_file_idx[c] < 0) { fits = false; break; }
                    const size_t sb = st.desc.slice_bytes[c];
                    const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                    const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                    const size_t   lead = (size_t) (foff - aoff);
                    const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    if (probe + alen > l3_buf_bytes) { fits = false; break; }
                    probe += alen;
                }
                if (fits) {
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        const size_t sb = st.desc.slice_bytes[c];
                        const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                        const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                        const size_t   lead = (size_t) (foff - aoff);
                        const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                        append_split_dio_reqs(dio_reqs, st.direct_file_idx[c], aoff, alen, lead + sb, h_l3_buf + l3_off, 0);
                        eptrs[u].comp[c] = h_l3_buf + l3_off + lead;
                        l3_off += alen;
                    }
                    eptrs[u].from_l3 = true;
                    need_dio = true;
                    continue;
                }
            }
#endif
            // Direct stock host_data pointer (UVA mode or mmap fallback) — ZERO copy, ZERO repack!
            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                eptrs[u].comp[c] = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e * st.desc.slice_bytes[c];
            }
        }

#ifdef __linux__
        if (need_dio && !dio_reqs.empty()) {
            if (dio_ring->read_batch(dio_reqs.data(), dio_reqs.size())) {
                uint64_t l3_bytes = 0;
                for (int32_t u = 0; u < n_cpu_unique; ++u) {
                    if (eptrs[u].from_l3) l3_bytes += st.expert_total_bytes;
                }
                if (p_dio_reads) p_dio_reads->fetch_add((uint64_t) dio_reqs.size(), std::memory_order_relaxed);
                if (p_dio_bytes) p_dio_bytes->fetch_add(l3_bytes, std::memory_order_relaxed);
            } else {
                for (int32_t u = 0; u < n_cpu_unique; ++u) {
                    if (!eptrs[u].from_l3) continue;
                    const int32_t e = slot->cpu_expert[u];
                    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                        eptrs[u].comp[c] = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e * st.desc.slice_bytes[c];
                    }
                    eptrs[u].from_l3 = false;
                }
            }
        }
#endif

        // Snapshot route->unique mapping once so inner loop has fast local access.
        int32_t u_route_cnt[k_hybrid_max_routes] = {};
        uint8_t u_routes[k_hybrid_max_routes][k_hybrid_max_batch * 2];
        for (int32_t r = 0; r < n_cpu_routes; ++r) {
            const int32_t u = (int32_t) slot->route_unique_idx[r];
            if (u >= 0 && u < n_cpu_unique && u_route_cnt[u] < (k_hybrid_max_batch * 2)) {
                u_routes[u][u_route_cnt[u]++] = (uint8_t) r;
            }
        }

        // 2) Execute zero-repack multi-threaded batched AVX2+FMA+F16C FFN across ALL UNIQUE cold experts
        //    in just 3 total thread-pool barriers (down from 3*n_cpu_unique = 18-36 barriers/layer!)
        //    with CCD-local 2-group partitioning when >= 2 experts and >= 8 threads, plus parallel Q8 quantize!
        const int32_t uop   = slot->unary_op;
        const float   limit = slot->swiglu_limit;
        const bool unary_only = (fused_ug && uop == GGML_UNARY_OP_RELU);

        struct cpu_exp_job {
            int32_t      u;
            int32_t      rc;
            int32_t      n_tu;
            int32_t      toks[k_hybrid_max_batch];
            int32_t      tok_to_col[k_hybrid_max_batch];
            const void * ptr_up;
            const void * ptr_gate;
            const void * ptr_down;
            const void * bx_up;
            const void * bx_gate;
            size_t       vec_off;   // offset in units of (n_ff floats / qpar_stride bytes)
            size_t       y_off;     // offset in units of n_embd floats into tmp_y (if !direct_single)
            bool         direct_single;
            float      * dst_y;
        };
        cpu_exp_job jobs[k_hybrid_max_routes];
        int32_t n_jobs = 0;
        size_t total_vecs = 0;
        size_t total_y_vecs = 0;
        size_t total_batch_qx = 0;

        for (int32_t u = 0; u < n_cpu_unique; ++u) {
            const int32_t rc = u_route_cnt[u];
            if (rc <= 0) continue;
            if (eptrs[u].comp[0] == nullptr) {
                for (int32_t ri = 0; ri < rc; ++ri) {
                    const int32_t r = (int32_t) u_routes[u][ri];
                    std::memset(slot->y_out + (size_t) r * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
                }
                continue;
            }
            const uint8_t tmask = slot->cpu_tok_mask[u];
            cpu_exp_job & jb = jobs[n_jobs];
            jb.u = u;
            jb.rc = rc;
            for (int32_t t = 0; t < k_hybrid_max_batch; ++t) jb.tok_to_col[t] = -1;
            jb.n_tu = 0;
            for (int32_t t = 0; t < n_tokens; ++t) {
                if ((tmask & (1u << t)) != 0u) {
                    jb.tok_to_col[t] = jb.n_tu;
                    jb.toks[jb.n_tu++] = t;
                }
            }
            if (jb.n_tu <= 0) continue;

            jb.ptr_up   = unary_only
                ? eptrs[u].comp[0]
                : (fused_ug ? (eptrs[u].comp[0] + (size_t) n_ff * gate_stride) : eptrs[u].comp[0]);
            jb.ptr_gate = unary_only
                ? nullptr
                : (fused_ug ? eptrs[u].comp[0] : eptrs[u].comp[1]);
            jb.ptr_down = fused_ug ? eptrs[u].comp[1] : eptrs[u].comp[2];
            jb.vec_off  = total_vecs;
            total_vecs += (size_t) jb.n_tu;
            jb.direct_single = (jb.n_tu == 1 && rc == 1);
            if (!jb.direct_single) {
                jb.y_off = total_y_vecs;
                total_y_vecs += (size_t) jb.n_tu;
            } else {
                jb.y_off = 0;
            }
            if (jb.n_tu > 1) {
                total_batch_qx += (size_t) jb.n_tu;
            }
            n_jobs++;
        }

        if (n_jobs > 0) {
            if (tmp_up.size()   < total_vecs * (size_t) n_ff) tmp_up.resize(total_vecs * (size_t) n_ff);
            if (!unary_only && tmp_gate.size() < total_vecs * (size_t) n_ff) tmp_gate.resize(total_vecs * (size_t) n_ff);
            if (tmp_par.size()  < total_vecs * (size_t) n_ff) tmp_par.resize(total_vecs * (size_t) n_ff);
            if (q_par.size()    < total_vecs * qpar_stride)   q_par.resize(total_vecs * qpar_stride);
            if (total_y_vecs > 0 && tmp_y.size() < total_y_vecs * (size_t) n_embd) {
                tmp_y.resize(total_y_vecs * (size_t) n_embd);
            }
            if (total_batch_qx > 0) {
                if (batch_qx_up.size() < total_batch_qx * qx_up_stride) {
                    batch_qx_up.resize(total_batch_qx * qx_up_stride);
                }
                if (typeB_gate != typeB_up && batch_qx_gate.size() < total_batch_qx * qx_gate_stride) {
                    batch_qx_gate.resize(total_batch_qx * qx_gate_stride);
                }
            }

            size_t bqx_cur = 0;
            for (int32_t ji = 0; ji < n_jobs; ++ji) {
                cpu_exp_job & jb = jobs[ji];
                jb.dst_y = jb.direct_single
                    ? (slot->y_out + (size_t) u_routes[jb.u][0] * (size_t) n_embd)
                    : (tmp_y.data() + jb.y_off * (size_t) n_embd);
                if (jb.n_tu == 1) {
                    const int32_t t0 = jb.toks[0];
                    jb.bx_up   = q_x_up.data() + (size_t) t0 * qx_up_stride;
                    jb.bx_gate = (typeB_gate == typeB_up)
                        ? jb.bx_up
                        : (q_x_gate.data() + (size_t) t0 * qx_gate_stride);
                } else {
                    uint8_t * dst_bu = batch_qx_up.data() + bqx_cur * qx_up_stride;
                    uint8_t * dst_bg = (typeB_gate != typeB_up) ? (batch_qx_gate.data() + bqx_cur * qx_gate_stride) : nullptr;
                    for (int32_t ti = 0; ti < jb.n_tu; ++ti) {
                        const int32_t t = jb.toks[ti];
                        std::memcpy(dst_bu + (size_t) ti * qx_up_stride,
                                    q_x_up.data() + (size_t) t * qx_up_stride, qx_up_stride);
                        if (dst_bg) {
                            std::memcpy(dst_bg + (size_t) ti * qx_gate_stride,
                                        q_x_gate.data() + (size_t) t * qx_gate_stride, qx_gate_stride);
                        }
                    }
                    jb.bx_up   = dst_bu;
                    jb.bx_gate = dst_bg ? dst_bg : dst_bu;
                    bqx_cur += (size_t) jb.n_tu;
                }
            }

            // Partition threads into CCD-local groups when >= 2 experts and >= 8 threads so each
            // expert stays inside local L3 caches (2 groups on 8-24 threads; up to 8 CCD groups on 32-64+ cores).
            const int n_groups = (n_jobs < 2 || n_threads < 8)
                ? 1
                : (n_threads <= 24 ? 2 : std::min<int>(n_jobs, std::min<int>(8, std::max<int>(2, n_threads / 8))));
            const int grp_base = n_threads / n_groups;
            const int grp_rem  = n_threads % n_groups;
            auto map_group = [&](int ith, int & my_g, int & g_ith, int & g_nth) {
                if (n_groups <= 1) {
                    my_g  = 0;
                    g_ith = ith;
                    g_nth = n_threads;
                    return;
                }
                const int big_cut = grp_rem * (grp_base + 1);
                if (ith < big_cut) {
                    my_g  = ith / (grp_base + 1);
                    g_ith = ith % (grp_base + 1);
                    g_nth = grp_base + 1;
                } else {
                    const int rem_i = ith - big_cut;
                    my_g  = grp_rem + rem_i / grp_base;
                    g_ith = rem_i % grp_base;
                    g_nth = grp_base;
                }
            };

            // Barrier 1: All experts up (+ gate) GEMV/GEMM
            run_parallel([&](int ith, int /*nth*/) {
                int my_g = 0, g_ith = 0, g_nth = 1;
                map_group(ith, my_g, g_ith, g_nth);
                for (int32_t ji = 0; ji < n_jobs; ++ji) {
                    if (n_groups > 1 && (ji % n_groups) != my_g) continue;
                    const cpu_exp_job & jb = jobs[ji];
                    float * out_u = tmp_up.data() + jb.vec_off * (size_t) n_ff;
                    cpu_gemm_row_range(n_ff, jb.n_tu, n_embd, up_t, jb.ptr_up, up_stride,
                                       typeB_up, jb.bx_up, qx_up_stride, out_u, n_ff, g_ith, g_nth);
                    if (!unary_only) {
                        float * out_g = tmp_gate.data() + jb.vec_off * (size_t) n_ff;
                        cpu_gemm_row_range(n_ff, jb.n_tu, n_embd, gate_t, jb.ptr_gate, gate_stride,
                                           typeB_gate, jb.bx_gate, qx_gate_stride, out_g, n_ff, g_ith, g_nth);
                    }
                }
            });

            // Barrier 2: Fused parallel Activation + block-aligned Q8 quantization across all (expert, tok) vectors!
            // NOTE: GGML_TYPE_Q8_{0,1,2}_X4 pack 4 consecutive QK8_* (128) elements into interleaved
            //       block_q8_*_x4 superblocks, with only the final (< 4 blocks) tail stored unpacked.
            //       Quantizing 1 block (32 elems) at a time yields nb4 = 0 and corrupts iqk_mul_mat!
            //       Always chunk by superblock multiples (4 * blck_down = 128) for X4 types so full
            //       superblocks and any partial tail (< 128) match whole-row quantization bit-for-bit.
            const bool is_q8_x4_down =
                (typeB_down == GGML_TYPE_Q8_0_X4 ||
                 typeB_down == GGML_TYPE_Q8_1_X4 ||
                 typeB_down == GGML_TYPE_Q8_2_X4);
            const bool is_block_indep_down =
                (typeB_down == GGML_TYPE_F32 ||
                 typeB_down == GGML_TYPE_F16 ||
                 typeB_down == GGML_TYPE_BF16 ||
                 typeB_down == GGML_TYPE_Q8_0 ||
                 typeB_down == GGML_TYPE_Q8_1 ||
                 typeB_down == GGML_TYPE_Q8_K ||
                 typeB_down == GGML_TYPE_Q8_K16 ||
                 typeB_down == GGML_TYPE_Q8_K32 ||
                 typeB_down == GGML_TYPE_Q8_K64 ||
                 typeB_down == GGML_TYPE_Q8_K128 ||
                 is_q8_x4_down);
            const int32_t raw_blck = (typeB_down == GGML_TYPE_F32 || typeB_down == GGML_TYPE_F16 || typeB_down == GGML_TYPE_BF16)
                ? 32 : (int32_t) ggml_blck_size(typeB_down);
            const size_t raw_ts = (typeB_down == GGML_TYPE_F32) ? (32u * sizeof(float))
                : (typeB_down == GGML_TYPE_F16 || typeB_down == GGML_TYPE_BF16) ? (32u * sizeof(uint16_t))
                : ggml_type_size(typeB_down);
            const int32_t blck_down = is_q8_x4_down ? (raw_blck * 4) : raw_blck;
            const size_t  ts_down   = is_q8_x4_down ? (raw_ts * 4u)  : raw_ts;
            const bool can_block_par = is_block_indep_down && raw_blck > 0 && (n_ff % raw_blck) == 0 &&
                (is_q8_x4_down || (n_ff % blck_down) == 0);
            const int32_t n_blocks_per_vec = can_block_par ? ((n_ff + blck_down - 1) / blck_down) : 1;
            const int32_t total_work_units = (int32_t) total_vecs * n_blocks_per_vec;

            run_parallel([&](int ith, int nth) {
                const int32_t per = (total_work_units + nth - 1) / nth;
                const int32_t w0  = ith * per;
                const int32_t w1  = std::min<int32_t>(total_work_units, w0 + per);
                for (int32_t w = w0; w < w1; ++w) {
                    const int32_t vec_idx = w / n_blocks_per_vec;
                    const int32_t blk_idx = w % n_blocks_per_vec;
                    const int32_t elem_off = can_block_par ? (blk_idx * blck_down) : 0;
                    const int32_t elem_cnt = can_block_par ? std::min<int32_t>(blck_down, n_ff - elem_off) : n_ff;
                    const size_t  base_f   = (size_t) vec_idx * (size_t) n_ff + (size_t) elem_off;
                    for (int32_t k = 0; k < elem_cnt; ++k) {
                        const size_t idx = base_f + (size_t) k;
                        float v = tmp_up[idx];
                        float res = 0.0f;
                        if (unary_only) {
                            if (limit >= 1e-6f && limit < 1e20f) {
                                v = limit * std::tanh(v / limit);
                            }
                            res = v > 0.0f ? (v * v) : 0.0f;
                        } else {
                            float g = tmp_gate[idx];
                            if (uop == GGML_UNARY_OP_SILU) {
                                g = g / (1.0f + std::exp(-g));
                                g = std::min(g, limit);
                                res = std::max(-limit, std::min(limit, v)) * g;
                            } else if (uop == GGML_UNARY_OP_GELU) {
                                constexpr float GELU_COEF_A    = 0.044715f;
                                constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                                res = 0.5f * g * v * (1.0f + std::tanh(SQRT_2_OVER_PI * g * (1.0f + GELU_COEF_A * g * g)));
                            } else if (uop == GGML_UNARY_OP_RELU) {
                                res = std::max(g, 0.0f) * v;
                            } else { // GGML_UNARY_OP_SWIGLU_OAI
                                constexpr float alpha = 1.702f;
                                constexpr float oai_l = 7.0f;
                                g = std::min(g, oai_l);
                                v = std::max(std::min(v, oai_l), -oai_l);
                                res = g / (1.0f + std::exp(-g * alpha)) * (1.0f + v);
                            }
                        }
                        tmp_par[idx] = res;
                    }
                    uint8_t * dst_q = q_par.data() + (size_t) vec_idx * qpar_stride +
                        (can_block_par ? ((size_t) blk_idx * ts_down) : 0u);
                    quantize_f32_into(tmp_par.data() + base_f, elem_cnt, typeB_down, dst_q);
                }
            });

            // Barrier 3: All experts down GEMV/GEMM (matching the same CCD group assignment!)
            run_parallel([&](int ith, int /*nth*/) {
                int my_g = 0, g_ith = 0, g_nth = 1;
                map_group(ith, my_g, g_ith, g_nth);
                for (int32_t ji = 0; ji < n_jobs; ++ji) {
                    if (n_groups > 1 && (ji % n_groups) != my_g) continue;
                    const cpu_exp_job & jb = jobs[ji];
                    const uint8_t * qp = q_par.data() + jb.vec_off * qpar_stride;
                    cpu_gemm_row_range(n_embd, jb.n_tu, n_ff, down_t, jb.ptr_down, down_stride,
                                       typeB_down, qp, qpar_stride, jb.dst_y, n_embd, g_ith, g_nth);
                }
            });

            for (int32_t ji = 0; ji < n_jobs; ++ji) {
                const cpu_exp_job & jb = jobs[ji];
                if (!jb.direct_single) {
                    for (int32_t ri = 0; ri < jb.rc; ++ri) {
                        const int32_t r  = (int32_t) u_routes[jb.u][ri];
                        const int32_t t  = (int32_t) slot->route_tok[r];
                        const int32_t ti = (t >= 0 && t < k_hybrid_max_batch) ? jb.tok_to_col[t] : -1;
                        if (ti >= 0) {
                            std::memcpy(slot->y_out + (size_t) r * (size_t) n_embd,
                                        jb.dst_y + (size_t) ti * (size_t) n_embd,
                                        (size_t) n_embd * sizeof(float));
                        }
                    }
                }
            }
        }

        // Snapshot expert IDs BEFORE releasing the GPU so the next layer cannot overwrite slot->cpu_expert!
        int32_t cpu_experts_snap[k_hybrid_max_routes] = {};
        for (int32_t u = 0; u < n_cpu_unique; ++u) {
            cpu_experts_snap[u] = slot->cpu_expert[u];
        }

        // Release GPU FIRST (minimum critical-path latency!), then unpin L2 slots / opportunistically cache L3!
        std::atomic_thread_fence(std::memory_order_release);
        ese_atomic_store_u32_release(&slot->done_flag, 1u);

        cpu_experts_run.fetch_add((uint64_t) n_cpu_unique, std::memory_order_relaxed);
        cpu_routes_run.fetch_add((uint64_t) n_cpu_routes, std::memory_order_relaxed);
        cpu_bytes_saved.fetch_add((uint64_t) n_cpu_unique * st.expert_total_bytes, std::memory_order_relaxed);

        if (has_l2) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            for (int32_t u = 0; u < n_cpu_unique; ++u) {
                const int32_t s2 = eptrs[u].l2_pinned_slot;
                if (s2 >= 0 && (uint32_t) s2 < st.l2.pool->slot_cpu_pin.size() && st.l2.pool->slot_cpu_pin[(size_t) s2] > 0u) {
                    st.l2.pool->slot_cpu_pin[(size_t) s2]--;
                } else if (eptrs[u].from_l3 && st.l2.pool->used_slots < st.l2.pool->n_slots) {
                    // Populate empty L2 slots with freshly read L3 cold experts so repeat hits stay in RAM!
                    (void) st.l2.insert_locked(cpu_experts_snap[u], eptrs[u].comp, st.desc.slice_bytes,
                                               st.desc.n_components, /*allow_sync=*/false, ds.device, nullptr, false);
                }
            }
        }
    }

    void master_loop() {
#ifdef __linux__
        (void) ::prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        if (!phys_cpu_ids.empty()) {
            pin_current_thread_to_cpu(phys_cpu_ids[0]);
        }
        if (direct_io_on && !worker_dio_fds.empty() && h_l3_buf != nullptr) {
            auto r = std::make_unique<direct_io_uring_ctx>();
            if (r->init(worker_dio_fds, 128u, /*single_issuer=*/true)) {
                std::vector<struct iovec> iovs = { { h_l3_buf, l3_buf_bytes } };
                (void) r->register_buffers(iovs);
                dio_ring = std::move(r);
            } else {
                direct_io_on = false;
            }
        }
#endif
        master_ready.store(true, std::memory_order_release);
        int idle = 0;
        while (!stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            if (prefill_job_t * pj = prefill_job.exchange(nullptr, std::memory_order_acq_rel)) {
                service_prefill(*pj);
                prefill_done.store(true, std::memory_order_release);
                did_work = true;
            }
            for (int dev : active_devs) {
                dev_state & ds = devs[dev];
                const uint32_t cur_seq = ese_atomic_load_u32_acquire(&ds.h_slot->req_seq);
                if (cur_seq != ds.last_seq) {
                    ds.last_seq = cur_seq;
                    service_hybrid(ds);
                    did_work = true;
                }
            }
            if (did_work) {
                idle = 0;
            } else {
                idle++;
                if (idle < 80000) {
                    ese_cpu_pause();
                } else if (idle < 100000) {
#ifdef __linux__
                    ::sched_yield();
#else
                    std::this_thread::yield();
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    ~hybrid_cpu_worker() {
        stop.store(true, std::memory_order_release);
        if (master_thread.joinable()) master_thread.join();
        for (auto & t : pool_threads) {
            if (t.joinable()) t.join();
        }
#ifdef __linux__
        dio_ring.reset();
#endif
        if (h_l3_buf != nullptr) {
            std::free(h_l3_buf);
            h_l3_buf = nullptr;
        }
        if (h_pf_src1 != nullptr)    { (void) cudaFreeHost(h_pf_src1);    h_pf_src1 = nullptr; }
        if (h_pf_ids != nullptr)     { (void) cudaFreeHost(h_pf_ids);     h_pf_ids = nullptr; }
        if (h_pf_out != nullptr)     { (void) cudaFreeHost(h_pf_out);     h_pf_out = nullptr; }
        if (h_pf_dst_idx != nullptr) { (void) cudaFreeHost(h_pf_dst_idx); h_pf_dst_idx = nullptr; }
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
            dev_state & ds = devs[dev];
            if (ds.device < 0) continue;
            ggml_cuda_set_device(ds.device);
            if (ds.ev_pf_h2d_done != nullptr) {
                (void) cudaEventDestroy(ds.ev_pf_h2d_done);
                ds.ev_pf_h2d_done = nullptr;
            }
            if (ds.d_req_seq != nullptr) {
                (void) cudaFree(ds.d_req_seq);
                ds.d_req_seq = nullptr;
            }
            if (ds.h_slot != nullptr) {
                (void) cudaFreeHost(ds.h_slot);
                ds.h_slot = nullptr;
            }
        }
    }
};

} // namespace

struct ggml_cuda_gpu_expert_cache {
    std::vector<gpu_expert_layer_state> layers;
    std::vector<int32_t>                layer_to_entry;
    std::vector<pinned_host_span>       pinned_spans;
    uint64_t                            pinned_host_bytes = 0;
    uint64_t                            vram_meta_bytes   = 0;
    uint64_t                            prefill_chunks    = 0;
    uint64_t                            prefill_stream_bytes         = 0;
    uint64_t                            prefill_resident_saved_bytes = 0;
    uint32_t                            policy            = GGML_GPU_EXPERT_POLICY_LRU;

    // 3-tier Over-RAM Bounce-Buffer streaming state (used when model experts exceed host RAM).
    // Events are tracked per CUDA device so multi-GPU Over-RAM streaming never records a cross-device event!
    bool                              uva_mode            = true;
    bool                              direct_io_enabled   = false;
    uint8_t                         * h_bounce_buf[2]     = { nullptr, nullptr };
    size_t                            bounce_half_bytes   = 0;
    cudaEvent_t                       ev_bounce_h2d[GGML_CUDA_MAX_DEVICES][2]    = {};
    bool                              bounce_in_flight[GGML_CUDA_MAX_DEVICES][2] = {};
    int                               bounce_owner_dev[2] = { -1, -1 };
    int                               bounce_cur          = 0;
    std::atomic<uint64_t>             host_p2p_hits{0};
    std::atomic<uint64_t>             host_p2p_bytes{0};
    std::atomic<uint64_t>             direct_io_reads{0};
    std::atomic<uint64_t>             direct_io_bytes{0};
    std::atomic<uint64_t>             l2_ram_hits{0};
    std::atomic<uint64_t>             l2_ram_hit_bytes{0};
    std::atomic<uint64_t>             l2_ram_misses{0};
    std::atomic<uint64_t>             l2_victim_writes{0};
    std::atomic<uint64_t>             l2_victim_bytes{0};
    std::atomic<uint64_t>             l2_cross_prefetches{0};
    std::atomic<uint64_t>             l2_cross_prefetch_hits{0};
    uint64_t                          l2_ram_capacity_bytes = 0;
    uint32_t                          l2_ram_slots_total    = 0;
    std::vector<std::unique_ptr<l2_ram_pool>> l2_pools;
    int32_t                         * h_bounce_meta       = nullptr; // [1 + 3 * GGML_GPU_EXPERT_MAX_EXPERTS]
    int32_t                         * h_prefill_bounds    = nullptr; // [GGML_GPU_EXPERT_MAX_EXPERTS + 1]
    std::atomic<bool>                 vram_draft_only{false};
    int32_t                         * h_vram_draft_only   = nullptr; // mapped pinned flag for CUDA Graphs
    int32_t                         * d_vram_draft_only[GGML_CUDA_MAX_DEVICES] = {};
    std::unique_ptr<bounce_copy_pool> bounce_pool;
    std::vector<bounce_copy_task>     bounce_tasks;
    std::vector<direct_io_req>        dio_reqs;
    std::vector<bounce_h2d_span>      dio_h2d;
    std::unique_ptr<bounce_prefetch_worker> pf_worker;
    std::unique_ptr<bounce_mailbox_worker>  mailbox_worker;
    std::unique_ptr<hybrid_cpu_worker>      hybrid_worker;
#ifdef __linux__
    std::vector<int>                  dio_fds;
    std::unique_ptr<direct_io_uring_ctx> dio_ring;
#endif
};

bool ggml_cuda_gpu_expert_cache_is_graph_safe(
        const struct ggml_cuda_gpu_expert_cache * cache) {
    return cache == nullptr || cache->uva_mode || cache->mailbox_worker != nullptr;
}

bool ggml_cuda_gpu_expert_step_is_graph_safe(const ggml_gpu_expert_step & step) {
    if (step.cache == nullptr) {
        return true;
    }
    const ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx >= 0 && (size_t) step.layer_idx < cache->layer_to_entry.size()) {
        const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
        if (entry >= 0 && (size_t) entry < cache->layers.size()) {
            const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
            if (st.vram_preloaded_full && st.desc.n_slots >= st.desc.n_expert) {
                return true;
            }
        }
    }
    return ggml_cuda_gpu_expert_cache_is_graph_safe(cache);
}

namespace {

static void ensure_bounce_half_idle(ggml_cuda_gpu_expert_cache * cache, int half, int cur_dev) {
    const int prev_dev = cache->bounce_owner_dev[half];
    if (prev_dev >= 0 && prev_dev < GGML_CUDA_MAX_DEVICES && cache->bounce_in_flight[prev_dev][half]) {
        if (prev_dev != cur_dev) {
            ggml_cuda_set_device(prev_dev);
        }
        CUDA_CHECK(cudaEventSynchronize(cache->ev_bounce_h2d[prev_dev][half]));
        cache->bounce_in_flight[prev_dev][half] = false;
        cache->bounce_owner_dev[half] = -1;
        if (prev_dev != cur_dev) {
            ggml_cuda_set_device(cur_dev);
        }
    }
    if (cur_dev >= 0 && cur_dev < GGML_CUDA_MAX_DEVICES && cache->ev_bounce_h2d[cur_dev][half] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&cache->ev_bounce_h2d[cur_dev][half], cudaEventDisableTiming));
    }
}

// Execute miss gather either via zero-sync UVA/P2P kernel (when all host experts are pinned)
// or via double-buffered pinned bounce staging (3-tier Over-RAM mode: VRAM <-> P2P <-> OS page cache / disk).
static void dispatch_gather_misses(
        ggml_cuda_gpu_expert_cache * cache,
        gpu_expert_layer_state & st,
        cudaStream_t stream,
        uint32_t gather_blocks,
        const ese_cond_capture & cond_cap = {},
        cudaEvent_t ug_done_event = nullptr) {
    if (cache->uva_mode) {
        gather_component_args cargs[GGML_GPU_EXPERT_MAX_COMPONENTS] = {};
        const bool has_peer = (st.n_peers > 0u && st.d_peer_expert_to_slot != nullptr);
        for (uint32_t c = 0; c < st.desc.n_components; ++c) {
            cargs[c].host_base   = reinterpret_cast<const uint8_t *>(st.dev_host_ptr[c]);
            for (int32_t p = 0; p < gpu_expert_layer_state::k_max_peers; ++p) {
                cargs[c].peer_bases[p] = (has_peer && (uint32_t) p < st.n_peers && st.peers[p].device >= 0)
                    ? reinterpret_cast<const uint8_t *>(st.peers[p].vram_data[c])
                    : nullptr;
            }
            cargs[c].vram_base   = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]);
            cargs[c].slice_bytes = st.desc.slice_bytes[c];
        }
        const int32_t * p_peer_map = has_peer ? st.d_peer_expert_to_slot : nullptr;
        unsigned long long * p_stats = st.d_stats;
        uint64_t exp_bytes = st.expert_total_bytes;
        if (ug_done_event != nullptr && st.desc.n_components >= 2u) {
            const uint32_t ug_end = st.desc.n_components - 1u;
            gpu_expert_gather_misses_uva_kernel<<<gather_blocks, k_gather_threads, 0, stream>>>(
                    st.d_n_misses,
                    st.d_miss_expert,
                    st.d_miss_slot,
                    p_peer_map,
                    p_stats,
                    exp_bytes,
                    0u,
                    ug_end,
                    cargs[0],
                    cargs[1],
                    cargs[2]);
            CUDA_CHECK(cudaEventRecord(ug_done_event, stream));
            gpu_expert_gather_misses_uva_kernel<<<gather_blocks, k_gather_threads, 0, stream>>>(
                    st.d_n_misses,
                    st.d_miss_expert,
                    st.d_miss_slot,
                    p_peer_map,
                    p_stats,
                    exp_bytes,
                    ug_end,
                    st.desc.n_components,
                    cargs[0],
                    cargs[1],
                    cargs[2]);
            return;
        }
        if (cond_cap.handle != 0ULL && cond_cap.graph != nullptr) {
            const int32_t * p_n_misses = st.d_n_misses;
            const int32_t * p_miss_e   = st.d_miss_expert;
            const int32_t * p_miss_s   = st.d_miss_slot;
            uint32_t        comp_begin = 0u;
            uint32_t        comp_end   = st.desc.n_components;
            void * kargs[] = {
                (void *) &p_n_misses,
                (void *) &p_miss_e,
                (void *) &p_miss_s,
                (void *) &p_peer_map,
                (void *) &p_stats,
                (void *) &exp_bytes,
                (void *) &comp_begin,
                (void *) &comp_end,
                (void *) &cargs[0],
                (void *) &cargs[1],
                (void *) &cargs[2],
            };
            if (ese_try_add_conditional_kernel_node(
                    stream, cond_cap,
                    dim3(gather_blocks), dim3(k_gather_threads), 0,
                    reinterpret_cast<void *>(&gpu_expert_gather_misses_uva_kernel),
                    kargs)) {
                return;
            }
        }
        gpu_expert_gather_misses_uva_kernel<<<gather_blocks, k_gather_threads, 0, stream>>>(
                st.d_n_misses,
                st.d_miss_expert,
                st.d_miss_slot,
                p_peer_map,
                p_stats,
                exp_bytes,
                0u,
                st.desc.n_components,
                cargs[0],
                cargs[1],
                cargs[2]);
        return;
    }

    // ESE v3.0 Graphed 3-Tier Lock-Free UVA Mailbox path (0 host syncs, 0 SM occupancy wait!):
    // Works identically inside unbroken CUDA Graphs AND eager streams!
    if (cache->mailbox_worker != nullptr &&
        st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES &&
        cache->mailbox_worker->devs[st.desc.device].active) {
        auto & ds = cache->mailbox_worker->devs[st.desc.device];
        const int32_t layer_entry = (int32_t) (&st - cache->layers.data());
        mailbox_vram_args vargs = {};
        vargs.n_components = st.desc.n_components;
        size_t cur_off = 0;
        for (uint32_t c = 0; c < st.desc.n_components; ++c) {
            cur_off = (cur_off + 63u) & ~(size_t) 63u;
            vargs.vram_base[c]   = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]);
            vargs.slice_bytes[c] = st.desc.slice_bytes[c];
            vargs.comp_off[c]    = cur_off;
            cur_off += st.desc.slice_bytes[c];
        }
        const bool want_evict = st.l2.active() && cache->mailbox_worker->exclusive_l2 &&
                                ds.dev_evict_staging != 0ULL && ds.evict_cap > 0;
        const int32_t ev_cap = want_evict ? ds.evict_cap : 0;
        const bool want_mp   = (ug_done_event != nullptr && st.desc.n_components >= 2u);

        // 1) Ring lock-free UVA doorbell FIRST so host NVMe io_uring starts immediately!
        //    (On all-hit layers, sets ug_done_flag=done_flag=1 with 0 host wakeup!)
        auto * dev_slot = reinterpret_cast<bounce_mailbox_slot *>(static_cast<uintptr_t>(ds.dev_slot_ptr));
        gpu_expert_mailbox_ring_kernel<<<1, k_resolve_threads, 0, stream>>>(
                st.d_n_misses,
                st.d_miss_expert,
                st.d_miss_slot,
                st.d_miss_evicted,
                st.d_expert_freq,
                ds.d_req_seq,
                dev_slot,
                layer_entry,
                (int32_t) st.desc.n_expert,
                (int32_t) st.desc.n_slots,
                ev_cap,
                want_mp ? 1u : 0u);

        // 2) Copy non-cold evicted L1 victims into mapped pinned staging OVERLAPPED with NVMe io_uring,
        //    strictly BEFORE gather overwrites the VRAM slots!
        if (want_evict) {
            const uint32_t ev_blocks = std::min<uint32_t>(gather_blocks, 16u);
            gpu_expert_evict_to_staging_kernel<<<ev_blocks, k_gather_threads, 0, stream>>>(
                    dev_slot,
                    reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(ds.dev_evict_staging)),
                    (int32_t) st.desc.n_slots,
                    ev_cap,
                    ds.evict_stride,
                    vargs);
            gpu_expert_evict_done_kernel<<<1, 1, 0, stream>>>(dev_slot);
        }

        // 3) SM-throttled non-temporal L1-bypassing UVA gather from P2P / L2 pinned RAM / fixed L3 staging!
        const int32_t safe_blocks = std::max<int32_t>(1, std::min<int32_t>(
                gather_blocks, ggml_cuda_info().devices[st.desc.device].nsm));
        if (want_mp) {
            const uint32_t ug_end = st.desc.n_components - 1u;
            if (!ese_try_stream_wait_value32_eq(stream, ds.dev_ug_done_flag_ptr, 1u)) {
                gpu_expert_mailbox_await_ug_fallback_kernel<<<1, 1, 0, stream>>>(dev_slot);
            }
            gpu_expert_gather_mailbox_uva_kernel<<<safe_blocks, k_gather_threads, 0, stream>>>(
                    dev_slot,
                    ds.d_gather_barrier,
                    vargs,
                    0u,
                    ug_end,
                    /*stage_idx=*/0u);
            CUDA_CHECK(cudaEventRecord(ug_done_event, stream));
            if (!ese_try_stream_wait_value32_eq(stream, ds.dev_done_flag_ptr, 1u)) {
                gpu_expert_mailbox_await_fallback_kernel<<<1, 1, 0, stream>>>(dev_slot);
            }
            gpu_expert_gather_mailbox_uva_kernel<<<safe_blocks, k_gather_threads, 0, stream>>>(
                    dev_slot,
                    ds.d_gather_barrier,
                    vargs,
                    ug_end,
                    st.desc.n_components,
                    /*stage_idx=*/1u);
            return;
        }

        if (!ese_try_stream_wait_value32_eq(stream, ds.dev_done_flag_ptr, 1u)) {
            gpu_expert_mailbox_await_fallback_kernel<<<1, 1, 0, stream>>>(dev_slot);
        }
        gpu_expert_gather_mailbox_uva_kernel<<<safe_blocks, k_gather_threads, 0, stream>>>(
                dev_slot,
                ds.d_gather_barrier,
                vargs,
                0u,
                st.desc.n_components,
                /*stage_idx=*/0u);
        return;
    }

    // Over-RAM Bounce-Buffer path: single-sync speculative D2H readback of n_misses +
    // top-K miss lists, followed by exclusive L1->L2 victim D2H writeback, direct P2P/L2 H2D,
    // and split 1 MiB io_uring O_DIRECT / striped memcpy for L3 misses.
    if (cache->vram_draft_only.load(std::memory_order_acquire)) {
        return;
    }
    int32_t * h_n_misses = cache->h_bounce_meta;
    int32_t * h_miss_e   = cache->h_bounce_meta + 1;
    int32_t * h_miss_s   = cache->h_bounce_meta + 1 + GGML_GPU_EXPERT_MAX_EXPERTS;
    int32_t * h_miss_ev  = cache->h_bounce_meta + 1 + 2 * GGML_GPU_EXPERT_MAX_EXPERTS;
    const int32_t k_fast = (int32_t) std::min<uint32_t>(st.desc.n_expert_used, st.desc.n_slots);

    CUDA_CHECK(cudaMemcpyAsync(h_n_misses, st.d_n_misses, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (k_fast > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_miss_e,  st.d_miss_expert,  (size_t) k_fast * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_miss_s,  st.d_miss_slot,    (size_t) k_fast * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_miss_ev, st.d_miss_evicted, (size_t) k_fast * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t n_misses = *h_n_misses;
    if (n_misses <= 0) {
        return;
    }
    const int32_t capped = std::min<int32_t>(n_misses, (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS);
    if (capped > k_fast) {
        const size_t rem = (size_t) (capped - k_fast);
        CUDA_CHECK(cudaMemcpyAsync(h_miss_e  + k_fast, st.d_miss_expert  + k_fast, rem * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_miss_s  + k_fast, st.d_miss_slot    + k_fast, rem * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_miss_ev + k_fast, st.d_miss_evicted + k_fast, rem * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Service peer-resident misses directly via P2P/D2D and L2-resident misses via
    // direct pinned-RAM PCIe H2D DMA (23.4 GB/s) without touching bounce or disk!
    int32_t host_miss_count = 0;
    const bool has_peer     = (st.n_peers > 0u && !st.h_peer_expert_to_slot.empty());
    const bool has_l2       = st.l2.active() && st.l2.mu != nullptr;
    const bool exclusive_l2 = has_l2 && is_l2_exclusive_enabled();

    // Exclusive L1->L2 Victim Cache Pass 1: queue async D2H of evicted L1 VRAM experts
    // BEFORE any H2D overwrites their VRAM slots (100% overlapped with L2 H2D & NVMe reads!).
    if (exclusive_l2) {
        uint8_t protect_e[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
        for (int32_t m = 0; m < capped; ++m) {
            const int32_t em = h_miss_e[m];
            if (em >= 0 && em < (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS) {
                protect_e[em] = 1u;
            }
        }
        std::lock_guard<std::mutex> lk(*st.l2.mu);
        for (int32_t m = 0; m < capped; ++m) {
            const int32_t e  = h_miss_e[m];
            const int32_t sl = h_miss_s[m];
            const int32_t ev = h_miss_ev[m];
            if (e < 0 || e >= (int32_t) st.desc.n_expert || sl < 0 || sl >= (int32_t) st.desc.n_slots) {
                continue;
            }
            if (ev < 0 || ev >= (int32_t) st.desc.n_expert) {
                continue;
            }
            if (has_peer && st.h_peer_expert_to_slot[(size_t) ev] >= 0) {
                continue;
            }
            if (st.l2.enqueue_victim_d2h_locked(ev, (uint32_t) sl, st.desc, /*stream_id=*/0,
                                                stream, /*allow_sync=*/false, protect_e)) {
                cache->l2_victim_writes.fetch_add(1u, std::memory_order_relaxed);
                cache->l2_victim_bytes.fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
            }
        }
    }

    for (int32_t m = 0; m < capped; ++m) {
        const int32_t e  = h_miss_e[m];
        const int32_t sl = h_miss_s[m];
        if (e < 0 || e >= (int32_t) st.desc.n_expert || sl < 0 || sl >= (int32_t) st.desc.n_slots) {
            continue;
        }
        int32_t pidx = -1, peer_s = -1;
        if (has_peer && gpu_expert_layer_state::decode_peer_packed(
                st.h_peer_expert_to_slot[(size_t) e], st.peers, st.n_peers, pidx, peer_s)) {
            const auto & pe = st.peers[pidx];
            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                const size_t sb = st.desc.slice_bytes[c];
                uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                const uint8_t * psrc = reinterpret_cast<const uint8_t *>(pe.vram_data[c]) + (size_t) peer_s * sb;
                if (pe.device == st.desc.device) {
                    CUDA_CHECK(cudaMemcpyAsync(vdst, psrc, sb, cudaMemcpyDeviceToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(vdst, st.desc.device, psrc, pe.device, sb, stream));
                }
            }
            cache->host_p2p_hits.fetch_add(1u, std::memory_order_relaxed);
            cache->host_p2p_bytes.fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
            continue;
        }
        if (has_l2) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            if (st.l2.try_hit_and_enqueue_locked(e, (uint32_t) sl, st.desc, /*stream_id=*/0,
                                                 stream, /*release_on_hit=*/exclusive_l2)) {
                cache->l2_ram_hits.fetch_add(1u, std::memory_order_relaxed);
                cache->l2_ram_hit_bytes.fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                continue;
            }
            cache->l2_ram_misses.fetch_add(1u, std::memory_order_relaxed);
        }
        h_miss_e[host_miss_count] = e;
        h_miss_s[host_miss_count] = sl;
        host_miss_count++;
    }
    if (host_miss_count <= 0) {
        return;
    }

    const size_t per_exp_budget = cache->direct_io_enabled
        ? (st.expert_total_bytes + (size_t) st.desc.n_components * 2u * k_dio_align)
        : st.expert_total_bytes;
    const int32_t batch_cap = (per_exp_budget > 0)
        ? std::max<int32_t>(1, (int32_t) (cache->bounce_half_bytes / per_exp_budget))
        : 1;
    const int dev = st.desc.device;
    const bool want_inclusive_l2 = has_l2 && !exclusive_l2;
    std::vector<std::array<const uint8_t *, GGML_GPU_EXPERT_MAX_COMPONENTS>> l2_ptrs;
    for (int32_t m0 = 0; m0 < host_miss_count; m0 += batch_cap) {
        const int32_t cnt = std::min<int32_t>(batch_cap, host_miss_count - m0);
        const int half = cache->bounce_cur;
        cache->bounce_cur ^= 1;
        ensure_bounce_half_idle(cache, half, dev);
        uint8_t * dst_bounce = cache->h_bounce_buf[half];

        if (want_inclusive_l2) {
            l2_ptrs.assign((size_t) cnt, { nullptr, nullptr, nullptr });
        }

        bool dio_done = false;
#ifdef __linux__
        if (cache->direct_io_enabled && cache->dio_ring != nullptr) {
            cache->dio_reqs.clear();
            cache->dio_h2d.clear();
            size_t buf_off = 0;
            bool can_dio = true;
            for (int32_t j = 0; j < cnt && can_dio; ++j) {
                const int32_t e  = h_miss_e[m0 + j];
                const int32_t sl = h_miss_s[m0 + j];
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    if (st.direct_file_idx[c] < 0) {
                        can_dio = false;
                        break;
                    }
                    const size_t   sb   = st.desc.slice_bytes[c];
                    const uint64_t foff = st.direct_file_off[c] + (uint64_t) e * (uint64_t) sb;
                    const uint64_t aoff = foff & ~(uint64_t) (k_dio_align - 1u);
                    const size_t   lead = (size_t) (foff - aoff);
                    const size_t   alen = (lead + sb + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    if (buf_off + alen > cache->bounce_half_bytes) {
                        can_dio = false;
                        break;
                    }
                    const int bidx = (dst_bounce == cache->h_bounce_buf[0]) ? 0 : 1;
                    append_split_dio_reqs(cache->dio_reqs, st.direct_file_idx[c], aoff, alen, lead + sb, dst_bounce + buf_off, bidx);
                    uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                    const uint8_t * psrc = dst_bounce + buf_off + lead;
                    cache->dio_h2d.push_back({ vdst, psrc, sb });
                    if (want_inclusive_l2) {
                        l2_ptrs[(size_t) j][c] = psrc;
                    }
                    buf_off += alen;
                }
            }
            if (can_dio && !cache->dio_reqs.empty() &&
                cache->dio_ring->read_batch(cache->dio_reqs.data(), cache->dio_reqs.size())) {
                uint64_t bytes_sum = 0;
                for (const auto & sp : cache->dio_h2d) {
                    CUDA_CHECK(cudaMemcpyAsync(sp.vdst, sp.hsrc, sp.nbytes, cudaMemcpyHostToDevice, stream));
                    bytes_sum += sp.nbytes;
                }
                cache->direct_io_reads.fetch_add((uint64_t) cache->dio_reqs.size(), std::memory_order_relaxed);
                cache->direct_io_bytes.fetch_add(bytes_sum, std::memory_order_relaxed);
                dio_done = true;
            }
        }
#endif
        if (!dio_done) {
            cache->bounce_tasks.clear();
            size_t off = 0;
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t e = h_miss_e[m0 + j];
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e * sb;
                    append_striped_copy_tasks(cache->bounce_tasks, dst_bounce + off, hsrc, sb);
                    if (want_inclusive_l2) {
                        l2_ptrs[(size_t) j][c] = dst_bounce + off;
                    }
                    off += sb;
                }
            }
            cache->bounce_pool->run(cache->bounce_tasks);
            off = 0;
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t sl = h_miss_s[m0 + j];
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) sl * sb;
                    CUDA_CHECK(cudaMemcpyAsync(vdst, dst_bounce + off, sb, cudaMemcpyHostToDevice, stream));
                    off += sb;
                }
            }
        }
        CUDA_CHECK(cudaEventRecord(cache->ev_bounce_h2d[dev][half], stream));
        cache->bounce_in_flight[dev][half] = true;
        cache->bounce_owner_dev[half] = dev;

        // Inclusive L2 fallback (only when ESE_EXPERT_L2_EXCLUSIVE=0)
        if (want_inclusive_l2) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            for (int32_t j = 0; j < cnt; ++j) {
                if (l2_ptrs[(size_t) j][0] == nullptr) continue;
                (void) st.l2.insert_locked(
                        h_miss_e[m0 + j], l2_ptrs[(size_t) j].data(),
                        st.desc.slice_bytes, st.desc.n_components, /*allow_sync=*/true);
            }
        }
    }
}

} // namespace

void ggml_cuda_gpu_expert_prepare_decode_handoff(
        const ggml_gpu_expert_step * steps,
        size_t n_steps,
        cudaStream_t compute_stream) {
    if (!steps || n_steps == 0) {
        return;
    }
    static const bool force_reseed = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_RESEED");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    static const bool disable_seed = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_SEED");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();

    for (size_t idx = 0; idx < n_steps; ++idx) {
        const ggml_gpu_expert_step & step = steps[idx];
        if (step.mode != GGML_GPU_EXPERT_STEP_DECODE || !step.cache) {
            continue;
        }
        ggml_cuda_gpu_expert_cache * cache = step.cache;
        if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
            continue;
        }
        const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
        if (entry < 0 || (size_t) entry >= cache->layers.size()) {
            continue;
        }
        gpu_expert_layer_state & st = cache->layers[(size_t) entry];
        if (!st.cache_dirty_from_prefill) {
            continue;
        }
        if (st.vram_preloaded_full) {
            st.cache_dirty_from_prefill = false;
            st.prefill_ubatch_seen      = 0;
            continue;
        }

        if (disable_seed) {
            gpu_expert_invalidate_cache_meta_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    st.d_expert_to_slot,
                    st.d_slot_to_expert,
                    st.d_slot_last_used,
                    st.d_slot_hits,
                    st.d_expert_freq,
                    st.d_slot_prefetched,
                    st.d_n_misses,
                    st.d_step_counter,
                    (int32_t) st.desc.n_expert,
                    (int32_t) st.desc.n_slots);
        } else if (force_reseed) {
            gpu_expert_invalidate_cache_meta_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    st.d_expert_to_slot,
                    st.d_slot_to_expert,
                    st.d_slot_last_used,
                    st.d_slot_hits,
                    st.d_expert_freq,
                    st.d_slot_prefetched,
                    st.d_n_misses,
                    st.d_step_counter,
                    (int32_t) st.desc.n_expert,
                    (int32_t) st.desc.n_slots);
            gpu_expert_seed_from_freq_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    st.d_prefill_freq,
                    st.d_expert_to_slot,
                    st.d_slot_to_expert,
                    st.d_slot_last_used,
                    st.d_slot_hits,
                    st.d_expert_freq,
                    st.d_slot_prefetched,
                    st.d_miss_expert,
                    st.d_miss_slot,
                    st.d_miss_evicted,
                    st.d_n_misses,
                    st.d_step_counter,
                    st.d_stats,
                    (int32_t) st.desc.n_expert,
                    (int32_t) st.desc.n_slots,
                    st.policy,
                    (int32_t) st.probation_slots,
                    st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u);
            dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks());
        } else {
            CUDA_CHECK(cudaMemcpyAsync(
                    st.d_prefill_slot_e,
                    st.prefill_slot_map_host.data(),
                    (size_t) st.desc.n_slots * sizeof(int32_t),
                    cudaMemcpyHostToDevice,
                    compute_stream));
            gpu_expert_adopt_prefill_slots_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    st.d_prefill_freq,
                    st.d_prefill_slot_e,
                    st.d_expert_to_slot,
                    st.d_slot_to_expert,
                    st.d_slot_last_used,
                    st.d_slot_hits,
                    st.d_expert_freq,
                    st.d_slot_prefetched,
                    st.d_n_misses,
                    st.d_step_counter,
                    st.d_stats,
                    (int32_t) st.desc.n_expert,
                    (int32_t) st.desc.n_slots,
                    (int32_t) st.prefill_R,
                    st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u);
            // In exclusive L1/L2 mode, detach experts adopted into L1 VRAM from L2 so decode
            // starts with 100% disjoint L1 & L2 capacity (zero duplicate pinned RAM slots).
            if (is_l2_exclusive_enabled() && st.l2.active() && st.l2.mu != nullptr) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                for (int32_t e : st.prefill_slot_map_host) {
                    if (e >= 0) {
                        st.l2.release_expert_locked(e);
                    }
                }
            }
        }
        st.cache_dirty_from_prefill = false;
        st.prefill_resident_valid   = false;
        st.prefill_res_in_flight    = false;
        st.prefill_prefetched_pp    = 0;
        st.prefill_ubatch_seen       = 0;
        st.prefill_freq_promoted     = false;
        st.prefill_freq_d2h_inflight = false;
        st.prefill_layout_ready      = false;
        st.l2_prefill_allow_valid    = false;
        st.l2_prefill_expanded       = false;
        if (st.l2.pool != nullptr && st.l2.mu != nullptr) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            st.l2.pool->n_prefill_layers_seen = 0u;
            std::fill(st.l2.pool->prefill_layer_seen.begin(), st.l2.pool->prefill_layer_seen.end(), uint8_t(0));
        }
    }
}

void ggml_cuda_gpu_expert_wait_prefetch_host(
        struct ggml_cuda_gpu_expert_cache * cache) {
    if (cache != nullptr && cache->pf_worker != nullptr) {
        cache->pf_worker->wait_idle();
    }
}

bool ggml_cuda_gpu_expert_prefetch_lookahead_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  ready_event,
        cudaEvent_t  done_event) {
    if (step.mode != GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD ||
        !step.cache || !step.ids_tensor || !step.ids_tensor->data ||
        step.ids_tensor->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    const bool bounce_async = !cache->uva_mode && cache->mailbox_worker == nullptr;
    if (bounce_async && cache->vram_draft_only.load(std::memory_order_acquire)) {
        return false;
    }
    if (bounce_async &&
        (cache->pf_worker == nullptr || aux_stream == nullptr || aux_stream == compute_stream ||
         ready_event == nullptr || done_event == nullptr)) {
        return false;
    }
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    // DDR bandwidth guardrail: when hybrid GPU+CPU miss-compute actively serves this layer,
    // skip speculative lookahead prefetching so PCIe DMA does not contend with AVX2 CPU GEMV.
    if (st.last_step_used_hybrid &&
        cache->hybrid_worker != nullptr &&
        st.desc.n_components == 3u &&
        step.device >= 0 && step.device < GGML_CUDA_MAX_DEVICES &&
        cache->hybrid_worker->devs[step.device].active) {
        return false;
    }
    const int32_t n_tok = (int32_t) std::min<uint32_t>(
            std::max<uint32_t>(1u, step.n_tokens),
            (uint32_t) GGML_GPU_EXPERT_MAX_BATCH);
    if (st.desc.n_slots >= st.desc.n_expert ||
        step.ids_tensor->ne[0] < (int64_t) st.desc.n_expert ||
        step.ids_tensor->ne[1] < (int64_t) n_tok) {
        return false;
    }

    const int la_mode   = get_lookahead_mode();
    const bool probe    = (la_mode == 2);
    const int32_t k_used_eff = (int32_t) (step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used);
    int32_t pred_k = get_lookahead_k((int32_t) st.desc.n_expert, k_used_eff, probe);
    if (n_tok > 1) {
        pred_k = std::min<int32_t>(
                std::min<int32_t>(k_max_pred_k, (int32_t) st.desc.n_expert),
                std::max<int32_t>(pred_k, n_tok * k_used_eff));
    }
    const int32_t max_pf = probe ? 0 : get_lookahead_max_pf(st.expert_total_bytes, step.ids_row_stride_elems);
    const float conf_thresh = get_lookahead_conf_thresh();
    const float l3_conf_thresh = get_lookahead_l3_conf_thresh();
    const uint8_t * d_l2_pres = (!cache->uva_mode && st.l2.active()) ? st.l2.d_present : nullptr;
    const int32_t use_lfu = is_lfu_slru_enabled() ? 1 : 0;

    const bool will_gather = (!probe && max_pf > 0);
    if (bounce_async && !will_gather) {
        return false;
    }
    const ese_cond_capture cond_cap = (will_gather && cache->uva_mode)
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    gpu_expert_prefetch_lookahead_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            reinterpret_cast<const float *>(step.ids_tensor->data),
            st.d_pred_ids,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_slot_prefetched,
            st.d_expert_freq,
            d_l2_pres,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            n_tok,
            pred_k,
            max_pf,
            conf_thresh,
            l3_conf_thresh,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes,
            use_lfu,
            probe ? 1 : 0,
            cond_cap.handle,
            (st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES)
                ? cache->d_vram_draft_only[st.desc.device] : nullptr);

    if (!will_gather) {
        return false;
    }

    if (bounce_async) {
        // Overlapped Async Bounce Lookahead: main thread enqueues tiny D2H of predicted
        // misses on aux_stream and wakes pf_worker, then IMMEDIATELY returns to queue
        // Attention on compute_stream while pf_worker runs victim D2H + L2 H2D + io_uring
        // O_DIRECT + cudaEventRecord(done_event) in parallel!
        cache->pf_worker->wait_idle();
        const int32_t clamped_pf = std::min<int32_t>(max_pf, k_max_pred_k);
        CUDA_CHECK(cudaEventRecord(ready_event, compute_stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ready_event, 0));
        int32_t * h_meta = cache->pf_worker->h_pf_meta;
        CUDA_CHECK(cudaMemcpyAsync(h_meta, st.d_n_misses, sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
        if (clamped_pf > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1, st.d_miss_expert,
                    (size_t) clamped_pf * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_slot,
                    (size_t) clamped_pf * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + 2 * GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_evicted,
                    (size_t) clamped_pf * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
        }
        cudaEvent_t ev_meta = cache->pf_worker->ensure_meta_event(st.desc.device);
        CUDA_CHECK(cudaEventRecord(ev_meta, aux_stream));
        cache->pf_worker->submit({ &st, aux_stream, done_event, /*ev_ug_done=*/nullptr, clamped_pf, /*is_demand=*/false });
        return true;
    }

    if (aux_stream != nullptr && aux_stream != compute_stream &&
        ready_event != nullptr && done_event != nullptr) {
        CUDA_CHECK(cudaEventRecord(ready_event, compute_stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ready_event, 0));
        dispatch_gather_misses(cache, st, aux_stream, get_overlap_gather_blocks(), cond_cap);
        CUDA_CHECK(cudaEventRecord(done_event, aux_stream));
        return true;
    }

    dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks(), cond_cap);
    return false;
}

static int32_t get_policy_d_max_misses() {
    static const int32_t val = []() -> int32_t {
        const char * e = std::getenv("ESE_EXPERT_POLICY_D_MAX_MISSES");
        if (e != nullptr && e[0] != '\0') {
            const int v = std::atoi(e);
            if (v > 0 && v <= 32) return (int32_t) v;
        }
        return 0;
    }();
    return val;
}

static int get_matrix_pipeline_mode() {
    static const int mode = []() {
        const char * e = std::getenv("ESE_EXPERT_MATRIX_PIPELINE");
        if (e != nullptr) {
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) {
                return 0;
            }
            if (std::strcmp(e, "force") == 0 || std::strcmp(e, "2") == 0) {
                return 2;
            }
        }
        return 1;
    }();
    return mode;
}

bool ggml_cuda_gpu_expert_is_matrix_pipelined(const ggml_gpu_expert_step & step) {
    const int mode = get_matrix_pipeline_mode();
    if (mode == 0 || !step.cache) {
        return false;
    }
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= step.cache->layer_to_entry.size()) return false;
    const int32_t entry = step.cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= step.cache->layers.size()) return false;
    const gpu_expert_layer_state & st = step.cache->layers[(size_t) entry];
    if (st.desc.n_components < 2u) return false;
    // Graphed 3-tier mailbox & UVA paths: single fused Pass-2 gather+compute beats splitting
    // NVMe io_uring & GPU gather into two barriers (+1.0 t/s on 3-GPU NemoChonk); keep 2-stage
    // opt-in via ESE_EXPERT_MATRIX_PIPELINE=force for ultra-large (>16 MiB) experts on slow PCIe.
    if (step.cache->mailbox_worker != nullptr &&
        st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES &&
        step.cache->mailbox_worker->devs[st.desc.device].active) {
        return mode >= 2;
    }
    if (step.cache->uva_mode) {
        return mode >= 2;
    }
    // Legacy non-graphed bounce pf_worker path:
    return step.cache->pf_worker != nullptr && step.cache->direct_io_enabled && st.store_file_idx < 0;
}

void ggml_cuda_gpu_expert_wait_ug_host(struct ggml_cuda_gpu_expert_cache * cache) {
    if (cache != nullptr && cache->pf_worker != nullptr) {
        cache->pf_worker->wait_ug_ready();
    }
}

static int get_transient_split_mode() {
    static const int cached = []() -> int {
        if (const char * e = std::getenv("ESE_EXPERT_TRANSIENT_SPLIT")) {
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
            if (std::strcmp(e, "2") == 0 || std::strcmp(e, "force") == 0) return 2;
        }
        return 1;
    }();
    return cached;
}

struct split_transient_layout {
    int32_t s_hot     = 0;
    int32_t w_trans   = 0;
    int32_t max_waves = 0;
};

static split_transient_layout compute_split_transient_layout(
        int32_t n_slots, int32_t n_expert, int32_t k_used, int32_t n_tokens) {
    split_transient_layout lay;
    if (n_slots < 4 || n_slots >= n_expert || k_used <= 0 || n_tokens < 2) {
        return lay;
    }
    const int32_t total_k = n_tokens * k_used;
    if (total_k <= 0 || total_k > (int32_t) GGML_GPU_EXPERT_MAX_TOPK) {
        return lay;
    }
    int32_t w_trans = std::max<int32_t>(k_used, n_slots / 4);
    const int32_t max_w = std::max<int32_t>(2, n_slots / 2);
    if (w_trans > max_w) {
        w_trans = max_w;
    }
    const int32_t s_hot = n_slots - w_trans;
    if (s_hot < 2 || w_trans < 1) {
        return lay;
    }
    const int32_t max_unique_misses = std::min<int32_t>(total_k, n_expert);
    lay.s_hot     = s_hot;
    lay.w_trans   = w_trans;
    lay.max_waves = (max_unique_misses + w_trans - 1) / w_trans;
    return lay;
}

static bool moe_step_supports_preserve_sentinel(
        const ggml_gpu_expert_step & step,
        const gpu_expert_layer_state & st,
        int32_t k_used) {
    const ggml_tensor * fnode = step.first_moe_node;
    const ggml_tensor * dnode = step.second_moe_node;
    if (!fnode || !dnode ||
        fnode->op != GGML_OP_MOE_FUSED_UP_GATE ||
        dnode->op != GGML_OP_MUL_MAT_ID ||
        fnode->src[0] == nullptr || fnode->src[2] == nullptr || fnode->src[3] == nullptr ||
        fnode->src[4] != nullptr || fnode->src[5] != nullptr ||
        dnode->src[0] == nullptr || dnode->src[1] != fnode || dnode->src[2] != fnode->src[3] ||
        fnode->type != GGML_TYPE_F32 || dnode->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * ids_t = fnode->src[3];
    const void * expected_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? step.remap_ids_tensor->data
        : static_cast<const void *>(st.desc.d_remap_ids);
    if (ids_t->type != GGML_TYPE_I32 || ids_t->data == nullptr || ids_t->data != expected_remap ||
        ids_t->ne[0] != (int64_t) k_used || ids_t->ne[1] != (int64_t) step.n_tokens ||
        ids_t->nb[0] != sizeof(int32_t) ||
        (step.n_tokens > 1u && ids_t->nb[1] != (size_t) k_used * sizeof(int32_t))) {
        return false;
    }
    const ggml_tensor * src0_1 = fnode->src[0];
    const ggml_tensor * src0_2 = fnode->src[1];
    const ggml_tensor * x_in   = fnode->src[2];
    const ggml_tensor * w_down = dnode->src[0];
    if (x_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_in) || x_in->data == nullptr ||
        x_in->ne[1] != 1 || x_in->ne[2] != (int64_t) step.n_tokens || x_in->ne[3] != 1) {
        return false;
    }
    if (src0_1->buffer == nullptr ||
        (src0_2 && src0_2->buffer == nullptr) ||
        x_in->buffer == nullptr ||
        ids_t->buffer == nullptr ||
        fnode->buffer == nullptr ||
        w_down->buffer == nullptr ||
        dnode->buffer == nullptr) {
        return false;
    }

    // Path A (n_tokens <= 8): Quantized batched MoE MMVQ preserves -2 rows untouched.
    if (step.n_tokens <= (uint32_t) MMVQ_MAX_BATCH_SIZE) {
        if (ggml_cuda_mmvq_moe_batched_supported(src0_1->type) &&
            (!src0_2 || src0_2->type == src0_1->type) &&
            ggml_cuda_mmvq_moe_batched_supported(w_down->type) &&
            (x_in->ne[0] % QK8_1) == 0 &&
            (fnode->ne[0] % QK8_1) == 0) {
            return true;
        }
        // Path B (n_tokens <= 8): Vectorized BF16/F16 fast MoE decode kernels preserve -2.
        const auto unary_op = (ggml_unary_op) fnode->op_params[0];
        if ((src0_1->type == GGML_TYPE_BF16 || src0_1->type == GGML_TYPE_F16) &&
            (!src0_2 || (src0_2->type == src0_1->type && src0_2->nb[1] == src0_1->nb[1] && src0_2->nb[2] == src0_1->nb[2])) &&
            (w_down->type == GGML_TYPE_BF16 || w_down->type == GGML_TYPE_F16) &&
            (unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_GELU ||
             unary_op == GGML_UNARY_OP_SWIGLU_OAI || (unary_op == GGML_UNARY_OP_RELU && src0_2 == nullptr)) &&
            (src0_1->ne[0] % 8) == 0 && (w_down->ne[0] % 8) == 0 &&
            src0_1->nb[0] == sizeof(uint16_t) && w_down->nb[0] == sizeof(uint16_t) &&
            x_in->nb[0] == sizeof(float) && fnode->nb[0] == sizeof(float) && dnode->nb[0] == sizeof(float) &&
            ((reinterpret_cast<uintptr_t>(src0_1->data) & 15u) == 0) &&
            (!src0_2 || ((reinterpret_cast<uintptr_t>(src0_2->data) & 15u) == 0)) &&
            ((reinterpret_cast<uintptr_t>(w_down->data) & 15u) == 0) &&
            ((src0_1->nb[1] & 15u) == 0) && ((src0_1->nb[2] & 15u) == 0) &&
            ((w_down->nb[1] & 15u) == 0) && ((w_down->nb[2] & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(x_in->data) & 15u) == 0) && ((x_in->nb[2] & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(fnode->data) & 15u) == 0) &&
            ((fnode->nb[1] & 15u) == 0) && ((fnode->nb[2] & 15u) == 0)) {
            return true;
        }
        return false;
    }

    // Path C (n_tokens = 9..GGML_GPU_EXPERT_MAX_BATCH): Quantized MMQ_ID (and MMVQ_MOE_GROUPED
    // for 9..16) only write active non-negative routes and leave all -2 rows of dnode untouched!
    if (step.n_tokens <= (uint32_t) GGML_GPU_EXPERT_MAX_BATCH &&
        st.desc.device >= 0 && st.desc.device < ggml_cuda_info().device_count &&
        ggml_is_quantized(src0_1->type) &&
        (!src0_2 || src0_2->type == src0_1->type) &&
        ggml_is_quantized(w_down->type)) {
        const int cc = ggml_cuda_info().devices[st.desc.device].cc;
        const bool mmq_ok =
            ggml_cuda_can_compute_row_ids(st.desc.device, (int) step.n_tokens) &&
            ggml_cuda_can_use_mmq_id(src0_1->type, cc, (int64_t) step.n_tokens) &&
            ggml_cuda_can_use_mmq_id(w_down->type, cc, (int64_t) step.n_tokens) &&
            ((int64_t) step.n_tokens <= 32LL * (int64_t) st.desc.n_slots);
        if (mmq_ok) {
            return true;
        }
        if (step.n_tokens <= 16u && ggml_cuda_mmvq_moe_grouped_enabled() &&
            k_used <= 16 && (int32_t) step.n_tokens * k_used <= 256 &&
            (int32_t) step.n_tokens * k_used <= 2 * (int32_t) st.desc.n_slots &&
            ggml_cuda_mmvq_moe_grouped_supported(src0_1->type) &&
            ggml_cuda_mmvq_moe_batched_supported(src0_1->type) &&
            ggml_cuda_mmvq_moe_grouped_supported(w_down->type) &&
            ggml_cuda_mmvq_moe_batched_supported(w_down->type) &&
            (x_in->ne[0] % QK8_1) == 0 && (fnode->ne[0] % QK8_1) == 0) {
            return true;
        }
    }
    return false;
}

int32_t ggml_cuda_gpu_expert_transient_wave_count(const ggml_gpu_expert_step & step) {
    const int mode = get_transient_split_mode();
    if (mode == 0 ||
        step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        step.n_tokens < 2u || step.n_tokens > (uint32_t) GGML_GPU_EXPERT_MAX_BATCH ||
        (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u ||
        !step.cache || !step.first_moe_node || !step.second_moe_node ||
        !step.ids_tensor || !step.ids_tensor->data) {
        return 0;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (!cache->uva_mode || cache->vram_draft_only.load(std::memory_order_acquire)) {
        return 0;
    }
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) return 0;
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) return 0;
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (st.vram_preloaded_full || st.desc.n_slots >= st.desc.n_expert ||
        st.d_remap_misses == nullptr || st.d_trans_orig_ids == nullptr ||
        st.d_trans_miss_experts == nullptr || st.d_trans_n_misses == nullptr) {
        return 0;
    }
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    if (k_used <= 0 || (int32_t) step.n_tokens * k_used > (int32_t) GGML_GPU_EXPERT_MAX_TOPK) {
        return 0;
    }
    const int32_t total_k = (int32_t) step.n_tokens * k_used;
    const bool high_pressure =
        mode == 2 ||
        total_k > (int32_t) st.desc.n_slots ||
        step.n_tokens >= 8u ||
        (step.n_tokens >= 4u && total_k * 2 > (int32_t) st.desc.n_slots);
    if (!high_pressure) {
        return 0;
    }
    if (!moe_step_supports_preserve_sentinel(step, st, k_used)) {
        return 0;
    }
    const split_transient_layout lay = compute_split_transient_layout(
            (int32_t) st.desc.n_slots, (int32_t) st.desc.n_expert, k_used, (int32_t) step.n_tokens);
    return lay.max_waves;
}

void ggml_cuda_gpu_expert_prepare_transient_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event) {
    if (step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        !step.cache || !step.ids_tensor || !step.ids_tensor->data) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) return;
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) return;
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride = (int32_t) (step.ids_row_stride_elems > 0u
            ? step.ids_row_stride_elems
            : (uint32_t) k_used);
    const split_transient_layout lay = compute_split_transient_layout(
            (int32_t) st.desc.n_slots, (int32_t) st.desc.n_expert, k_used, n_tok);
    if (lay.max_waves <= 0) {
        return;
    }
    st.prefill_resident_valid = false;
    st.last_step_used_hybrid  = false;

    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);
    int32_t * d_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? reinterpret_cast<int32_t *>(step.remap_ids_tensor->data)
        : st.desc.d_remap_ids;
    const int32_t use_lfu = is_lfu_slru_enabled() ? 1 : 0;
    const ese_cond_capture cond_cap = cache->uva_mode
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    gpu_expert_transient_plan_and_wave0_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            d_ids,
            d_remap,
            st.d_remap_misses,
            st.d_trans_orig_ids,
            st.d_trans_miss_experts,
            st.d_trans_n_misses,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_expert_freq,
            st.d_slot_prefetched,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            lay.s_hot,
            lay.w_trans,
            k_used,
            n_tok,
            row_stride,
            st.policy,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes,
            use_lfu,
            cond_cap.handle);

    const bool use_aux = (aux_stream != nullptr && aux_stream != compute_stream &&
                          route_event != nullptr && done_event != nullptr);
    if (use_aux) {
        CUDA_CHECK(cudaEventRecord(route_event, compute_stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, route_event, 0));
        if (!cache->uva_mode && cache->mailbox_worker == nullptr && cache->pf_worker != nullptr) {
            cache->pf_worker->wait_idle();
            const int32_t max_demand = std::min<int32_t>(
                    std::min<int32_t>(n_tok * k_used, (int32_t) st.desc.n_slots),
                    (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS);
            int32_t * h_meta = cache->pf_worker->h_pf_meta;
            CUDA_CHECK(cudaMemcpyAsync(h_meta, st.d_n_misses, sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            if (max_demand > 0) {
                CUDA_CHECK(cudaMemcpyAsync(h_meta + 1, st.d_miss_expert,
                        (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_slot,
                        (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + 2 * GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_evicted,
                        (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            }
            cudaEvent_t ev_meta = cache->pf_worker->ensure_meta_event(st.desc.device);
            CUDA_CHECK(cudaEventRecord(ev_meta, aux_stream));
            cache->pf_worker->submit({ &st, aux_stream, done_event, nullptr, max_demand, /*is_demand=*/true });
            return;
        }
        dispatch_gather_misses(cache, st, aux_stream, get_overlap_gather_blocks(), cond_cap);
        CUDA_CHECK(cudaEventRecord(done_event, aux_stream));
    } else {
        dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks(), cond_cap);
        if (done_event != nullptr) {
            CUDA_CHECK(cudaEventRecord(done_event, compute_stream));
        }
    }
}

void ggml_cuda_gpu_expert_prepare_transient_wave(
        const ggml_gpu_expert_step & step,
        int32_t wave_idx,
        cudaStream_t compute_stream) {
    if (wave_idx <= 0 || !step.cache) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) return;
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) return;
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const split_transient_layout lay = compute_split_transient_layout(
            (int32_t) st.desc.n_slots, (int32_t) st.desc.n_expert, k_used, n_tok);
    if (lay.max_waves <= 0 || wave_idx >= lay.max_waves) {
        return;
    }
    if (!cache->uva_mode && cache->mailbox_worker == nullptr && cache->pf_worker != nullptr) {
        cache->pf_worker->wait_idle();
    }
    const ese_cond_capture cond_cap = cache->uva_mode
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    gpu_expert_transient_wave_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            st.d_trans_orig_ids,
            st.d_trans_miss_experts,
            st.d_trans_n_misses,
            st.d_remap_misses,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            lay.s_hot,
            lay.w_trans,
            wave_idx,
            n_tok * k_used,
            st.expert_total_bytes,
            cond_cap.handle);

    dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks(), cond_cap);
}

int32_t ggml_cuda_gpu_expert_micro_pass_count(const ggml_gpu_expert_step & step) {
    if (step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        step.n_tokens <= 1u || step.n_tokens > (uint32_t) GGML_GPU_EXPERT_MAX_BATCH ||
        (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u ||
        !step.cache || !step.first_moe_node || !step.second_moe_node) {
        return 1;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) return 1;
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) return 1;
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (st.vram_preloaded_full || st.desc.n_slots >= st.desc.n_expert) {
        return 1;
    }
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    if (k_used <= 0 || (int32_t) step.n_tokens * k_used <= (int32_t) st.desc.n_slots) {
        return 1;
    }
    if (step.n_tokens > (uint32_t) MMVQ_MAX_BATCH_SIZE && !moe_step_supports_preserve_sentinel(step, st, k_used)) {
        return 1;
    }
    const int32_t tok_per_pass = std::max<int32_t>(1, (int32_t) st.desc.n_slots / k_used);
    return ((int32_t) step.n_tokens + tok_per_pass - 1) / tok_per_pass;
}

void ggml_cuda_gpu_expert_prepare_micro_pass(
        const ggml_gpu_expert_step & step,
        int32_t pass_idx,
        int32_t n_passes,
        cudaStream_t compute_stream) {
    if (!step.cache || !step.ids_tensor || !step.ids_tensor->data || n_passes <= 1) {
        ggml_cuda_gpu_expert_prepare(step, compute_stream);
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) return;
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) return;
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride = (int32_t) (step.ids_row_stride_elems > 0u ? step.ids_row_stride_elems : (uint32_t) k_used);
    const int32_t tok_per_pass = std::max<int32_t>(1, (int32_t) st.desc.n_slots / std::max<int32_t>(1, k_used));
    const int32_t t0 = std::min<int32_t>(n_tok, pass_idx * tok_per_pass);
    const int32_t t1 = std::min<int32_t>(n_tok, t0 + tok_per_pass);
    if (t0 >= t1) return;

    if (!st.vram_preloaded_full) {
        st.prefill_resident_valid = false;
    }
    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);
    int32_t * d_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? reinterpret_cast<int32_t *>(step.remap_ids_tensor->data)
        : st.desc.d_remap_ids;
    const int32_t use_lfu = is_lfu_slru_enabled() ? 1 : 0;
    const ese_cond_capture cond_cap = cache->uva_mode
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    gpu_expert_resolve_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            d_ids,
            d_remap,
            /*d_remap_misses=*/nullptr,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_expert_freq,
            st.d_slot_prefetched,
            st.d_pred_ids,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            k_used,
            n_tok,
            row_stride,
            st.policy,
            (int32_t) st.probation_slots,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes,
            use_lfu,
            /*probe_mode=*/0,
            get_policy_d_max_misses(),
            cond_cap.handle,
            t0,
            t1,
            (st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES)
                ? cache->d_vram_draft_only[st.desc.device] : nullptr);
    dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks(), cond_cap);
}

static bool is_two_pass_overlap_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_TWO_PASS");
        if (e != nullptr && std::strcmp(e, "0") == 0) {
            return false;
        }
        return true;
    }();
    return enabled;
}

bool ggml_cuda_gpu_expert_can_two_pass(const ggml_gpu_expert_step & step) {
    if (!is_two_pass_overlap_enabled() ||
        step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        step.n_tokens < 1u || step.n_tokens > (uint32_t) GGML_GPU_EXPERT_MAX_BATCH ||
        (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u ||
        !step.cache ||
        !step.first_moe_node ||
        !step.second_moe_node ||
        !step.ids_tensor || !step.ids_tensor->data) {
        return false;
    }
    if (ggml_cuda_gpu_expert_micro_pass_count(step) > 1) {
        return false;
    }
    if (ggml_cuda_gpu_expert_is_hybrid_step(step)) {
        const int32_t dev = (step.layer_idx >= 0 && (size_t) step.layer_idx < step.cache->layer_to_entry.size() &&
                             step.cache->layer_to_entry[(size_t) step.layer_idx] >= 0)
            ? step.cache->layers[(size_t) step.cache->layer_to_entry[(size_t) step.layer_idx]].desc.device
            : -1;
        const double h2d = (step.cache->hybrid_worker != nullptr && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES)
            ? step.cache->hybrid_worker->devs[dev].h2d_gbps
            : 20.0;
        // On fast PCIe 4.0 x16 (>= 12 GB/s, both UVA and L2-backed mailbox), 1-pass Hybrid avoids
        // redundant Pass-2 launches & preserves fused up_gate+down on layers where cold misses go to CPU.
        // Keep 3-Way Hybrid + 2-Pass active on slow-PCIe (< 12 GB/s) devices where hot-miss DMA dominates!
        if (h2d >= 12.0) {
            return false;
        }
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (st.vram_preloaded_full || st.desc.n_slots >= st.desc.n_expert || st.d_remap_misses == nullptr) {
        return false;
    }
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    if (k_used <= 0 || (int32_t) step.n_tokens * k_used > (int32_t) GGML_GPU_EXPERT_MAX_TOPK) {
        return false;
    }
    return moe_step_supports_preserve_sentinel(step, st, k_used);
}

void * ggml_cuda_gpu_expert_get_miss_remap_ptr(const ggml_gpu_expert_step & step) {
    if (!step.cache || step.layer_idx < 0 || (size_t) step.layer_idx >= step.cache->layer_to_entry.size()) {
        return nullptr;
    }
    const int32_t entry = step.cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= step.cache->layers.size()) {
        return nullptr;
    }
    return static_cast<void *>(step.cache->layers[(size_t) entry].d_remap_misses);
}

bool ggml_cuda_gpu_expert_is_hybrid_step(const ggml_gpu_expert_step & step) {
    if (step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        step.n_tokens < 1u || step.n_tokens > (uint32_t) k_hybrid_max_batch ||
        (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u ||
        !step.cache ||
        step.cache->hybrid_worker == nullptr ||
        !step.first_moe_node ||
        !step.second_moe_node ||
        !step.ids_tensor || !step.ids_tensor->data) {
        return false;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (st.desc.device < 0 || st.desc.device >= GGML_CUDA_MAX_DEVICES ||
        !cache->hybrid_worker->devs[st.desc.device].active ||
        st.vram_preloaded_full ||
        st.desc.n_slots >= st.desc.n_expert) {
        return false;
    }
    // For multi-slot decode on normal/fast PCIe (>= 8 GB/s), prefer GPU Split Hot-L1 / 2-Pass
    // instead of routing multi-sequence tokens onto CPU AVX2 (unless user forces HYBRID_CPU=1).
    if (step.n_tokens > 1u &&
        (step.flags & GGML_GPU_EXPERT_STEP_FLAG_SPEC_VERIFY) == 0u &&
        get_hybrid_cpu_mode() != 2 &&
        cache->hybrid_worker->devs[st.desc.device].h2d_gbps >= 8.0) {
        return false;
    }
    const ggml_tensor * fnode = step.first_moe_node;
    const ggml_tensor * dnode = step.second_moe_node;
    if (fnode->op != GGML_OP_MOE_FUSED_UP_GATE ||
        dnode->op != GGML_OP_MUL_MAT_ID ||
        fnode->src[0] == nullptr || fnode->src[2] == nullptr ||
        fnode->src[4] != nullptr || fnode->src[5] != nullptr ||
        dnode->src[0] == nullptr || dnode->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * x_in = fnode->src[2];
    if (x_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_in) || x_in->data == nullptr ||
        x_in->ne[1] != 1 || x_in->ne[2] != (int64_t) step.n_tokens || x_in->ne[3] != 1 ||
        x_in->buffer == nullptr || ggml_backend_buffer_is_host(x_in->buffer)) {
        return false;
    }
    const int32_t unary_op = (int32_t) fnode->op_params[0];
    if (unary_op != GGML_UNARY_OP_SILU &&
        unary_op != GGML_UNARY_OP_GELU &&
        unary_op != GGML_UNARY_OP_RELU &&
        unary_op != GGML_UNARY_OP_SWIGLU_OAI) {
        return false;
    }
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_embd = (int32_t) x_in->ne[0];
    const int32_t n_ff   = (int32_t) fnode->ne[0];
    if (k_used <= 0 || k_used > k_hybrid_max_k ||
        (int32_t) step.n_tokens * k_used > (int32_t) GGML_GPU_EXPERT_MAX_TOPK ||
        (step.n_tokens > 1u && (int32_t) step.n_tokens * k_used > (int32_t) st.desc.n_slots) ||
        n_embd <= 0 || n_embd > k_hybrid_max_embd ||
        n_ff <= 0 ||
        dnode->ne[0] != (int64_t) n_embd ||
        dnode->ne[1] != (int64_t) k_used ||
        dnode->ne[2] != (int64_t) step.n_tokens ||
        dnode->src[0]->ne[0] != (int64_t) n_ff) {
        return false;
    }
    const ggml_type up_t   = fnode->src[0]->type;
    const ggml_type gate_t = (fnode->src[1] != nullptr) ? fnode->src[1]->type : up_t;
    const ggml_type down_t = dnode->src[0]->type;
    auto type_cpu_ok = [](ggml_type t) -> bool {
        const ggml_type_traits_t tt = ggml_internal_get_type_traits(t);
        if (tt.vec_dot == nullptr) return false;
        if (tt.vec_dot_type == GGML_TYPE_F32) return true;
        return ggml_internal_get_type_traits(tt.vec_dot_type).from_float != nullptr;
    };
    return type_cpu_ok(up_t) && type_cpu_ok(gate_t) && type_cpu_ok(down_t);
}

static bool dispatch_hybrid_resolve(
        ggml_cuda_gpu_expert_cache * cache,
        gpu_expert_layer_state     & st,
        int32_t                      entry,
        const ggml_gpu_expert_step & step,
        const int32_t              * d_ids,
        int32_t                    * d_remap,
        int32_t                    * d_remap_misses,
        int32_t                      k_used,
        cudaStream_t                 compute_stream) {
    if (!ggml_cuda_gpu_expert_is_hybrid_step(step)) {
        st.last_step_used_hybrid = false;
        return false;
    }
    st.last_step_used_hybrid = true;
    hybrid_cpu_worker::dev_state & hds = cache->hybrid_worker->devs[st.desc.device];
    const ggml_tensor * fnode = step.first_moe_node;
    const ggml_tensor * dnode = step.second_moe_node;
    const ggml_tensor * x_in  = fnode->src[2];
    const int32_t n_tok       = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride  = (int32_t) (step.ids_row_stride_elems > 0u ? step.ids_row_stride_elems : (uint32_t) k_used);
    const int64_t x_tok_stride_floats = (int64_t) (x_in->nb[2] / sizeof(float));
    const int32_t n_embd      = (int32_t) x_in->ne[0];
    const int32_t n_ff        = (int32_t) fnode->ne[0];
    const int32_t unary_op    = (int32_t) fnode->op_params[0];
    float swiglu_limit        = 0.0f;
    std::memcpy(&swiglu_limit, fnode->op_params + 1, sizeof(float));
    if (swiglu_limit <= 1e-6f) {
        swiglu_limit = std::numeric_limits<float>::infinity();
    }
    const ggml_type up_t     = fnode->src[0]->type;
    const ggml_type gate_t   = (fnode->src[1] != nullptr) ? fnode->src[1]->type : up_t;
    const ggml_type down_t   = dnode->src[0]->type;
    const uint32_t  fused_ug = (fnode->src[1] == nullptr) ? 1u : 0u;
    const int32_t   use_lfu  = is_lfu_slru_enabled() ? 1 : 0;

    gpu_expert_hybrid_resolve_and_ring_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            d_ids,
            reinterpret_cast<const float *>(x_in->data),
            d_remap,
            d_remap_misses,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_expert_freq,
            st.d_slot_prefetched,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            hds.d_req_seq,
            reinterpret_cast<hybrid_cpu_slot *>(static_cast<uintptr_t>(hds.dev_slot_ptr)),
            entry,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            k_used,
            n_tok,
            row_stride,
            x_tok_stride_floats,
            st.policy,
            (int32_t) st.probation_slots,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes,
            use_lfu,
            cache->hybrid_worker->promote_freq,
            n_embd,
            n_ff,
            unary_op,
            swiglu_limit,
            (uint32_t) up_t,
            (uint32_t) gate_t,
            (uint32_t) down_t,
            fused_ug,
            ((step.flags & GGML_GPU_EXPERT_STEP_FLAG_SPEC_VERIFY) != 0u) ? 1 : 0,
            (st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES)
                ? cache->d_vram_draft_only[st.desc.device] : nullptr);
    return true;
}

void ggml_cuda_gpu_expert_finish_hybrid_cpu(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream) {
    if (!step.cache || step.cache->hybrid_worker == nullptr || !step.second_moe_node || !step.second_moe_node->data) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return;
    }
    const gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (st.desc.device < 0 || st.desc.device >= GGML_CUDA_MAX_DEVICES ||
        !cache->hybrid_worker->devs[st.desc.device].active) {
        return;
    }
    const hybrid_cpu_worker::dev_state & hds = cache->hybrid_worker->devs[st.desc.device];
    if (!ese_try_stream_wait_value32_eq(compute_stream, hds.dev_done_flag_ptr, 1u)) {
        gpu_expert_hybrid_await_fallback_kernel<<<1, 1, 0, compute_stream>>>(
                reinterpret_cast<hybrid_cpu_slot *>(static_cast<uintptr_t>(hds.dev_slot_ptr)));
    }
    const ggml_tensor * dnode = step.second_moe_node;
    const int64_t row_stride_floats = (int64_t) (dnode->nb[1] / sizeof(float));
    const int64_t tok_stride_floats = (int64_t) (dnode->nb[2] / sizeof(float));
    gpu_expert_hybrid_scatter_kernel<<<4, 256, 0, compute_stream>>>(
            reinterpret_cast<const hybrid_cpu_slot *>(static_cast<uintptr_t>(hds.dev_slot_ptr)),
            reinterpret_cast<float *>(dnode->data),
            row_stride_floats,
            tok_stride_floats);
}

void ggml_cuda_gpu_expert_prepare(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream) {
    if (step.mode == GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD) {
        (void) ggml_cuda_gpu_expert_prefetch_lookahead_async(step, compute_stream, nullptr, nullptr, nullptr);
        return;
    }
    if (!step.cache || !step.ids_tensor || !step.ids_tensor->data) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride = (int32_t) (step.ids_row_stride_elems > 0u
            ? step.ids_row_stride_elems
            : (uint32_t) k_used);
    if (k_used <= 0 || n_tok <= 0) {
        return;
    }

    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);

    if (step.mode == GGML_GPU_EXPERT_STEP_PREFILL_OBSERVE || step.mode == GGML_GPU_EXPERT_STEP_PREFILL_SEED) {
        gpu_expert_observe_prefill_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                d_ids,
                st.d_prefill_freq,
                (int32_t) st.desc.n_expert,
                k_used,
                n_tok,
                row_stride);
        if (step.mode == GGML_GPU_EXPERT_STEP_PREFILL_SEED) {
            gpu_expert_seed_from_freq_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    st.d_prefill_freq,
                    st.d_expert_to_slot,
                    st.d_slot_to_expert,
                    st.d_slot_last_used,
                    st.d_slot_hits,
                    st.d_expert_freq,
                    st.d_slot_prefetched,
                    st.d_miss_expert,
                    st.d_miss_slot,
                    st.d_miss_evicted,
                    st.d_n_misses,
                    st.d_step_counter,
                    st.d_stats,
                    (int32_t) st.desc.n_expert,
                    (int32_t) st.desc.n_slots,
                    st.policy,
                    (int32_t) st.probation_slots,
                    st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u);

            dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks());
        }
        return;
    }

    if (!st.vram_preloaded_full) {
        st.prefill_resident_valid = false;
    }

    int32_t * d_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? reinterpret_cast<int32_t *>(step.remap_ids_tensor->data)
        : st.desc.d_remap_ids;

    if (st.vram_preloaded_full && st.desc.n_slots >= st.desc.n_expert) {
        st.last_step_used_hybrid = false;
        const int32_t total_k = n_tok * k_used;
        const uint32_t blocks = (uint32_t) std::max<int32_t>(1, (total_k + 255) / 256);
        gpu_expert_identity_remap_kernel<<<blocks, 256, 0, compute_stream>>>(
                d_ids, d_remap, st.d_stats, (int32_t) st.desc.n_expert, k_used, n_tok, row_stride);
        return;
    }

    const int32_t use_lfu    = is_lfu_slru_enabled() ? 1 : 0;
    const int32_t probe_mode = (get_lookahead_mode() == 2) ? 1 : 0;
    const ese_cond_capture cond_cap = cache->uva_mode
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    if (dispatch_hybrid_resolve(cache, st, entry, step, d_ids, d_remap, /*d_remap_misses=*/nullptr, k_used, compute_stream)) {
        dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks());
        return;
    }

    gpu_expert_resolve_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
            d_ids,
            d_remap,
            /*d_remap_misses=*/nullptr,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_expert_freq,
            st.d_slot_prefetched,
            st.d_pred_ids,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            k_used,
            n_tok,
            row_stride,
            st.policy,
            (int32_t) st.probation_slots,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
            st.expert_total_bytes,
            use_lfu,
            probe_mode,
            get_policy_d_max_misses(),
            cond_cap.handle,
            0,
            -1,
            (st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES)
                ? cache->d_vram_draft_only[st.desc.device] : nullptr);

    dispatch_gather_misses(cache, st, compute_stream, get_gather_blocks(), cond_cap);
}

void ggml_cuda_gpu_expert_prepare_decode_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event,
        bool         two_pass,
        cudaEvent_t  ug_done_event) {
    if (step.mode != GGML_GPU_EXPERT_STEP_DECODE ||
        !step.cache || !step.ids_tensor || !step.ids_tensor->data) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride = (int32_t) (step.ids_row_stride_elems > 0u
            ? step.ids_row_stride_elems
            : (uint32_t) k_used);
    if (k_used <= 0 || n_tok <= 0) {
        return;
    }

    if (!st.vram_preloaded_full) {
        st.prefill_resident_valid = false;
    }

    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);
    int32_t * d_remap = (step.remap_ids_tensor && step.remap_ids_tensor->data)
        ? reinterpret_cast<int32_t *>(step.remap_ids_tensor->data)
        : st.desc.d_remap_ids;

    if (st.vram_preloaded_full && st.desc.n_slots >= st.desc.n_expert) {
        st.last_step_used_hybrid = false;
        const int32_t total_k = n_tok * k_used;
        const uint32_t blocks = (uint32_t) std::max<int32_t>(1, (total_k + 255) / 256);
        gpu_expert_identity_remap_kernel<<<blocks, 256, 0, compute_stream>>>(
                d_ids, d_remap, st.d_stats, (int32_t) st.desc.n_expert, k_used, n_tok, row_stride);
        if (done_event != nullptr) {
            CUDA_CHECK(cudaEventRecord(done_event, compute_stream));
        }
        return;
    }

    const int32_t use_lfu    = is_lfu_slru_enabled() ? 1 : 0;
    const int32_t probe_mode = (get_lookahead_mode() == 2) ? 1 : 0;
    const ese_cond_capture cond_cap = cache->uva_mode
        ? ese_try_create_stream_cond_handle(compute_stream, st.desc.device)
        : ese_cond_capture{};

    // 1) Resolve on compute_stream immediately while step.ids_tensor->data is live!
    int32_t * d_remap_misses_arg = (two_pass && st.d_remap_misses != nullptr) ? st.d_remap_misses : nullptr;
    const bool hybrid_used = dispatch_hybrid_resolve(cache, st, entry, step, d_ids, d_remap, d_remap_misses_arg, k_used, compute_stream);
    if (!hybrid_used) {
        gpu_expert_resolve_kernel<<<1, k_resolve_threads, 0, compute_stream>>>(
                d_ids,
                d_remap,
                d_remap_misses_arg,
                st.d_expert_to_slot,
                st.d_slot_to_expert,
                st.d_slot_last_used,
                st.d_slot_hits,
                st.d_expert_freq,
                st.d_slot_prefetched,
                st.d_pred_ids,
                st.d_miss_expert,
                st.d_miss_slot,
                st.d_miss_evicted,
                st.d_n_misses,
                st.d_step_counter,
                st.d_stats,
                (int32_t) st.desc.n_expert,
                (int32_t) st.desc.n_slots,
                k_used,
                n_tok,
                row_stride,
                st.policy,
                (int32_t) st.probation_slots,
                st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u,
                st.expert_total_bytes,
                use_lfu,
                probe_mode,
                get_policy_d_max_misses(),
                cond_cap.handle,
                0,
                -1,
                (st.desc.device >= 0 && st.desc.device < GGML_CUDA_MAX_DEVICES)
                    ? cache->d_vram_draft_only[st.desc.device] : nullptr);
    }

    // 2) Fork ONLY the miss gather (reading persistent d_n_misses/d_miss_*) onto aux_stream!
    // In 3-tier bounce mode (!uva_mode), dispatch onto pf_worker so the main thread immediately
    // launches Shared FFN (overlap_tensor) on compute_stream concurrently with L2 DMA + io_uring!
    CUDA_CHECK(cudaEventRecord(route_event, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(aux_stream, route_event, 0));
    if (!cache->uva_mode && cache->mailbox_worker == nullptr && cache->pf_worker != nullptr && aux_stream != compute_stream) {
        if (cache->vram_draft_only.load(std::memory_order_acquire)) {
            CUDA_CHECK(cudaEventRecord(done_event, aux_stream));
            return;
        }
        cache->pf_worker->wait_idle();
        const int32_t max_demand = std::min<int32_t>(
                std::min<int32_t>(n_tok * k_used, (int32_t) st.desc.n_slots),
                (int32_t) GGML_GPU_EXPERT_MAX_EXPERTS);
        int32_t * h_meta = cache->pf_worker->h_pf_meta;
        CUDA_CHECK(cudaMemcpyAsync(h_meta, st.d_n_misses, sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
        if (max_demand > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1, st.d_miss_expert,
                    (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_slot,
                    (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
            CUDA_CHECK(cudaMemcpyAsync(h_meta + 1 + 2 * GGML_GPU_EXPERT_MAX_EXPERTS, st.d_miss_evicted,
                    (size_t) max_demand * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream));
        }
        cudaEvent_t ev_meta = cache->pf_worker->ensure_meta_event(st.desc.device);
        CUDA_CHECK(cudaEventRecord(ev_meta, aux_stream));
        cache->pf_worker->submit({ &st, aux_stream, done_event, ug_done_event, max_demand, /*is_demand=*/true });
        return;
    }
    dispatch_gather_misses(cache, st, aux_stream, get_overlap_gather_blocks(),
                           hybrid_used ? ese_cond_capture{} : cond_cap, ug_done_event);
    CUDA_CHECK(cudaEventRecord(done_event, aux_stream));
}

void ggml_cuda_gpu_expert_prepare_prefill_async(
        const ggml_gpu_expert_step & step,
        cudaStream_t compute_stream,
        cudaStream_t aux_stream,
        cudaEvent_t  route_event,
        cudaEvent_t  done_event) {
    if (!step.cache || !step.ids_tensor || !step.ids_tensor->data) {
        return;
    }
    ggml_cuda_gpu_expert_cache * cache = step.cache;
    if (step.layer_idx < 0 || (size_t) step.layer_idx >= cache->layer_to_entry.size()) {
        return;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    const int32_t k_used = (int32_t) std::min<uint32_t>(
            step.n_expert_used > 0 ? step.n_expert_used : st.desc.n_expert_used,
            st.desc.n_expert_used);
    const int32_t n_tok = (int32_t) (step.n_tokens > 0u ? step.n_tokens : 1u);
    const int32_t row_stride = (int32_t) (step.ids_row_stride_elems > 0u
            ? step.ids_row_stride_elems
            : (uint32_t) k_used);
    if (k_used <= 0 || n_tok <= 0) {
        return;
    }

    const int32_t * d_ids = reinterpret_cast<const int32_t *>(step.ids_tensor->data);
    gpu_expert_observe_prefill_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
            d_ids,
            st.d_prefill_freq,
            (int32_t) st.desc.n_expert,
            k_used,
            n_tok,
            row_stride);

    if (step.mode != GGML_GPU_EXPERT_STEP_PREFILL_SEED) {
        return;
    }

    CUDA_CHECK(cudaEventRecord(route_event, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(aux_stream, route_event, 0));

    gpu_expert_seed_from_freq_kernel<<<1, k_gather_threads, 0, aux_stream>>>(
            st.d_prefill_freq,
            st.d_expert_to_slot,
            st.d_slot_to_expert,
            st.d_slot_last_used,
            st.d_slot_hits,
            st.d_expert_freq,
            st.d_slot_prefetched,
            st.d_miss_expert,
            st.d_miss_slot,
            st.d_miss_evicted,
            st.d_n_misses,
            st.d_step_counter,
            st.d_stats,
            (int32_t) st.desc.n_expert,
            (int32_t) st.desc.n_slots,
            st.policy,
            (int32_t) st.probation_slots,
            st.min_hot_obs > 1u ? (st.min_hot_obs - 1u) : 1u);

    dispatch_gather_misses(cache, st, aux_stream, get_gather_blocks());

    CUDA_CHECK(cudaEventRecord(done_event, aux_stream));
}

namespace {

static void compute_prefill_partition(uint32_t n_expert, uint32_t n_slots, uint32_t & out_R, uint32_t & out_B) {
    static const bool disable_resident = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_NO_RESIDENT");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    static const uint32_t env_chunk_size = []() -> uint32_t {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_CHUNK");
        if (!e) return 0u;
        const int v = std::atoi(e);
        return (v >= 1 && v <= 256) ? (uint32_t) v : 0u;
    }();

    if (n_slots >= n_expert) {
        out_R = n_expert;
        out_B = 0u;
    } else if (disable_resident) {
        uint32_t b = env_chunk_size > 0u ? std::min<uint32_t>(env_chunk_size, n_slots / 2u) : (n_slots / 2u);
        out_B = std::max<uint32_t>(1u, b);
        out_R = 0u;
    } else {
        uint32_t target_B = env_chunk_size > 0u
            ? env_chunk_size
            : (n_slots >= 128u ? 20u : (n_slots >= 96u ? 16u : (n_slots >= 48u ? 12u : (n_slots >= 32u ? 8u : std::max<uint32_t>(1u, n_slots / 4u)))));
        if (target_B * 2u > n_slots) {
            target_B = n_slots / 2u;
        }
        out_B = std::max<uint32_t>(1u, target_B);
        out_R = (n_slots > 2u * out_B) ? (n_slots - 2u * out_B) : 0u;
        if (out_R > n_expert) {
            out_R = n_expert;
        }
    }
}

static void upload_prefill_chunk_tables(gpu_expert_layer_state & st, cudaStream_t stream) {
    const uint32_t n_expert = st.desc.n_expert;
    const uint32_t B        = st.prefill_B;
    std::vector<int32_t> h_e2chunk(n_expert, -1);
    std::vector<int32_t> h_e2local(n_expert, -1);

    for (uint32_t i = 0; i < (uint32_t) st.prefill_res_experts.size(); ++i) {
        const int32_t e = st.prefill_res_experts[i];
        h_e2chunk[e] = 0;
        h_e2local[e] = (int32_t) i;
    }
    const uint32_t n_stream = (uint32_t) st.prefill_stream_experts.size();
    st.prefill_n_stream_chunks = (B > 0u && n_stream > 0u) ? ((n_stream + B - 1u) / B) : 0u;
    for (uint32_t idx = 0; idx < n_stream; ++idx) {
        const int32_t  e   = st.prefill_stream_experts[idx];
        const uint32_t cid = 1u + idx / B;
        const uint32_t loc = idx % B;
        h_e2chunk[e] = (int32_t) cid;
        h_e2local[e] = (int32_t) loc;
    }

    CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2chunk, h_e2chunk.data(),
            (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2local, h_e2local.data(),
            (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    st.prefill_layout_ready = true;
}

static void ensure_default_prefill_layout(gpu_expert_layer_state & st, cudaStream_t stream) {
    if (st.prefill_layout_ready) {
        return;
    }
    compute_prefill_partition(st.desc.n_expert, st.desc.n_slots, st.prefill_R, st.prefill_B);
    st.prefill_res_experts.resize(st.prefill_R);
    for (uint32_t i = 0; i < st.prefill_R; ++i) {
        st.prefill_res_experts[i] = (int32_t) i;
    }
    const uint32_t n_stream = st.desc.n_expert - st.prefill_R;
    st.prefill_stream_experts.resize(n_stream);
    for (uint32_t i = 0; i < n_stream; ++i) {
        st.prefill_stream_experts[i] = (int32_t) (st.prefill_R + i);
    }
    st.prefill_slot_map_host.assign((size_t) st.desc.n_slots, -1);
    upload_prefill_chunk_tables(st, stream);
}

// Coalesce contiguous runs of expert IDs into minimal Hardware Copy Engine cudaMemcpyAsync DMA calls.
// Peer-resident experts (NVLink / PCIe P2P overflow pool) are copied directly peer-VRAM -> local-VRAM!
// In over-RAM bounce mode (!uva_mode), stages non-peer experts into double-buffered pinned host RAM so
// PCIe DMA runs at full hardware bandwidth from unpinned OS mmap pages without pinning the full model.
static void enqueue_h2d_expert_list(
        ggml_cuda_gpu_expert_cache * cache,
        gpu_expert_layer_state & st,
        const int32_t * experts,
        uint32_t cnt,
        uint32_t dst_slot_base,
        cudaStream_t copy_stream,
        bool insert_l2 = true) {
    if (cnt == 0u) return;
    const bool has_peer = (st.n_peers > 0u && !st.h_peer_expert_to_slot.empty());
    const bool has_l2   = (!cache->uva_mode) && st.l2.active() && st.l2.mu != nullptr;

    auto enqueue_peer_run = [&](uint32_t start_idx, uint32_t run, int32_t pidx, int32_t peer_slot0) {
        const auto & pe = st.peers[pidx];
        for (uint32_t c = 0; c < st.desc.n_components; ++c) {
            const size_t sb = st.desc.slice_bytes[c];
            const uint8_t * psrc = reinterpret_cast<const uint8_t *>(pe.vram_data[c]) + (size_t) peer_slot0 * sb;
            uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) (dst_slot_base + start_idx) * sb;
            if (pe.device == st.desc.device) {
                CUDA_CHECK(cudaMemcpyAsync(vdst, psrc, (size_t) run * sb, cudaMemcpyDeviceToDevice, copy_stream));
            } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(vdst, st.desc.device, psrc, pe.device, (size_t) run * sb, copy_stream));
            }
        }
        cache->host_p2p_hits.fetch_add((uint64_t) run, std::memory_order_relaxed);
        cache->host_p2p_bytes.fetch_add((uint64_t) run * st.expert_total_bytes, std::memory_order_relaxed);
    };

    if (cache->uva_mode) {
        uint32_t i = 0u;
        while (i < cnt) {
            const int32_t e0 = experts[i];
            int32_t pidx0 = -1, ps0 = -1;
            const int32_t pk0 = (has_peer && e0 >= 0 && (uint32_t) e0 < st.desc.n_expert)
                ? st.h_peer_expert_to_slot[(size_t) e0] : -1;
            if (gpu_expert_layer_state::decode_peer_packed(pk0, st.peers, st.n_peers, pidx0, ps0)) {
                uint32_t run = 1u;
                while (i + run < cnt) {
                    const int32_t ek = experts[i + run];
                    const int32_t pkk = (ek >= 0 && (uint32_t) ek < st.desc.n_expert)
                        ? st.h_peer_expert_to_slot[(size_t) ek] : -1;
                    if (pkk != pk0 + (int32_t) run) break;
                    run++;
                }
                enqueue_peer_run(i, run, pidx0, ps0);
                i += run;
                continue;
            }
            uint32_t run = 1u;
            while (i + run < cnt && experts[i + run] == e0 + (int32_t) run) {
                if (has_peer) {
                    const int32_t ek = experts[i + run];
                    if (ek >= 0 && (uint32_t) ek < st.desc.n_expert && st.h_peer_expert_to_slot[(size_t) ek] >= 0) {
                        break;
                    }
                }
                run++;
            }
            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                const size_t sb = st.desc.slice_bytes[c];
                const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e0 * sb;
                uint8_t       * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) (dst_slot_base + i) * sb;
                CUDA_CHECK(cudaMemcpyAsync(vdst, hsrc, (size_t) run * sb, cudaMemcpyHostToDevice, copy_stream));
            }
            i += run;
        }
    } else {
        const size_t per_exp_budget = cache->direct_io_enabled
            ? (st.expert_total_bytes + (size_t) st.desc.n_components * 2u * k_dio_align)
            : st.expert_total_bytes;
        const uint32_t batch_cap = (per_exp_budget > 0)
            ? std::max<uint32_t>(1u, (uint32_t) (cache->bounce_half_bytes / per_exp_budget))
            : 1u;
        const int dev = st.desc.device;
        std::vector<std::array<const uint8_t *, GGML_GPU_EXPERT_MAX_COMPONENTS>> l2_ptrs;
        uint32_t off = 0u;
        while (off < cnt) {
            if (has_peer) {
                const int32_t e0 = experts[off];
                int32_t pidx0 = -1, ps0 = -1;
                const int32_t pk0 = (e0 >= 0 && (uint32_t) e0 < st.desc.n_expert)
                    ? st.h_peer_expert_to_slot[(size_t) e0] : -1;
                if (gpu_expert_layer_state::decode_peer_packed(pk0, st.peers, st.n_peers, pidx0, ps0)) {
                    uint32_t run = 1u;
                    while (off + run < cnt) {
                        const int32_t ek = experts[off + run];
                        const int32_t pkk = (ek >= 0 && (uint32_t) ek < st.desc.n_expert)
                            ? st.h_peer_expert_to_slot[(size_t) ek] : -1;
                        if (pkk != pk0 + (int32_t) run) break;
                        run++;
                    }
                    enqueue_peer_run(off, run, pidx0, ps0);
                    off += run;
                    continue;
                }
            }
            if (has_l2) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                if (st.l2.try_hit_and_enqueue_locked(experts[off], dst_slot_base + off, st.desc, /*stream_id=*/0, copy_stream)) {
                    cache->l2_ram_hits.fetch_add(1u, std::memory_order_relaxed);
                    cache->l2_ram_hit_bytes.fetch_add(st.expert_total_bytes, std::memory_order_relaxed);
                    off++;
                    continue;
                }
            }
            uint32_t n = std::min<uint32_t>(batch_cap, cnt - off);
            if (has_peer || has_l2) {
                std::unique_lock<std::mutex> lk;
                if (has_l2) {
                    lk = std::unique_lock<std::mutex>(*st.l2.mu);
                }
                for (uint32_t k = 1u; k < n; ++k) {
                    const int32_t ek = experts[off + k];
                    if (has_peer && ek >= 0 && (uint32_t) ek < st.desc.n_expert && st.h_peer_expert_to_slot[(size_t) ek] >= 0) {
                        n = k;
                        break;
                    }
                    if (has_l2 && ek >= 0 && (uint32_t) ek < st.desc.n_expert && st.l2.expert_to_slot[(size_t) ek] >= 0) {
                        n = k;
                        break;
                    }
                }
            }
            if (has_l2) {
                cache->l2_ram_misses.fetch_add((uint64_t) n, std::memory_order_relaxed);
                l2_ptrs.assign((size_t) n, { nullptr, nullptr, nullptr });
            }
            const int half = cache->bounce_cur;
            cache->bounce_cur ^= 1;
            ensure_bounce_half_idle(cache, half, dev);
            uint8_t * bounce_base = cache->h_bounce_buf[half];
            bool all_dio_ok = false;
#ifdef __linux__
            // Coalesce ALL components (up, gate, down) into a single high-QD split-1MiB io_uring batch!
            // Saturates NVMe flash channels instead of waiting serially per component.
            if (cache->direct_io_enabled && cache->dio_ring != nullptr) {
                cache->dio_reqs.clear();
                cache->dio_h2d.clear();
                size_t buf_off = 0;
                bool can_dio = true;
                if (st.store_file_idx >= 0 && st.store_expert_stride > 0) {
                    const int bidx = (bounce_base == cache->h_bounce_buf[0]) ? 0 : 1;
                    uint32_t j = 0u;
                    while (j < n && can_dio) {
                        const int32_t e0 = experts[off + j];
                        uint32_t run = 1u;
                        while (j + run < n && experts[off + j + run] == e0 + (int32_t) run) {
                            run++;
                        }
                        const size_t alen = (size_t) run * st.store_expert_stride;
                        if (buf_off + alen > cache->bounce_half_bytes) { can_dio = false; break; }
                        const uint64_t aoff = st.store_layer_off + (uint64_t) e0 * (uint64_t) st.store_expert_stride;
                        append_split_dio_reqs(cache->dio_reqs, st.store_file_idx, aoff, alen, alen, bounce_base + buf_off, bidx);
                        for (uint32_t r = 0u; r < run; ++r) {
                            const uint8_t * slot_base = bounce_base + buf_off + (size_t) r * st.store_expert_stride;
                            for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                                const size_t sb = st.desc.slice_bytes[c];
                                uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) (dst_slot_base + off + j + r) * sb;
                                const uint8_t * psrc = slot_base + st.store_comp_off[c];
                                cache->dio_h2d.push_back({ vdst, psrc, sb });
                                if (has_l2 && insert_l2) l2_ptrs[(size_t) (j + r)][c] = psrc;
                            }
                        }
                        buf_off += alen;
                        j += run;
                    }
                } else {
                for (uint32_t c = 0; c < st.desc.n_components && can_dio; ++c) {
                    if (st.direct_file_idx[c] < 0) {
                        can_dio = false;
                        break;
                    }
                    const size_t sb = st.desc.slice_bytes[c];
                    buf_off = (buf_off + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    uint32_t j = 0u;
                    while (j < n && can_dio) {
                        const int32_t e0 = experts[off + j];
                        uint32_t run = 1u;
                        while (j + run < n && experts[off + j + run] == e0 + (int32_t) run) {
                            run++;
                        }
                        const size_t   rbytes = (size_t) run * sb;
                        const uint64_t foff   = st.direct_file_off[c] + (uint64_t) e0 * (uint64_t) sb;
                        const uint64_t aoff   = foff & ~(uint64_t) (k_dio_align - 1u);
                        const size_t   lead   = (size_t) (foff - aoff);
                        const size_t   alen   = (lead + rbytes + k_dio_align - 1u) & ~(k_dio_align - 1u);
                        if (buf_off + alen > cache->bounce_half_bytes) {
                            can_dio = false;
                            break;
                        }
                        const int bidx = (bounce_base == cache->h_bounce_buf[0]) ? 0 : 1;
                        append_split_dio_reqs(cache->dio_reqs, st.direct_file_idx[c], aoff, alen, lead + rbytes, bounce_base + buf_off, bidx);
                        uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) (dst_slot_base + off + j) * sb;
                        const uint8_t * psrc = bounce_base + buf_off + lead;
                        cache->dio_h2d.push_back({ vdst, psrc, rbytes });
                        if (has_l2 && insert_l2) {
                            for (uint32_t r = 0u; r < run; ++r) {
                                l2_ptrs[(size_t) (j + r)][c] = psrc + (size_t) r * sb;
                            }
                        }
                        buf_off += alen;
                        j += run;
                    }
                }
                }
                if (can_dio && !cache->dio_reqs.empty() &&
                    cache->dio_ring->read_batch(cache->dio_reqs.data(), cache->dio_reqs.size())) {
                    uint64_t bytes_sum = 0;
                    for (const auto & sp : cache->dio_h2d) {
                        CUDA_CHECK(cudaMemcpyAsync(sp.vdst, sp.hsrc, sp.nbytes, cudaMemcpyHostToDevice, copy_stream));
                        bytes_sum += sp.nbytes;
                    }
                    cache->direct_io_reads.fetch_add((uint64_t) cache->dio_reqs.size(), std::memory_order_relaxed);
                    cache->direct_io_bytes.fetch_add(bytes_sum, std::memory_order_relaxed);
                    all_dio_ok = true;
                }
            }
#endif
            if (!all_dio_ok) {
                size_t comp_off = 0;
                // Fallback mmap-striped copy one component at a time (pipelined with PCIe DMA).
                for (uint32_t c = 0; c < st.desc.n_components; ++c) {
                    const size_t sb = st.desc.slice_bytes[c];
                    uint8_t * comp_dst = bounce_base + comp_off;
                    cache->bounce_tasks.clear();
                    uint32_t j = 0u;
                    while (j < n) {
                        const int32_t e0 = experts[off + j];
                        uint32_t run = 1u;
                        while (j + run < n && experts[off + j + run] == e0 + (int32_t) run) {
                            run++;
                        }
                        const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(st.desc.host_data[c]) + (size_t) e0 * sb;
                        append_striped_copy_tasks(cache->bounce_tasks, comp_dst + (size_t) j * sb, hsrc, (size_t) run * sb);
                        if (has_l2 && insert_l2) {
                            for (uint32_t r = 0u; r < run; ++r) {
                                l2_ptrs[(size_t) (j + r)][c] = comp_dst + (size_t) (j + r) * sb;
                            }
                        }
                        j += run;
                    }
                    cache->bounce_pool->run(cache->bounce_tasks);
                    uint8_t * vdst = reinterpret_cast<uint8_t *>(st.desc.vram_data[c]) + (size_t) (dst_slot_base + off) * sb;
                    CUDA_CHECK(cudaMemcpyAsync(vdst, comp_dst, (size_t) n * sb, cudaMemcpyHostToDevice, copy_stream));
                    comp_off += (size_t) n * sb;
                }
            }
            CUDA_CHECK(cudaEventRecord(cache->ev_bounce_h2d[dev][half], copy_stream));
            cache->bounce_in_flight[dev][half] = true;
            cache->bounce_owner_dev[half] = dev;

            // Non-thrashing Bounded Pinned RAM L2 prefill population (overlapped with H2D DMA):
            // - After ubatch 0 frequency promotion: ONLY admit Top-K stream experts in l2_prefill_allow
            //   (100% disjoint from L1 resident experts -> zero L2 thrashing across ubatches!).
            // - During ubatch 0 (before histogram): only fill empty L2 slots (never evict existing hot L2).
            if (has_l2 && insert_l2) {
                std::lock_guard<std::mutex> lk(*st.l2.mu);
                for (uint32_t j = 0u; j < n; ++j) {
                    if (l2_ptrs[(size_t) j][0] == nullptr) continue;
                    const int32_t ej = experts[off + j];
                    bool allow_ins = false;
                    if (st.l2_prefill_allow_valid) {
                        allow_ins = (ej >= 0 && (size_t) ej < st.l2_prefill_allow.size() && st.l2_prefill_allow[(size_t) ej] != 0u);
                    } else {
                        allow_ins = (st.l2.used_slots < st.l2.n_slots && st.l2.pool->used_slots < st.l2.pool->n_slots);
                    }
                    if (allow_ins) {
                        (void) st.l2.insert_locked(
                                ej, l2_ptrs[(size_t) j].data(),
                                st.desc.slice_bytes, st.desc.n_components, /*allow_sync=*/false,
                                /*cur_dev=*/dev, /*protect_experts=*/nullptr, /*prefill_mode=*/true);
                    }
                }
            }
            off += n;
        }
    }
    cache->prefill_stream_bytes += (uint64_t) cnt * st.expert_total_bytes;
}

static void apply_prefill_freq_promotion(
        gpu_expert_layer_state & st,
        const uint32_t * freq_ptr,
        cudaStream_t compute_stream) {
    const uint32_t E = st.desc.n_expert;
    const uint32_t R = st.prefill_R;
    if (R == 0u || R >= E || freq_ptr == nullptr) {
        return;
    }

    std::vector<int32_t> order(E);
    for (uint32_t e = 0; e < E; ++e) order[e] = (int32_t) e;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return freq_ptr[(size_t) a] > freq_ptr[(size_t) b];
    });
    st.prefill_res_experts.assign(order.begin(), order.begin() + (ptrdiff_t) R);
    st.prefill_stream_experts.assign(order.begin() + (ptrdiff_t) R, order.end());
    // Seed non-thrashing L2 allow-list with Top-K active stream experts (order[R .. R + quota - 1]),
    // 100% disjoint from L1 resident experts, and detach any stale non-allowed L2 entries cleanly.
    if (st.l2.active() && st.l2.mu != nullptr) {
        std::lock_guard<std::mutex> lk(*st.l2.mu);
        uint32_t quota = st.l2.n_slots;
        if (st.l2.pool != nullptr && st.l2.pool->n_prefill_layers_seen > 0u &&
            st.l2.pool->n_prefill_layers_seen < st.l2.pool->n_bucket_layers &&
            st.prefill_ubatch_seen >= 1u) {
            quota = std::max<uint32_t>(quota, st.l2.pool->n_slots / st.l2.pool->n_prefill_layers_seen);
        }
        st.l2_prefill_allow.assign(E, uint8_t(0));
        const uint32_t l2_end = std::min<uint32_t>(E, R + quota);
        for (uint32_t idx = R; idx < l2_end; ++idx) {
            st.l2_prefill_allow[(size_t) order[idx]] = 1u;
        }
        st.l2_prefill_allow_valid = true;
        for (uint32_t e = 0u; e < E; ++e) {
            const int32_t s2 = st.l2.expert_to_slot[(size_t) e];
            if (s2 >= 0 && st.l2_prefill_allow[(size_t) e] == 0u) {
                st.l2.release_slot_after_dma_locked(s2);
            }
        }
    }
    // Sort each group ascending to maximize contiguous Hardware Copy Engine DMA coalescing!
    std::sort(st.prefill_res_experts.begin(), st.prefill_res_experts.end());
    std::sort(st.prefill_stream_experts.begin(), st.prefill_stream_experts.end());
    upload_prefill_chunk_tables(st, compute_stream);
    st.prefill_resident_valid = false; // triggers one-time load of Top-R set
    st.prefill_res_in_flight  = false;
    st.prefill_prefetched_pp  = 0;
    st.prefill_freq_promoted  = true;
}

// Zero-sync per-layer Top-R frequency promotion after ubatch 0:
// Ubatch 0 enqueues a 1 KiB async D2H of d_prefill_freq into pinned host memory right after
// gpu_expert_observe_prefill_kernel, overlapped with the remaining 39 layers (~300 ms).
// When ubatch 1 reaches this layer (or prefetches it), ev_prefill_freq is already complete -> 0 us wait!
static void maybe_promote_prefill_layer(
        gpu_expert_layer_state & st,
        cudaStream_t compute_stream) {
    static const bool disable_top_res = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_NO_TOP_RESIDENT");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (disable_top_res || st.prefill_ubatch_seen != 1u || st.prefill_freq_promoted ||
        st.prefill_R == 0u || st.prefill_R >= st.desc.n_expert) {
        return;
    }
    const uint32_t E = st.desc.n_expert;
    const uint32_t * freq_ptr = nullptr;
    std::vector<uint32_t> h_freq_fallback;
    if (st.prefill_freq_d2h_inflight && st.h_prefill_freq_pinned != nullptr && st.ev_prefill_freq != nullptr) {
        CUDA_CHECK(cudaEventSynchronize(st.ev_prefill_freq));
        st.prefill_freq_d2h_inflight = false;
        freq_ptr = st.h_prefill_freq_pinned;
    } else {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        h_freq_fallback.resize(E);
        CUDA_CHECK(cudaMemcpy(h_freq_fallback.data(), st.d_prefill_freq, (size_t) E * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        freq_ptr = h_freq_fallback.data();
    }
    apply_prefill_freq_promotion(st, freq_ptr, compute_stream);
}

// Lookahead prefetch onto copy_stream for a layer whose MoE has not started yet in this ubatch.
// Enqueues resident [0..R-1] (if not yet valid) + up to 2 ping-pong chunks so copy_stream
// stays 100% saturated across Attention/DeltaNet/Shared FFN boundaries!
static void prefetch_layer_for_prefill(
        ggml_cuda_gpu_expert_cache * cache,
        gpu_expert_layer_state & st,
        cudaStream_t compute_stream,
        cudaStream_t copy_stream) {
    static const bool disable_lookahead = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_NO_LOOKAHEAD");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (disable_lookahead || st.prefill_prefetched_pp > 0u || st.prefill_res_in_flight) {
        return;
    }
    ensure_default_prefill_layout(st, compute_stream);
    maybe_promote_prefill_layer(st, compute_stream);

    // Ensure any previous ubatch's compute on this layer is finished before overwriting its ping-pong slots.
    CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[0], compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[0], 0));

    if (st.prefill_R > 0u && !st.prefill_resident_valid) {
        enqueue_h2d_expert_list(cache, st, st.prefill_res_experts.data(), st.prefill_R, 0u, copy_stream, /*insert_l2=*/false);
        CUDA_CHECK(cudaEventRecord(st.ev_res_h2d, copy_stream));
        st.prefill_resident_valid = true;
        st.prefill_res_in_flight  = true;
        for (uint32_t i = 0; i < st.prefill_R; ++i) {
            st.prefill_slot_map_host[i] = st.prefill_res_experts[i];
        }
    }

    const uint32_t n_stream = (uint32_t) st.prefill_stream_experts.size();
    const uint32_t B        = st.prefill_B;
    const uint32_t pp_base[2] = { st.prefill_R, st.prefill_R + B };
    uint32_t n_pre = 0u;
    for (uint32_t s = 0; s < 2u && s < st.prefill_n_stream_chunks; ++s) {
        const uint32_t off = s * B;
        const uint32_t cnt = std::min<uint32_t>(B, n_stream - off);
        enqueue_h2d_expert_list(cache, st, st.prefill_stream_experts.data() + off, cnt, pp_base[s], copy_stream);
        CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[s], copy_stream));
        n_pre++;
    }
    st.prefill_prefetched_pp = n_pre;
}

} // namespace

void ggml_cuda_gpu_expert_prefill_begin_pass(
        const ggml_gpu_expert_step * steps,
        size_t n_steps,
        cudaStream_t compute_stream,
        cudaStream_t copy_stream) {
    if (!steps || n_steps == 0) {
        return;
    }

    // Prime the very first prefill layer onto copy_stream so DMA overlaps with Layer 0 attention
    // (only for dense UVA ubatches; sparse short ubatches & over-RAM bounce mode inspect active IDs first!).
    // Top-R promotion after ubatch 0 is handled lazily per layer via already-completed async pinned D2H events!
    static const bool enable_hybrid_prefill_pass = []() {
        const char * e = std::getenv("ESE_EXPERT_HYBRID_PREFILL");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    for (size_t idx = 0; idx < n_steps; ++idx) {
        const auto & step = steps[idx];
        if ((step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM ||
             step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED) && step.cache) {
            const int32_t entry = (step.layer_idx >= 0 && (size_t) step.layer_idx < step.cache->layer_to_entry.size())
                ? step.cache->layer_to_entry[(size_t) step.layer_idx] : -1;
            if (entry >= 0) {
                auto & st0 = step.cache->layers[(size_t) entry];
                const uint64_t ne_rows0 = (uint64_t) step.n_tokens * (uint64_t) (step.n_expert_used > 0u ? step.n_expert_used : st0.desc.n_expert_used);
                const bool hybrid_pf_will_run =
                    enable_hybrid_prefill_pass &&
                    step.cache->hybrid_worker != nullptr &&
                    step.cache->hybrid_worker->devs[st0.desc.device].prefill_active &&
                    step.n_tokens >= 32u &&
                    st0.desc.n_slots < st0.desc.n_expert;
                if (step.cache->uva_mode && !hybrid_pf_will_run && ne_rows0 >= (uint64_t) st0.desc.n_expert * 3u) {
                    prefetch_layer_for_prefill(step.cache, st0, compute_stream, copy_stream);
                }
            }
            break;
        }
    }
}

void ggml_cuda_gpu_expert_prefill_stream_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_gpu_expert_step & step,
        const ggml_gpu_expert_step * next_step,
        ggml_tensor * par_node,
        ggml_tensor * down_node,
        cudaStream_t copy_stream) {
    GGML_ASSERT(step.cache != nullptr && par_node != nullptr && down_node != nullptr);
    GGML_ASSERT(par_node->op == GGML_OP_MOE_FUSED_UP_GATE);
    GGML_ASSERT(down_node->op == GGML_OP_MUL_MAT_ID);

    ggml_cuda_gpu_expert_cache * cache = step.cache;
    GGML_ASSERT(step.layer_idx >= 0 && (size_t) step.layer_idx < cache->layer_to_entry.size());
    const int32_t entry = cache->layer_to_entry[(size_t) step.layer_idx];
    GGML_ASSERT(entry >= 0 && (size_t) entry < cache->layers.size());
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];

    const ggml_tensor * w_up_or_ug = par_node->src[0];
    const ggml_tensor * w_gate     = par_node->src[1]; // nullptr for 2-component up_gate
    const ggml_tensor * src1       = par_node->src[2]; // [n_embd, 1, n_tokens]
    const ggml_tensor * ids_in     = step.ids_tensor ? step.ids_tensor : par_node->src[3];
    const ggml_tensor * w_down     = down_node->src[0];
    GGML_ASSERT(w_up_or_ug && src1 && ids_in && w_down);
    GGML_ASSERT(w_up_or_ug->data == st.desc.vram_data[0]);
    if (w_gate != nullptr) {
        GGML_ASSERT(st.desc.n_components == 3u);
        GGML_ASSERT(w_gate->data == st.desc.vram_data[1]);
        GGML_ASSERT(w_down->data == st.desc.vram_data[2]);
    } else {
        GGML_ASSERT(st.desc.n_components == 2u);
        GGML_ASSERT(w_down->data == st.desc.vram_data[1]);
    }

    cudaStream_t compute_stream = ctx.stream();
    const uint32_t n_expert = st.desc.n_expert;
    const int64_t  n_tokens = src1->ne[2];
    const int64_t  k_used   = ids_in->ne[0];
    const int64_t  ne_rows  = n_tokens * k_used;
    const int32_t  row_stride = (int32_t) (step.ids_row_stride_elems > 0u
            ? step.ids_row_stride_elems
            : (uint32_t) (ids_in->nb[1] / sizeof(int32_t)));

    static const bool disable_seed = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_SEED");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();

    // 1) Observe routing frequency histogram for Top-R promotion & decode warm-adopt (< 2 us).
    if (!disable_seed) {
        gpu_expert_observe_prefill_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                reinterpret_cast<const int32_t *>(ids_in->data),
                st.d_prefill_freq,
                (int32_t) n_expert,
                (int32_t) k_used,
                (int32_t) n_tokens,
                row_stride);
        // Kick off 1 KiB async pinned D2H right after ubatch 0's histogram so it overlaps with
        // all remaining layers (~300 ms) and is already ready with 0 us wait by ubatch 1!
        if (st.prefill_ubatch_seen == 0u && !st.prefill_freq_promoted && !st.prefill_freq_d2h_inflight &&
            st.h_prefill_freq_pinned != nullptr && st.ev_prefill_freq != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(st.h_prefill_freq_pinned, st.d_prefill_freq,
                    (size_t) n_expert * sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaEventRecord(st.ev_prefill_freq, compute_stream));
            st.prefill_freq_d2h_inflight = true;
        }
    }

    ensure_default_prefill_layout(st, compute_stream);
    // Register this layer as active in its unified L2 pool during prefill, and on ubatch 1
    // expand its L2 prefill quota if only a subset of the bucket's layers are active (e.g.
    // DeepSeek-V4.1 multi-ubatch decoder skip lets encoder layers 0..19 use 100% of Bucket 1!).
    if (st.l2.active() && st.l2.pool != nullptr && st.l2.mu != nullptr) {
        std::lock_guard<std::mutex> lk(*st.l2.mu);
        auto * pool = st.l2.pool;
        if ((size_t) entry < pool->prefill_layer_seen.size() && pool->prefill_layer_seen[(size_t) entry] == 0u) {
            pool->prefill_layer_seen[(size_t) entry] = 1u;
            pool->n_prefill_layers_seen++;
        }
        if (st.prefill_ubatch_seen >= 1u && st.prefill_freq_promoted && !st.l2_prefill_expanded &&
            pool->n_prefill_layers_seen > 0u && pool->n_prefill_layers_seen < pool->n_bucket_layers &&
            st.h_prefill_freq_pinned != nullptr) {
            const uint32_t expanded_quota = pool->n_slots / pool->n_prefill_layers_seen;
            if (expanded_quota > st.l2.n_slots) {
                const uint32_t E = st.desc.n_expert;
                const uint32_t R = st.prefill_R;
                std::vector<int32_t> order(E);
                for (uint32_t e = 0; e < E; ++e) order[e] = (int32_t) e;
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                    return st.h_prefill_freq_pinned[(size_t) a] > st.h_prefill_freq_pinned[(size_t) b];
                });
                st.l2_prefill_allow.assign(E, uint8_t(0));
                const uint32_t l2_end = std::min<uint32_t>(E, R + expanded_quota);
                for (uint32_t idx = R; idx < l2_end; ++idx) {
                    st.l2_prefill_allow[(size_t) order[idx]] = 1u;
                }
                st.l2_prefill_allow_valid = true;
            }
            st.l2_prefill_expanded = true;
        }
    }
    maybe_promote_prefill_layer(st, compute_stream);
    const uint32_t R_full   = st.prefill_R;
    const uint32_t B_full   = st.prefill_B;

    // Sparse Active-Expert Prefill Filtering: for short/medium prompts, warmup batches,
    // or over-RAM disk-backed models, inspect the exact set of routed experts in this ubatch
    // (< 2 us) and stream ONLY active experts instead of all 256 (3x-32x less PCIe & disk I/O!).
    uint32_t R        = R_full;
    uint32_t B        = B_full;
    std::vector<int32_t> sparse_stream_experts;
    const int32_t * stream_ptr = st.prefill_stream_experts.data();
    uint32_t n_stream = (uint32_t) st.prefill_stream_experts.size();
    uint32_t n_schunk = st.prefill_n_stream_chunks;
    bool use_res_this_ub    = (R > 0u);
    bool skip_res_compute   = false;
    bool sparse_single_shot = false;
    bool restore_layout_after = false;

    const bool is_fp16_bf16_pre =
        (w_up_or_ug->type == GGML_TYPE_BF16 || w_up_or_ug->type == GGML_TYPE_F16);
    const auto unary_op_pre = (ggml_unary_op) par_node->op_params[0];
    const bool is_dsv41_qat_pre = (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u;
    static const bool enable_hybrid_prefill = []() {
        const char * e = std::getenv("ESE_EXPERT_HYBRID_PREFILL");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    static const uint32_t hybrid_prefill_max_toks_env = []() -> uint32_t {
        const char * e = std::getenv("ESE_EXPERT_HYBRID_PREFILL_MAX_TOKS");
        if (e && e[0] != '\0') {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 128) return (uint32_t) v;
        }
        return 0u;
    }();
    const bool fast_pcie_pf = (cache->hybrid_worker != nullptr &&
                               cache->hybrid_worker->devs[st.desc.device].h2d_gbps >= 12.0);
    const bool high_bw_host_pf = (cache->hybrid_worker != nullptr &&
                                  cache->hybrid_worker->host_bw_gbps >= 80.0);
    const uint32_t hybrid_prefill_max_toks = hybrid_prefill_max_toks_env > 0u
        ? hybrid_prefill_max_toks_env
        : (fast_pcie_pf ? (high_bw_host_pf ? 12u : 6u) : 32u);
    const bool can_hybrid_prefill =
        enable_hybrid_prefill &&
        cache->hybrid_worker != nullptr &&
        cache->hybrid_worker->devs[st.desc.device].prefill_active &&
        st.expert_total_bytes >= 262144u &&
        !is_fp16_bf16_pre &&
        !is_dsv41_qat_pre &&
        n_tokens >= 32 &&
        st.desc.n_slots < n_expert &&
        src1->type == GGML_TYPE_F32 &&
        src1->ne[1] == 1 &&
        src1->nb[0] == sizeof(float) &&
        down_node->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(down_node) &&
        (unary_op_pre == GGML_UNARY_OP_SILU || unary_op_pre == GGML_UNARY_OP_GELU ||
         unary_op_pre == GGML_UNARY_OP_RELU || unary_op_pre == GGML_UNARY_OP_SWIGLU_OAI);

    uint32_t h_ubatch_counts[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
    bool have_ubatch_counts = false;
    bool hybrid_inputs_synced = false;
    const int64_t pf_src1_stride_tok = (int64_t) (src1->nb[2] / sizeof(float));
    const size_t need_src1_f_pre     = (size_t) n_tokens * (size_t) pf_src1_stride_tok;
    const size_t need_ids_pre        = (size_t) n_tokens * (size_t) row_stride;

    const bool allow_sparse_filter =
        (st.prefill_prefetched_pp == 0u && !st.prefill_res_in_flight) &&
        (!cache->uva_mode || can_hybrid_prefill || (uint64_t) ne_rows < (uint64_t) n_expert * 3u);
    if (allow_sparse_filter && st.desc.n_slots < n_expert) {
        if (can_hybrid_prefill &&
            cache->hybrid_worker->ensure_prefill_pinned(need_src1_f_pre, need_ids_pre, 1u, 1u)) {
            auto * hw = cache->hybrid_worker.get();
            auto & hds = hw->devs[st.desc.device];
            if (hds.pf_h2d_recorded) {
                CUDA_CHECK(cudaEventSynchronize(hds.ev_pf_h2d_done));
                hds.pf_h2d_recorded = false;
            }
            // Single coalesced D2H + 1 sync: fetch src1 + ids_in once and count expert histogram on CPU (~2 us)!
            CUDA_CHECK(cudaMemcpyAsync(hw->h_pf_src1, src1->data, need_src1_f_pre * sizeof(float),
                    cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(hw->h_pf_ids, ids_in->data, need_ids_pre * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t * row_ids = hw->h_pf_ids + (size_t) t * (size_t) row_stride;
                for (int64_t k = 0; k < k_used; ++k) {
                    const int32_t e = row_ids[k];
                    if (e >= 0 && e < (int32_t) n_expert) {
                        h_ubatch_counts[(size_t) e]++;
                    }
                }
            }
            have_ubatch_counts   = true;
            hybrid_inputs_synced = true;
        } else {
            ggml_cuda_pool_alloc<uint32_t> d_counts(ctx.pool(), (size_t) n_expert);
            gpu_expert_count_ubatch_kernel<<<1, k_gather_threads, 0, compute_stream>>>(
                    reinterpret_cast<const int32_t *>(ids_in->data),
                    d_counts.get(),
                    (int32_t) n_expert,
                    (int32_t) k_used,
                    (int32_t) n_tokens,
                    row_stride);
            CUDA_CHECK(cudaMemcpyAsync(h_ubatch_counts, d_counts.get(), (size_t) n_expert * sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            have_ubatch_counts = true;
        }

        uint8_t h_active[GGML_GPU_EXPERT_MAX_EXPERTS];
        uint32_t n_active_total = 0u;
        for (uint32_t e = 0u; e < n_expert; ++e) {
            h_active[e] = (h_ubatch_counts[e] > 0u) ? 1u : 0u;
            if (h_active[e]) n_active_total++;
        }

        if (n_active_total == 0u) {
            st.cache_dirty_from_prefill = true;
            st.prefill_ubatch_seen++;
            return;
        }

        // Ubatch-0 Instant Top-R L1 + Top-K L2 Frequency Seeding (0 extra sync!):
        // In 3-tier bounce mode we ALREADY synchronized compute_stream above after copying
        // d_prefill_freq -> h_prefill_freq_pinned, so we know exact ubatch-0 expert frequencies
        // BEFORE streaming a single chunk! Promoting immediately populates Top-R into L1 VRAM
        // and Next Top-L2 into L2 RAM on ubatch 0 itself (zero ubatch-1 reload waste, and
        // single-ubatch prompts warm-seed BOTH L1 and L2 before decode token #1!).
        static const bool disable_ub0_top = []() {
            const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_NO_TOP_RESIDENT");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        if (!disable_seed && !disable_ub0_top &&
            st.prefill_ubatch_seen == 0u && !st.prefill_freq_promoted &&
            st.prefill_freq_d2h_inflight && st.h_prefill_freq_pinned != nullptr &&
            n_active_total > st.desc.n_slots && st.prefill_R > 0u && st.prefill_R < n_expert) {
            st.prefill_freq_d2h_inflight = false;
            apply_prefill_freq_promotion(st, st.h_prefill_freq_pinned, compute_stream);
            R               = st.prefill_R;
            B               = st.prefill_B;
            stream_ptr      = st.prefill_stream_experts.data();
            n_stream        = (uint32_t) st.prefill_stream_experts.size();
            n_schunk        = st.prefill_n_stream_chunks;
            use_res_this_ub = (R > 0u);
        }

        if (n_active_total < n_expert) {
            if (!st.prefill_resident_valid && !st.prefill_freq_promoted &&
                (n_active_total <= st.desc.n_slots || n_active_total * 2u < n_expert)) {
                // Truly sparse cold ubatch (e.g., warmup 8/256 or short chat prompt):
                // skip loading inactive resident experts and stream ONLY active experts!
                sparse_stream_experts.reserve(n_active_total);
                for (uint32_t e = 0u; e < n_expert; ++e) {
                    if (h_active[e]) sparse_stream_experts.push_back((int32_t) e);
                }
                use_res_this_ub = false;
                R = 0u;
                if (n_active_total <= st.desc.n_slots) {
                    // Entire active set fits in VRAM simultaneously -> 1 single chunk!
                    sparse_single_shot = true;
                    B = n_active_total;
                    n_stream = n_active_total;
                    n_schunk = 1u;
                } else {
                    B = std::max<uint32_t>(1u, st.desc.n_slots / 2u);
                    n_stream = n_active_total;
                    n_schunk = (n_stream + B - 1u) / B;
                }
                stream_ptr = sparse_stream_experts.data();

                std::vector<int32_t> h_e2c(n_expert, -1), h_e2l(n_expert, -1);
                for (uint32_t idx = 0u; idx < n_stream; ++idx) {
                    const int32_t e = sparse_stream_experts[idx];
                    h_e2c[e] = (int32_t) (1u + idx / B);
                    h_e2l[e] = (int32_t) (idx % B);
                }
                CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2chunk, h_e2c.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2local, h_e2l.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                restore_layout_after = true;
            } else {
                // Keep resident zone [0..R-1], filter stream list to active non-resident experts only!
                bool any_res_act = false;
                for (int32_t e : st.prefill_res_experts) {
                    if (e >= 0 && e < (int32_t) n_expert && h_active[e]) {
                        any_res_act = true;
                        break;
                    }
                }
                skip_res_compute = !any_res_act;
                sparse_stream_experts.reserve(st.prefill_stream_experts.size());
                for (int32_t e : st.prefill_stream_experts) {
                    if (e >= 0 && e < (int32_t) n_expert && h_active[e]) {
                        sparse_stream_experts.push_back(e);
                    }
                }
                if (sparse_stream_experts.size() < st.prefill_stream_experts.size()) {
                    stream_ptr = sparse_stream_experts.data();
                    n_stream   = (uint32_t) sparse_stream_experts.size();
                    n_schunk   = (B > 0u && n_stream > 0u) ? ((n_stream + B - 1u) / B) : 0u;

                    std::vector<int32_t> h_e2c(n_expert, -1), h_e2l(n_expert, -1);
                    for (uint32_t i = 0u; i < (uint32_t) st.prefill_res_experts.size(); ++i) {
                        const int32_t e = st.prefill_res_experts[i];
                        h_e2c[e] = 0;
                        h_e2l[e] = (int32_t) i;
                    }
                    for (uint32_t idx = 0u; idx < n_stream; ++idx) {
                        const int32_t e = sparse_stream_experts[idx];
                        h_e2c[e] = (int32_t) (1u + idx / B);
                        h_e2l[e] = (int32_t) (idx % B);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2chunk, h_e2c.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                    CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2local, h_e2l.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                    restore_layout_after = true;
                }
            }
        }
    }

    // 2) Allocate scratch from ctx.pool() ONCE for all chunks of this layer.
    // Hybrid CPU+GPU Zipf Prefill Split: offload light-tail RAM-resident non-resident experts
    // (1..16 tokens) to the multi-core CPU worker in parallel with GPU Resident-R + heavy chunks,
    // saving 25-45% of PCIe H2D traffic with zero tail latency!
    hybrid_cpu_worker::prefill_job_t hybrid_pf_job;
    bool hybrid_pf_active = false;
    std::vector<int32_t> hybrid_gpu_stream_experts;

    if (can_hybrid_prefill && have_ubatch_counts && n_stream > 1u &&
        st.prefill_prefetched_pp == 0u && !st.prefill_res_in_flight) {
        auto * hw = cache->hybrid_worker.get();
        auto & hds = hw->devs[st.desc.device];
        const bool has_l2 = !cache->uva_mode && st.l2.active() && st.l2.mu != nullptr && st.l2.pool != nullptr;

        struct pf_cand {
            int32_t         e;
            uint32_t        cnt;
            int32_t         l2_slot;
            const uint8_t * comp[GGML_GPU_EXPERT_MAX_COMPONENTS];
        };
        std::vector<pf_cand> cands;
        cands.reserve(n_stream);

        if (cache->uva_mode) {
            for (uint32_t i = 0u; i < n_stream; ++i) {
                const int32_t e = stream_ptr[i];
                if (e < 0 || e >= (int32_t) n_expert) continue;
                const uint32_t cnt = h_ubatch_counts[(size_t) e];
                if (cnt == 0u || cnt > hybrid_prefill_max_toks) continue;
                pf_cand c = { e, cnt, -1, { nullptr, nullptr, nullptr } };
                for (uint32_t comp = 0u; comp < st.desc.n_components; ++comp) {
                    c.comp[comp] = reinterpret_cast<const uint8_t *>(st.desc.host_data[comp])
                                 + (size_t) e * st.desc.slice_bytes[comp];
                }
                cands.push_back(c);
            }
        } else if (has_l2) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            for (uint32_t i = 0u; i < n_stream; ++i) {
                const int32_t e = stream_ptr[i];
                if (e < 0 || e >= (int32_t) n_expert) continue;
                const uint32_t cnt = h_ubatch_counts[(size_t) e];
                if (cnt == 0u || cnt > hybrid_prefill_max_toks) continue;
                const int32_t s2 = st.l2.expert_to_slot[(size_t) e];
                if (s2 >= 0 && (uint32_t) s2 < st.l2.pool->n_slots) {
                    pf_cand c = { e, cnt, s2, { nullptr, nullptr, nullptr } };
                    const uint8_t * sbase = st.l2.pool->h_slab + (size_t) s2 * st.l2.pool->slot_stride;
                    for (uint32_t comp = 0u; comp < st.desc.n_components; ++comp) {
                        c.comp[comp] = sbase + st.l2.comp_off[comp];
                    }
                    cands.push_back(c);
                }
            }
        }

        if (!cands.empty()) {
            std::sort(cands.begin(), cands.end(), [](const pf_cand & a, const pf_cand & b) {
                return a.cnt < b.cnt;
            });

            const bool pf_unary_only = (w_gate == nullptr && unary_op_pre == GGML_UNARY_OP_RELU);
            const double t_gpu_per_exp_us = (double) st.expert_total_bytes / (std::max(hds.h2d_gbps, 1.0) * 1e3);
            const double cpu_bw_gbps      = hw->host_bw_probed
                ? std::max(5.0, std::min(500.0, hw->host_bw_gbps * (fast_pcie_pf ? 0.70 : 0.85)))
                : (fast_pcie_pf ? 22.0 : 30.0);
            const double cpu_gflops_th    = fast_pcie_pf ? 6.0e3 : 16.0e3;
            const double cpu_budget_frac  = fast_pcie_pf ? 0.55 : 0.72;
            const double t_cpu_base_us    = (double) st.expert_total_bytes / (cpu_bw_gbps * 1e3);
            const double t_cpu_tok_us     = (double) ((int64_t) src1->ne[0] * par_node->ne[0] * (pf_unary_only ? 2 : 3))
                                          / (std::max<double>(1.0, (double) hw->n_threads) * cpu_gflops_th);

            double t_gpu_rem = (double) n_stream * t_gpu_per_exp_us;
            double t_cpu_tot = 0.0;
            uint32_t n_gpu_rem = n_stream;
            uint8_t is_cpu_exp[GGML_GPU_EXPERT_MAX_EXPERTS] = {};
            std::vector<pf_cand> chosen;
            chosen.reserve(cands.size());

            for (const auto & c : cands) {
                if (n_gpu_rem <= 1u) break;
                const double add_cpu = t_cpu_base_us + (double) c.cnt * t_cpu_tok_us;
                if (t_cpu_tot + add_cpu > cpu_budget_frac * (t_gpu_rem - t_gpu_per_exp_us)) {
                    break;
                }
                t_cpu_tot += add_cpu;
                t_gpu_rem -= t_gpu_per_exp_us;
                n_gpu_rem--;
                is_cpu_exp[(size_t) c.e] = 1u;
                chosen.push_back(c);
            }

            if (chosen.size() >= 4u) {
                uint32_t total_cpu_routes = 0u;
                uint32_t max_m = 0u;
                for (const auto & c : chosen) {
                    total_cpu_routes += c.cnt;
                    if (c.cnt > max_m) max_m = c.cnt;
                }
                const int64_t pf_src1_stride_tok = (int64_t) (src1->nb[2] / sizeof(float));
                const size_t need_src1_f = (size_t) n_tokens * (size_t) pf_src1_stride_tok;
                const size_t need_ids    = (size_t) n_tokens * (size_t) row_stride;
                const size_t need_out_f  = (size_t) total_cpu_routes * (size_t) down_node->ne[0];

                if (hw->ensure_prefill_pinned(need_src1_f, need_ids, need_out_f, (size_t) total_cpu_routes)) {
                    // Re-verify and pin L2 slots right before kicking off async CPU work.
                    bool l2_pin_ok = true;
                    if (has_l2) {
                        std::lock_guard<std::mutex> lk(*st.l2.mu);
                        for (auto & c : chosen) {
                            const int32_t s2 = st.l2.expert_to_slot[(size_t) c.e];
                            if (s2 >= 0 && (uint32_t) s2 < st.l2.pool->n_slots) {
                                c.l2_slot = s2;
                                st.l2.pool->slot_cpu_pin[(size_t) s2]++;
                                st.l2.pool->slot_last_used[(size_t) s2] = ++st.l2.pool->step;
                                st.l2.pool->slot_hits[(size_t) s2]++;
                                const uint8_t * sbase = st.l2.pool->h_slab + (size_t) s2 * st.l2.pool->slot_stride;
                                for (uint32_t comp = 0u; comp < st.desc.n_components; ++comp) {
                                    c.comp[comp] = sbase + st.l2.comp_off[comp];
                                }
                            } else {
                                l2_pin_ok = false;
                                c.l2_slot = -1;
                            }
                        }
                        if (!l2_pin_ok) {
                            for (const auto & c : chosen) {
                                if (c.l2_slot >= 0 && st.l2.pool->slot_cpu_pin[(size_t) c.l2_slot] > 0u) {
                                    st.l2.pool->slot_cpu_pin[(size_t) c.l2_slot]--;
                                }
                            }
                        }
                    }

                    if (l2_pin_ok) {
                        if (!hybrid_inputs_synced) {
                            if (hds.pf_h2d_recorded) {
                                CUDA_CHECK(cudaEventSynchronize(hds.ev_pf_h2d_done));
                                hds.pf_h2d_recorded = false;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(hw->h_pf_src1, src1->data, need_src1_f * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream));
                            CUDA_CHECK(cudaMemcpyAsync(hw->h_pf_ids, ids_in->data, need_ids * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, compute_stream));
                            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                        }

                        // LPT (Longest Processing Time first): dispatch heaviest CPU experts first
                        // so 15 workers finish on tiny 1-token experts with minimal tail straggler!
                        std::sort(chosen.begin(), chosen.end(), [](const pf_cand & a, const pf_cand & b) {
                            return a.cnt > b.cnt;
                        });

                        int32_t exp_to_item[GGML_GPU_EXPERT_MAX_EXPERTS];
                        for (uint32_t e = 0u; e < n_expert; ++e) exp_to_item[e] = -1;

                        hybrid_pf_job.h_src1             = hw->h_pf_src1;
                        hybrid_pf_job.n_tokens           = (int32_t) n_tokens;
                        hybrid_pf_job.src1_stride_tok    = (int32_t) pf_src1_stride_tok;
                        hybrid_pf_job.n_embd             = (int32_t) src1->ne[0];
                        hybrid_pf_job.n_ff               = (int32_t) par_node->ne[0];
                        hybrid_pf_job.n_embd_down        = (int32_t) down_node->ne[0];
                        hybrid_pf_job.up_t               = w_up_or_ug->type;
                        hybrid_pf_job.gate_t             = w_gate ? w_gate->type : w_up_or_ug->type;
                        hybrid_pf_job.down_t             = w_down->type;
                        hybrid_pf_job.fused_ug           = (w_gate == nullptr);
                        hybrid_pf_job.unary_only         = pf_unary_only;
                        hybrid_pf_job.unary_op           = (int32_t) unary_op_pre;
                        hybrid_pf_job.limit              = *(const float *) (par_node->op_params + 1);
                        hybrid_pf_job.max_m              = max_m;
                        hybrid_pf_job.expert_total_bytes = st.expert_total_bytes;
                        hybrid_pf_job.h_out_rows         = hw->h_pf_out;
                        hybrid_pf_job.items.resize(chosen.size());

                        uint32_t cur_off = 0u;
                        for (size_t ci = 0; ci < chosen.size(); ++ci) {
                            auto & it = hybrid_pf_job.items[ci];
                            it.expert      = chosen[ci].e;
                            it.l2_slot     = chosen[ci].l2_slot;
                            it.route_begin = cur_off;
                            it.route_count = 0u;
                            for (uint32_t comp = 0u; comp < st.desc.n_components; ++comp) {
                                it.comp[comp] = chosen[ci].comp[comp];
                            }
                            exp_to_item[(size_t) chosen[ci].e] = (int32_t) ci;
                            cur_off += chosen[ci].cnt;
                        }
                        hybrid_pf_job.route_toks.resize(cur_off);
                        hybrid_pf_job.route_dst_idx.resize(cur_off);

                        for (int64_t t = 0; t < n_tokens; ++t) {
                            const int32_t * row_ids = hw->h_pf_ids + (size_t) t * (size_t) row_stride;
                            for (int64_t k = 0; k < k_used; ++k) {
                                const int32_t e = row_ids[k];
                                if (e >= 0 && e < (int32_t) n_expert) {
                                    const int32_t ci = exp_to_item[(size_t) e];
                                    if (ci >= 0) {
                                        auto & it = hybrid_pf_job.items[(size_t) ci];
                                        const uint32_t pos = it.route_begin + it.route_count++;
                                        hybrid_pf_job.route_toks[pos]    = (int32_t) t;
                                        hybrid_pf_job.route_dst_idx[pos] = (int32_t) (t * k_used + k);
                                    }
                                }
                            }
                        }

                        // Remove CPU-assigned experts from GPU stream list & mark -1 in d_prefill_e2chunk!
                        hybrid_gpu_stream_experts.reserve(n_stream - chosen.size());
                        for (uint32_t i = 0u; i < n_stream; ++i) {
                            const int32_t e = stream_ptr[i];
                            if (e >= 0 && e < (int32_t) n_expert && !is_cpu_exp[(size_t) e]) {
                                hybrid_gpu_stream_experts.push_back(e);
                            }
                        }
                        stream_ptr = hybrid_gpu_stream_experts.data();
                        n_stream   = (uint32_t) hybrid_gpu_stream_experts.size();
                        if (sparse_single_shot) {
                            B = std::max<uint32_t>(1u, n_stream);
                            n_schunk = n_stream > 0u ? 1u : 0u;
                        } else {
                            n_schunk = (B > 0u && n_stream > 0u) ? ((n_stream + B - 1u) / B) : 0u;
                        }

                        std::vector<int32_t> h_e2c(n_expert, -1), h_e2l(n_expert, -1);
                        if (use_res_this_ub && R > 0u) {
                            for (uint32_t i = 0u; i < (uint32_t) st.prefill_res_experts.size(); ++i) {
                                const int32_t e = st.prefill_res_experts[i];
                                if (e >= 0 && e < (int32_t) n_expert) {
                                    h_e2c[(size_t) e] = 0;
                                    h_e2l[(size_t) e] = (int32_t) i;
                                }
                            }
                        }
                        for (uint32_t idx = 0u; idx < n_stream; ++idx) {
                            const int32_t e = hybrid_gpu_stream_experts[idx];
                            h_e2c[(size_t) e] = (int32_t) (1u + idx / B);
                            h_e2l[(size_t) e] = (int32_t) (idx % B);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2chunk, h_e2c.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                        CUDA_CHECK(cudaMemcpyAsync(st.d_prefill_e2local, h_e2l.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
                        restore_layout_after = true;

                        std::memcpy(hw->h_pf_dst_idx, hybrid_pf_job.route_dst_idx.data(),
                                    hybrid_pf_job.route_dst_idx.size() * sizeof(int32_t));
                        hw->submit_prefill(&hybrid_pf_job);
                        hybrid_pf_active = true;
                    }
                }
            }
        }
    }

    const uint32_t max_chunk_experts = std::max<uint32_t>(R, B);
    ggml_cuda_pool_alloc<int32_t> chunk_ids_buf(ctx.pool(), (size_t) ne_rows);
    ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool(), (size_t) (2 * ne_rows + max_chunk_experts + 1u));

    const bool is_fp16_bf16 =
        (w_up_or_ug->type == GGML_TYPE_BF16 || w_up_or_ug->type == GGML_TYPE_F16);
    const bool is_bf16 = (w_up_or_ug->type == GGML_TYPE_BF16);

    const int64_t ne10        = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t n_ff        = par_node->ne[0];
    const int64_t n_ff_padded = GGML_PAD(n_ff, MATRIX_ROW_PADDING);
    const int64_t n_embd_down = down_node->ne[0];
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t src1_stride_tok = (int64_t) (src1->nb[2] / ts_src1);
    const auto    unary_op    = (ggml_unary_op) par_node->op_params[0];
    const bool    is_unary_only = (w_gate == nullptr && unary_op == GGML_UNARY_OP_RELU);
    const float   limit       = *(const float *) (par_node->op_params + 1);
    const bool    is_dsv41_qat = (step.flags & GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT) != 0u;
    const float * dsv41_weights_ptr = nullptr;
    const float   dsv41_limit = (limit >= 1e-6f) ? limit : 10.0f;
    if (is_dsv41_qat) {
        GGML_ASSERT(w_gate != nullptr && !is_fp16_bf16);
        GGML_ASSERT(step.weights_tensor != nullptr && step.weights_tensor->data != nullptr);
        GGML_ASSERT(step.weights_tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(step.weights_tensor));
        GGML_ASSERT((n_ff % 32) == 0 && ggml_nelements(step.weights_tensor) == ne_rows);
        dsv41_weights_ptr = reinterpret_cast<const float *>(step.weights_tensor->data);
    }
    const int     dev_cc      = ggml_cuda_info().devices[ctx.device].cc;

    static const int prefill_q8_mode = []() -> int {
        const char * env = std::getenv("ESE_PREFILL_Q8_MODE");
        return (env && env[0]) ? std::atoi(env) : 3;
    }();
    const bool enable_single_pass_src1_q8 = (prefill_q8_mode & 1) != 0;
    const bool enable_fused_down_q8       = (prefill_q8_mode & 2) != 0;

    const bool use_single_pass_src1_q8 =
        enable_single_pass_src1_q8 &&
        !is_fp16_bf16 &&
        src1->ne[1] == 1 &&
        (ne10 % 4) == 0 &&
        (src1_stride_tok % 4) == 0 &&
        (ne10_padded % (4 * QK8_1)) == 0 &&
        !ggml_cuda_can_mul_mat_nvfp4_id(w_up_or_ug, src1, dev_cc) &&
        (w_gate == nullptr || !ggml_cuda_can_mul_mat_nvfp4_id(w_gate, src1, dev_cc)) &&
        (w_gate == nullptr || mmq_get_q8_1_ds_layout(w_up_or_ug->type) == mmq_get_q8_1_ds_layout(w_gate->type));

    const bool use_fused_down_q8 =
        enable_fused_down_q8 &&
        !is_fp16_bf16 &&
        (n_ff % 4) == 0 &&
        (n_ff_padded % (4 * QK8_1)) == 0 &&
        !ggml_cuda_can_mul_mat_nvfp4_id(w_down, par_node, dev_cc) &&
        (unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_GELU ||
         unary_op == GGML_UNARY_OP_SWIGLU_OAI || unary_op == GGML_UNARY_OP_RELU);

    ggml_cuda_pool_alloc<char>           src1_quantized(ctx.pool());
    ggml_cuda_pool_alloc<block_q8_1_mmq> src1_q8_tokens(ctx.pool());
    ggml_cuda_pool_alloc<uint16_t>       x_half_buf(ctx.pool());
    ggml_cuda_pool_alloc<uint16_t>       par_half_buf(ctx.pool());
    ggml_cuda_pool_alloc<float>          down_contig_buf(ctx.pool());
    const int32_t n_blocks_k  = (int32_t) (ne10_padded / (4 * QK8_1));
    const int32_t n_blocks_ff = (int32_t) (n_ff_padded / (4 * QK8_1));
    if (!is_fp16_bf16) {
        const size_t nbytes_src1_q8_1 = (size_t) ne_rows * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1
                                      + 128u * 4u * sizeof(block_q8_1);
        const size_t nbytes_down_q8_1 = use_fused_down_q8
            ? ((size_t) ne_rows * (size_t) n_ff_padded * sizeof(block_q8_1) / QK8_1
               + 128u * 4u * sizeof(block_q8_1))
            : 0u;
        src1_quantized.alloc(std::max(nbytes_src1_q8_1, nbytes_down_q8_1));
        if (use_single_pass_src1_q8) {
            src1_q8_tokens.alloc((size_t) n_blocks_k * (size_t) n_tokens);
            const int64_t block_num_y = (ne10_padded + 4 * 256 - 1) / (4 * 256);
            const dim3 qgrid((uint32_t) n_tokens, (uint32_t) block_num_y, 1u);
            switch (mmq_get_q8_1_ds_layout(w_up_or_ug->type)) {
                case MMQ_Q8_1_DS_LAYOUT_D4:
                    gpu_expert_quantize_src1_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D4><<<qgrid, 256, 0, compute_stream>>>(
                            (const float *) src1->data, src1_q8_tokens.get(), ne10, src1_stride_tok, ne10_padded, (int32_t) n_tokens);
                    break;
                case MMQ_Q8_1_DS_LAYOUT_DS4:
                    gpu_expert_quantize_src1_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_DS4><<<qgrid, 256, 0, compute_stream>>>(
                            (const float *) src1->data, src1_q8_tokens.get(), ne10, src1_stride_tok, ne10_padded, (int32_t) n_tokens);
                    break;
                case MMQ_Q8_1_DS_LAYOUT_D2S6:
                    gpu_expert_quantize_src1_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6><<<qgrid, 256, 0, compute_stream>>>(
                            (const float *) src1->data, src1_q8_tokens.get(), ne10, src1_stride_tok, ne10_padded, (int32_t) n_tokens);
                    break;
                default:
                    GGML_ABORT("unsupported Q8_1 ds_layout");
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        x_half_buf.alloc((size_t) ne_rows * (size_t) ne10);
        par_half_buf.alloc((size_t) ne_rows * (size_t) n_ff);
        down_contig_buf.alloc((size_t) ne_rows * (size_t) n_embd_down);
    }

    ggml_cuda_pool_alloc<char> dst_up_or_ug_buf(ctx.pool());
    ggml_cuda_pool_alloc<char> dst_gate_buf(ctx.pool());
    const size_t par_nbytes = ggml_nbytes(par_node);
    if (w_gate != nullptr) {
        dst_up_or_ug_buf.alloc(par_nbytes);
        dst_gate_buf.alloc(par_nbytes);
    } else {
        dst_up_or_ug_buf.alloc(is_unary_only ? par_nbytes : (2u * par_nbytes));
    }
    // Clear down output once (preserves 0 for negative sentinel routes) & par row 0 (safe unused tail).
    CUDA_CHECK(cudaMemsetAsync(down_node->data, 0, ggml_nbytes(down_node), compute_stream));
    if (!is_fp16_bf16 && !use_fused_down_q8) {
        CUDA_CHECK(cudaMemsetAsync(par_node->data, 0, (size_t) par_node->ne[0] * sizeof(float), compute_stream));
    }

    ggml_tensor chunk_ids_t = *ids_in;
    chunk_ids_t.data  = chunk_ids_buf.get();
    chunk_ids_t.ne[0] = k_used;
    chunk_ids_t.ne[1] = n_tokens;
    chunk_ids_t.ne[2] = 1;
    chunk_ids_t.ne[3] = 1;
    chunk_ids_t.nb[0] = sizeof(int32_t);
    chunk_ids_t.nb[1] = (size_t) k_used * sizeof(int32_t);
    chunk_ids_t.nb[2] = chunk_ids_t.nb[1] * (size_t) n_tokens;
    chunk_ids_t.nb[3] = chunk_ids_t.nb[2];

    const bool dedup_moe_quant = (!is_fp16_bf16 && !use_single_pass_src1_q8 && k_used > 1);

    // Helper: compute up/gate + sparse-indexed activation + down (reusing ids_dst/expert_bounds!).
    auto compute_chunk = [&](int32_t chunk_id, uint32_t cnt, uint32_t slot_base) {
        if (cnt == 0u) return;
        cache->prefill_chunks++;

        const int32_t remap_blocks = (int32_t) std::min<int64_t>(64, (ne_rows + 255) / 256);
        gpu_expert_chunk_remap_ids_mapped_kernel<<<remap_blocks, 256, 0, compute_stream>>>(
                reinterpret_cast<const int32_t *>(ids_in->data),
                st.d_prefill_e2chunk,
                st.d_prefill_e2local,
                chunk_ids_buf.get(),
                (int32_t) n_expert,
                (int32_t) n_tokens,
                (int32_t) k_used,
                row_stride,
                chunk_id);

        int32_t * ids_src1      = ids_device.get();
        int32_t * ids_dst       = ids_src1 + ne_rows;
        int32_t * expert_bounds = ids_dst  + ne_rows;

        if (!use_single_pass_src1_q8 || !use_fused_down_q8) {
            CUDA_CHECK(cudaMemsetAsync(ids_src1, dedup_moe_quant ? 0xFF : 0, (size_t) ne_rows * sizeof(int32_t), compute_stream));
        }
        CUDA_CHECK(cudaMemsetAsync(ids_dst,  0, (size_t) ne_rows * sizeof(int32_t), compute_stream));

        compute_row_ids(chunk_ids_buf.get(), ids_src1, ids_dst, expert_bounds,
                (int64_t) cnt, n_tokens, k_used, src1->ne[1], src1->nb[1], src1->nb[2],
                chunk_ids_t.nb[1], dedup_moe_quant, compute_stream);

        if (is_fp16_bf16) {
            static const bool force_cublas_prefill = []() {
                const char * e = std::getenv("ESE_EXPERT_PREFILL_CUBLAS");
                return e != nullptr && std::strcmp(e, "1") == 0;
            }();
            const int cc = ggml_cuda_info().devices[ctx.device].cc;
            const bool can_wmma_grouped = !force_cublas_prefill &&
                cnt <= 256u &&
                (ne10 % 16) == 0 && (n_ff % 16) == 0 &&
                (is_bf16 ? (cc >= CC_AMPERE) : (cc >= CC_VOLTA));
            const int64_t ne01_w = w_up_or_ug->ne[1];
            float * y_up_f32   = reinterpret_cast<float *>(dst_up_or_ug_buf.get());
            float * y_gate_f32 = w_gate ? reinterpret_cast<float *>(dst_gate_buf.get()) : nullptr;

            if (can_wmma_grouped) {
                // ESE v3.0 R5c: 100% Zero-Sync Device-Side Persistent WMMA Grouped GEMM!
                // Zero D2H expert_bounds, zero cudaStreamSynchronize, 100% copy_stream H2D overlap.
                const int32_t * d_total_rows = expert_bounds + cnt;
                const int32_t row_blocks = (int32_t) std::min<int64_t>(256, std::max<int64_t>(32, ne_rows));
                const int32_t gemm_blocks = std::min<int32_t>(
                        ggml_cuda_info().devices[ctx.device].nsm * 4, 256);
                if (is_bf16) {
                    gpu_expert_gather_cast_f32_to_half_kernel<true><<<row_blocks, 256, 0, compute_stream>>>(
                            reinterpret_cast<const char *>(src1->data), src1->nb[1],
                            ids_src1, x_half_buf.get(), 0, (int32_t) ne10, d_total_rows);
                    gpu_expert_grouped_gemm_wmma_kernel<true><<<gemm_blocks, 128, 0, compute_stream>>>(
                            x_half_buf.get(), reinterpret_cast<const char *>(w_up_or_ug->data), w_up_or_ug->nb[2],
                            y_up_f32, expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) ne01_w, (int32_t) ne10);
                    if (w_gate != nullptr) {
                        gpu_expert_grouped_gemm_wmma_kernel<true><<<gemm_blocks, 128, 0, compute_stream>>>(
                                x_half_buf.get(), reinterpret_cast<const char *>(w_gate->data), w_gate->nb[2],
                                y_gate_f32, expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) ne01_w, (int32_t) ne10);
                    }
                } else {
                    gpu_expert_gather_cast_f32_to_half_kernel<false><<<row_blocks, 256, 0, compute_stream>>>(
                            reinterpret_cast<const char *>(src1->data), src1->nb[1],
                            ids_src1, x_half_buf.get(), 0, (int32_t) ne10, d_total_rows);
                    gpu_expert_grouped_gemm_wmma_kernel<false><<<gemm_blocks, 128, 0, compute_stream>>>(
                            x_half_buf.get(), reinterpret_cast<const char *>(w_up_or_ug->data), w_up_or_ug->nb[2],
                            y_up_f32, expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) ne01_w, (int32_t) ne10);
                    if (w_gate != nullptr) {
                        gpu_expert_grouped_gemm_wmma_kernel<false><<<gemm_blocks, 128, 0, compute_stream>>>(
                                x_half_buf.get(), reinterpret_cast<const char *>(w_gate->data), w_gate->nb[2],
                                y_gate_f32, expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) ne01_w, (int32_t) ne10);
                    }
                }

                const bool two_comp = (w_gate == nullptr);
                const float * g_src = two_comp ? y_up_f32 : y_gate_f32;
                const float * u_src = two_comp ? nullptr  : y_up_f32;
                auto launch_act_dev = [&](auto tag_two, auto tag_bf16) {
                    constexpr bool TC = decltype(tag_two)::value;
                    constexpr bool BF = decltype(tag_bf16)::value;
                    if (unary_op == GGML_UNARY_OP_SILU) {
                        gpu_expert_fused_mul_unary_to_half_kernel<TC, 0, BF><<<row_blocks, 256, 0, compute_stream>>>(
                                g_src, u_src, par_half_buf.get(), 0, (int32_t) n_ff, limit, d_total_rows);
                    } else if (unary_op == GGML_UNARY_OP_GELU) {
                        gpu_expert_fused_mul_unary_to_half_kernel<TC, 1, BF><<<row_blocks, 256, 0, compute_stream>>>(
                                g_src, u_src, par_half_buf.get(), 0, (int32_t) n_ff, limit, d_total_rows);
                    } else if (unary_op == GGML_UNARY_OP_RELU) {
                        gpu_expert_fused_mul_unary_to_half_kernel<TC, 3, BF><<<row_blocks, 256, 0, compute_stream>>>(
                                g_src, u_src, par_half_buf.get(), 0, (int32_t) n_ff, limit, d_total_rows);
                    } else {
                        gpu_expert_fused_mul_unary_to_half_kernel<TC, 2, BF><<<row_blocks, 256, 0, compute_stream>>>(
                                g_src, u_src, par_half_buf.get(), 0, (int32_t) n_ff, limit, d_total_rows);
                    }
                };
                if (two_comp) {
                    if (is_bf16) launch_act_dev(std::true_type{},  std::true_type{});
                    else         launch_act_dev(std::true_type{},  std::false_type{});
                } else {
                    if (is_bf16) launch_act_dev(std::false_type{}, std::true_type{});
                    else         launch_act_dev(std::false_type{}, std::false_type{});
                }

                if (is_bf16) {
                    gpu_expert_grouped_gemm_wmma_kernel<true><<<gemm_blocks, 128, 0, compute_stream>>>(
                            par_half_buf.get(), reinterpret_cast<const char *>(w_down->data), w_down->nb[2],
                            down_contig_buf.get(), expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) n_embd_down, (int32_t) n_ff);
                } else {
                    gpu_expert_grouped_gemm_wmma_kernel<false><<<gemm_blocks, 128, 0, compute_stream>>>(
                            par_half_buf.get(), reinterpret_cast<const char *>(w_down->data), w_down->nb[2],
                            down_contig_buf.get(), expert_bounds, (int32_t) cnt, (int32_t) slot_base, (int32_t) n_embd_down, (int32_t) n_ff);
                }

                gpu_expert_scatter_f32_kernel<<<row_blocks, 256, 0, compute_stream>>>(
                        down_contig_buf.get(), reinterpret_cast<float *>(down_node->data),
                        ids_dst, 0, (int32_t) n_embd_down, d_total_rows);
                CUDA_CHECK(cudaGetLastError());
                return;
            }

            // Legacy cuBLAS fallback (ESE_EXPERT_PREFILL_CUBLAS=1 or non-multiple-of-16 K).
            int32_t * h_bounds = cache->h_prefill_bounds;
            CUDA_CHECK(cudaMemcpyAsync(h_bounds, expert_bounds, (size_t) (cnt + 1u) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            const int32_t total_rows = h_bounds[cnt];
            if (total_rows <= 0) {
                return;
            }

            const int32_t row_blocks = std::min<int32_t>(256, total_rows);
            if (is_bf16) {
                gpu_expert_gather_cast_f32_to_half_kernel<true><<<row_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const char *>(src1->data), src1->nb[1],
                        ids_src1, x_half_buf.get(), total_rows, (int32_t) ne10);
            } else {
                gpu_expert_gather_cast_f32_to_half_kernel<false><<<row_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const char *>(src1->data), src1->nb[1],
                        ids_src1, x_half_buf.get(), total_rows, (int32_t) ne10);
            }

            cublasHandle_t cublas_h = ctx.cublas_handle(ctx.device, compute_stream);
            const cudaDataType_t half_dtype = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
            const float alpha_f32 = 1.0f;
            const float beta_f32  = 0.0f;

            for (uint32_t e = 0u; e < cnt; ++e) {
                const int32_t b   = h_bounds[e];
                const int32_t n_e = h_bounds[e + 1u] - b;
                if (n_e <= 0) continue;
                const void * x_ptr  = x_half_buf.get() + (size_t) b * (size_t) ne10;
                const void * w0_ptr = reinterpret_cast<const char *>(w_up_or_ug->data)
                        + (size_t) (slot_base + e) * w_up_or_ug->nb[2];
                CUBLAS_CHECK(cublasGemmEx(
                        cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) ne01_w, (int) n_e, (int) ne10,
                        &alpha_f32, w0_ptr, half_dtype, (int) ne10,
                                    x_ptr,  half_dtype, (int) ne10,
                        &beta_f32,  y_up_f32 + (size_t) b * (size_t) ne01_w, CUDA_R_32F, (int) ne01_w,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (w_gate != nullptr) {
                    const void * w1_ptr = reinterpret_cast<const char *>(w_gate->data)
                            + (size_t) (slot_base + e) * w_gate->nb[2];
                    CUBLAS_CHECK(cublasGemmEx(
                            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            (int) ne01_w, (int) n_e, (int) ne10,
                            &alpha_f32, w1_ptr, half_dtype, (int) ne10,
                                        x_ptr,  half_dtype, (int) ne10,
                            &beta_f32,  y_gate_f32 + (size_t) b * (size_t) ne01_w, CUDA_R_32F, (int) ne01_w,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }

            const bool two_comp = (w_gate == nullptr);
            const float * g_src = two_comp ? y_up_f32 : y_gate_f32;
            const float * u_src = two_comp ? nullptr  : y_up_f32;
            auto launch_act = [&](auto tag_two, auto tag_bf16) {
                constexpr bool TC = decltype(tag_two)::value;
                constexpr bool BF = decltype(tag_bf16)::value;
                if (unary_op == GGML_UNARY_OP_SILU) {
                    gpu_expert_fused_mul_unary_to_half_kernel<TC, 0, BF><<<row_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, par_half_buf.get(), total_rows, (int32_t) n_ff, limit);
                } else if (unary_op == GGML_UNARY_OP_GELU) {
                    gpu_expert_fused_mul_unary_to_half_kernel<TC, 1, BF><<<row_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, par_half_buf.get(), total_rows, (int32_t) n_ff, limit);
                } else if (unary_op == GGML_UNARY_OP_RELU) {
                    gpu_expert_fused_mul_unary_to_half_kernel<TC, 3, BF><<<row_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, par_half_buf.get(), total_rows, (int32_t) n_ff, limit);
                } else {
                    gpu_expert_fused_mul_unary_to_half_kernel<TC, 2, BF><<<row_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, par_half_buf.get(), total_rows, (int32_t) n_ff, limit);
                }
            };
            if (two_comp) {
                if (is_bf16) launch_act(std::true_type{},  std::true_type{});
                else         launch_act(std::true_type{},  std::false_type{});
            } else {
                if (is_bf16) launch_act(std::false_type{}, std::true_type{});
                else         launch_act(std::false_type{}, std::false_type{});
            }

            for (uint32_t e = 0u; e < cnt; ++e) {
                const int32_t b   = h_bounds[e];
                const int32_t n_e = h_bounds[e + 1u] - b;
                if (n_e <= 0) continue;
                const void * p_ptr  = par_half_buf.get() + (size_t) b * (size_t) n_ff;
                const void * wd_ptr = reinterpret_cast<const char *>(w_down->data)
                        + (size_t) (slot_base + e) * w_down->nb[2];
                CUBLAS_CHECK(cublasGemmEx(
                        cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) n_embd_down, (int) n_e, (int) n_ff,
                        &alpha_f32, wd_ptr, half_dtype, (int) n_ff,
                                    p_ptr,  half_dtype, (int) n_ff,
                        &beta_f32,  down_contig_buf.get() + (size_t) b * (size_t) n_embd_down,
                        CUDA_R_32F, (int) n_embd_down,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }

            gpu_expert_scatter_f32_kernel<<<row_blocks, 256, 0, compute_stream>>>(
                    down_contig_buf.get(), reinterpret_cast<float *>(down_node->data),
                    ids_dst, total_rows, (int32_t) n_embd_down);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (use_single_pass_src1_q8) {
            const int32_t gather_blks = (int32_t) std::min<int64_t>(256, std::max<int64_t>(32, ne_rows / 4));
            gpu_expert_gather_q8_1_mmq_kernel<<<gather_blks, 256, 0, compute_stream>>>(
                    src1_q8_tokens.get(),
                    reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                    ids_dst,
                    expert_bounds,
                    (int32_t) cnt,
                    (int32_t) k_used,
                    (int32_t) n_tokens,
                    (int32_t) ne_rows,
                    n_blocks_k);
        } else if (dedup_moe_quant) {
            quantize_mmq_q8_1_cuda_id_broadcast((const float *) src1->data, ids_src1, src1_quantized.get(),
                    w_up_or_ug->type, ne10, src1->nb[2] / ts_src1, ne10_padded, n_tokens, k_used, compute_stream);
        } else {
            quantize_mmq_q8_1_cuda_id((const float *) src1->data, ids_src1, src1_quantized.get(),
                    w_up_or_ug->type, ne10, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[2] / ts_src1,
                    ne10_padded, ne_rows, 1, 1, compute_stream);
        }

        ggml_tensor dst_row = *par_node;
        dst_row.op = GGML_OP_MUL_MAT;
        dst_row.op_params[0] = GGML_PREC_DEFAULT;

        ggml_tensor w0_chunk = *w_up_or_ug;
        w0_chunk.data  = reinterpret_cast<char *>(w_up_or_ug->data) + (size_t) slot_base * w_up_or_ug->nb[2];
        w0_chunk.ne[2] = (int64_t) cnt;

        const int32_t act_blocks = (int32_t) std::min<int64_t>(256, std::max<int64_t>(32, ne_rows / 4));

        if (w_gate != nullptr) {
            dst_row.data = dst_up_or_ug_buf.get();
            ggml_cuda_mul_mat_q_id(ctx, &w0_chunk, src1, &chunk_ids_t, &dst_row,
                    reinterpret_cast<char *>(ids_device.get()), src1_quantized.get(), (int64_t) n_expert);

            ggml_tensor w1_chunk = *w_gate;
            w1_chunk.data  = reinterpret_cast<char *>(w_gate->data) + (size_t) slot_base * w_gate->nb[2];
            w1_chunk.ne[2] = (int64_t) cnt;
            dst_row.data = dst_gate_buf.get();
            ggml_cuda_mul_mat_q_id(ctx, &w1_chunk, src1, &chunk_ids_t, &dst_row,
                    reinterpret_cast<char *>(ids_device.get()), src1_quantized.get(), (int64_t) n_expert);
        } else {
            if (!is_unary_only) {
                dst_row.ne[0] *= 2;
                dst_row.nb[1] *= 2;
                dst_row.nb[2] *= 2;
                dst_row.nb[3] *= 2;
            }
            dst_row.data = dst_up_or_ug_buf.get();
            ggml_cuda_mul_mat_q_id(ctx, &w0_chunk, src1, &chunk_ids_t, &dst_row,
                    reinterpret_cast<char *>(ids_device.get()), src1_quantized.get(), (int64_t) n_expert);
        }

        ggml_tensor wd_chunk = *w_down;
        wd_chunk.data  = reinterpret_cast<char *>(w_down->data) + (size_t) slot_base * w_down->nb[2];
        wd_chunk.ne[2] = (int64_t) cnt;

        if (use_fused_down_q8) {
            if (is_dsv41_qat) {
                const float * g_src = reinterpret_cast<const float *>(dst_gate_buf.get());
                const float * u_src = reinterpret_cast<const float *>(dst_up_or_ug_buf.get());
                const auto down_layout = mmq_get_q8_1_ds_layout(w_down->type);
                if (down_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    gpu_expert_fused_dsv41_to_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D4><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, dsv41_weights_ptr, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, dsv41_limit);
                } else if (down_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                    gpu_expert_fused_dsv41_to_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_DS4><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, dsv41_weights_ptr, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, dsv41_limit);
                } else {
                    gpu_expert_fused_dsv41_to_q8_1_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, dsv41_weights_ptr, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, dsv41_limit);
                }
                ggml_cuda_mul_mat_q_id(ctx, &wd_chunk, par_node, &chunk_ids_t, down_node,
                        reinterpret_cast<char *>(ids_device.get()), src1_quantized.get(), (int64_t) n_expert);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            const bool two_comp = (w_gate == nullptr);
            const float * g_src = reinterpret_cast<const float *>(two_comp ? dst_up_or_ug_buf.get() : dst_gate_buf.get());
            const float * u_src = two_comp ? nullptr : reinterpret_cast<const float *>(dst_up_or_ug_buf.get());
            auto launch_fused_down = [&](auto tag_two, auto tag_layout) {
                constexpr bool TC = decltype(tag_two)::value;
                constexpr mmq_q8_1_ds_layout DL = decltype(tag_layout)::value;
                if (unary_op == GGML_UNARY_OP_SILU) {
                    gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel<TC, 0, DL><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, limit);
                } else if (unary_op == GGML_UNARY_OP_GELU) {
                    gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel<TC, 1, DL><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, limit);
                } else if (unary_op == GGML_UNARY_OP_RELU) {
                    gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel<TC, 3, DL><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, limit);
                } else {
                    gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel<TC, 2, DL><<<act_blocks, 256, 0, compute_stream>>>(
                            g_src, u_src, reinterpret_cast<block_q8_1_mmq *>(src1_quantized.get()),
                            ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, n_blocks_ff, (int32_t) ne_rows, limit);
                }
            };
            const auto down_layout = mmq_get_q8_1_ds_layout(w_down->type);
            if (two_comp) {
                if (down_layout == MMQ_Q8_1_DS_LAYOUT_D4)       launch_fused_down(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
                else if (down_layout == MMQ_Q8_1_DS_LAYOUT_DS4) launch_fused_down(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
                else                                            launch_fused_down(std::true_type{},  std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{});
            } else {
                if (down_layout == MMQ_Q8_1_DS_LAYOUT_D4)       launch_fused_down(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
                else if (down_layout == MMQ_Q8_1_DS_LAYOUT_DS4) launch_fused_down(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
                else                                            launch_fused_down(std::false_type{}, std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{});
            }
            ggml_cuda_mul_mat_q_id(ctx, &wd_chunk, par_node, &chunk_ids_t, down_node,
                    reinterpret_cast<char *>(ids_device.get()), src1_quantized.get(), (int64_t) n_expert);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (is_dsv41_qat) {
            gpu_expert_fused_dsv41_indexed_kernel<<<act_blocks, 256, 0, compute_stream>>>(
                    reinterpret_cast<const float *>(dst_gate_buf.get()),
                    reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                    dsv41_weights_ptr,
                    reinterpret_cast<float *>(par_node->data),
                    ids_dst, expert_bounds, (int32_t) cnt, (int32_t) n_ff, dsv41_limit);
        } else if (w_gate != nullptr) {
            if (unary_op == GGML_UNARY_OP_SILU) {
                gpu_expert_fused_mul_unary_indexed_kernel<false, 0><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_gate_buf.get()),
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_GELU) {
                gpu_expert_fused_mul_unary_indexed_kernel<false, 1><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_gate_buf.get()),
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_RELU) {
                gpu_expert_fused_mul_unary_indexed_kernel<true, 3><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        nullptr,
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32(
                        reinterpret_cast<const float *>(dst_gate_buf.get()),
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<float *>(par_node->data),
                        ggml_nelements(par_node), dst_row.ne[0], dst_row.ne[0], dst_row.ne[0],
                        1.702f, 7.0f, compute_stream);
            } else {
                ggml_fused_mul_unary(ctx, unary_op, ggml_nelements(&dst_row),
                        reinterpret_cast<const float *>(dst_gate_buf.get()),
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<float *>(par_node->data), limit);
            }
        } else {
            if (unary_op == GGML_UNARY_OP_SILU) {
                gpu_expert_fused_mul_unary_indexed_kernel<true, 0><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        nullptr,
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_GELU) {
                gpu_expert_fused_mul_unary_indexed_kernel<true, 1><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        nullptr,
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_RELU) {
                gpu_expert_fused_mul_unary_indexed_kernel<true, 3><<<act_blocks, 256, 0, compute_stream>>>(
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        nullptr,
                        reinterpret_cast<float *>(par_node->data),
                        ids_dst, expert_bounds, (int32_t) cnt, (int32_t) par_node->ne[0], limit);
            } else if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32(
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()) + par_node->ne[0],
                        reinterpret_cast<float *>(par_node->data),
                        ggml_nelements(par_node), par_node->ne[0], w_up_or_ug->ne[1], w_up_or_ug->ne[1],
                        1.702f, 7.0f, compute_stream);
            } else {
                ggml_fused_mul_unary(ctx, unary_op, ggml_nelements(par_node), par_node->ne[0],
                        reinterpret_cast<const float *>(dst_up_or_ug_buf.get()),
                        reinterpret_cast<float *>(par_node->data), limit);
            }
        }

        // Reuse ids_dst & expert_bounds directly for down_node (eliminates 2nd mmq_ids_helper launch!).
        CUDA_CHECK(cudaMemcpyAsync(ids_src1, ids_dst, (size_t) ne_rows * sizeof(int32_t),
                cudaMemcpyDeviceToDevice, compute_stream));
        ggml_cuda_mul_mat_q_id(ctx, &wd_chunk, par_node, &chunk_ids_t, down_node,
                reinterpret_cast<char *>(ids_device.get()), nullptr, (int64_t) n_expert);
        CUDA_CHECK(cudaGetLastError());
    };

    // 3) Consume lookahead prefetch state and execute Pinned Resident Prefix (chunk_id = 0).
    const uint32_t pp_base[2] = { R, sparse_single_shot ? R : (R + B) };
    uint32_t prefetched_pp = st.prefill_prefetched_pp;
    st.prefill_prefetched_pp = 0u;

    if (use_res_this_ub && R > 0u) {
        if (st.prefill_res_in_flight) {
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, st.ev_res_h2d, 0));
            st.prefill_res_in_flight = false;
        } else if (!st.prefill_resident_valid) {
            CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[0], compute_stream));
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[0], 0));
            enqueue_h2d_expert_list(cache, st, st.prefill_res_experts.data(), R, 0u, copy_stream, /*insert_l2=*/false);
            CUDA_CHECK(cudaEventRecord(st.ev_res_h2d, copy_stream));
            st.prefill_resident_valid = true;
            for (uint32_t i = 0; i < R; ++i) {
                st.prefill_slot_map_host[i] = st.prefill_res_experts[i];
            }
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, st.ev_res_h2d, 0));
        } else {
            cache->prefill_resident_saved_bytes += (uint64_t) R * st.expert_total_bytes;
        }

        // Overlap Resident-R compute with Chunk-0 H2D / io_uring!
        // In non-UVA 3-tier mode, enqueue_h2d_expert_list runs blocking CPU io_uring reads, so
        // submit Resident-R compute FIRST so the GPU runs Chunk 0 while the CPU reads Stream Chunk 0!
        if (!cache->uva_mode) {
            if (n_schunk > 0u && prefetched_pp == 0u) {
                CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[0], compute_stream));
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[0], 0));
            }
            if (!skip_res_compute) {
                compute_chunk(0, R, 0u);
            }
            if (n_schunk > 0u && prefetched_pp == 0u) {
                const uint32_t cnt0 = std::min<uint32_t>(B, n_stream);
                enqueue_h2d_expert_list(cache, st, stream_ptr, cnt0, pp_base[0], copy_stream);
                CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[0], copy_stream));
                prefetched_pp = 1u;
            }
        } else {
            if (n_schunk > 0u && prefetched_pp == 0u) {
                const uint32_t cnt0 = std::min<uint32_t>(B, n_stream);
                CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[0], compute_stream));
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[0], 0));
                enqueue_h2d_expert_list(cache, st, stream_ptr, cnt0, pp_base[0], copy_stream);
                CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[0], copy_stream));
                prefetched_pp = 1u;
            }
            if (!skip_res_compute) {
                compute_chunk(0, R, 0u);
            }
        }
    }

    // 4) Stream remaining chunks (chunk_id = 1 .. n_schunk) through double-buffered Ping-Pong Buffers 0 & 1!
    bool next_layer_prefetched = false;
    auto try_prefetch_next_layer = [&]() {
        if (next_layer_prefetched || !next_step || next_step->cache != cache) {
            return;
        }
        // Only blindly prefetch next layer's full chunks on dense UVA ubatches without hybrid Zipf split!
        if (!cache->uva_mode || can_hybrid_prefill || (uint64_t) ne_rows < (uint64_t) n_expert * 3u) {
            return;
        }
        if (next_step->mode != GGML_GPU_EXPERT_STEP_PREFILL_STREAM &&
            next_step->mode != GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED) {
            return;
        }
        const int32_t next_entry = (next_step->layer_idx >= 0 && (size_t) next_step->layer_idx < cache->layer_to_entry.size())
            ? cache->layer_to_entry[(size_t) next_step->layer_idx] : -1;
        if (next_entry >= 0 && next_entry != entry) {
            prefetch_layer_for_prefill(cache, cache->layers[(size_t) next_entry], compute_stream, copy_stream);
            next_layer_prefetched = true;
        }
    };

    if (n_schunk > 0u) {
        if (prefetched_pp == 0u) {
            const uint32_t cnt0 = std::min<uint32_t>(B, n_stream);
            CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[0], compute_stream));
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[0], 0));
            enqueue_h2d_expert_list(cache, st, stream_ptr, cnt0, pp_base[0], copy_stream);
            CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[0], copy_stream));
            prefetched_pp = 1u;
        }

        for (uint32_t k = 0u; k < n_schunk; ++k) {
            const uint32_t cur = k & 1u;
            const uint32_t nxt = (k + 1u) & 1u;
            const uint32_t off = k * B;
            const uint32_t cnt = std::min<uint32_t>(B, n_stream - off);

            if (!cache->uva_mode) {
                // Over-RAM bounce mode: launch GPU compute on chunk `cur` FIRST so the CPU
                // immediately enters io_uring O_DIRECT NVMe read for chunk `k+1` while the
                // GPU is actively crunching chunk `k` (zero cold chunk-1 stall!).
                CUDA_CHECK(cudaStreamWaitEvent(compute_stream, st.ev_pp_h2d[cur], 0));
                compute_chunk((int32_t) (1u + k), cnt, pp_base[cur]);
                CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[cur], compute_stream));
                // Flush GPU work immediately before blocking CPU in io_uring read_batch.
                (void) cudaStreamQuery(compute_stream);

                if (k + 1u < n_schunk) {
                    if (k + 1u >= prefetched_pp) {
                        const uint32_t off_next = (k + 1u) * B;
                        const uint32_t cnt_next = std::min<uint32_t>(B, n_stream - off_next);
                        if (k >= 1u) {
                            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[nxt], 0));
                        }
                        enqueue_h2d_expert_list(cache, st, stream_ptr + off_next, cnt_next, pp_base[nxt], copy_stream);
                        CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[nxt], copy_stream));
                    }
                } else {
                    try_prefetch_next_layer();
                }
            } else {
                // Launch H2D DMA for Chunk k+1 BEFORE computing Chunk k (unless already prefetched)!
                if (k + 1u < n_schunk) {
                    if (k + 1u >= prefetched_pp) {
                        const uint32_t off_next = (k + 1u) * B;
                        const uint32_t cnt_next = std::min<uint32_t>(B, n_stream - off_next);
                        if (k >= 1u) {
                            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, st.ev_pp_comp[nxt], 0));
                        }
                        enqueue_h2d_expert_list(cache, st, stream_ptr + off_next, cnt_next, pp_base[nxt], copy_stream);
                        CUDA_CHECK(cudaEventRecord(st.ev_pp_h2d[nxt], copy_stream));
                    }
                } else {
                    // This is the LAST chunk of layer `il`: immediately start Layer `il+1`'s DMA
                    // on copy_stream so it overlaps with Layer `il`'s tail + Layer `il+1`'s attention!
                    try_prefetch_next_layer();
                }

                CUDA_CHECK(cudaStreamWaitEvent(compute_stream, st.ev_pp_h2d[cur], 0));
                compute_chunk((int32_t) (1u + k), cnt, pp_base[cur]);
                CUDA_CHECK(cudaEventRecord(st.ev_pp_comp[cur], compute_stream));
            }

            // Track exact logical experts currently occupying ping-pong buffer `cur` for instant adopt!
            if (sparse_single_shot) {
                st.prefill_slot_map_host.assign((size_t) st.desc.n_slots, -1);
                for (uint32_t j = 0u; j < cnt && j < st.desc.n_slots; ++j) {
                    st.prefill_slot_map_host[j] = stream_ptr[off + j];
                }
            } else {
                for (uint32_t j = 0u; j < B; ++j) {
                    const uint32_t slot = pp_base[cur] + j;
                    if (slot < st.desc.n_slots) {
                        st.prefill_slot_map_host[slot] = (j < cnt) ? stream_ptr[off + j] : -1;
                    }
                }
            }
        }
    } else {
        try_prefetch_next_layer();
    }

    if (hybrid_pf_active) {
        auto * hw = cache->hybrid_worker.get();
        auto & hds = hw->devs[st.desc.device];
        hw->wait_prefill();
        if (!cache->uva_mode && st.l2.active() && st.l2.mu != nullptr && st.l2.pool != nullptr) {
            std::lock_guard<std::mutex> lk(*st.l2.mu);
            for (const auto & it : hybrid_pf_job.items) {
                if (it.l2_slot >= 0 && (uint32_t) it.l2_slot < st.l2.pool->slot_cpu_pin.size() &&
                    st.l2.pool->slot_cpu_pin[(size_t) it.l2_slot] > 0u) {
                    st.l2.pool->slot_cpu_pin[(size_t) it.l2_slot]--;
                }
            }
        }
        const int32_t n_cpu_r = (int32_t) hybrid_pf_job.route_dst_idx.size();
        if (n_cpu_r > 0) {
            ggml_cuda_pool_alloc<float>   d_cpu_out(ctx.pool(), (size_t) n_cpu_r * (size_t) n_embd_down);
            ggml_cuda_pool_alloc<int32_t> d_cpu_dst(ctx.pool(), (size_t) n_cpu_r);
            CUDA_CHECK(cudaMemcpyAsync(d_cpu_out.get(), hw->h_pf_out,
                    (size_t) n_cpu_r * (size_t) n_embd_down * sizeof(float),
                    cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_cpu_dst.get(), hw->h_pf_dst_idx,
                    (size_t) n_cpu_r * sizeof(int32_t),
                    cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaEventRecord(hds.ev_pf_h2d_done, compute_stream));
            hds.pf_h2d_recorded = true;
            const int32_t scatter_blks = std::min<int32_t>(256, n_cpu_r);
            gpu_expert_scatter_f32_kernel<<<scatter_blks, 256, 0, compute_stream>>>(
                    d_cpu_out.get(),
                    reinterpret_cast<float *>(down_node->data),
                    d_cpu_dst.get(),
                    n_cpu_r,
                    (int32_t) n_embd_down);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    if (restore_layout_after) {
        upload_prefill_chunk_tables(st, compute_stream);
    }
    st.cache_dirty_from_prefill = true;
    st.prefill_ubatch_seen++;
}

GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs) {
    return ggml_backend_cuda_gpu_expert_cache_create_v2(layers, n_layers, policy, min_hot_obs, -1);
}

GGML_CALL struct ggml_cuda_gpu_expert_cache * ggml_backend_cuda_gpu_expert_cache_create_v2(
        const struct ggml_gpu_expert_layer_desc * layers,
        int n_layers,
        uint32_t policy,
        uint32_t min_hot_obs,
        int64_t l2_ram_budget_bytes) {
    if (!layers || n_layers <= 0) {
        return nullptr;
    }

    if (l2_ram_budget_bytes < 0) {
        if (const char * env_l2 = std::getenv("ESE_EXPERT_L2_RAM_MIB")) {
            const long long mib = std::atoll(env_l2);
            if (mib >= 0) {
                l2_ram_budget_bytes = (int64_t) mib * 1024LL * 1024LL;
            }
        }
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

    // 1) Coalesce contiguous/near-contiguous host expert weight spans without rounding
    //    outward past tensor ends (prevents pinning unrelated glibc brk-heap neighbors
    //    that share boundary 4 KiB pages, which would break cudaMemcpyAsync across pages).
    const size_t page_sz = query_os_page_size();
    std::vector<std::pair<uintptr_t, uintptr_t>> raw_spans;
    raw_spans.reserve((size_t) n_layers * GGML_GPU_EXPERT_MAX_COMPONENTS);
    for (int i = 0; i < n_layers; ++i) {
        const auto & d = layers[i];
        if (d.n_slots >= d.n_expert) {
            // 100%-VRAM-resident layers are bulk-copied to VRAM once at init and never miss,
            // saving tens of GiB of pinned host RAM on heterogeneous multi-GPU splits!
            continue;
        }
        for (uint32_t c = 0; c < d.n_components; ++c) {
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(d.host_data[c]);
            const size_t    nb = (size_t) d.n_expert * d.slice_bytes[c];
            raw_spans.push_back({ p0, p0 + nb });
        }
    }
    std::sort(raw_spans.begin(), raw_spans.end());

    std::vector<pinned_host_span> merged_spans;
    uint64_t total_span_bytes = 0;
    for (const auto & sp : raw_spans) {
        if (!merged_spans.empty() && sp.first <= merged_spans.back().base + merged_spans.back().size + page_sz) {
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

    // 2) Verify host RAM headroom before UVA pinning; if model experts exceed RAM
    //    (e.g., BF16 35B or 100B+ MoEs), seamlessly activate 3-tier Over-RAM Bounce-Buffer
    //    GPU expert streaming instead of falling back to slow CPU MoE execution.
    uint64_t avail_ram = 0, total_ram = 0;
    query_host_ram_bytes(&avail_ram, &total_ram);
    uint64_t ram_reserve_bytes = 4096ULL * 1024ULL * 1024ULL;
    if (total_ram > 0) {
        const uint64_t floor_res = std::min<uint64_t>(2048ULL * 1024ULL * 1024ULL, total_ram / 4ULL);
        const uint64_t cap_res   = std::min<uint64_t>(6144ULL * 1024ULL * 1024ULL, (total_ram * 15ULL) / 100ULL);
        ram_reserve_bytes = std::max<uint64_t>(floor_res, cap_res);
    }
    if (const char * env_res = std::getenv("ESE_EXPERT_GPU_CACHE_RAM_RESERVE_MIB")) {
        const long long mib = std::atoll(env_res);
        if (mib >= 0) {
            ram_reserve_bytes = (uint64_t) mib * 1024ULL * 1024ULL;
        }
    }
    const bool force_bounce = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_BOUNCE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }() || (l2_ram_budget_bytes > 0);
    const uint64_t additional_ram = estimate_additional_pin_ram_bytes(merged_spans);

    // Best-effort Linux THP hint on large host expert arenas (>= 2 MiB) to cut dTLB pressure.
    for (const auto & sp : merged_spans) {
        ese_advise_hugepage(reinterpret_cast<void *>(sp.base), sp.size);
    }

    bool use_uva = !force_bounce && (avail_ram == 0 || additional_ram + ram_reserve_bytes <= avail_ram);
    ggml_cuda_set_device(layers[0].device);
    if (use_uva) {
        // 3) Pin merged host spans once (set CUDA device to the first layer's device).
        for (size_t i = 0; i < merged_spans.size(); ++i) {
            if (!try_pin_host_span(merged_spans[i])) {
                fprintf(stderr,
                        "ggml_cuda_gpu_expert_cache: cudaHostRegister failed for host expert span %zu (%.1f MiB); switching to 3-tier Over-RAM Bounce-Buffer GPU expert streaming\n",
                        i, merged_spans[i].size / (1024.0 * 1024.0));
                for (size_t j = 0; j < i; ++j) {
                    if (merged_spans[j].we_registered) {
                        (void) cudaHostUnregister(reinterpret_cast<void *>(merged_spans[j].base));
                    }
                }
                merged_spans.clear();
                total_span_bytes = 0;
                use_uva = false;
                break;
            }
        }
    } else {
        merged_spans.clear();
        total_span_bytes = 0;
    }

    size_t max_expert_bytes = 0;
    uint64_t total_expert_bytes = 0;
    for (int i = 0; i < n_layers; ++i) {
        size_t eb = 0;
        for (uint32_t c = 0; c < layers[i].n_components; ++c) {
            eb += layers[i].slice_bytes[c];
        }
        if (eb > max_expert_bytes) {
            max_expert_bytes = eb;
        }
        if (layers[i].n_slots < layers[i].n_expert) {
            total_expert_bytes += (uint64_t) layers[i].n_expert * (uint64_t) eb;
        }
    }

    auto * cache = new ggml_cuda_gpu_expert_cache();
    cache->layers.resize((size_t) n_layers);
    cache->layer_to_entry.assign((size_t) max_layer_idx + 1u, -1);
    cache->pinned_spans      = std::move(merged_spans);
    cache->pinned_host_bytes = total_span_bytes;
    cache->policy            = policy;
    cache->uva_mode          = use_uva;

    const uint32_t eff_min_hot_obs = std::max<uint32_t>(2u, min_hot_obs);

    // Pinned host array for BF16/F16 prefill chunk bounds (4 KiB).
    bool ok = true;
    if (cudaHostAlloc(&cache->h_prefill_bounds,
            (size_t) (GGML_GPU_EXPERT_MAX_EXPERTS + 1u) * sizeof(int32_t),
            cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        ok = false;
    }
    if (ok) {
        if (cudaHostAlloc(&cache->h_vram_draft_only, sizeof(int32_t),
                cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            *cache->h_vram_draft_only = 0;
            for (int i = 0; i < n_layers; ++i) {
                const int d = layers[i].device;
                if (d >= 0 && d < GGML_CUDA_MAX_DEVICES && cache->d_vram_draft_only[d] == nullptr) {
                    ggml_cuda_set_device(d);
                    void * dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, cache->h_vram_draft_only, 0) == cudaSuccess) {
                        cache->d_vram_draft_only[d] = reinterpret_cast<int32_t *>(dp);
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            ggml_cuda_set_device(layers[0].device);
        } else {
            (void) cudaGetLastError();
            cache->h_vram_draft_only = nullptr;
        }
    }

    auto init_bounce_buffers = [&]() -> bool {
        if (cache->h_bounce_buf[0] != nullptr) {
            return true;
        }
        ggml_cuda_set_device(layers[0].device);
        const size_t min_half = std::max<size_t>(max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align, 4ULL << 20);
        const size_t cap_half = std::max<size_t>(max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align, 96ULL << 20);
        const size_t half_sz  = std::min<size_t>(std::max<size_t>((max_expert_bytes + GGML_GPU_EXPERT_MAX_COMPONENTS * 2u * k_dio_align) * 8u, min_half), cap_half);
        for (int h = 0; h < 2; ++h) {
            if (cudaHostAlloc(&cache->h_bounce_buf[h], half_sz, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const int d0 = layers[0].device;
            if (d0 >= 0 && d0 < GGML_CUDA_MAX_DEVICES && cache->ev_bounce_h2d[d0][h] == nullptr) {
                if (cudaEventCreateWithFlags(&cache->ev_bounce_h2d[d0][h], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        const size_t meta_elems = 1u + 3u * (size_t) GGML_GPU_EXPERT_MAX_EXPERTS;
        if (cudaHostAlloc(&cache->h_bounce_meta, meta_elems * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cache->bounce_half_bytes = half_sz;
        cache->pinned_host_bytes = 2u * (uint64_t) half_sz;
        cache->bounce_pool       = std::make_unique<bounce_copy_pool>(6u);
        cache->bounce_tasks.reserve(128u);

        // Optional Bounded Pinned RAM L2 Tier (VRAM L1 -> Bounded Pinned RAM L2 -> io_uring O_DIRECT NVMe L3).
        // L1 misses that hit L2 stream directly over PCIe at 23.4 GB/s (zero CPU copy, zero disk I/O, zero page cache bloat).
        uint64_t l2_budget = 0;
        if (l2_ram_budget_bytes > 0) {
            l2_budget = std::min<uint64_t>((uint64_t) l2_ram_budget_bytes, total_expert_bytes);
        } else if (l2_ram_budget_bytes < 0) {
            const uint64_t safety_margin = ram_reserve_bytes + 512ULL * 1024ULL * 1024ULL;
            if (avail_ram > safety_margin) {
                const uint64_t free_for_l2 = avail_ram - safety_margin;
                const uint64_t capped_l2   = (avail_ram * 7ULL) / 10ULL;
                const uint64_t raw_auto_l2 = std::min<uint64_t>(std::min<uint64_t>(free_for_l2, capped_l2), total_expert_bytes);
                uint64_t auto_l2_cap = 64ULL << 30; // 64 GiB default cap avoids multi-minute cudaHostAlloc stalls on 512 GiB - 2 TiB hosts
                if (const char * env_cap = std::getenv("ESE_AUTO_L2_CAP_MIB")) {
                    const long long cap_mib = std::atoll(env_cap);
                    if (cap_mib == 0) {
                        auto_l2_cap = UINT64_MAX;
                    } else if (cap_mib > 0) {
                        auto_l2_cap = (uint64_t) cap_mib * 1024ULL * 1024ULL;
                    }
                }
                if (raw_auto_l2 > auto_l2_cap) {
                    l2_budget = auto_l2_cap;
                    fprintf(stderr,
                            "ggml_cuda_gpu_expert_cache: auto L2 pinned RAM capped at %.1f GiB "
                            "(uncapped would pin %.1f GiB for %.1f GiB experts); "
                            "pass --expert-l2-ram-mib %llu (or set ESE_AUTO_L2_CAP_MIB) to pin more L2 RAM\n",
                            (double) auto_l2_cap / (1024.0 * 1024.0 * 1024.0),
                            (double) raw_auto_l2 / (1024.0 * 1024.0 * 1024.0),
                            (double) total_expert_bytes / (1024.0 * 1024.0 * 1024.0),
                            (unsigned long long) (raw_auto_l2 / (1024ULL * 1024ULL)));
                } else {
                    l2_budget = raw_auto_l2;
                }
            } else if (avail_ram >= 6144ULL * 1024ULL * 1024ULL) {
                // Safe L2 floor under moderate RAM pressure so L2 pinned RAM does not collapse to 0 MiB.
                const uint64_t safe_floor = std::min<uint64_t>(2048ULL * 1024ULL * 1024ULL, avail_ram / 3ULL);
                l2_budget = std::min<uint64_t>(safe_floor, total_expert_bytes);
            }
        }

        if (l2_budget > 0) {
            std::vector<size_t> layer_strides((size_t) n_layers, 0);
            std::vector<uint64_t> layer_full_bytes((size_t) n_layers, 0);
            uint64_t sum_full_bytes = 0;
            for (int li = 0; li < n_layers; ++li) {
                if (layers[li].n_slots >= layers[li].n_expert) {
                    continue;
                }
                size_t stride = 0;
                for (uint32_t c = 0; c < layers[li].n_components; ++c) {
                    stride = (stride + 63u) & ~(size_t) 63u;
                    stride += layers[li].slice_bytes[c];
                }
                stride = (stride + 63u) & ~(size_t) 63u;
                layer_strides[(size_t) li] = stride;
                layer_full_bytes[(size_t) li] = (uint64_t) layers[li].n_expert * (uint64_t) stride;
                sum_full_bytes += layer_full_bytes[(size_t) li];
            }
            if (sum_full_bytes > 0) {
                std::vector<uint32_t> plan_slots((size_t) n_layers, 0u);
                uint64_t planned_bytes = 0;
                for (int li = 0; li < n_layers; ++li) {
                    const size_t stride = layer_strides[(size_t) li];
                    if (stride == 0) continue;
                    const uint64_t share = (uint64_t) (((double) l2_budget * (double) layer_full_bytes[(size_t) li]) / (double) sum_full_bytes);
                    const uint32_t s = (uint32_t) std::min<uint64_t>(layers[li].n_expert, share / (uint64_t) stride);
                    plan_slots[(size_t) li] = s;
                    planned_bytes += (uint64_t) s * (uint64_t) stride;
                }
                // Round-robin distribute leftover L2 budget cleanly across layers.
                bool added = true;
                while (added) {
                    added = false;
                    for (int li = 0; li < n_layers; ++li) {
                        const size_t stride = layer_strides[(size_t) li];
                        if (stride == 0) continue;
                        if (plan_slots[(size_t) li] < layers[li].n_expert &&
                            planned_bytes + (uint64_t) stride <= l2_budget) {
                            plan_slots[(size_t) li]++;
                            planned_bytes += (uint64_t) stride;
                            added = true;
                        }
                    }
                }
                const bool unified_l2 = is_l2_unified_enabled();
                // Group layers by exact slot_stride when unified L2 is enabled (0% padding waste!),
                // or 1 pool per layer when ESE_EXPERT_L2_UNIFIED=0.
                struct l2_bucket {
                    size_t stride = 0;
                    std::vector<int> layer_indices;
                    uint32_t total_slots = 0;
                };
                std::vector<l2_bucket> buckets;
                for (int li = 0; li < n_layers; ++li) {
                    const uint32_t n_sl = plan_slots[(size_t) li];
                    const size_t stride = layer_strides[(size_t) li];
                    if (n_sl == 0u || stride == 0u) continue;
                    int b_idx = -1;
                    if (unified_l2) {
                        for (size_t b = 0; b < buckets.size(); ++b) {
                            if (buckets[b].stride == stride) {
                                b_idx = (int) b;
                                break;
                            }
                        }
                    }
                    if (b_idx < 0) {
                        b_idx = (int) buckets.size();
                        buckets.push_back({ stride, {}, 0u });
                    }
                    buckets[(size_t) b_idx].layer_indices.push_back(li);
                    buckets[(size_t) b_idx].total_slots += n_sl;
                }

                bool pin_capped = false;
                for (auto & bk : buckets) {
                    if (pin_capped) break;
                    uint32_t n_sl = bk.total_slots;
                    const size_t stride = bk.stride;
                    if (n_sl == 0u || stride == 0u) continue;
                    uint8_t * slab = nullptr;
                    while (n_sl > 0u) {
                        const size_t slab_bytes = (size_t) n_sl * stride;
                        if (cudaHostAlloc(&slab, slab_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
                            break;
                        }
                        (void) cudaGetLastError();
                        slab = nullptr;
                        n_sl /= 2u;
                        pin_capped = true;
                    }
                    if (slab != nullptr && n_sl > 0u) {
                        auto pool = std::make_unique<l2_ram_pool>();
                        pool->h_slab          = slab;
                        void * d_slab = nullptr;
                        if (cudaHostGetDevicePointer(&d_slab, slab, 0) == cudaSuccess && d_slab != nullptr) {
                            pool->dev_slab_ptr = (uint64_t) reinterpret_cast<uintptr_t>(d_slab);
                        } else {
                            (void) cudaGetLastError();
                        }
                        pool->n_slots         = n_sl;
                        pool->used_slots      = 0u;
                        pool->slot_stride     = stride;
                        pool->n_bucket_layers = (uint32_t) bk.layer_indices.size();
                        pool->layers_vec      = &cache->layers;
                        const uint32_t min_used = layers[bk.layer_indices[0]].n_expert_used;
                        if (policy == GGML_GPU_EXPERT_POLICY_SLRU && n_sl > min_used + 2u) {
                            uint32_t prob = std::max<uint32_t>(min_used, n_sl / 4u);
                            if (prob >= n_sl) prob = min_used;
                            pool->probation_slots = (n_sl > prob) ? prob : 0u;
                        } else {
                            pool->probation_slots = 0u;
                        }
                        pool->slot_to_layer.assign((size_t) n_sl, -1);
                        pool->slot_to_expert.assign((size_t) n_sl, -1);
                        pool->slot_last_used.assign((size_t) n_sl, 0u);
                        pool->slot_cpu_pin.assign((size_t) n_sl, 0u);
                        pool->slot_cross_prefetched.assign((size_t) n_sl, uint8_t(0));
                        pool->p_cross_pf_hits = &cache->l2_cross_prefetch_hits;
                        pool->slot_hits.assign((size_t) n_sl, 0u);
                        pool->slot_dma_dev.assign((size_t) n_sl, int8_t(-1));
                        pool->slot_dma_sid.assign((size_t) n_sl, int8_t(0));
                        pool->slot_dma_gen.assign((size_t) n_sl, 0ULL);
                        pool->slot_dma_is_d2h.assign((size_t) n_sl, uint8_t(0));
                        pool->prefill_layer_seen.assign((size_t) n_layers, uint8_t(0));
                        pool->n_prefill_layers_seen = 0u;

                        const uint32_t nom_per_layer = std::max<uint32_t>(1u, n_sl / std::max<uint32_t>(1u, pool->n_bucket_layers));
                        for (int li : bk.layer_indices) {
                            auto & l2 = cache->layers[(size_t) li].l2;
                            l2.pool        = pool.get();
                            l2.layer_entry = li;
                            l2.mu          = &pool->mu;
                            l2.n_slots     = nom_per_layer;
                            l2.used_slots  = 0u;
                            size_t off = 0;
                            for (uint32_t c = 0; c < layers[li].n_components; ++c) {
                                off = (off + 63u) & ~(size_t) 63u;
                                l2.comp_off[c] = off;
                                off += layers[li].slice_bytes[c];
                            }
                            l2.expert_to_slot.assign((size_t) layers[li].n_expert, -1);
                            l2.expert_freq.assign((size_t) layers[li].n_expert, uint8_t(0));
                            // Tiny mapped presence bitmap [n_expert] (~384 B) for zero-waste L2-aware lookahead!
                            ggml_cuda_set_device(layers[li].device);
                            uint8_t * hp = nullptr;
                            if (cudaHostAlloc(&hp, (size_t) layers[li].n_expert, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
                                std::memset(hp, 0, (size_t) layers[li].n_expert);
                                void * dp = nullptr;
                                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                                    l2.h_present = hp;
                                    l2.d_present = reinterpret_cast<uint8_t *>(dp);
                                } else {
                                    (void) cudaGetLastError();
                                    (void) cudaFreeHost(hp);
                                }
                            } else {
                                (void) cudaGetLastError();
                            }
                        }
                        ggml_cuda_set_device(layers[0].device);
                        const uint64_t alloc_bytes = (uint64_t) n_sl * (uint64_t) stride;
                        cache->l2_ram_capacity_bytes += alloc_bytes;
                        cache->l2_ram_slots_total    += n_sl;
                        cache->pinned_host_bytes     += alloc_bytes;
                        cache->l2_pools.push_back(std::move(pool));
                    }
                }
            }
        }

        // Optional Linux Direct io_uring O_DIRECT backing (zero OS page-cache / swap pressure).
        // Enabled automatically when bounded L2 RAM tier is active or host expert weights exceed
        // available physical RAM, or forced via ESE_EXPERT_DIRECT_IO=1 (opt-out via 0).
        const char * dio_env = std::getenv("ESE_EXPERT_DIRECT_IO");
        const bool dio_force_on  = dio_env != nullptr && (std::strcmp(dio_env, "1") == 0 || std::strcmp(dio_env, "on") == 0);
        const bool dio_force_off = dio_env != nullptr && (std::strcmp(dio_env, "0") == 0 || std::strcmp(dio_env, "off") == 0);
        const bool truly_over_ram = (avail_ram > 0 && additional_ram > avail_ram);
        const bool want_dio = !dio_force_off && (dio_force_on || truly_over_ram || cache->l2_ram_capacity_bytes > 0 || l2_ram_budget_bytes > 0);
        const std::vector<int> * pf_fds = nullptr;
#ifdef __linux__
        if (want_dio) {
            std::unordered_map<std::string, int32_t> path_to_idx;
            for (int li = 0; li < n_layers; ++li) {
                for (uint32_t c = 0; c < layers[li].n_components; ++c) {
                    const char * p = layers[li].host_file_path[c];
                    if (!p || !p[0]) {
                        continue;
                    }
                    std::string ps(p);
                    auto it = path_to_idx.find(ps);
                    int32_t fidx = -1;
                    if (it != path_to_idx.end()) {
                        fidx = it->second;
                    } else {
                        int fd = ::open(ps.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                        if (fd >= 0) {
                            fidx = (int32_t) cache->dio_fds.size();
                            cache->dio_fds.push_back(fd);
                            path_to_idx.emplace(std::move(ps), fidx);
                        }
                    }
                    cache->layers[(size_t) li].direct_file_idx[c] = fidx;
                    cache->layers[(size_t) li].direct_file_off[c] = layers[li].host_file_offset[c];
                }
            }
            // ESE v2.3.0 R1: Optional contiguous 4 KiB slot-packed .ese-expert-store NVMe cache
            // (ESE_EXPERT_STORE_DIR or --expert-store-dir). Coalesces all components of each expert
            // into 1 single aligned READ_FIXED SQE (2-3x fewer IOPS, 0 lead-byte waste).
            const char * store_dir = std::getenv("ESE_EXPERT_STORE_DIR");
            if (store_dir != nullptr && store_dir[0] != '\0') {
                struct ese_store_hdr {
                    char     magic[8];
                    uint32_t version;
                    uint32_t n_layers;
                    uint64_t fingerprint;
                    uint64_t total_bytes;
                };
                uint64_t fp = 14695981039346656037ULL;
                auto fnv_mix = [&](const void * data, size_t len) {
                    const uint8_t * p = reinterpret_cast<const uint8_t *>(data);
                    for (size_t k = 0; k < len; ++k) {
                        fp ^= (uint64_t) p[k];
                        fp *= 1099511628211ULL;
                    }
                };
                uint64_t cur_off = k_dio_align;
                std::vector<uint64_t> l_base((size_t) n_layers, 0);
                std::vector<size_t>   l_stride((size_t) n_layers, 0);
                std::vector<std::array<size_t, GGML_GPU_EXPERT_MAX_COMPONENTS>> l_coff((size_t) n_layers);
                for (int li = 0; li < n_layers; ++li) {
                    const auto & d = layers[li];
                    fnv_mix(&d.layer_idx, sizeof(d.layer_idx));
                    fnv_mix(&d.n_expert, sizeof(d.n_expert));
                    fnv_mix(&d.n_components, sizeof(d.n_components));
                    size_t coff = 0;
                    for (uint32_t c = 0; c < d.n_components; ++c) {
                        coff = (coff + 63u) & ~(size_t) 63u;
                        l_coff[(size_t) li][c] = coff;
                        coff += d.slice_bytes[c];
                        fnv_mix(&d.slice_bytes[c], sizeof(d.slice_bytes[c]));
                        fnv_mix(&d.host_file_offset[c], sizeof(d.host_file_offset[c]));
                    }
                    const size_t stride_4k = (coff + k_dio_align - 1u) & ~(k_dio_align - 1u);
                    l_base[(size_t) li]   = cur_off;
                    l_stride[(size_t) li] = stride_4k;
                    cur_off += (uint64_t) d.n_expert * (uint64_t) stride_4k;
                }
                if (n_layers > 0 && layers[0].host_data[0] != nullptr) {
                    const size_t sample_b = std::min<size_t>(64u, layers[0].slice_bytes[0]);
                    fnv_mix(layers[0].host_data[0], sample_b);
                }
                char hex_fp[32];
                std::snprintf(hex_fp, sizeof(hex_fp), "%016llx", (unsigned long long) fp);
                std::string dir_s(store_dir);
                while (!dir_s.empty() && dir_s.back() == '/') dir_s.pop_back();
                const std::string store_path = dir_s + "/ese_expert_store_" + hex_fp + ".bin";
                const std::string tmp_path   = store_path + ".tmp." + std::to_string((long) ::getpid());

                bool store_ready = false;
                {
                    int rfd = ::open(store_path.c_str(), O_RDONLY | O_CLOEXEC);
                    if (rfd >= 0) {
                        struct stat stbuf = {};
                        ese_store_hdr hdr = {};
                        if (::fstat(rfd, &stbuf) == 0 && (uint64_t) stbuf.st_size == cur_off &&
                            ::pread(rfd, &hdr, sizeof(hdr), 0) == (ssize_t) sizeof(hdr) &&
                            std::memcmp(hdr.magic, "ESEEXP01", 8) == 0 &&
                            hdr.version == 1u && hdr.n_layers == (uint32_t) n_layers &&
                            hdr.fingerprint == fp && hdr.total_bytes == cur_off) {
                            store_ready = true;
                        }
                        ::close(rfd);
                    }
                }
                if (!store_ready) {
                    int wfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                    if (wfd >= 0) {
                        bool w_ok = true;
                        std::vector<uint8_t> hdr_page(k_dio_align, 0);
                        ese_store_hdr hdr = {};
                        std::memcpy(hdr.magic, "ESEEXP01", 8);
                        hdr.version     = 1u;
                        hdr.n_layers    = (uint32_t) n_layers;
                        hdr.fingerprint = fp;
                        hdr.total_bytes = cur_off;
                        std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
                        auto write_all_at = [&](const uint8_t * src, size_t len, uint64_t off) -> bool {
                            size_t done = 0;
                            while (done < len) {
                                const ssize_t r = ::pwrite(wfd, src + done, len - done, (off_t) (off + done));
                                if (r <= 0) return false;
                                done += (size_t) r;
                            }
                            return true;
                        };
                        w_ok = write_all_at(hdr_page.data(), hdr_page.size(), 0);
                        std::vector<uint8_t> slot_buf;
                        for (int li = 0; li < n_layers && w_ok; ++li) {
                            const auto & d = layers[li];
                            const size_t stride_4k = l_stride[(size_t) li];
                            const uint32_t batch_e = std::max<uint32_t>(1u, (uint32_t) ((4ULL << 20) / std::max<size_t>(1u, stride_4k)));
                            slot_buf.resize((size_t) batch_e * stride_4k);
                            for (uint32_t e0 = 0; e0 < d.n_expert && w_ok; e0 += batch_e) {
                                const uint32_t cnt = std::min<uint32_t>(batch_e, d.n_expert - e0);
                                const size_t wbytes = (size_t) cnt * stride_4k;
                                std::memset(slot_buf.data(), 0, wbytes);
                                for (uint32_t r = 0; r < cnt; ++r) {
                                    uint8_t * dst_s = slot_buf.data() + (size_t) r * stride_4k;
                                    for (uint32_t c = 0; c < d.n_components; ++c) {
                                        const size_t sb = d.slice_bytes[c];
                                        const uint8_t * hsrc = reinterpret_cast<const uint8_t *>(d.host_data[c]) + (size_t) (e0 + r) * sb;
                                        std::memcpy(dst_s + l_coff[(size_t) li][c], hsrc, sb);
                                    }
                                }
                                w_ok = write_all_at(slot_buf.data(), wbytes, l_base[(size_t) li] + (uint64_t) e0 * (uint64_t) stride_4k);
                            }
                        }
                        if (w_ok && ::fdatasync(wfd) == 0) {
                            ::close(wfd);
                            if (::rename(tmp_path.c_str(), store_path.c_str()) == 0) {
                                store_ready = true;
                            } else {
                                ::unlink(tmp_path.c_str());
                            }
                        } else {
                            ::close(wfd);
                            ::unlink(tmp_path.c_str());
                        }
                    }
                }
                if (store_ready) {
                    int sfd = ::open(store_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                    if (sfd >= 0) {
                        const int32_t sfidx = (int32_t) cache->dio_fds.size();
                        cache->dio_fds.push_back(sfd);
                        for (int li = 0; li < n_layers; ++li) {
                            auto & lst = cache->layers[(size_t) li];
                            lst.store_file_idx      = sfidx;
                            lst.store_layer_off     = l_base[(size_t) li];
                            lst.store_expert_stride = l_stride[(size_t) li];
                            for (uint32_t c = 0; c < layers[li].n_components; ++c) {
                                lst.store_comp_off[c] = l_coff[(size_t) li][c];
                            }
                        }
                        fprintf(stderr,
                                "ggml_cuda_gpu_expert_cache: .ese-expert-store active (%s, %.1f MiB, 4 KiB slot-packed, 1 SQE/expert)\n",
                                store_path.c_str(), (double) cur_off / (1024.0 * 1024.0));
                    }
                }
            }
            if (!cache->dio_fds.empty()) {
                auto r = std::make_unique<direct_io_uring_ctx>();
                if (r->init(cache->dio_fds, 128u)) {
                    std::vector<struct iovec> b_iovs = {
                        { cache->h_bounce_buf[0], cache->bounce_half_bytes },
                        { cache->h_bounce_buf[1], cache->bounce_half_bytes },
                    };
                    (void) r->register_buffers(b_iovs);
                    cache->dio_ring          = std::move(r);
                    cache->direct_io_enabled = true;
                    pf_fds                   = &cache->dio_fds;
                }
            }
        }
#else
        (void) want_dio;
#endif

        // ESE v3.0 Zero-SM-Occupancy Graphed 3-Tier Mailbox Worker:
        // Auto-enabled when expert <= 2 MiB (IQ1..Q5: CUDA Graph savings dominate);
        // huge experts (> 2 MiB, e.g. Q8_0/BF16) auto-select full-duplex hardware DMA copy engines!
        int32_t max_n_expert = 0;
        for (int li = 0; li < n_layers; ++li) {
            if ((int32_t) layers[li].n_expert > max_n_expert) max_n_expert = (int32_t) layers[li].n_expert;
        }
        if (should_enable_bounce_graph(max_expert_bytes)) {
            std::vector<int> devs_used;
            for (int li = 0; li < n_layers; ++li) {
                const int d = layers[li].device;
                if (d >= 0 && std::find(devs_used.begin(), devs_used.end(), d) == devs_used.end()) {
                    devs_used.push_back(d);
                }
            }
            auto mbw = std::make_unique<bounce_mailbox_worker>();
            if (mbw->init(devs_used, max_expert_bytes, max_n_expert, &cache->layers, cache->direct_io_enabled, pf_fds,
                          &cache->direct_io_reads, &cache->direct_io_bytes,
                          &cache->host_p2p_hits, &cache->host_p2p_bytes,
                          &cache->l2_ram_hits, &cache->l2_ram_hit_bytes, &cache->l2_ram_misses,
                          &cache->l2_victim_writes, &cache->l2_victim_bytes,
                          &cache->l2_cross_prefetches, &cache->l2_cross_prefetch_hits)) {
                cache->pinned_host_bytes += mbw->pinned_bytes;
                cache->mailbox_worker = std::move(mbw);
                ggml_cuda_set_device(layers[0].device);
            }
        }

        // Legacy async bounce worker (fallback only when ESE_EXPERT_BOUNCE_GRAPH=0 or expert > 2 MiB).
        if (cache->mailbox_worker == nullptr) {
            auto pfw = std::make_unique<bounce_prefetch_worker>();
            if (pfw->init(max_expert_bytes, max_n_expert, layers[0].device, cache->direct_io_enabled, &cache->layers, pf_fds,
                          &cache->direct_io_reads, &cache->direct_io_bytes,
                          &cache->host_p2p_hits, &cache->host_p2p_bytes,
                          &cache->l2_ram_hits, &cache->l2_ram_hit_bytes, &cache->l2_ram_misses,
                          &cache->l2_victim_writes, &cache->l2_victim_bytes,
                          &cache->l2_cross_prefetches, &cache->l2_cross_prefetch_hits)) {
                cache->pinned_host_bytes += (uint64_t) pfw->pf_buf_bytes + (uint64_t) pfw->cross_pf.pf_buf_bytes;
                cache->pf_worker = std::move(pfw);
            }
        }

        fprintf(stderr,
                "ggml_cuda_gpu_expert_cache: activating 3-tier Over-RAM GPU expert streaming "
                "(avail_ram=%.1f MiB, need=%.1f + %.1f MiB reserve -> l2_pinned_ram=%.1f MiB [%u slots, %zu %s pool(s), %s], pinned_total=%.1f MiB, l3_io=%s, graphed_mailbox=%s, VRAM+L2 SLRU active)\n",
                avail_ram / (1024.0 * 1024.0),
                additional_ram / (1024.0 * 1024.0),
                ram_reserve_bytes / (1024.0 * 1024.0),
                cache->l2_ram_capacity_bytes / (1024.0 * 1024.0),
                cache->l2_ram_slots_total,
                cache->l2_pools.size(),
                is_l2_unified_enabled() ? "unified" : "per-layer",
                is_l2_exclusive_enabled() ? "exclusive-victim" : "inclusive",
                cache->pinned_host_bytes / (1024.0 * 1024.0),
                cache->direct_io_enabled ? "io_uring O_DIRECT fixed" : "mmap-striped",
                cache->mailbox_worker != nullptr ? "on" : "off");
        return true;
    };

    if (ok && !cache->uva_mode) {
        ok = init_bounce_buffers();
    }

    for (int i = 0; i < n_layers && ok; ++i) {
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
            if (cache->uva_mode && st.desc.n_slots < st.desc.n_expert) {
                cudaError_t derr = cudaHostGetDevicePointer(&st.dev_host_ptr[c], st.desc.host_data[c], 0);
                if (derr != cudaSuccess || st.dev_host_ptr[c] == nullptr) {
                    (void) cudaGetLastError();
                    fprintf(stderr,
                            "ggml_cuda_gpu_expert_cache: cudaHostGetDevicePointer failed on device %d layer %d comp %u (%s); switching to Over-RAM Bounce-Buffer mode\n",
                            st.desc.device, st.desc.layer_idx, c, cudaGetErrorString(derr));
                    for (const auto & sp : cache->pinned_spans) {
                        if (sp.we_registered) {
                            (void) cudaHostUnregister(reinterpret_cast<void *>(sp.base));
                        }
                    }
                    cache->pinned_spans.clear();
                    cache->uva_mode = false;
                    for (int prev = 0; prev <= i; ++prev) {
                        for (uint32_t pc = 0; pc < GGML_GPU_EXPERT_MAX_COMPONENTS; ++pc) {
                            cache->layers[(size_t) prev].dev_host_ptr[pc] = nullptr;
                        }
                    }
                    if (!init_bounce_buffers()) {
                        ok = false;
                        break;
                    }
                    ggml_cuda_set_device(st.desc.device);
                    break;
                }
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

        // Pre-size tiny per-slot metadata arrays to max(n_expert, n_slots) (~6 KiB/layer)
        // so live post-prefill D2D cache resizing requires ZERO metadata cudaMalloc/cudaFree!
        const size_t slot_cap = std::max<size_t>(st.desc.n_expert, st.desc.n_slots);
        ok = alloc_dev(st.d_expert_to_slot,  (size_t) st.desc.n_expert * sizeof(int32_t)) &&
             alloc_dev(st.d_slot_to_expert,  slot_cap * sizeof(int32_t)) &&
             alloc_dev(st.d_slot_last_used,  slot_cap * sizeof(uint32_t)) &&
             alloc_dev(st.d_slot_hits,       slot_cap * sizeof(uint32_t)) &&
             alloc_dev(st.d_expert_freq,     (size_t) st.desc.n_expert * sizeof(uint8_t)) &&
             alloc_dev(st.d_slot_prefetched, slot_cap * sizeof(uint8_t)) &&
             alloc_dev(st.d_pred_ids,        (size_t) k_max_pred_k     * sizeof(int32_t)) &&
             alloc_dev(st.d_miss_expert,     slot_cap * sizeof(int32_t)) &&
             alloc_dev(st.d_miss_slot,       slot_cap * sizeof(int32_t)) &&
             alloc_dev(st.d_miss_evicted,       slot_cap * sizeof(int32_t)) &&
             alloc_dev(st.d_remap_misses,       (size_t) GGML_GPU_EXPERT_MAX_TOPK * sizeof(int32_t)) &&
             alloc_dev(st.d_trans_orig_ids,     (size_t) GGML_GPU_EXPERT_MAX_TOPK * sizeof(int32_t)) &&
             alloc_dev(st.d_trans_miss_experts, (size_t) GGML_GPU_EXPERT_MAX_TOPK * sizeof(int32_t)) &&
             alloc_dev(st.d_trans_n_misses,     sizeof(int32_t)) &&
             alloc_dev(st.d_n_misses,           sizeof(int32_t)) &&
             alloc_dev(st.d_step_counter,    sizeof(uint32_t)) &&
             alloc_dev(st.d_prefill_freq,    (size_t) st.desc.n_expert * sizeof(uint32_t)) &&
             alloc_dev(st.d_prefill_e2chunk, (size_t) st.desc.n_expert * sizeof(int32_t)) &&
             alloc_dev(st.d_prefill_e2local, (size_t) st.desc.n_expert * sizeof(int32_t)) &&
             alloc_dev(st.d_prefill_slot_e,  slot_cap * sizeof(int32_t)) &&
             alloc_dev(st.d_stats,           k_stats_len * sizeof(unsigned long long));
        if (ok) {
            auto mk_ev = [](cudaEvent_t & ev) -> bool {
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                return true;
            };
            ok = mk_ev(st.ev_res_h2d) &&
                 mk_ev(st.ev_pp_h2d[0]) && mk_ev(st.ev_pp_h2d[1]) &&
                 mk_ev(st.ev_pp_comp[0]) && mk_ev(st.ev_pp_comp[1]) &&
                 mk_ev(st.ev_prefill_freq);
            if (ok) {
                if (cudaHostAlloc((void **) &st.h_prefill_freq_pinned,
                                  (size_t) st.desc.n_expert * sizeof(uint32_t),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st.h_prefill_freq_pinned = nullptr; // non-fatal: falls back to sync copy
                }
            }
        }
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

    // ESE v3.0 R2: Zero-Repack Hybrid GPU + CPU Miss-Compute Crossover.
    // Auto-measures per-GPU PCIe H2D bandwidth (~2 ms) and activates hybrid cold-miss CPU
    // execution on bandwidth-starved GPUs (<8 GB/s, e.g. PCIe x1/x4/riser) or when forced
    // via ESE_EXPERT_HYBRID_CPU=1 (opt-out: ESE_EXPERT_HYBRID_CPU=0).
    const int hybrid_mode = get_hybrid_cpu_mode();
    if (hybrid_mode != 0 && max_expert_bytes > 0) {
        std::vector<int> devs_partial;
        for (int li = 0; li < n_layers; ++li) {
            if (layers[li].n_slots >= layers[li].n_expert) continue;
            const int d = layers[li].device;
            if (d >= 0 && d < GGML_CUDA_MAX_DEVICES &&
                std::find(devs_partial.begin(), devs_partial.end(), d) == devs_partial.end()) {
                devs_partial.push_back(d);
            }
        }
        double dev_gbps[GGML_CUDA_MAX_DEVICES] = {};
        for (int d : devs_partial) {
            dev_gbps[d] = measure_device_h2d_gbps(d);
        }
        if (!devs_partial.empty()) {
            const std::vector<int> * hybrid_fds = nullptr;
#ifdef __linux__
            if (!cache->uva_mode && cache->direct_io_enabled && !cache->dio_fds.empty()) {
                hybrid_fds = &cache->dio_fds;
            }
#endif
            auto hw = std::make_unique<hybrid_cpu_worker>();
            if (hw->init(devs_partial, hybrid_mode, dev_gbps, max_expert_bytes, &cache->layers,
                         cache->uva_mode, cache->direct_io_enabled, hybrid_fds,
                         &cache->direct_io_reads, &cache->direct_io_bytes,
                         &cache->l2_ram_hits, &cache->l2_ram_hit_bytes, &cache->l2_ram_misses)) {
                cache->pinned_host_bytes += hw->pinned_bytes;
                fprintf(stderr,
                        "ggml_cuda_gpu_expert_cache: R2 hybrid GPU+CPU active on %zu prefill / %zu decode device(s) "
                        "(dev%d H2D=%.2f GB/s, host_bw=%.2f GB/s%s, threads=%d, promote_freq=%u, mode=%s)\n",
                        devs_partial.size(), hw->n_decode_devs, devs_partial[0], dev_gbps[devs_partial[0]],
                        hw->host_bw_gbps, hw->host_bw_probed ? "" : " [fallback]",
                        hw->n_threads, hw->promote_freq,
                        hybrid_mode == 2 ? "forced" : (hw->n_decode_devs > 0 ? "auto-bw" : "auto-zipf-prefill"));
                cache->hybrid_worker = std::move(hw);
                ggml_cuda_set_device(layers[0].device);
            }
        }
    }

    return cache;
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_destroy(
        struct ggml_cuda_gpu_expert_cache * cache) {
    if (!cache) {
        return;
    }
    if (cache->hybrid_worker != nullptr) {
        const uint64_t ce = cache->hybrid_worker->cpu_experts_run.load(std::memory_order_relaxed);
        const uint64_t cr = cache->hybrid_worker->cpu_routes_run.load(std::memory_order_relaxed);
        const uint64_t cb = cache->hybrid_worker->cpu_bytes_saved.load(std::memory_order_relaxed);
        if (ce > 0) {
            fprintf(stderr,
                    "ggml_cuda_gpu_expert_cache: R2 hybrid CPU summary: cpu_experts=%llu, cpu_routes=%llu, pcie_saved=%.1f MiB\n",
                    (unsigned long long) ce, (unsigned long long) cr, cb / (1024.0 * 1024.0));
        }
        cache->hybrid_worker.reset();
    }
    const uint64_t cpf_i = cache->l2_cross_prefetches.load(std::memory_order_relaxed);
    const uint64_t cpf_h = cache->l2_cross_prefetch_hits.load(std::memory_order_relaxed);
    if (cpf_i > 0) {
        fprintf(stderr,
                "ggml_cuda_gpu_expert_cache: L->L+1 NVMe->L2 cross-prefetch summary: issued=%llu, hits=%llu (%.1f%%)\n",
                (unsigned long long) cpf_i, (unsigned long long) cpf_h,
                100.0 * (double) cpf_h / (double) cpf_i);
    }
    cache->mailbox_worker.reset();
    cache->pf_worker.reset();
#ifdef __linux__
    cache->dio_ring.reset();
    for (int fd : cache->dio_fds) {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    cache->dio_fds.clear();
#endif
    int first_dev = -1;
    for (auto & st : cache->layers) {
        if (first_dev < 0 && st.desc.device >= 0) {
            first_dev = st.desc.device;
        }
        free_layer_device_state(st);
    }
    for (auto & pool : cache->l2_pools) {
        if (pool) {
            pool->cleanup(first_dev);
        }
    }
    cache->l2_pools.clear();
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        bool dev_set = false;
        for (int h = 0; h < 2; ++h) {
            if (cache->ev_bounce_h2d[d][h] != nullptr) {
                if (!dev_set) {
                    ggml_cuda_set_device(d);
                    dev_set = true;
                }
                if (cache->bounce_in_flight[d][h]) {
                    (void) cudaEventSynchronize(cache->ev_bounce_h2d[d][h]);
                    cache->bounce_in_flight[d][h] = false;
                }
                (void) cudaEventDestroy(cache->ev_bounce_h2d[d][h]);
                cache->ev_bounce_h2d[d][h] = nullptr;
            }
        }
    }
    if (first_dev >= 0) {
        ggml_cuda_set_device(first_dev);
    }
    for (int h = 0; h < 2; ++h) {
        if (cache->h_bounce_buf[h] != nullptr) {
            (void) cudaFreeHost(cache->h_bounce_buf[h]);
            cache->h_bounce_buf[h] = nullptr;
        }
    }
    if (cache->h_bounce_meta != nullptr) {
        (void) cudaFreeHost(cache->h_bounce_meta);
        cache->h_bounce_meta = nullptr;
    }
    if (cache->h_prefill_bounds != nullptr) {
        (void) cudaFreeHost(cache->h_prefill_bounds);
        cache->h_prefill_bounds = nullptr;
    }
    if (cache->h_vram_draft_only != nullptr) {
        (void) cudaFreeHost(cache->h_vram_draft_only);
        cache->h_vram_draft_only = nullptr;
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            cache->d_vram_draft_only[d] = nullptr;
        }
    }
    for (const auto & sp : cache->pinned_spans) {
        if (sp.we_registered) {
            (void) cudaHostUnregister(reinterpret_cast<void *>(sp.base));
        }
    }
    delete cache;
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_set_vram_draft(
        struct ggml_cuda_gpu_expert_cache * cache,
        bool enabled) {
    if (!cache) {
        return;
    }
    cache->vram_draft_only.store(enabled, std::memory_order_release);
    if (cache->h_vram_draft_only != nullptr) {
        *reinterpret_cast<volatile int32_t *>(cache->h_vram_draft_only) = enabled ? 1 : 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

GGML_CALL void ggml_backend_cuda_gpu_expert_cache_reset(
        struct ggml_cuda_gpu_expert_cache * cache) {
    if (!cache) {
        return;
    }
    ggml_backend_cuda_gpu_expert_cache_set_vram_draft(cache, false);
    ggml_cuda_gpu_expert_wait_prefetch_host(cache);
    if (cache->mailbox_worker != nullptr) {
        cache->mailbox_worker->clear_pending_releases();
    }
    cache->host_p2p_hits.store(0u, std::memory_order_relaxed);
    cache->host_p2p_bytes.store(0u, std::memory_order_relaxed);
    cache->direct_io_reads.store(0u, std::memory_order_relaxed);
    cache->direct_io_bytes.store(0u, std::memory_order_relaxed);
    cache->l2_ram_hits.store(0u, std::memory_order_relaxed);
    cache->l2_ram_hit_bytes.store(0u, std::memory_order_relaxed);
    cache->l2_ram_misses.store(0u, std::memory_order_relaxed);
    cache->l2_victim_writes.store(0u, std::memory_order_relaxed);
    cache->l2_victim_bytes.store(0u, std::memory_order_relaxed);
    cache->l2_cross_prefetches.store(0u, std::memory_order_relaxed);
    cache->l2_cross_prefetch_hits.store(0u, std::memory_order_relaxed);
    if (cache->hybrid_worker != nullptr) {
        cache->hybrid_worker->cpu_experts_run.store(0u, std::memory_order_relaxed);
        cache->hybrid_worker->cpu_routes_run.store(0u, std::memory_order_relaxed);
        cache->hybrid_worker->cpu_bytes_saved.store(0u, std::memory_order_relaxed);
    }
    if (cache->mailbox_worker != nullptr) {
        cache->mailbox_worker->cross_pf.reset();
    }
    if (cache->pf_worker != nullptr) {
        cache->pf_worker->wait_idle();
        cache->pf_worker->cross_pf.reset();
    }
    cache->prefill_chunks               = 0;
    cache->prefill_stream_bytes         = 0;
    cache->prefill_resident_saved_bytes = 0;
    for (auto & st : cache->layers) {
        reset_layer_device_state(st);
    }
}

GGML_CALL bool ggml_backend_cuda_gpu_expert_can_peer(
        int dst_device,
        int src_device) {
    const int n_dev = ggml_cuda_info().device_count;
    if (dst_device < 0 || dst_device >= n_dev || src_device < 0 || src_device >= n_dev) {
        return false;
    }
    if (dst_device == src_device) {
        return true;
    }
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, dst_device, src_device) != cudaSuccess || can == 0) {
        (void) cudaGetLastError();
        return false;
    }
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    ggml_cuda_set_device(dst_device);
    cudaError_t err = cudaDeviceEnablePeerAccess(src_device, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void) cudaGetLastError();
        err = cudaSuccess;
    } else if (err != cudaSuccess) {
        (void) cudaGetLastError();
    }
    if (prev_dev >= 0 && prev_dev != dst_device) {
        ggml_cuda_set_device(prev_dev);
    }
    return err == cudaSuccess;
}

GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_set_peer_pool(
        struct ggml_cuda_gpu_expert_cache * cache,
        const struct ggml_gpu_expert_peer_desc * peer_desc) {
    if (!cache || !peer_desc) {
        return false;
    }
    if (peer_desc->layer_idx < 0 || (size_t) peer_desc->layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) peer_desc->layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    ggml_cuda_set_device(st.desc.device);

    if (peer_desc->n_peer_slots == 0u) {
        if (peer_desc->peer_device < 0) {
            st.n_peers = 0u;
            for (int32_t p = 0; p < gpu_expert_layer_state::k_max_peers; ++p) {
                st.peers[p] = {};
            }
            st.h_peer_expert_to_slot.clear();
            if (st.d_peer_expert_to_slot != nullptr) {
                CUDA_CHECK(cudaMemset(st.d_peer_expert_to_slot, 0xff, (size_t) st.desc.n_expert * sizeof(int32_t)));
            }
            return true;
        }
        // Detach only this specific peer device from the N-GPU directory.
        for (uint32_t p = 0; p < st.n_peers; ++p) {
            if (st.peers[p].device == peer_desc->peer_device) {
                st.peers[p] = {};
                for (int32_t & pk : st.h_peer_expert_to_slot) {
                    if (pk >= 0 && (pk >> 24) == (int32_t) p) {
                        pk = -1;
                    }
                }
                if (st.d_peer_expert_to_slot != nullptr && !st.h_peer_expert_to_slot.empty()) {
                    CUDA_CHECK(cudaMemcpy(st.d_peer_expert_to_slot, st.h_peer_expert_to_slot.data(),
                            (size_t) st.desc.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                break;
            }
        }
        return true;
    }

    if (peer_desc->n_components != st.desc.n_components || peer_desc->h_peer_expert_to_slot == nullptr) {
        return false;
    }
    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
        if (peer_desc->peer_vram_data[c] == nullptr) {
            return false;
        }
    }
    if (!ggml_backend_cuda_gpu_expert_can_peer(st.desc.device, peer_desc->peer_device)) {
        return false;
    }

    // Find existing slot for peer_device or allocate a new peer slot (up to k_max_peers = 4).
    int32_t pidx = -1;
    for (uint32_t p = 0; p < st.n_peers; ++p) {
        if (st.peers[p].device == peer_desc->peer_device) {
            pidx = (int32_t) p;
            break;
        }
    }
    if (pidx < 0) {
        for (uint32_t p = 0; p < st.n_peers; ++p) {
            if (st.peers[p].device < 0) {
                pidx = (int32_t) p;
                break;
            }
        }
    }
    if (pidx < 0) {
        if (st.n_peers >= (uint32_t) gpu_expert_layer_state::k_max_peers) {
            return false;
        }
        pidx = (int32_t) st.n_peers++;
    }

    std::vector<int32_t> merged = st.h_peer_expert_to_slot;
    if (merged.size() != (size_t) st.desc.n_expert) {
        merged.assign((size_t) st.desc.n_expert, -1);
    }
    // Clear previous entries owned by this pidx before merging new assignments.
    for (int32_t & pk : merged) {
        if (pk >= 0 && (pk >> 24) == pidx) {
            pk = -1;
        }
    }
    for (uint32_t e = 0; e < st.desc.n_expert; ++e) {
        const int32_t ps = peer_desc->h_peer_expert_to_slot[e];
        if (ps >= 0) {
            if ((uint32_t) ps >= peer_desc->n_peer_slots || ps > 0x00FFFFFF) {
                return false;
            }
            merged[e] = (pidx << 24) | ps;
        }
    }

    ggml_cuda_set_device(st.desc.device);
    if (st.d_peer_expert_to_slot == nullptr) {
        const size_t map_bytes = (size_t) st.desc.n_expert * sizeof(int32_t);
        if (cudaMalloc(&st.d_peer_expert_to_slot, map_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cache->vram_meta_bytes += (uint64_t) map_bytes;
    }
    CUDA_CHECK(cudaMemcpy(
            st.d_peer_expert_to_slot,
            merged.data(),
            (size_t) st.desc.n_expert * sizeof(int32_t),
            cudaMemcpyHostToDevice));

    st.peers[pidx].device  = peer_desc->peer_device;
    st.peers[pidx].n_slots = peer_desc->n_peer_slots;
    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
        st.peers[pidx].vram_data[c] = peer_desc->peer_vram_data[c];
    }
    st.h_peer_expert_to_slot = std::move(merged);
    return true;
}

__global__ static void gpu_expert_invalidate_dropped_slots_kernel(
        int32_t * __restrict__ d_expert_to_slot,
        uint32_t n_expert,
        int32_t  new_slots) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_expert && d_expert_to_slot[e] >= new_slots) {
        d_expert_to_slot[e] = -1;
    }
}

GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_resize_layer(
        struct ggml_cuda_gpu_expert_cache * cache,
        const struct ggml_gpu_expert_layer_desc * new_desc) {
    if (!cache || !new_desc) {
        return false;
    }
    ggml_cuda_gpu_expert_wait_prefetch_host(cache);
    if (new_desc->layer_idx < 0 || (size_t) new_desc->layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) new_desc->layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    gpu_expert_layer_state & st = cache->layers[(size_t) entry];
    if (new_desc->device != st.desc.device ||
        new_desc->n_expert != st.desc.n_expert ||
        new_desc->n_components != st.desc.n_components ||
        new_desc->n_slots < st.desc.n_expert_used ||
        new_desc->n_slots > st.desc.n_expert ||
        new_desc->d_remap_ids == nullptr) {
        return false;
    }
    bool all_same_ptrs = true;
    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
        if (!new_desc->vram_data[c] || new_desc->slice_bytes[c] != st.desc.slice_bytes[c]) {
            return false;
        }
        if (new_desc->vram_data[c] != st.desc.vram_data[c]) {
            all_same_ptrs = false;
        }
    }

    if (new_desc->n_slots < st.desc.n_expert && st.vram_preloaded_full &&
        cache->uva_mode && st.dev_host_ptr[0] == nullptr) {
        return false;
    }
    ggml_cuda_set_device(st.desc.device);
    CUDA_CHECK(cudaStreamSynchronize(0));

    const uint32_t old_slots  = st.desc.n_slots;
    const uint32_t new_slots  = new_desc->n_slots;
    const uint32_t keep_slots = std::min<uint32_t>(old_slots, new_slots);

    // 1) Copy warm weight slices VRAM->VRAM asynchronously (skipped when VMM resized in-place!).
    if (!all_same_ptrs) {
        for (uint32_t c = 0; c < st.desc.n_components; ++c) {
            const size_t copy_bytes = (size_t) keep_slots * st.desc.slice_bytes[c];
            if (copy_bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(new_desc->vram_data[c], st.desc.vram_data[c], copy_bytes, cudaMemcpyDeviceToDevice, 0));
            }
        }
    }

    // 2) Update only the exposed or dropped metadata tail in-place.
    if (new_slots > old_slots) {
        const size_t delta = (size_t) (new_slots - old_slots);
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_to_expert  + old_slots, 0xff, delta * sizeof(int32_t),  0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_last_used  + old_slots, 0x00, delta * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_hits       + old_slots, 0x00, delta * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_prefetched + old_slots, 0x00, delta * sizeof(uint8_t),  0));
        CUDA_CHECK(cudaMemsetAsync(st.d_prefill_slot_e  + old_slots, 0xff, delta * sizeof(int32_t),  0));
    } else if (new_slots < old_slots) {
        const size_t dropped = (size_t) (old_slots - new_slots);
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_to_expert  + new_slots, 0xff, dropped * sizeof(int32_t),  0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_last_used  + new_slots, 0x00, dropped * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_hits       + new_slots, 0x00, dropped * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync(st.d_slot_prefetched + new_slots, 0x00, dropped * sizeof(uint8_t),  0));
        CUDA_CHECK(cudaMemsetAsync(st.d_prefill_slot_e  + new_slots, 0xff, dropped * sizeof(int32_t),  0));

        const uint32_t inv_blocks = (st.desc.n_expert + 255u) / 256u;
        gpu_expert_invalidate_dropped_slots_kernel<<<inv_blocks, 256, 0, 0>>>(
                st.d_expert_to_slot, st.desc.n_expert, (int32_t) new_slots);
        st.vram_preloaded_full    = false;
        st.prefill_layout_ready   = false;
        st.prefill_resident_valid = false;
        st.prefill_res_in_flight  = false;
        st.prefill_prefetched_pp  = 0;
    }

    st.desc.n_slots     = new_slots;
    st.desc.d_remap_ids = new_desc->d_remap_ids;
    for (uint32_t c = 0; c < st.desc.n_components; ++c) {
        st.desc.vram_data[c] = new_desc->vram_data[c];
    }
    if (st.policy == GGML_GPU_EXPERT_POLICY_SLRU && st.desc.n_slots > st.desc.n_expert_used + 2u) {
        uint32_t prob = std::max<uint32_t>(st.desc.n_expert_used, st.desc.n_slots / 4u);
        if (prob >= st.desc.n_slots) {
            prob = st.desc.n_expert_used;
        }
        st.probation_slots = (st.desc.n_slots > prob) ? prob : 0u;
    } else {
        st.probation_slots = 0u;
    }
    st.prefill_slot_map_host.resize((size_t) new_slots, -1);

    // Ensure D2D copy from old weight buffers completes before caller frees them.
    CUDA_CHECK(cudaStreamSynchronize(0));
    return true;
}

GGML_CALL bool ggml_backend_cuda_gpu_expert_cache_get_layer_pressure(
        const struct ggml_cuda_gpu_expert_cache * cache,
        int layer_idx,
        uint64_t * out_misses,
        uint64_t * out_tail_weight) {
    if (out_misses) *out_misses = 0;
    if (out_tail_weight) *out_tail_weight = 0;
    if (!cache || layer_idx < 0 || (size_t) layer_idx >= cache->layer_to_entry.size()) {
        return false;
    }
    const int32_t entry = cache->layer_to_entry[(size_t) layer_idx];
    if (entry < 0 || (size_t) entry >= cache->layers.size()) {
        return false;
    }
    const auto & st = cache->layers[(size_t) entry];
    ggml_cuda_set_device(st.desc.device);
    if (out_misses && st.d_stats) {
        unsigned long long h_stats[k_stats_len] = {};
        if (cudaMemcpy(h_stats, st.d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost) == cudaSuccess) {
            *out_misses = (uint64_t) h_stats[2];
        }
    }
    if (out_tail_weight && st.d_prefill_freq && st.prefill_ubatch_seen > 0u && st.desc.n_slots < st.desc.n_expert) {
        std::vector<uint32_t> freqs((size_t) st.desc.n_expert, 0u);
        if (cudaMemcpy(freqs.data(), st.d_prefill_freq, (size_t) st.desc.n_expert * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::sort(freqs.begin(), freqs.end(), std::greater<uint32_t>());
            uint64_t tail = 0;
            for (size_t i = (size_t) st.desc.n_slots; i < freqs.size(); ++i) {
                tail += (uint64_t) freqs[i];
            }
            *out_tail_weight = tail;
        }
    }
    return true;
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
    out_stats->pinned_host_bytes            = cache->pinned_host_bytes;
    out_stats->vram_meta_bytes              = cache->vram_meta_bytes;
    out_stats->prefill_chunks               = cache->prefill_chunks;
    out_stats->prefill_stream_bytes         = cache->prefill_stream_bytes;
    out_stats->prefill_resident_saved_bytes = cache->prefill_resident_saved_bytes;
    out_stats->p2p_hits                     = cache->host_p2p_hits.load(std::memory_order_relaxed);
    out_stats->p2p_bytes                    = cache->host_p2p_bytes.load(std::memory_order_relaxed);
    out_stats->direct_io_reads              = cache->direct_io_reads.load(std::memory_order_relaxed);
    out_stats->direct_io_bytes              = cache->direct_io_bytes.load(std::memory_order_relaxed);
    out_stats->l2_ram_hits                  = cache->l2_ram_hits.load(std::memory_order_relaxed);
    out_stats->l2_ram_hit_bytes             = cache->l2_ram_hit_bytes.load(std::memory_order_relaxed);
    out_stats->l2_ram_misses                = cache->l2_ram_misses.load(std::memory_order_relaxed);
    out_stats->l2_ram_capacity_bytes        = cache->l2_ram_capacity_bytes;
    out_stats->l2_ram_slots_total           = cache->l2_ram_slots_total;
    out_stats->l2_victim_writes             = cache->l2_victim_writes.load(std::memory_order_relaxed);
    out_stats->l2_victim_bytes              = cache->l2_victim_bytes.load(std::memory_order_relaxed);
    out_stats->l2_cross_prefetches          = cache->l2_cross_prefetches.load(std::memory_order_relaxed);
    out_stats->l2_cross_prefetch_hits       = cache->l2_cross_prefetch_hits.load(std::memory_order_relaxed);
    if (cache->hybrid_worker != nullptr) {
        out_stats->hybrid_cpu_experts       = cache->hybrid_worker->cpu_experts_run.load(std::memory_order_relaxed);
        out_stats->hybrid_cpu_routes        = cache->hybrid_worker->cpu_routes_run.load(std::memory_order_relaxed);
        out_stats->hybrid_cpu_bytes_saved   = cache->hybrid_worker->cpu_bytes_saved.load(std::memory_order_relaxed);
    }
    out_stats->n_layers                     = (uint32_t) cache->layers.size();
    out_stats->policy                       = cache->policy;

    const char * diag_layers_env = std::getenv("ESE_EXPERT_GPU_CACHE_DIAG_LAYERS");
    const bool print_layers = diag_layers_env != nullptr && diag_layers_env[0] != '\0' && diag_layers_env[0] != '0';
    uint64_t total_probe_m   = 0;
    uint64_t total_probe_k8  = 0;
    uint64_t total_probe_k12 = 0;
    uint64_t total_probe_k16 = 0;
    uint64_t total_probe_k24 = 0;
    for (const auto & st : cache->layers) {
        if (!st.d_stats) continue;
        ggml_cuda_set_device(st.desc.device);
        unsigned long long h_stats[k_stats_len] = {};
        if (cudaMemcpy(h_stats, st.d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost) == cudaSuccess) {
            out_stats->steps           += (uint64_t) h_stats[0];
            out_stats->hits            += (uint64_t) h_stats[1];
            out_stats->misses          += (uint64_t) h_stats[2];
            out_stats->evictions       += (uint64_t) h_stats[3];
            out_stats->miss_bytes      += (uint64_t) h_stats[4];
            out_stats->seeded_experts  += (uint64_t) h_stats[5];
            out_stats->prefetch_issued += (uint64_t) h_stats[6];
            out_stats->prefetch_hits   += (uint64_t) h_stats[7];
            out_stats->prefetch_bytes  += (uint64_t) h_stats[8];
            out_stats->p2p_hits        += (uint64_t) h_stats[14];
            out_stats->p2p_bytes       += (uint64_t) h_stats[15];
            total_probe_m              += (uint64_t) h_stats[9];
            total_probe_k8             += (uint64_t) h_stats[10];
            total_probe_k12            += (uint64_t) h_stats[11];
            total_probe_k16            += (uint64_t) h_stats[12];
            total_probe_k24            += (uint64_t) h_stats[13];
            if (print_layers && h_stats[0] > 0ULL) {
                const double hr = (h_stats[1] + h_stats[2]) > 0ULL
                    ? 100.0 * (double) h_stats[1] / (double) (h_stats[1] + h_stats[2])
                    : 0.0;
                const double raw_hr = (h_stats[1] + h_stats[2]) > 0ULL && h_stats[1] >= h_stats[7]
                    ? 100.0 * (double) (h_stats[1] - h_stats[7]) / (double) (h_stats[1] + h_stats[2])
                    : hr;
                std::fprintf(stderr, "gpu_expert_layer[%2d]: slots=%3u/%u steps=%llu hits=%llu (raw=%.1f%%, eff=%.1f%%) misses=%llu pf=%llu/%llu evict=%llu\n",
                        st.desc.layer_idx, st.desc.n_slots, st.desc.n_expert,
                        h_stats[0], h_stats[1], raw_hr, hr, h_stats[2], h_stats[7], h_stats[6], h_stats[3]);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    if (total_probe_m > 0) {
        std::fprintf(stderr,
                "gpu_expert_lookahead_probe: demand_misses=%llu recall@8=%.1f%% recall@12=%.1f%% recall@16=%.1f%% recall@24=%.1f%%\n",
                (unsigned long long) total_probe_m,
                100.0 * (double) total_probe_k8  / (double) total_probe_m,
                100.0 * (double) total_probe_k12 / (double) total_probe_m,
                100.0 * (double) total_probe_k16 / (double) total_probe_m,
                100.0 * (double) total_probe_k24 / (double) total_probe_m);
    }
}

GGML_CALL bool ggml_backend_cuda_gpu_expert_prefill_supported(
        int device,
        enum ggml_type type_up_or_ug,
        enum ggml_type type_gate_or_none,
        enum ggml_type type_down,
        int64_t n_tokens) {
    static const bool disabled = []() {
        const char * e = std::getenv("ESE_EXPERT_GPU_PREFILL_DISABLE");
        return e && e[0] && e[0] != '0';
    }();
    if (disabled || n_tokens <= 1) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return false;
    }
    const int cc = info.devices[device].cc;
    if (!ggml_cuda_can_compute_row_ids(device, (int) n_tokens)) {
        return false;
    }
    const auto type_ok = [&](enum ggml_type t) -> bool {
        if (ggml_is_quantized(t)) {
            return ggml_cuda_can_use_mmq_id(t, cc, n_tokens);
        }
        if (t == GGML_TYPE_BF16) {
            return cc >= CC_AMPERE;
        }
        if (t == GGML_TYPE_F16) {
            return cc >= CC_VOLTA;
        }
        return false;
    };
    if (!type_ok(type_up_or_ug)) {
        return false;
    }
    if (type_gate_or_none != GGML_TYPE_COUNT) {
        if (type_gate_or_none != type_up_or_ug || !type_ok(type_gate_or_none)) {
            return false;
        }
    }
    if (!type_ok(type_down)) {
        return false;
    }
    if (!ggml_is_quantized(type_up_or_ug) && type_down != type_up_or_ug) {
        return false;
    }
    return true;
}

GGML_CALL bool ggml_backend_cuda_has_native_qkv_fattn(
        int device,
        int head_dim_k,
        int head_dim_v,
        enum ggml_type type_k,
        enum ggml_type type_v) {
    static const bool disabled = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_FATTN_NATIVE_QKV_PREFILL");
        return e && e[0] && e[0] != '0';
    }();
    if (disabled) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return false;
    }
    if (head_dim_k != head_dim_v || (head_dim_k != 128 && head_dim_k != 256)) {
        return false;
    }
    if (type_k != type_v || (type_k != GGML_TYPE_Q4_0 && type_k != GGML_TYPE_Q8_0)) {
        return false;
    }
    return cp_async_available(info.devices[device].cc);
}
