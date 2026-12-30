//

// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#include "ggml-cuda.h"
#include "ggml-flash-kv-stream.h"
#include "ggml-cuda-batch-copy.h"
#include "ggml-cuda-pool-memory.h"
#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-turbo-kv.h"
#include "ggml-tmu-kv.h"
#include "ggml-qat.h"
#include "ggml-cuda/qat.cuh"
//#include "ggml-impl.h"
#include "ggml-utils.h"

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/expert-f32.cuh"
#include "ggml-expert-f32.h"
#include <atomic>
#include <mutex>
#include <map>
#include <new>
#ifdef USE_CUDA_GRAPH
// CUDA addresses and graph arena addresses can both be recycled after free.
// Track allocation identity separately from those addresses without changing
// the public buffer or private backend-context layouts.
static std::mutex ggml_cuda_graph_binding_mutex;
static std::map<const ggml_cuda_graph *, std::vector<uint64_t>> ggml_cuda_graph_bindings;
struct ggml_cuda_graph_tensor_layout {
    bool present = false;
    ggml_type type = GGML_TYPE_COUNT;
    ggml_backend_buffer_type_t buffer_type = nullptr;
    int64_t ne[GGML_MAX_DIMS] = {};
    size_t nb[GGML_MAX_DIMS] = {};
};
struct ggml_cuda_graph_node_layout {
    ggml_cuda_graph_tensor_layout output;
    ggml_cuda_graph_tensor_layout sources[GGML_MAX_SRC];
};
static std::map<const ggml_cuda_graph *, std::vector<ggml_cuda_graph_node_layout>> ggml_cuda_graph_layouts;
static void ggml_cuda_graph_forget_bindings(const ggml_cuda_graph * graph) {
    std::lock_guard<std::mutex> lock(ggml_cuda_graph_binding_mutex);
    ggml_cuda_graph_bindings.erase(graph);
    ggml_cuda_graph_layouts.erase(graph);
}
#endif
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
#include <cublasLt.h>
#include <cstring>
#include <map>
static void ese_bf16_batch_cleanup(ggml_backend_cuda_context * ctx);
#endif
static void ggml_cuda_flash_kv_destroy_state(ggml_backend_cuda_context * ctx);
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/f8.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/dmmv.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/fma.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/nvfp4.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/flash-kv-sparse.cuh"
#include "ggml-cuda/expert-cache-gpu.cuh"
#include "ggml-cuda/turbo-kv.cuh"
#include "ggml-cuda/tmu-kv.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/mmq_id.cuh"
#include "ggml-cuda/quantize_id.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-conv-m2.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/multiadd.cuh"
#include "ggml-cuda/hadamard.cuh"
#include "ggml-cuda/reduce.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/delta-net.cuh"
#include "ggml-cuda/kda.cuh"
#include "ggml-cuda/sinkhorn.cuh"
#include "ggml-cuda/latent_attn.cuh"
#include "ggml-cuda/blend.cuh"
#include "ggml-cuda/indexer_topk.cuh"
#include "ggml-cuda/ds4_comp.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <float.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#ifdef __linux__
#include <sys/mman.h>
#endif

#define IK_PRINT_TIMING 0

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

static void ggml_cuda_default_log_callback(enum ggml_log_level level, const char * msg, void * user_data) {
    GGML_UNUSED(level);
    GGML_UNUSED(user_data);
    fprintf(stderr, "%s", msg);
}

ggml_log_callback ggml_cuda_log_callback = ggml_cuda_default_log_callback;
void * ggml_cuda_log_user_data = NULL;

GGML_CALL void ggml_backend_cuda_log_set_callback(ggml_log_callback log_callback, void * user_data) {
    ggml_cuda_log_callback = log_callback;
    ggml_cuda_log_user_data = user_data;
}

#define GGML_CUDA_LOG_INFO(...) ggml_cuda_log(GGML_LOG_LEVEL_INFO, __VA_ARGS__)
#define GGML_CUDA_LOG_WARN(...) ggml_cuda_log(GGML_LOG_LEVEL_WARN, __VA_ARGS__)
#define GGML_CUDA_LOG_ERROR(...) ggml_cuda_log(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define GGML_CUDA_LOG_DEBUG(...) ggml_cuda_log(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)

GGML_ATTRIBUTE_FORMAT(2, 3)
static void ggml_cuda_log(enum ggml_log_level level, const char * format, ...) {
    if (ggml_cuda_log_callback != NULL) {
        va_list args;
        va_start(args, format);
        char buffer[128];
        int len = vsnprintf(buffer, 128, format, args);
        if (len < 128) {
            ggml_cuda_log_callback(level, buffer, ggml_cuda_log_user_data);
        } else {
            std::vector<char> buffer2(len + 1);  // vsnprintf adds a null terminator
            va_end(args);
            va_start(args, format);
            vsnprintf(&buffer2[0], buffer2.size(), format, args);
            ggml_cuda_log_callback(level, buffer2.data(), ggml_cuda_log_user_data);
        }
        va_end(args);
    }
}

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    cudaGetDevice(&id);

    GGML_CUDA_LOG_ERROR("CUDA error: %s\n", msg);
    GGML_CUDA_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_CUDA_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ASSERT to get a stack trace
    GGML_ABORT("CUDA error");
}

void ggml_cuda_set_device(int device) {
#if defined(GGML_USE_HIPBLAS) || defined(GGML_USE_MUSA)
    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (device == current_device) {
        return;
    }
#endif

    // A fresh host thread can report the default device without having a
    // current CUDA context. Always select it so uploads and graph execution
    // have a context, including after a driver client detaches that context.
    CUDA_CHECK(cudaSetDevice(device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
#if defined(GGML_USE_HIPBLAS) && defined(GGML_HIP_UMA)
    auto res = hipMallocManaged(ptr, size);
    if (res == hipSuccess) {
        // if error we "need" to know why...
        CUDA_CHECK(hipMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device));
    }
    return res;
#else

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr)
    {
        err = cudaMallocManaged(ptr, size);
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
#else
    return cudaMalloc(ptr, size);
#endif // !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)

#endif
}

#ifdef GGML_USE_NCCL
static void ggml_cuda_nccl_cleanup(ggml_cuda_device_info & info, bool abort_comms) {
    bool have_comms = false;
    for (auto comm : info.nccl_coms) {
        if (comm == nullptr) {
            continue;
        }
        have_comms = true;
        if (!abort_comms) {
            ncclResult_t async_status = ncclSuccess;
            const auto status = ncclCommGetAsyncError(comm, &async_status);
            if (status != ncclSuccess || async_status != ncclSuccess) {
                fprintf(stderr, "%s: NCCL communicator error; aborting communicators\n", __func__);
                abort_comms = true;
            }
        }
    }
    info.have_nccl = false;
    if (!have_comms) {
        return;
    }

    // One thread owns every rank in the main and pair communicators. Group
    // their teardown so NCCL can complete collective shutdown across ranks.
    const auto start_status = ncclGroupStart();
    if (start_status != ncclSuccess) {
        fprintf(stderr, "%s: ncclGroupStart failed: %s\n", __func__, ncclGetErrorString(start_status));
        return;
    }
    for (auto & comm : info.nccl_coms) {
        if (comm == nullptr) {
            continue;
        }
        const auto status = abort_comms ? ncclCommAbort(comm) : ncclCommDestroy(comm);
        comm = nullptr; // NCCL forbids accessing a communicator after destroy.
        if (status != ncclSuccess) {
            fprintf(stderr, "%s: NCCL communicator cleanup failed: %s\n", __func__, ncclGetErrorString(status));
        }
    }
    const auto end_status = ncclGroupEnd();
    if (end_status != ncclSuccess) {
        fprintf(stderr, "%s: ncclGroupEnd failed: %s\n", __func__, ncclGetErrorString(end_status));
    }
}

struct ggml_cuda_nccl_owner {
    ggml_cuda_device_info & info;
    explicit ggml_cuda_nccl_owner(ggml_cuda_device_info & info) : info(info) {}
    ggml_cuda_nccl_owner(const ggml_cuda_nccl_owner &) = delete;
    ggml_cuda_nccl_owner & operator=(const ggml_cuda_nccl_owner &) = delete;
    ~ggml_cuda_nccl_owner() {
        ggml_cuda_nccl_cleanup(info, false);
    }
};
#endif

static ggml_cuda_device_info ggml_cuda_init() {
#ifdef __HIP_PLATFORM_AMD__
    // Workaround for a rocBLAS bug when using multiple graphics cards:
    // https://github.com/ROCmSoftwarePlatform/rocBLAS/issues/1346
    rocblas_initialize();
    CUDA_CHECK(cudaDeviceSynchronize());
#endif

    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.device_count);
    if (err != cudaSuccess) {
        GGML_CUDA_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_CUDA_MAX_DEVICES);

    int64_t total_vram = 0;
#ifdef GGML_CUDA_FORCE_MMQ
    GGML_CUDA_LOG_INFO("%s: GGML_CUDA_FORCE_MMQ (instead of CUBLAS):    yes\n", __func__);
#endif // GGML_CUDA_FORCE_MMQ
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_CUDA_LOG_INFO("%s: GGML_CUDA_FORCE_CUBLAS (Instead of MMQ):    yes\n", __func__);
#endif // GGML_CUDA_FORCE_CUBLAS
    GGML_CUDA_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices:\n", __func__, info.device_count);
    for (int id = 0; id < info.device_count; ++id) {
        int device_vmm = 0;

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        GGML_CUDA_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n", id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                prop.totalGlobalMem/(1024*1024));

        info.default_tensor_split[id] = total_vram;
        total_vram += prop.totalGlobalMem;

        info.devices[id].nsm   = prop.multiProcessorCount;
        info.devices[id].smpb  = prop.sharedMemPerBlock;
        info.devices[id].integrated = prop.integrated;
#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__)
        info.devices[id].smpbo = prop.sharedMemPerBlock;
        info.devices[id].cc = 100*prop.major + 10*prop.minor + CC_OFFSET_AMD;
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
#endif // defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__)
        GGML_CUDA_LOG_INFO("    NVFP4 W4A4 MMQ: %s\n", ggml_cuda_nvfp4_available(info.devices[id].cc) ? "available" : "unavailable");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    // Discovery describes hardware only. Communicators are initialized at the
    // first eligible reduction, so CPU/single-device callers do not allocate
    // NCCL ranks on every visible card.
    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
#ifdef GGML_USE_NCCL
    // Register after initialization: destroy communicators before the info
    // object and CUDA runtime. The returned-by-value init object is not an owner.
    static ggml_cuda_nccl_owner nccl_owner(info);
#endif
    return info;
}

#ifdef GGML_USE_NCCL
// The ranks are shared across backend contexts. Serialize creation and grouped
// operations: NCCL does not permit parallel host calls on one communicator.
std::mutex & ggml_cuda_nccl_mutex() {
    static std::mutex mutex;
    return mutex;
}

// The caller holds ggml_cuda_nccl_mutex for initialization and its subsequent
// collective group. A failed first attempt is cleaned up and uses the existing
// reduction fallback; repeating it for each token would create new allocations.
bool ggml_cuda_nccl_initialize() {
    auto & info = const_cast<ggml_cuda_device_info &>(ggml_cuda_info());
    static bool attempted = false;
    if (attempted || info.device_count < 2) return info.have_nccl;
    attempted = true;

    int previous_device = 0;
    CUDA_CHECK(cudaGetDevice(&previous_device));
    int gpu_list[GGML_CUDA_MAX_DEVICES];
    for (int i = 0; i < info.device_count; ++i) gpu_list[i] = i;
    const auto status = ncclCommInitAll(info.nccl_coms, info.device_count, gpu_list);
    if (status != ncclSuccess) {
        GGML_CUDA_LOG_WARN("%s: NCCL initialization failed: %s; using reduction fallback\n",
                __func__, ncclGetErrorString(status));
        ggml_cuda_nccl_cleanup(info, true);
    } else {
        info.have_nccl = true;
        GGML_CUDA_LOG_INFO("%s: NCCL communicator initialized for %d devices\n",
                __func__, info.device_count);
    }
    // ncclCommInitAll can leave another rank's device current.
    ggml_cuda_set_device(previous_device);
    return info.have_nccl;
}
#endif

/* ---------- hot-swap: invalidate all cached CUDA graphs ---------- */
extern "C" void ggml_backend_cuda_invalidate_graphs(const void * model) {
#ifdef USE_CUDA_GRAPH
    auto & info = const_cast<ggml_cuda_device_info &>(ggml_cuda_info());
    if (auto it = info.all_ctx.find(model); it != info.all_ctx.end()) {
        for (auto ctx : it->second) {
            if (ctx) {
                for (const auto & entry : ctx->cuda_graphs) {
                    ggml_cuda_graph_forget_bindings(entry.second.get());
                }
                ctx->cuda_graphs.clear();
            }
        }
    } else {
        fprintf(stderr, "================================= %s: did not find entry for model at %p\n", __func__, model);
    }
#else
    GGML_UNUSED(model);
#endif // USE_CUDA_GRAPH
    //for (int i = 0; i < info.device_count; ++i) {
    //    if (info.all_ctx[i]) {
    //        info.all_ctx[i]->cuda_graphs.clear();
    //    }
    //}
}

// #define DEBUG_CUDA_MALLOC

struct ggml_cuda_pool_allocation_error : public std::bad_alloc {};

struct ggml_cuda_pool_tracked : public ggml_cuda_pool {
    uint64_t budget = UINT64_MAX;
    uint64_t rejections = 0;
    ggml_memory_budget_t ledger = nullptr;
    uint64_t charged = 0;
    ~ggml_cuda_pool_tracked() {
        ggml_memory_budget_release(ledger,charged);
        ggml_memory_budget_free(ledger);
    }
    void admit(size_t committed, size_t growth) {
        if (committed > budget || growth > budget-committed || growth > SIZE_MAX-committed) {
            ++rejections;
            throw ggml_cuda_pool_allocation_error();
        }
        if(!ggml_memory_budget_reserve(ledger,growth)) reject();
        if(ledger) charged+=growth;
    }
    void release_charge(uint64_t bytes) {
        if(ledger) { GGML_ASSERT(bytes<=charged);charged-=bytes;ggml_memory_budget_release(ledger,bytes); }
    }
    [[noreturn]] void reject() { ++rejections; throw ggml_cuda_pool_allocation_error(); }
};

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool_tracked {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;
    size_t peak_pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        if (size > SIZE_MAX-size/20 || size+size/20 > SIZE_MAX-255) reject();
        size_t look_ahead_size = size + size/20;
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        admit(pool_size, look_ahead_size);
        ggml_cuda_set_device(device);
        const auto status = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (status == cudaErrorMemoryAllocation) {
            release_charge(look_ahead_size);
            (void) cudaGetLastError();
            throw ggml_cuda_pool_allocation_error();
        }
        CUDA_CHECK(status);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        peak_pool_size = std::max(peak_pool_size, pool_size);
        ++epoch;
#ifdef DEBUG_CUDA_MALLOC
        GGML_CUDA_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_CUDA_LOG_WARN("Cuda buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        release_charge(size);
        ++epoch;
    }

    size_t trim() override {
        size_t freed = 0;
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                freed     += b.size;
                pool_size -= b.size;
                release_charge(b.size);
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
        if (freed > 0) {
            ++epoch;
        }
        return freed;
    }
};

// pool with virtual memory
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool_tracked {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        if (size > SIZE_MAX-(alignment-1)) reject();
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            if (reserve_size > SIZE_MAX-(granularity-1)) reject();
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            if (pool_size > CUDA_POOL_VMM_MAX_SIZE || reserve_size > CUDA_POOL_VMM_MAX_SIZE-pool_size) reject();
            admit(pool_size, reserve_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            CUmemGenericAllocationHandle handle;
            const auto create_status = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (create_status == CUDA_ERROR_OUT_OF_MEMORY) {
                release_charge(reserve_size);
                throw ggml_cuda_pool_allocation_error();
            }
            CU_CHECK(create_status);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CU_CHECK(cuMemMap(pool_addr + pool_size, reserve_size, 0, handle, 0));

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // set access
            CUmemAccessDesc access = {};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = device;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            CU_CHECK(cuMemSetAccess(pool_addr + pool_size, reserve_size, &access, 1));

            // add to the pool
            pool_size += reserve_size;
            ++epoch;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) (pool_addr + pool_used);
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) (pool_addr + pool_used));
    }

    size_t trim() override {
        if (pool_used == 0 && pool_size > 0 && pool_addr != 0) {
            const size_t freed = pool_size;
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
            pool_size = 0;
            release_charge(freed);
            ++epoch;
            return freed;
        }
        return 0;
    }
};
#endif // !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)

static bool ggml_cuda_pool_uses_vmm(int device) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    return ggml_cuda_info().devices[device].vmm;
#else
    (void) device;
    return false;
#endif
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int device) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_pool_uses_vmm(device)) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
//static std::atomic<int> ggml_cuda_lock_counter;
static int ggml_cuda_lock_counter = 0;

ggml_backend_cuda_context::ggml_backend_cuda_context(int device, const void * model) :
    device(device), name(GGML_CUDA_NAME + std::to_string(device)), model(model) {
    auto info = const_cast<ggml_cuda_device_info*>(&ggml_cuda_info());
    auto & all_ctx = info->all_ctx[model];
    if (all_ctx[device]) {
        GGML_CUDA_LOG_WARN("%s: a context for device %d already exists?\n", __func__, device);
    } else{
        all_ctx[device] = this;
    }
}

struct ese_cuda_xfer_state {
    static constexpr int    k_h2d_stage_slots      = 4;
    static constexpr size_t k_h2d_stage_init_bytes = 256u * 1024u;
    static constexpr size_t k_h2d_stage_max_bytes  = 8u * 1024u * 1024u;
    uint8_t *   h2d_stage_buf[k_h2d_stage_slots]   = { nullptr };
    size_t      h2d_stage_cap[k_h2d_stage_slots]   = { 0 };
    cudaEvent_t h2d_stage_ev[k_h2d_stage_slots]    = { nullptr };
    bool        h2d_stage_busy[k_h2d_stage_slots]  = { false };
    int         h2d_stage_cursor = 0;
    void *      wire_bf16_buf    = nullptr;
    size_t      wire_bf16_bytes  = 0;
};

static std::mutex g_ese_xfer_mu;
static std::unordered_map<const ggml_backend_cuda_context *, std::unique_ptr<ese_cuda_xfer_state>> g_ese_xfer_map;

static ese_cuda_xfer_state & ese_get_xfer_state(const ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lk(g_ese_xfer_mu);
    auto & ptr = g_ese_xfer_map[&ctx];
    if (!ptr) {
        ptr = std::make_unique<ese_cuda_xfer_state>();
    }
    return *ptr;
}

static void ese_destroy_xfer_state(const ggml_backend_cuda_context * ctx) {
    std::unique_ptr<ese_cuda_xfer_state> st;
    {
        std::lock_guard<std::mutex> lk(g_ese_xfer_mu);
        auto it = g_ese_xfer_map.find(ctx);
        if (it == g_ese_xfer_map.end()) return;
        st = std::move(it->second);
        g_ese_xfer_map.erase(it);
    }
    if (!st) return;
    if (st->wire_bf16_buf != nullptr) {
        CUDA_CHECK(cudaFree(st->wire_bf16_buf));
        st->wire_bf16_buf   = nullptr;
        st->wire_bf16_bytes = 0;
    }
    for (int s = 0; s < ese_cuda_xfer_state::k_h2d_stage_slots; ++s) {
        if (st->h2d_stage_ev[s] != nullptr) {
            CUDA_CHECK(cudaEventDestroy(st->h2d_stage_ev[s]));
            st->h2d_stage_ev[s] = nullptr;
        }
        if (st->h2d_stage_buf[s] != nullptr) {
            CUDA_CHECK(cudaFreeHost(st->h2d_stage_buf[s]));
            st->h2d_stage_buf[s] = nullptr;
        }
        st->h2d_stage_cap[s]  = 0;
        st->h2d_stage_busy[s] = false;
    }
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {

    ggml_cuda_set_device(device);

#ifdef USE_CUDA_GRAPH
    // Let's leave this debug log in for now, so we have a trace in case
    // number of CUDA graphs goes crazy
    const int executable_graphs = std::count_if(cuda_graphs.begin(), cuda_graphs.end(),
            [](const auto & entry) { return entry.second->instance != nullptr; });
    GGML_CUDA_LOG_INFO("%s: have %d cached graphs, %d executable\n",
            __func__, int(cuda_graphs.size()), executable_graphs);
    for (const auto & entry : cuda_graphs) ggml_cuda_graph_forget_bindings(entry.second.get());
#endif

    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (compute_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(compute_event));
    }
    if (blocking_sync_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(blocking_sync_event));
        blocking_sync_event = nullptr;
    }
    ggml_cuda_flash_kv_destroy_state(this);
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
    if (copy_buffer != nullptr) {
        CUDA_CHECK(cudaFree(copy_buffer));
        copy_buffer = nullptr;
        copy_size = 0;
    }
    if (argmax_workspace != nullptr) {
        CUDA_CHECK(cudaFree(argmax_workspace));
        argmax_workspace = nullptr;
    }
    ese_destroy_xfer_state(this);
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    ese_bf16_batch_cleanup(this);
#endif
    auto info = const_cast<ggml_cuda_device_info*>(&ggml_cuda_info());
    if (auto it = info->all_ctx.find(model); it != info->all_ctx.end() && it->second[device] == this) {
        it->second[device] = nullptr;
    }
    //if (info->all_ctx[device] == this) {
    //    info->all_ctx[device] = nullptr;
    //}

}

static __global__ void ese_zero_bytes_kernel(uint8_t * __restrict__ dst, size_t nbytes) {
    const size_t tid    = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t stride = (size_t) gridDim.x  * (size_t) blockDim.x;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if ((addr & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4 * d16 = reinterpret_cast<uint4 *>(dst);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = tid; i < n16; i += stride) {
            d16[i] = z;
        }
        for (size_t i = (n16 << 4) + tid; i < nbytes; i += stride) {
            dst[i] = 0u;
        }
    } else {
        for (size_t i = tid; i < nbytes; i += stride) {
            dst[i] = 0u;
        }
    }
}

// Graph-safe zero fill: emits a cudaGraphNodeTypeKernel instead of cudaGraphNodeTypeMemset
// so CUDA graph updates stay on the fast cudaGraphExecUpdate path (zero graph teardown!).
static inline void ese_zero_bytes_cuda(void * ptr, size_t nbytes, cudaStream_t stream) {
    if (!ptr || nbytes == 0) {
        return;
    }
    const size_t work = ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) ? ((nbytes + 15u) >> 4) : nbytes;
    const int blocks  = (int) std::min<size_t>(256u, (work + 255u) / 256u);
    ese_zero_bytes_kernel<<<blocks > 0 ? blocks : 1, 256, 0, stream>>>(reinterpret_cast<uint8_t *>(ptr), nbytes);
}

// cuda buffer

static std::atomic<uint64_t> ggml_cuda_next_allocation_id{1};
struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
    const uint64_t allocation_id;
    bool from_mempool = false;
    struct ggml_cuda_vmm_slab * vmm_slab = nullptr;
    size_t tmu_va_reserved = 0;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr, bool from_mempool = false, struct ggml_cuda_vmm_slab * vmm_slab = nullptr, size_t tmu_va_reserved = 0) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)),
        allocation_id(ggml_cuda_next_allocation_id.fetch_add(1, std::memory_order_relaxed)),
        from_mempool(from_mempool),
        vmm_slab(vmm_slab),
        tmu_va_reserved(tmu_va_reserved) {
        GGML_ASSERT(allocation_id != 0);
    }

    ~ggml_backend_cuda_buffer_context() {
        if (tmu_va_reserved > 0) {
            ggml_cuda_tmu_kv_unregister_range(device, dev_ptr, tmu_va_reserved);
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
            if (dev_ptr != nullptr) {
                ggml_cuda_set_device(device);
                CU_CHECK(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(dev_ptr), tmu_va_reserved));
            }
#endif
            return;
        }
        if (vmm_slab != nullptr) {
            ggml_backend_cuda_vmm_slab_destroy(vmm_slab);
            return;
        }
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        if (from_mempool) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFreeAsync(dev_ptr, 0));
            return;
        }
#endif
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

GGML_CALL static const char * ggml_backend_cuda_buffer_get_name(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->name.c_str();
}

GGML_CALL bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.get_name == ggml_backend_cuda_buffer_get_name;
}

GGML_CALL static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    if (ctx->tmu_va_reserved == 0 && ctx->dev_ptr != nullptr && buffer->size > 0) {
        ggml_cuda_tmu_kv_unregister_range(ctx->device, ctx->dev_ptr, buffer->size);
    }
    delete ctx;
}

GGML_CALL static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

GGML_CALL static void ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (ctx->tmu_va_reserved > 0) {
        return;
    }

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return;
    }

    const auto usage = ggml_backend_buffer_get_usage(buffer);
    // Persistent cache aliases share storage across layouts. Only the cache
    // may clear their padding, after replacing the owning slot's payload.
    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr &&
            usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE && usage != GGML_BACKEND_BUFFER_USAGE_EXPERT_CACHE) {
        // initialize padding to 0 to avoid possible NaN values
        size_t original_size = ggml_nbytes(tensor);
        size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
}

GGML_CALL static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (ctx->tmu_va_reserved > 0) {
        ggml_cuda_tmu_kv_memset_tensor(ctx->device, tensor, value, offset, size);
        return;
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

GGML_CALL static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (ctx->tmu_va_reserved > 0) {
        ggml_cuda_tmu_kv_set_tensor(ctx->device, tensor, data, offset, size);
        return;
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *)tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (ggml_cuda_tmu_kv_type_supported(tensor->type)) {
        ggml_cuda_tmu_kv_mark_dirty_from_linear(ctx->device, tensor);
    }
}

GGML_CALL static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (ctx->tmu_va_reserved > 0) {
        ggml_cuda_tmu_kv_get_tensor(ctx->device, tensor, data, offset, size);
        return;
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *)tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

GGML_CALL static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
#ifndef NDEBUG
    printf("%s(%s -> %s)\n", __func__, src->name, dst->name);
#endif
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        if (src_ctx->tmu_va_reserved > 0 || dst_ctx->tmu_va_reserved > 0) {
            return false; // fallback cleanly through get_tensor/set_tensor TMU adapters
        }
        if (src_ctx->device == dst_ctx->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        if (ggml_cuda_tmu_kv_type_supported(dst->type)) {
            ggml_cuda_tmu_kv_mark_dirty_from_linear(dst_ctx->device, dst);
        }
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

template <typename data_t>
static __global__ void k_copy_up_or_gate_tg(const data_t * __restrict__ src, int64_t nb2, const int32_t * __restrict__ ids,
        data_t * __restrict__ dst, int n_ids, int n_as) {
    int i02 = ids[blockIdx.x];
    dst += nb2*i02;
    src += nb2*i02;
    for (int64_t i = threadIdx.x; i < nb2; i += blockDim.x) {
        dst[i] = src[i];
    }
    for (int j = 0; j < n_ids; ++j) {
        if (ids[j] == i02 + 1) return;
    }
    dst += nb2;
    for (int64_t i = threadIdx.x; i < 512/sizeof(data_t); i += blockDim.x) dst[i] = {};
}

template <typename data_t>
static __global__ void k_copy_up_or_gate(const data_t * __restrict__ src, int64_t nb2, const int32_t * __restrict__ bounds, data_t * __restrict__ dst) {
    int i02 = blockIdx.x;
    dst += nb2*i02;
    if (bounds && bounds[i02+1] <= bounds[i02]) {
        for (int64_t i = threadIdx.x; i < nb2; i += blockDim.x) dst[i] = {};
        return;
    }
    src += nb2*i02;
    for (int64_t i = threadIdx.x; i < nb2; i += blockDim.x) {
        dst[i] = src[i];
    }
}

template <typename data_t>
static __global__ void k_copy_up_gate(const data_t * __restrict__ src_up, const data_t * __restrict__ src_gate, int64_t nb2_up, int64_t nb2_gate,
        const int32_t * __restrict__ bounds, data_t * __restrict__ dst_up, data_t * __restrict__ dst_gate) {
    int i02 = blockIdx.x;
    auto src = src_up + nb2_up*i02;
    auto dst = dst_up + nb2_up*i02;
    if (bounds && bounds[i02+1] <= bounds[i02]) {
        for (int64_t i = threadIdx.x; i < nb2_up; i += blockDim.x) dst[i] = {};
        dst = dst_gate + nb2_gate*i02;
        for (int64_t i = threadIdx.x; i < nb2_gate; i += blockDim.x) dst[i] = {};
        return;
    }
    for (int64_t i = threadIdx.x; i < nb2_up; i += blockDim.x) {
        dst[i] = src[i];
    }
    src = src_gate + nb2_gate*i02;
    dst = dst_gate + nb2_gate*i02;
    for (int64_t i = threadIdx.x; i < nb2_gate; i += blockDim.x) {
        dst[i] = src[i];
    }
}

template <typename data_t>
static __global__ void k_copy_up_gate_tg(const data_t * __restrict__ src_up, const data_t * __restrict__ src_gate,
        int64_t nb2_up, int64_t nb2_gate,
        const int32_t * __restrict__ ids, data_t * __restrict__ dst_up, data_t * __restrict__ dst_gate, int n_ids, int n_as) {
    int i02 = ids[blockIdx.x];
    auto src = src_up + nb2_up*i02;
    auto dst = dst_up + nb2_up*i02;
    bool clear_bytes = true;
    for (int j = 0; j < n_ids; ++j) {
        if (ids[j] == i02 + 1) clear_bytes = false;
    }
    for (int64_t i = threadIdx.x; i < nb2_up; i += blockDim.x) {
        dst[i] = src[i];
    }
    if (clear_bytes) {
        dst += nb2_up;
        for (int64_t i = threadIdx.x; i < 512/sizeof(data_t); ++i) dst[i] = {};
    }
    src = src_gate + nb2_gate*i02;
    dst = dst_gate + nb2_gate*i02;
    for (int64_t i = threadIdx.x; i < nb2_gate; i += blockDim.x) {
        dst[i] = src[i];
    }
    if (clear_bytes) {
        dst += nb2_gate;
        for (int64_t i = threadIdx.x; i < 512/sizeof(data_t); ++i) dst[i] = {};
    }
}

static void copy_up_and_gate_experts(const ggml_tensor * up, const ggml_tensor * gate, const int32_t * expert_bounds,
        char * dst_up, char * dst_gate, cudaStream_t stream, int n_ids = 0) {
    constexpr int k_block_size = 256;
    GGML_ASSERT(up && gate);
    GGML_ASSERT(up->ne[2] == gate->ne[2]);
    GGML_ASSERT(up->nb[2] % sizeof(uint32_t) == 0);
    GGML_ASSERT(gate->nb[2] % sizeof(uint32_t) == 0);
    auto src_u_ptr = (uintptr_t)up->data;
    auto src_g_ptr = (uintptr_t)gate->data;
    auto dst_u_ptr = (uintptr_t)dst_up;
    auto dst_g_ptr = (uintptr_t)dst_gate;
    if (auto ts = sizeof(uint4); up->nb[2] % ts == 0 && gate->nb[2] % ts == 0 &&
            src_u_ptr % ts == 0 && src_g_ptr % ts == 0 && dst_u_ptr % ts == 0 && dst_g_ptr % ts == 0) {
        if (n_ids > 0) {
            k_copy_up_gate_tg<<<n_ids, k_block_size, 0, stream>>>((const uint4 *)up->data, (const uint4 *)gate->data,
                    up->nb[2]/ts, gate->nb[2]/ts, expert_bounds, (uint4 *)dst_up, (uint4 *)dst_gate, n_ids, up->ne[2]);
        } else {
            k_copy_up_gate<<<up->ne[2], k_block_size, 0, stream>>>((const uint4 *)up->data, (const uint4 *)gate->data,
                    up->nb[2]/ts, gate->nb[2]/ts, expert_bounds, (uint4 *)dst_up, (uint4 *)dst_gate);
        }
    } else {
        ts = sizeof(uint32_t);
        if (n_ids > 0) {
            k_copy_up_gate_tg<<<n_ids, k_block_size, 0, stream>>>((const uint32_t *)up->data, (const uint32_t *)gate->data,
                    up->nb[2]/ts, gate->nb[2]/ts, expert_bounds, (uint32_t *)dst_up, (uint32_t *)dst_gate, n_ids, up->ne[2]);
        } else {
            k_copy_up_gate<<<up->ne[2], k_block_size, 0, stream>>>((const uint32_t *)up->data, (const uint32_t *)gate->data,
                    up->nb[2]/ts, gate->nb[2]/ts, expert_bounds, (uint32_t *)dst_up, (uint32_t *)dst_gate);
        }
    }
}

static void copy_up_or_gate_experts(const ggml_tensor * src, const int32_t * expert_bounds, char * dst, cudaStream_t stream, int n_ids = 0) {
    GGML_ASSERT(src);
    GGML_ASSERT(src->nb[2] % sizeof(uint32_t) == 0);
    constexpr int k_block_size = 256;
    auto src_ptr = (uintptr_t)src->data;
    auto dst_ptr = (uintptr_t)dst;
    if (auto ts = sizeof(uint4); src->nb[2] % ts == 0 && src_ptr % ts == 0 && dst_ptr % ts == 0) {
        if (n_ids > 0) {
            k_copy_up_or_gate_tg<<<n_ids, k_block_size, 0, stream>>>((const uint4 *)src->data, src->nb[2]/ts, expert_bounds, (uint4 *)dst, n_ids, src->ne[2]);
        } else {
            k_copy_up_or_gate<<<src->ne[2], k_block_size, 0, stream>>>((const uint4 *)src->data, src->nb[2]/ts, expert_bounds, (uint4 *)dst);
        }
    } else {
        ts = sizeof(uint32_t);
        if (n_ids > 0) {
            k_copy_up_or_gate_tg<<<n_ids, k_block_size, 0, stream>>>((const uint32_t *)src->data, src->nb[2]/ts, expert_bounds, (uint32_t *)dst, n_ids, src->ne[2]);
        } else {
            k_copy_up_or_gate<<<src->ne[2], k_block_size, 0, stream>>>((const uint32_t *)src->data, src->nb[2]/ts, expert_bounds, (uint32_t *)dst);
        }
    }
}

GGML_CALL static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (ctx->tmu_va_reserved > 0) {
        ggml_cuda_tmu_kv_clear_range(ctx->device, ctx->dev_ptr, ctx->tmu_va_reserved, value);
        return;
    }

    const size_t clear_bytes = (ctx->vmm_slab != nullptr)
        ? ggml_backend_cuda_vmm_slab_mapped_bytes(ctx->vmm_slab)
        : buffer->size;
    if (clear_bytes == 0) {
        return;
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(ctx->dev_ptr, value, clear_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
}

static bool is_cuda_registered_host_ptr(const void * ptr) {
    cudaPointerAttributes attributes;
    cudaError_t err = cudaPointerGetAttributes(&attributes, ptr);
    CUDA_CHECK(cudaGetLastError());
    if (err == cudaSuccess) {
        return (attributes.type == cudaMemoryTypeHost);
    }
    return false;
}

static __global__ void k_wire_f32_to_bf16(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t u = __float_as_uint(src[i]);
        const uint32_t exp_bits = u & 0x7f800000u;
        if (exp_bits == 0x7f800000u) {
            dst[i] = (uint16_t) ((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
        } else {
            const uint32_t lsb = (u >> 16) & 1u;
            dst[i] = (uint16_t) ((u + 0x7fffu + lsb) >> 16);
        }
    }
}

static __global__ void k_wire_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __uint_as_float(((uint32_t) src[i]) << 16);
    }
}

static bool ese_cuda_devices_can_peer_cached(int dst_dev, int src_dev) {
    static int cache[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES];
    static bool initialized = false;
    if (!initialized) {
        std::memset(cache, -1, sizeof(cache));
        initialized = true;
    }
    if (dst_dev < 0 || dst_dev >= GGML_CUDA_MAX_DEVICES || src_dev < 0 || src_dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (dst_dev == src_dev) return true;
    int & v = cache[dst_dev][src_dev];
    if (v < 0) {
        int can_p = 0;
        if (cudaDeviceCanAccessPeer(&can_p, dst_dev, src_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            can_p = 0;
        }
        v = can_p ? 1 : 0;
    }
    return v == 1;
}

static bool ese_cuda_ensure_wire_bf16_buf(ggml_backend_cuda_context & c, size_t need_bytes) {
    auto & xs = ese_get_xfer_state(c);
    if (need_bytes <= xs.wire_bf16_bytes && xs.wire_bf16_buf != nullptr) {
        return true;
    }
    ggml_cuda_set_device(c.device);
    if (xs.wire_bf16_buf != nullptr) {
        CUDA_CHECK(cudaFree(xs.wire_bf16_buf));
        xs.wire_bf16_buf   = nullptr;
        xs.wire_bf16_bytes = 0;
    }
    const size_t alloc_sz = (need_bytes + 65535u) & ~(size_t) 65535u;
    if (cudaMalloc(&xs.wire_bf16_buf, alloc_sz) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    xs.wire_bf16_bytes = alloc_sz;
    return true;
}

GGML_CALL static bool ggml_backend_cuda_copy_all_inputs([[maybe_unused]] ggml_backend_sched_t sched, ggml_backend_t backend, int n_inputs,
        ggml_tensor ** inputs, ggml_tensor ** input_copies, const ggml_tensor * node0, bool has_lru_cache) {
    if (n_inputs < 1) return true;
    if (!backend || !ggml_backend_is_cuda(backend)) return false;
    if (!node0) return false;
    if (has_lru_cache && (node0->op == GGML_OP_MUL_MAT_ID || node0->op == GGML_OP_MOE_FUSED_UP_GATE)) return false;
    if (has_lru_cache && node0->op == GGML_OP_GET_ROWS) return false;
    if (node0->op == GGML_OP_MUL_MAT_ID || node0->op == GGML_OP_MOE_FUSED_UP_GATE) {
        if (has_lru_cache && node0->ne[2] <= 32) return false;
        auto all_good = [&inputs, &input_copies, n_inputs] (const ggml_tensor * t) {
            if (!t) return true;
            auto ptr = (uintptr_t)t->data;
            if ((ptr % 4) != 0 || t->nb[2] % 4 != 0) return false;
            for (int j = 0; j < n_inputs; ++j) {
                if (input_copies[j] == t) {
                    if (!is_cuda_registered_host_ptr(inputs[j]->data)) return false;
                    ptr = (uintptr_t)inputs[j]->data;
                    if ((ptr % 4) != 0 || inputs[j]->nb[2] %4 != 0 || inputs[j]->nb[2] != t->nb[2]) return false;
                    break;
                }
            }
            return true;
        };
        if (!all_good(node0->src[0])) return false;
        if (node0->op == GGML_OP_MOE_FUSED_UP_GATE) {
            if (!all_good(node0->src[1])) return false;
        }
    }

    bool sync_after_copy = false;
    auto & ctx = *(ggml_backend_cuda_context *)backend->context;
    for (int j = 0; j < n_inputs; ++j) {
        if (!inputs[j] || !inputs[j]->buffer) return false;
        if (!input_copies[j] || !input_copies[j]->buffer) return false;
        if (!ggml_backend_buffer_is_cuda(input_copies[j]->buffer)) return false;
        if (ggml_backend_buffer_get_usage(input_copies[j]->buffer) == GGML_BACKEND_BUFFER_USAGE_EXPERT_CACHE) return false;
        if (ggml_nbytes(inputs[j]) > ggml_nbytes(input_copies[j])) return false;
        if (!ggml_backend_buffer_is_cuda(inputs[j]->buffer) && !ggml_backend_buffer_is_host(inputs[j]->buffer)) return false;
        auto cuda_ctx = (ggml_backend_cuda_buffer_context *)input_copies[j]->buffer->context;
        if (!cuda_ctx || cuda_ctx->device != ctx.device) return false;
        if ((inputs[j]->flags & GGML_TENSOR_FLAG_INPUT) && ggml_backend_buffer_is_host(inputs[j]->buffer)) sync_after_copy = true;
    }
    ggml_tensor * experts[2] = { nullptr, nullptr };
    if (node0->op == GGML_OP_MUL_MAT_ID || node0->op == GGML_OP_MOE_FUSED_UP_GATE) {
        experts[0] = node0->src[0];
        if (node0->op == GGML_OP_MOE_FUSED_UP_GATE) experts[1] = node0->src[1];
    }
    uint8_t copied_stack[64];
    std::vector<uint8_t> copied_heap;
    uint8_t * copied = copied_stack;
    if (n_inputs > 64) {
        copied_heap.assign((size_t) n_inputs, 0u);
        copied = copied_heap.data();
    } else {
        std::memset(copied_stack, 0, (size_t) n_inputs);
    }
    int n_copied = 0;
    ggml_cuda_set_device(ctx.device);
    static const bool disable_async_p2p_handoff = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_ASYNC_P2P_HANDOFF");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    // First copy all host inputs that are not experts.
    // Use a 4-slot pinned host staging ring (auto-growing from 256 KiB up to 8 MiB)
    // so multi-slot decode batches never stall downstream GPUs on cudaStreamSynchronize(ctx.stream())!
    size_t stage_need_bytes = 0;
    for (int j = 0; j < n_inputs; ++j) {
        if (!ggml_backend_buffer_is_host(inputs[j]->buffer)) continue;
        if (input_copies[j] == experts[0] || input_copies[j] == experts[1]) continue;
        const bool needs_sync_copy =
            (inputs[j]->flags & GGML_TENSOR_FLAG_INPUT) ||
            (ggml_backend_buffer_get_usage(inputs[j]->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (needs_sync_copy) {
            stage_need_bytes = (stage_need_bytes + 63u) & ~(size_t) 63u;
            stage_need_bytes += ggml_nbytes(inputs[j]);
        }
    }
    auto & ctx_xs = ese_get_xfer_state(ctx);
    bool use_pinned_ring = (!disable_async_p2p_handoff &&
                            stage_need_bytes > 0 &&
                            stage_need_bytes <= ese_cuda_xfer_state::k_h2d_stage_max_bytes);
    int stage_slot = -1;
    size_t stage_off = 0;
    if (use_pinned_ring) {
        stage_slot = ctx_xs.h2d_stage_cursor & (ese_cuda_xfer_state::k_h2d_stage_slots - 1);
        if (ctx_xs.h2d_stage_busy[stage_slot]) {
            CUDA_CHECK(cudaEventSynchronize(ctx_xs.h2d_stage_ev[stage_slot]));
            ctx_xs.h2d_stage_busy[stage_slot] = false;
        }
        if (ctx_xs.h2d_stage_buf[stage_slot] == nullptr || ctx_xs.h2d_stage_cap[stage_slot] < stage_need_bytes) {
            size_t alloc_bytes = ese_cuda_xfer_state::k_h2d_stage_init_bytes;
            while (alloc_bytes < stage_need_bytes && alloc_bytes < ese_cuda_xfer_state::k_h2d_stage_max_bytes) {
                alloc_bytes <<= 1;
            }
            if (alloc_bytes > ese_cuda_xfer_state::k_h2d_stage_max_bytes) {
                alloc_bytes = ese_cuda_xfer_state::k_h2d_stage_max_bytes;
            }
            if (ctx_xs.h2d_stage_buf[stage_slot] != nullptr) {
                CUDA_CHECK(cudaFreeHost(ctx_xs.h2d_stage_buf[stage_slot]));
                ctx_xs.h2d_stage_buf[stage_slot] = nullptr;
                ctx_xs.h2d_stage_cap[stage_slot] = 0;
            }
            void * raw = nullptr;
            if (cudaHostAlloc(&raw, alloc_bytes, cudaHostAllocPortable) == cudaSuccess && raw != nullptr) {
                ctx_xs.h2d_stage_buf[stage_slot] = reinterpret_cast<uint8_t *>(raw);
                ctx_xs.h2d_stage_cap[stage_slot] = alloc_bytes;
                if (ctx_xs.h2d_stage_ev[stage_slot] == nullptr) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&ctx_xs.h2d_stage_ev[stage_slot], cudaEventDisableTiming));
                }
                ctx_xs.h2d_stage_busy[stage_slot] = false;
            } else {
                (void) cudaGetLastError();
                use_pinned_ring = false;
            }
        }
        if (use_pinned_ring) {
            ctx_xs.h2d_stage_cursor++;
        }
    }
    if (use_pinned_ring) {
        sync_after_copy = false;
    }
    for (int j = 0; j < n_inputs; ++j) {
        if (!ggml_backend_buffer_is_host(inputs[j]->buffer)) continue;
        if (input_copies[j] == experts[0] || input_copies[j] == experts[1]) continue;
        const size_t nb = ggml_nbytes(inputs[j]);
        const bool needs_sync_copy =
            (inputs[j]->flags & GGML_TENSOR_FLAG_INPUT) ||
            (ggml_backend_buffer_get_usage(inputs[j]->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (use_pinned_ring && needs_sync_copy && nb > 0) {
            stage_off = (stage_off + 63u) & ~(size_t) 63u;
            uint8_t * dst_p = ctx_xs.h2d_stage_buf[stage_slot] + stage_off;
            std::memcpy(dst_p, inputs[j]->data, nb);
            CUDA_CHECK(cudaMemcpyAsync(input_copies[j]->data, dst_p, nb, cudaMemcpyHostToDevice, ctx.stream()));
            stage_off += nb;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(input_copies[j]->data, inputs[j]->data, nb, cudaMemcpyHostToDevice, ctx.stream()));
            if (needs_sync_copy) {
                sync_after_copy = true;
            }
        }
        copied[j] = 1u;
        ++n_copied;
    }
    if (use_pinned_ring && stage_off > 0) {
        CUDA_CHECK(cudaEventRecord(ctx_xs.h2d_stage_ev[stage_slot], ctx.stream()));
        ctx_xs.h2d_stage_busy[stage_slot] = true;
    }
    // Synchronize host-to-device input copies BEFORE queuing cross-GPU
    // cudaStreamWaitEvent dependencies so synchronizing this device's H2D
    // transfers does not block the CPU on an upstream GPU's full split graph.
    if (sync_after_copy && !disable_async_p2p_handoff) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        sync_after_copy = false;
    }
    // Then copy all device inputs that are on the same device
    for (int j = 0; j < n_inputs; ++j) {
        if (!ggml_backend_buffer_is_cuda(inputs[j]->buffer)) continue;
        auto src_ctx = (ggml_backend_cuda_buffer_context *)inputs[j]->buffer->context;
        if (src_ctx->device != ctx.device) continue;
        if (input_copies[j]->data == inputs[j]->data) printf("Oops: scheduler wants to copy %s over itself\n", inputs[j]->name);
        else {
            printf("Oops: copying %s on same device %d?\n", inputs[j]->name, ctx.device);
            CUDA_CHECK(cudaMemcpyAsync(input_copies[j]->data, inputs[j]->data, ggml_nbytes(inputs[j]), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        copied[j] = 1u;
        ++n_copied;
    }
    static const bool enable_bf16_wire = []() {
        const char * e = std::getenv("ESE_CUDA_BF16_WIRE");
        return e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    }();
    uint64_t event_recorded_mask = 0u;
    auto & info = ggml_cuda_info();
    // Pre-pass: compress large (>= 256 KiB) non-P2P cross-GPU F32 tensors to BF16 on src_device
    // BEFORE recording src_ctx->copy_event, halving PCIe x1/x4 handoff latency with full FP32 range!
    struct wire_job {
        int    j;
        int    src_dev;
        size_t src_off;
        size_t dst_off;
        int64_t ne;
    };
    wire_job wire_jobs[16];
    int n_wire_jobs = 0;
    if (enable_bf16_wire) {
        auto it_m = info.all_ctx.find(ctx.model);
        if (it_m != info.all_ctx.end()) {
            size_t total_src_wire[GGML_CUDA_MAX_DEVICES] = {};
            size_t total_dst_wire = 0;
            for (int j = 0; j < n_inputs && n_wire_jobs < 16; ++j) {
                if (copied[j] || ggml_backend_buffer_is_host(inputs[j]->buffer)) continue;
                if (inputs[j]->type != GGML_TYPE_F32 || input_copies[j]->type != GGML_TYPE_F32) continue;
                if (!ggml_is_contiguous(inputs[j]) || !ggml_is_contiguous(input_copies[j])) continue;
                const size_t nb = ggml_nbytes(inputs[j]);
                if (nb < 262144u) continue;
                const int src_device = ((ggml_backend_cuda_buffer_context *)inputs[j]->buffer->context)->device;
                if (src_device == ctx.device || ese_cuda_devices_can_peer_cached(ctx.device, src_device)) continue;
                const int64_t ne = ggml_nelements(inputs[j]);
                const size_t bf16_nb = (size_t) ne * sizeof(uint16_t);
                const size_t s_off = (total_src_wire[src_device] + 255u) & ~(size_t) 255u;
                const size_t d_off = (total_dst_wire + 255u) & ~(size_t) 255u;
                wire_jobs[n_wire_jobs++] = { j, src_device, s_off, d_off, ne };
                total_src_wire[src_device] = s_off + bf16_nb;
                total_dst_wire             = d_off + bf16_nb;
            }
            if (n_wire_jobs > 0) {
                bool alloc_ok = ese_cuda_ensure_wire_bf16_buf(ctx, total_dst_wire);
                for (int d = 0; d < GGML_CUDA_MAX_DEVICES && alloc_ok; ++d) {
                    if (total_src_wire[d] > 0) {
                        alloc_ok = ese_cuda_ensure_wire_bf16_buf(*it_m->second[d], total_src_wire[d]);
                    }
                }
                if (alloc_ok) {
                    for (int w = 0; w < n_wire_jobs; ++w) {
                        const auto & wj = wire_jobs[w];
                        auto * src_ctx = it_m->second[wj.src_dev];
                        auto & src_xs  = ese_get_xfer_state(*src_ctx);
                        ggml_cuda_set_device(src_ctx->device);
                        const int blocks = (int) ((wj.ne + 255) / 256);
                        k_wire_f32_to_bf16<<<blocks, 256, 0, src_ctx->stream()>>>(
                                reinterpret_cast<const float *>(inputs[wj.j]->data),
                                reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(src_xs.wire_bf16_buf) + wj.src_off),
                                wj.ne);
                    }
                    ggml_cuda_set_device(ctx.device);
                } else {
                    n_wire_jobs = 0;
                }
            }
        }
    }
    for (int j = 0; j < n_inputs; ++j) {
        if (copied[j]) continue;
        if (ggml_backend_buffer_is_host(inputs[j]->buffer)) continue; // experts have not been copied yet
        auto src_device = ((ggml_backend_cuda_buffer_context *)inputs[j]->buffer->context)->device;
        if (auto it = info.all_ctx.find(ctx.model); it != info.all_ctx.end()) {
            auto src_ctx = it->second[src_device];
            const uint64_t dev_bit = 1ULL << (unsigned) src_device;
            if ((event_recorded_mask & dev_bit) == 0u) {
                ggml_cuda_set_device(src_ctx->device);
                if (!src_ctx->copy_event) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&src_ctx->copy_event, cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventRecord(src_ctx->copy_event, src_ctx->stream()));
                ggml_cuda_set_device(ctx.device);
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), src_ctx->copy_event));
                event_recorded_mask |= dev_bit;
            }
            int wire_idx = -1;
            for (int w = 0; w < n_wire_jobs; ++w) {
                if (wire_jobs[w].j == j) { wire_idx = w; break; }
            }
            if (wire_idx >= 0) {
                const auto & wj = wire_jobs[wire_idx];
                auto & src_xs = ese_get_xfer_state(*src_ctx);
                uint8_t * dst_bf16 = reinterpret_cast<uint8_t *>(ctx_xs.wire_bf16_buf) + wj.dst_off;
                const uint8_t * src_bf16 = reinterpret_cast<const uint8_t *>(src_xs.wire_bf16_buf) + wj.src_off;
                CUDA_CHECK(cudaMemcpyPeerAsync(dst_bf16, ctx.device, src_bf16, src_device,
                            (size_t) wj.ne * sizeof(uint16_t), ctx.stream()));
                const int blocks = (int) ((wj.ne + 255) / 256);
                k_wire_bf16_to_f32<<<blocks, 256, 0, ctx.stream()>>>(
                        reinterpret_cast<const uint16_t *>(dst_bf16),
                        reinterpret_cast<float *>(input_copies[j]->data),
                        wj.ne);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(input_copies[j]->data, inputs[j]->data, ggml_nbytes(inputs[j]),
                            cudaMemcpyDeviceToDevice, ctx.stream()));
            }
            copied[j] = 1u;
            ++n_copied;
        } else {
            GGML_ABORT("Fatal error");
        }
    }
    if (event_recorded_mask != 0u && n_copied == n_inputs && !disable_async_p2p_handoff) {
        // Order any future work on each upstream device AFTER this device's
        // P2P copy finishes reading the source activation buffers, without
        // blocking the host thread so downstream CUDA graphs launch ahead of time.
        ggml_cuda_set_device(ctx.device);
        if (!ctx.copy_event) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(ctx.copy_event, ctx.stream()));
        auto & model_ctxs = info.all_ctx.at(ctx.model);
        for (int src_device = 0; src_device < GGML_CUDA_MAX_DEVICES; ++src_device) {
            if ((event_recorded_mask & (1ULL << (unsigned) src_device)) == 0u) continue;
            auto src_ctx = model_ctxs[src_device];
            ggml_cuda_set_device(src_ctx->device);
            CUDA_CHECK(cudaStreamWaitEvent(src_ctx->stream(), ctx.copy_event));
        }
        ggml_cuda_set_device(ctx.device);
        return true;
    }
    if (sync_after_copy || event_recorded_mask != 0u) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
    if (n_copied == n_inputs) return true;

    // At this point the only inputs left to copy are experts on the host that we deferred further up
    // If node0 is not GGML_OP_MUL_MAT_ID or GGML_OP_MOE_FUSED_UP_GATE something went wrong with our logic
    if (node0->op != GGML_OP_MUL_MAT_ID && node0->op != GGML_OP_MOE_FUSED_UP_GATE) {
        GGML_ABORT("Fatal error");
    }

    auto ids    = node0->op == GGML_OP_MOE_FUSED_UP_GATE ? node0->src[3] : node0->src[2];
    auto dst0_1 = node0->src[0];
    auto dst0_2 = node0->op == GGML_OP_MOE_FUSED_UP_GATE ? node0->src[1] : nullptr;
    auto src1   = node0->op == GGML_OP_MOE_FUSED_UP_GATE ? node0->src[2] : node0->src[1];
    auto src0   = dst0_1;
    auto dst    = node0;
    GGML_TENSOR_BINARY_OP_LOCALS
    const int64_t n_ids = ids->ne[0];
    const int64_t n_as = ne02;

    const ggml_tensor *src0_1 = nullptr, *src0_2 = nullptr;
    for (int j = 0; j < n_inputs; ++j) {
        if (input_copies[j] == dst0_1) src0_1 = inputs[j];
        if (input_copies[j] == dst0_2) src0_2 = inputs[j];
    }

    if (node0->ne[2] == 1) {
        //size_t offload_size = dst0_1->nb[2]*n_ids;
        //if (dst0_2) offload_size += dst0_2->nb[2]*n_ids;
        //printf("TG case with %d active experts -> need to offload %.3f MiB\n", (int)ids->ne[0], offload_size/(1024.*1024.));
        //CUDA_CHECK(cudaMemsetAsync(dst0_1->data, 0, ggml_nbytes(dst0_1), ctx.stream()));
        //if (dst0_2) {
        //    CUDA_CHECK(cudaMemsetAsync(dst0_2->data, 0, ggml_nbytes(dst0_1), ctx.stream()));
        //}
        if (src0_1 && src0_2) {
            copy_up_and_gate_experts(src0_1, src0_2, (const int32_t *)ids->data,
                    (char *)dst0_1->data, (char *)dst0_2->data, ctx.stream(), n_ids);
        } else {
            copy_up_or_gate_experts(src0_1, (const int32_t *)ids->data, (char *)dst0_1->data, ctx.stream(), n_ids);
        }
        return true;
    }

    const int64_t ne_get_rows = ne12 * n_ids;
    ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool(), ne_get_rows + ne_get_rows + n_as + 1);
    auto ids_src1 = ids_device.get();
    auto ids_dst  = ids_src1 + ne_get_rows;
    auto expert_bounds = ids_dst + ne_get_rows;

    compute_row_ids((const int32_t *)ids->data, ids_src1, ids_dst, expert_bounds,
                    ne02, ne12, n_ids, ne11, nb11, nb12, ids->nb[1], false, ctx.stream());
    GGML_ASSERT(src0_1 != nullptr && (dst0_2 == nullptr || src0_2 != nullptr));
    GGML_ASSERT(((ggml_backend_cuda_buffer_context *)dst0_1->buffer->context)->device == ctx.device);
    if (dst0_2) {
        GGML_ASSERT(((ggml_backend_cuda_buffer_context *)dst0_2->buffer->context)->device == ctx.device);
    }
    if (src0_1 && src0_2) {
        copy_up_and_gate_experts(src0_1, src0_2, expert_bounds, (char *)dst0_1->data, (char *)dst0_2->data, ctx.stream());
    } else {
        copy_up_or_gate_experts(src0_1, expert_bounds, (char *)dst0_1->data, ctx.stream());
    }
    return true;
}

GGML_CALL bool ggml_backend_cuda_copy_all_inputs_to_cpu(ggml_backend_sched_t sched, ggml_backend_t backend, int n_inputs,
        ggml_tensor ** inputs, ggml_tensor ** input_copies, [[maybe_unused]] const ggml_tensor * node0, bool has_lru_cache) {
    if (n_inputs < 1) return true;
    if (has_lru_cache) return false;
    if (!backend || !ggml_backend_is_cpu(backend)) return false;
    for (int j = 0; j < n_inputs; ++j) {
        if (!input_copies[j] || !input_copies[j]->buffer || !ggml_backend_buffer_is_host(input_copies[j]->buffer)) return false;
        if (!inputs[j] || !inputs[j]->buffer || !ggml_backend_buffer_is_cuda(inputs[j]->buffer)) return false;
    }
    std::unordered_set<ggml_backend_cuda_context *> ctx_to_sync;
    //printf("%s: copying %d inputs for node %s\n", __func__, n_inputs, node0->name);
    for (int j = 0; j < n_inputs; ++j) {
        auto this_backend = ggml_backend_sched_get_backend_from_buffer(sched, inputs[j]->buffer);
        GGML_ASSERT(this_backend);
        auto ctx = (ggml_backend_cuda_context *)this_backend->context;
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaMemcpyAsync(input_copies[j]->data, inputs[j]->data, ggml_nbytes(inputs[j]),
                    cudaMemcpyDeviceToHost, ctx->stream()));
        ctx_to_sync.insert(ctx);
    }
    for (auto ctx : ctx_to_sync) {
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    }
    return true;
}

#if 0
GGML_CALL static bool ggml_backend_cuda_copy_experts(ggml_backend_t backend, const ggml_tensor * ids,
        const ggml_tensor * src0_1, const ggml_tensor * src0_2, ggml_tensor * dst1, ggml_tensor * dst2) {
    if (!backend || ggml_backend_is_cuda(backend)) return false;
    if (!ids || !src0_1 || !ids->buffer || !src0_1->buffer || !dst1 || !dst1->buffer) return false;
    if (!ggml_backend_buffer_is_cuda(ids->buffer)  ||
        !ggml_backend_buffer_is_cuda(dst1->buffer) ||
        !ggml_backend_buffer_is_host(src0_1->buffer)) return false;
    if (src0_2) {
        if (!src0_2->buffer || !dst2 || !dst2->buffer) return false;
        if (!ggml_backend_buffer_is_cuda(dst2->buffer) ||
            !ggml_backend_buffer_is_host(src0_2->buffer)) return false;
    }
    auto ctx_ids  = (ggml_backend_cuda_buffer_context *)ids->buffer->context;
    auto ctx_dst1 = (ggml_backend_cuda_buffer_context *)dst1->buffer->context;
    if (ctx_ids->device != ctx_dst1->device) return false;
    ggml_backend_cuda_buffer_context * ctx_dst2 = nullptr;
    if (dst2) {
        ctx_dst2 = (ggml_backend_cuda_buffer_context *)dst2->buffer->context;
        if (ctx_ids->device != ctx_dst2->device) return false;
    }
    auto & ctx = *(ggml_backend_cuda_context *)backend->context;
    if (ctx.device != ctx_ids->device) return false;

    const int64_t n_as = src0_1->ne[2];
    const int64_t ne_get_rows = ids->ne[0] * ids->ne[1];
    ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool(), ne_get_rows + ne_get_rows + n_as + 1);
    auto ids_src1 = ids_device.get();
    auto ids_dst  = ids_src1 + ne_get_rows;
    auto expert_bounds = ids_dst + ne_get_rows;

    ggml_cuda_set_device(ctx.device);

    //compute_row_ids((const int32_t *)ids->data, ids_src1, ids_dst, expert_bounds,
    //            src0_1->ne[2], ids->ne[1], ids->ne[0], ne11, nb11, nb12, ids->nb[1], ctx.stream());


    if (src0_1 && src0_2) {
    }
    return true;
}
#endif

static ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .get_name        = */ ggml_backend_cuda_buffer_get_name,
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

GGML_CALL static const char * ggml_backend_cuda_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_name;
}

static thread_local bool g_cuda_alloc_from_mempool = false;

static bool ggml_cuda_device_supports_mempool(int device) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) == cudaSuccess) {
        return supported != 0;
    }
    (void) cudaGetLastError();
#else
    GGML_UNUSED(device);
#endif
    return false;
}

GGML_CALL static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    size = std::max(size, (size_t)1); // cudaMalloc returns null for size 0

    void * dev_ptr = nullptr;
    bool used_mempool = false;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (g_cuda_alloc_from_mempool && ggml_cuda_device_supports_mempool(buft_ctx->device)) {
        cudaError_t perr = cudaMallocAsync(&dev_ptr, size, 0);
        if (perr == cudaSuccess && dev_ptr != nullptr) {
            used_mempool = true;
        } else {
            (void) cudaGetLastError();
            dev_ptr = nullptr;
        }
    }
#endif
    if (!used_mempool) {
        cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
        if (err != cudaSuccess) {
            // clear the error
            cudaGetLastError();
            GGML_CUDA_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
            return nullptr;
        }
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr, used_mempool);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

GGML_CALL static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

GGML_CALL static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
    if (ggml_cuda_tmu_kv_type_supported(tensor->type)) {
        return size;
    }
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_ctx_tensors_pooled(struct ggml_context * ctx, int device) {
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    if (!buft) {
        return nullptr;
    }
    const bool prev = g_cuda_alloc_from_mempool;
    g_cuda_alloc_from_mempool = true;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    g_cuda_alloc_from_mempool = prev;
    return buf;
}

GGML_CALL void ggml_backend_cuda_mempool_set_hold(int device, bool hold) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (device < 0 || device >= ggml_backend_cuda_get_device_count() || !ggml_cuda_device_supports_mempool(device)) {
        return;
    }
    ggml_cuda_set_device(device);
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess || pool == nullptr) {
        (void) cudaGetLastError();
        return;
    }
    if (hold) {
        uint64_t thr = UINT64_MAX;
        (void) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);
    } else {
        CUDA_CHECK(cudaStreamSynchronize(0));
        uint64_t thr = 0;
        (void) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);
        (void) cudaMemPoolTrimTo(pool, 0);
    }
#else
    GGML_UNUSED(device);
    GGML_UNUSED(hold);
#endif
}

struct ggml_cuda_vmm_slab {
    int         device         = -1;
    size_t      granularity    = 0;
    size_t      reserved_bytes = 0;
    size_t      mapped_bytes   = 0;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    CUdeviceptr base_va        = 0;
#endif
};

GGML_CALL struct ggml_cuda_vmm_slab * ggml_backend_cuda_vmm_slab_create(
        int device, size_t max_bytes, size_t initial_bytes, void ** out_ptr) {
    if (out_ptr) *out_ptr = nullptr;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    const auto & dev_info = ggml_cuda_info().devices[device];
    if (!dev_info.vmm || dev_info.vmm_granularity == 0) {
        return nullptr;
    }
    const size_t gran = dev_info.vmm_granularity;
    const size_t res_bytes = ((std::max<size_t>(max_bytes, 1u) + gran - 1u) / gran) * gran;
    ggml_cuda_set_device(device);

    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, res_bytes, 0, 0, 0) != CUDA_SUCCESS || va == 0) {
        return nullptr;
    }
    auto * slab = new ggml_cuda_vmm_slab();
    slab->device         = device;
    slab->granularity    = gran;
    slab->reserved_bytes = res_bytes;
    slab->mapped_bytes   = 0;
    slab->base_va        = va;

    if (initial_bytes > 0 && !ggml_backend_cuda_vmm_slab_resize(slab, initial_bytes)) {
        ggml_backend_cuda_vmm_slab_destroy(slab);
        return nullptr;
    }
    if (out_ptr) *out_ptr = reinterpret_cast<void *>(slab->base_va);
    return slab;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(max_bytes);
    GGML_UNUSED(initial_bytes);
    return nullptr;
#endif
}

GGML_CALL bool ggml_backend_cuda_vmm_slab_resize(
        struct ggml_cuda_vmm_slab * slab, size_t new_bytes) {
    if (!slab) return false;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    const size_t gran = slab->granularity;
    size_t target = ((new_bytes + gran - 1u) / gran) * gran;
    if (target > slab->reserved_bytes) {
        return false;
    }
    if (target == slab->mapped_bytes) {
        return true;
    }
    ggml_cuda_set_device(slab->device);
    if (target > slab->mapped_bytes) {
        CUmemAllocationProp prop = {};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = slab->device;

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id   = slab->device;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        size_t cur = slab->mapped_bytes;
        while (cur < target) {
            CUmemGenericAllocationHandle handle = 0;
            if (cuMemCreate(&handle, gran, &prop, 0) != CUDA_SUCCESS) {
                while (cur > slab->mapped_bytes) {
                    cur -= gran;
                    (void) cuMemUnmap(slab->base_va + cur, gran);
                }
                return false;
            }
            if (cuMemMap(slab->base_va + cur, gran, 0, handle, 0) != CUDA_SUCCESS) {
                (void) cuMemRelease(handle);
                while (cur > slab->mapped_bytes) {
                    cur -= gran;
                    (void) cuMemUnmap(slab->base_va + cur, gran);
                }
                return false;
            }
            (void) cuMemRelease(handle);
            if (cuMemSetAccess(slab->base_va + cur, gran, &access, 1) != CUDA_SUCCESS) {
                (void) cuMemUnmap(slab->base_va + cur, gran);
                while (cur > slab->mapped_bytes) {
                    cur -= gran;
                    (void) cuMemUnmap(slab->base_va + cur, gran);
                }
                return false;
            }
            cur += gran;
        }
        slab->mapped_bytes = target;
        return true;
    } else {
        size_t cur = slab->mapped_bytes;
        while (cur > target) {
            cur -= gran;
            CU_CHECK(cuMemUnmap(slab->base_va + cur, gran));
        }
        slab->mapped_bytes = target;
        return true;
    }
#else
    GGML_UNUSED(new_bytes);
    return false;
#endif
}

GGML_CALL size_t ggml_backend_cuda_vmm_slab_mapped_bytes(
        const struct ggml_cuda_vmm_slab * slab) {
    return slab ? slab->mapped_bytes : 0u;
}

GGML_CALL bool ggml_backend_cuda_vmm_slab_zero_range(
        struct ggml_cuda_vmm_slab * slab, size_t offset, size_t nbytes) {
    if (!slab || nbytes == 0) return true;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    if (offset >= slab->mapped_bytes) return true;
    const size_t clamped = std::min(nbytes, slab->mapped_bytes - offset);
    ggml_cuda_set_device(slab->device);
    const cudaError_t err = cudaMemset(reinterpret_cast<uint8_t *>(slab->base_va) + offset, 0, clamped);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    GGML_UNUSED(offset);
    return false;
#endif
}

GGML_CALL void ggml_backend_cuda_vmm_slab_destroy(
        struct ggml_cuda_vmm_slab * slab) {
    if (!slab) return;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    if (slab->base_va != 0) {
        ggml_cuda_set_device(slab->device);
        while (slab->mapped_bytes > 0) {
            slab->mapped_bytes -= slab->granularity;
            CU_CHECK(cuMemUnmap(slab->base_va + slab->mapped_bytes, slab->granularity));
        }
        CU_CHECK(cuMemAddressFree(slab->base_va, slab->reserved_bytes));
        slab->base_va = 0;
    }
#endif
    delete slab;
}

GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_wrap_vmm_slab_buffer(
        int device, struct ggml_cuda_vmm_slab * slab, struct ggml_tensor * tensor, size_t max_bytes) {
    if (!slab || !tensor) return nullptr;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    if (!buft) return nullptr;
    void * base_ptr = reinterpret_cast<void *>(slab->base_va);
    auto * ctx = new ggml_backend_cuda_buffer_context(device, base_ptr, false, slab);
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, max_bytes);
    if (!buf) {
        ctx->vmm_slab = nullptr;
        delete ctx;
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    tensor->buffer = buf;
    tensor->data   = base_ptr;
    return buf;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(max_bytes);
    return nullptr;
#endif
}

GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_tmu_ctx_tensors(
        struct ggml_context * ctx,
        int device,
        struct ggml_cuda_tmu_alloc_stats * out_stats) {
    return ggml_backend_cuda_alloc_tmu_ctx_tensors_elastic(ctx, device, 0, 0, out_stats);
}

GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_tmu_ctx_tensors_elastic(
        struct ggml_context * ctx,
        int device,
        uint32_t init_rows,
        uint32_t max_rows,
        struct ggml_cuda_tmu_alloc_stats * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    if (!ctx || !buft) return nullptr;

    const bool elastic = (init_rows > 0 && max_rows > init_rows);
    auto max_tensor_bytes = [&](const ggml_tensor * t) -> size_t {
        const size_t init_b = ggml_nbytes(t);
        if (!elastic) return init_b;
        const size_t per_row = init_b / init_rows;
        if (per_row == 0 || (init_b % init_rows) != 0) {
            return static_cast<size_t>((static_cast<uint64_t>(init_b) * max_rows + init_rows - 1u) / init_rows);
        }
        return per_row * static_cast<size_t>(max_rows);
    };

    size_t total_vbytes = 0;
    int n_tensors = 0;
    constexpr size_t kAlign = 128u;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) continue;
        GGML_ASSERT(ggml_cuda_tmu_kv_type_supported(t->type));
        total_vbytes = (total_vbytes + kAlign - 1u) & ~(kAlign - 1u);
        total_vbytes += max_tensor_bytes(t);
        ++n_tensors;
    }
    if (n_tensors == 0) return nullptr;

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
    const auto & dev_info = ggml_cuda_info().devices[device];
    if (dev_info.vmm && dev_info.vmm_granularity > 0) {
        const size_t gran = dev_info.vmm_granularity;
        const size_t res_bytes = ((std::max<size_t>(total_vbytes, 1u) + gran - 1u) / gran) * gran;
        ggml_cuda_set_device(device);
        CUdeviceptr va = 0;
        if (cuMemAddressReserve(&va, res_bytes, 0, 0, 0) == CUDA_SUCCESS && va != 0) {
            void * base_ptr = reinterpret_cast<void *>(va);
            auto * bctx = new ggml_backend_cuda_buffer_context(device, base_ptr, false, nullptr, res_bytes);
            ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, bctx, total_vbytes);
            if (!buf) {
                delete bctx;
                return nullptr;
            }

            size_t off = 0;
            size_t sum_arr = 0, sum_sc = 0;
            bool ok = true;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->view_src != nullptr) continue;
                off = (off + kAlign - 1u) & ~(kAlign - 1u);
                const size_t init_b = ggml_nbytes(t);
                const size_t max_b  = max_tensor_bytes(t);
                t->buffer = buf;
                t->data   = static_cast<char *>(base_ptr) + off;
                size_t ab = 0, sb = 0;
                if (!ggml_cuda_tmu_kv_register_virtual_elastic(device, t->type, t->data, init_b, max_b, &ab, &sb)) {
                    ok = false;
                    break;
                }
                sum_arr += ab;
                sum_sc  += sb;
                off     += max_b;
            }
            if (!ok) {
                ggml_backend_buffer_free(buf);
                return nullptr;
            }
            if (out_stats) {
                out_stats->virtual_bytes    = total_vbytes;
                out_stats->array_vram_bytes = sum_arr;
                out_stats->scale_vram_bytes = sum_sc;
                out_stats->linear_dup_bytes = 0;
                out_stats->n_tensors        = n_tensors;
                out_stats->single_copy_vmm  = true;
            }
            return buf;
        }
    }
#endif

    // Graceful fallback when VMM address reservation is unavailable: standard linear buffer + shadow cudaArray
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) return nullptr;
    ggml_backend_buffer_clear(buf, 0);
    if (out_stats) {
        out_stats->virtual_bytes    = total_vbytes;
        out_stats->linear_dup_bytes = ggml_backend_buffer_get_size(buf);
        out_stats->n_tensors        = n_tensors;
        out_stats->single_copy_vmm  = false;
    }
    return buf;
}

// cuda split buffer

struct ggml_backend_cuda_split_buffer_type_context {
    //std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
};

struct ggml_backend_cuda_split_buffer_context {
    ~ggml_backend_cuda_split_buffer_context() {
        //for (ggml_tensor_extra_gpu * extra : tensor_extras) {
        //    for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
        //        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
        //            if (extra->events[id][is] != nullptr) {
        //                CUDA_CHECK(cudaEventDestroy(extra->events[id][is]));
        //            }
        //        }
        //        if (extra->data_device[id] != nullptr) {
        //            CUDA_CHECK(cudaFree(extra->data_device[id]));
        //        }
        //    }
        //    delete extra;
        //}
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
};

GGML_CALL static const char * ggml_backend_cuda_split_buffer_get_name(ggml_backend_buffer_t buffer) {
    return GGML_CUDA_NAME "_Split";

    GGML_UNUSED(buffer);
}

static bool ggml_backend_buffer_is_cuda_split(ggml_backend_buffer_t buffer) {
    return buffer->iface.get_name == ggml_backend_cuda_split_buffer_get_name;
    GGML_UNUSED(ggml_backend_buffer_is_cuda_split); // only used in debug builds currently, avoid unused function warning in release builds
}

GGML_CALL static void ggml_backend_cuda_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    delete ctx;
}

GGML_CALL static void * ggml_backend_cuda_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

GGML_CALL static void ggml_backend_cuda_split_buffer_init_tensor([[maybe_unused]] ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (!tensor->extra) return;
    //printf("%s(%s, %p)\n", __func__, tensor->name, tensor->extra);
    auto extra = (ggml_split_tensor_t *)tensor->extra;
    GGML_ASSERT(extra->n_device <= ggml_backend_cuda_get_device_count());
    for (int i = 0; i < extra->n_device; ++i) {
        if (!extra->splits[i]) continue;
        auto split = extra->splits[i];
        auto ne0 = split->ne[0];
        auto size = ggml_nbytes(split);
        auto padded_size = size;
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            int nblock = (ne0 + MATRIX_ROW_PADDING - 1)/MATRIX_ROW_PADDING;
            auto padded_row_size = ggml_row_size(split->type, nblock*MATRIX_ROW_PADDING);
            auto row_size = ggml_row_size(split->type, ne0);
            padded_size += padded_row_size - row_size;
        }
        ggml_cuda_set_device(i);
        char * buf;
        CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, padded_size, i));
        if (padded_size > size) {
            CUDA_CHECK(cudaMemset(buf + size, 0, padded_size - size));
        }
        //printf("    allocated %zu bytes for tensor %s of type %s, dim = %ld x %ld x %ld. padding: %zu\n", padded_size, split->name, ggml_type_name(split->type),
        //        split->ne[0], split->ne[1], split->ne[2], padded_size - size);
        //printf("DEBUG init_tensor: dev=%d split_ne0=%ld type=%s ggml_nbytes=%zu padded=%zu data_ptr=%p\n",
        //       i, (long)ne0, ggml_type_name(split->type), size, padded_size, (void*)buf);
        //fflush(stdout);
        split->data = buf;
        auto ctx = new ggml_backend_cuda_buffer_context(i, buf);
        auto buft = ggml_backend_cuda_buffer_type(i);
        split->buffer = ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, padded_size);
        ggml_backend_buffer_set_usage(split->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    return;

}

GGML_CALL static void ggml_backend_cuda_split_buffer_set_tensor([[maybe_unused]] ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (!tensor->extra && tensor->view_src && tensor->view_src->extra) {
        // OK, this is an ugly hack, but I don't really see a way to trick the machine into correctly
        // loading non-contiguous merged split tensors.
        auto view_src = tensor->view_src;
        auto extra = (ggml_split_tensor_t *)view_src->extra;
        void * extra_ptr;
        memcpy(&extra_ptr, view_src->op_params, sizeof(extra_ptr));
        if (extra_ptr) {
            std::string merged_name = view_src->name;
            if (auto pos = merged_name.find("ffn_gate_up_exps.weight"); pos != std::string::npos) {
                std::string name = tensor->name;
                auto pos_u = name.find("ffn_up_exps.weight");
                auto pos_g = name.find("ffn_gate_exps.weight");
                if (pos_u != std::string::npos || pos_g != std::string::npos) {
                    GGML_ASSERT(extra->split_dim == 1);
                    auto & ranges = *(const std::vector<std::vector<std::pair<int,int>>> *)extra_ptr;
                    int ne = 0;
                    for (int is = 0; is < int(ranges.size()); ++is) {
                        auto & r = ranges[is];
                        GGML_ASSERT((extra->splits[is] && !r.empty()) || (!extra->splits[is] && r.empty()));
                        if (r.empty()) continue;
                        GGML_ASSERT(r.size() == 2);
                        auto split = extra->splits[is];
                        ggml_cuda_set_device(is);
                        int ir = pos_g != std::string::npos ? 0 : 1;
                        auto p = r[ir];
                        size_t offset = 0;
                        if (ir == 1) {
                            p.first -= tensor->ne[1];
                            GGML_ASSERT(p.first >= 0);
                            offset = split->ne[1]/2 * split->nb[1];
                        }
                        for (int i02 = 0; i02 < split->ne[2]; ++i02) {
                            auto dst = (char *)split->data + i02*split->nb[2] + offset;
                            auto src = (const char *)data + i02*tensor->nb[2] + ne*tensor->nb[1];
                            CUDA_CHECK(cudaMemcpyAsync(dst, src, p.second*tensor->nb[1], cudaMemcpyHostToDevice, cudaStreamPerThread));
                        }
                        ne += p.second;
                        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                    }
                }
                return;
            }
            if (auto pos = merged_name.find("ffn_gate_up_exps.bias"); pos != std::string::npos) {
                std::string name = tensor->name;
                auto pos_u = name.find("ffn_up_exps.bias");
                auto pos_g = name.find("ffn_gate_exps.bias");
                if (pos_u != std::string::npos || pos_g != std::string::npos) {
                    GGML_ASSERT(extra->split_dim == 0);
                    auto & ranges = *(const std::vector<std::vector<std::pair<int,int>>> *)extra_ptr;
                    int ne = 0;
                    for (int is = 0; is < int(ranges.size()); ++is) {
                        auto & r = ranges[is];
                        GGML_ASSERT((extra->splits[is] && !r.empty()) || (!extra->splits[is] && r.empty()));
                        if (r.empty()) continue;
                        GGML_ASSERT(r.size() == 2);
                        auto split = extra->splits[is];
                        ggml_cuda_set_device(is);
                        int ir = pos_g != std::string::npos ? 0 : 1;
                        auto p = r[ir];
                        size_t offset = 0;
                        if (ir == 1) {
                            p.first -= tensor->ne[0];
                            GGML_ASSERT(p.first >= 0);
                            offset = split->ne[0]/2 * split->nb[0];
                        }
                        for (int i01 = 0; i01 < split->ne[1]; ++i01) {
                            auto dst = (char *)split->data + i01*split->nb[1] + offset;
                            auto src = (const char *)data + i01*tensor->nb[1] + ne*tensor->nb[0];
                            CUDA_CHECK(cudaMemcpyAsync(dst, src, p.second*tensor->nb[0], cudaMemcpyHostToDevice, cudaStreamPerThread));
                        }
                        ne += p.second;
                        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                    }
                }
                return;
            }
        }
    }
    if (!tensor->extra) return;
    static std::map<ggml_type, int> k_map = {
        { GGML_TYPE_Q4_0_R8   , 8},
        { GGML_TYPE_Q5_0_R4   , 4},
        { GGML_TYPE_Q8_0_R8   , 8},
        { GGML_TYPE_Q2_K_R4   , 4},
        { GGML_TYPE_Q3_K_R4   , 4},
        { GGML_TYPE_Q4_K_R4   , 4},
        { GGML_TYPE_Q5_K_R4   , 4},
        { GGML_TYPE_Q6_K_R4   , 4},
        { GGML_TYPE_IQ2_XXS_R4, 4},
        { GGML_TYPE_IQ2_XS_R4 , 4},
        { GGML_TYPE_IQ3_XXS_R4, 4},
        { GGML_TYPE_IQ1_S_R4  , 4},
        { GGML_TYPE_IQ4_NL_R4 , 4},
        { GGML_TYPE_IQ3_S_R4  , 4},
        { GGML_TYPE_IQ2_S_R4  , 4},
        { GGML_TYPE_IQ4_XS_R8 , 8},
        { GGML_TYPE_IQ1_M_R4  , 4},
        { GGML_TYPE_BF16_R16  , 16},
        { GGML_TYPE_IQ3_KS_R16 , 16},
        { GGML_TYPE_Q6_0_R4   , 4},
        { GGML_TYPE_IQ2_BN_R4 , 4},
        { GGML_TYPE_IQ2_K_R4  , 4},
        { GGML_TYPE_IQ3_K_R4  , 4},
        { GGML_TYPE_IQ4_K_R4  , 4},
        { GGML_TYPE_IQ5_K_R4  , 4},
        { GGML_TYPE_IQ4_KS_R4 , 4},
        { GGML_TYPE_IQ5_KS_R4 , 4},
        { GGML_TYPE_Q8_K_R16  , 4},
        { GGML_TYPE_Q8_KV_R8  , 4},
        { GGML_TYPE_Q8_K_R8   , 8},
        { GGML_TYPE_IQ4_KS_R16, 16},
        { GGML_TYPE_IQ5_KS_R16, 16},
    };

    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    auto extra = (ggml_split_tensor_t *)tensor->extra;
    GGML_ASSERT(extra->n_device <= ggml_backend_cuda_get_device_count());

    if (extra->split_dim < 0) {
        GGML_ASSERT(ggml_is_contiguous(tensor));
        auto nbytes = ggml_nbytes(tensor);
        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            GGML_ASSERT(ggml_are_same_shape(tensor, split));
            GGML_ASSERT(ggml_nbytes(split) == nbytes);
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaMemcpyAsync(split->data, data, nbytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
        }
    }
    else if (extra->split_dim == 0) {
        int n_interleave = 1;
        if (auto it = k_map.find(tensor->type); it != k_map.end()) n_interleave = it->second;
        auto tt = ggml_internal_get_type_traits(tensor->type);
        std::vector<char> host_buffer;
        GGML_ASSERT(ggml_is_contiguous(tensor));
        int nrows = ggml_nrows(tensor);
        auto bs = tt.blck_size;
        auto ts = tt.type_size;
        void * extra_ptr;
        memcpy(&extra_ptr, tensor->op_params, sizeof(extra_ptr));
        if (extra_ptr) {
            auto & ranges = *(const std::vector<std::vector<std::pair<int,int>>> *)extra_ptr;
            GGML_ASSERT(extra->n_device == int(ranges.size()));
            GGML_ASSERT(tensor->ne[2]*tensor->ne[3] == 1);
            GGML_ASSERT(n_interleave == 1);
            GGML_ASSERT(tt.row_meta_size == 0);
            for (int i = 0; i < extra->n_device; ++i) {
                auto split = extra->splits[i];
                if (!split) {
                    GGML_ASSERT(ranges[i].empty());
                    continue;
                }
                GGML_ASSERT(!ranges[i].empty());
                GGML_ASSERT((int)ggml_nrows(split) == nrows);
                auto split_row_size = ggml_row_size(split->type, split->ne[0]);
                if (host_buffer.size() < nrows*split_row_size) host_buffer.resize(nrows*split_row_size);
                auto dst = host_buffer.data();
                for (int64_t i01 = 0; i01 < split->ne[1]; i01 += n_interleave) {
                    for (auto & p : ranges[i]) {
                        GGML_ASSERT(p.first  % bs == 0);
                        GGML_ASSERT(p.second % bs == 0);
                        auto src = (const char *)data + i01*tensor->nb[1] + (p.first/bs)*ts;
                        auto size = (p.second/bs)*ts;
                        memcpy(dst, src, size);
                        dst += size;
                    }
                }
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaMemcpyAsync(split->data, host_buffer.data(), nrows*split_row_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
            }
        } else {
            int ne = 0;
            for (int i = 0; i < extra->n_device; ++i) {
                auto split = extra->splits[i];
                if (!split) continue;
                GGML_ASSERT(split->ne[1]%n_interleave == 0);
                ggml_cuda_set_device(i);
                GGML_ASSERT(split->type == tensor->type);
                GGML_ASSERT((int)ggml_nrows(split) == nrows);
                GGML_ASSERT(ne % bs == 0);
                auto source_offset = n_interleave*(tt.row_meta_size + (ne / bs) * ts);
                auto split_row_size = ggml_row_size(split->type, split->ne[0]);
                if (host_buffer.size() < nrows*split_row_size) host_buffer.resize(nrows*split_row_size);
                for (int64_t i02 = 0; i02 < split->ne[2]; ++i02) {
                    for (int64_t i01 = 0; i01 < split->ne[1]; i01 += n_interleave) {
                        auto dst = host_buffer.data() + (i02*split->ne[1] + i01)*split_row_size;
                        auto src = (const char *)data + i02*tensor->nb[2] + i01*tensor->nb[1];
                        if (tt.row_meta_size > 0) {
                            memcpy(dst, src, tt.row_meta_size*n_interleave);
                        }
                        memcpy(dst + tt.row_meta_size*n_interleave, src + source_offset, n_interleave*(split_row_size - tt.row_meta_size));
                    }
                }
                //printf("DEBUG set_tensor: dev=%d split_ne0=%ld nrows=%d split_row_size=%zu total=%zu "
                //       "split_data=%p host_data=%p host_capacity=%zu source_offset=%zu\n",
                //       i, (long)split->ne[0], nrows, split_row_size, nrows*split_row_size,
                //       (void*)split->data, (void*)host_buffer.data(), host_buffer.size(),
                //       (size_t)source_offset);
                //fflush(stdout);
                CUDA_CHECK(cudaMemcpyAsync(split->data, host_buffer.data(), nrows*split_row_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
                ne += split->ne[0];
            }
        }
    }
    else if (extra->split_dim == 1) {
        void * extra_ptr;
        memcpy(&extra_ptr, tensor->op_params, sizeof(extra_ptr));
        if (tensor->ne[2] > 1) {
            auto row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            std::vector<char> host_buffer;
            int ne1 = 0;
            for (int i = 0; i < extra->n_device; ++i) {
                auto split = extra->splits[i];
                if (!split) continue;
                ggml_cuda_set_device(i);
                auto size = ggml_nbytes(split);
                if (host_buffer.size() < size) host_buffer.resize(size);
                for (int64_t i02 = 0; i02 < split->ne[2]; ++i02) {
                    auto dst = host_buffer.data() + i02*split->ne[1]*row_size;
                    if (extra_ptr) {
                        auto & ranges = *(const std::vector<std::vector<std::pair<int,int>>> *)extra_ptr;
                        for (auto & p : ranges[i]) {
                            auto this_src = (const char *)data + i02*tensor->nb[2] + p.first*tensor->nb[1];
                            auto this_size = p.second*tensor->nb[1];
                            memcpy(dst, this_src, this_size);
                            dst += this_size;
                        }
                    } else {
                        auto src = (const char *)data + i02*tensor->nb[2] + ne1*tensor->nb[1];
                        memcpy(dst, src, split->ne[1]*row_size);
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(split->data, host_buffer.data(), size, cudaMemcpyHostToDevice, cudaStreamPerThread));
                ne1 += split->ne[1];
            }
        } else {
            int n_interleave = 1;
            if (auto it = k_map.find(tensor->type); it != k_map.end()) n_interleave = it->second;
            if (extra_ptr) {
                auto & ranges = *(const std::vector<std::vector<std::pair<int,int>>> *)extra_ptr;
                GGML_ASSERT(extra->n_device == int(ranges.size()));
                GGML_ASSERT(tensor->ne[2]*tensor->ne[3] == 1);
                GGML_ASSERT(n_interleave == 1);
                for (int i = 0; i < extra->n_device; ++i) {
                    auto split = extra->splits[i];
                    if (!split) {
                        GGML_ASSERT(ranges[i].empty());
                        continue;
                    }
                    GGML_ASSERT(!ranges[i].empty());
                    ggml_cuda_set_device(i);
                    auto dst = (char *)split->data;
                    for (auto & p : ranges[i]) {
                        GGML_ASSERT(p.first  >= 0 && p.first < tensor->ne[1]);
                        GGML_ASSERT(p.second >= 0 && p.first + p.second <= tensor->ne[1]);
                        auto src = (const char *)data + p.first*tensor->nb[1];
                        auto size = p.second*tensor->nb[1];
                        CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
                        dst += size;
                    }
                }
            } else {
                size_t cur_offset = 0;
                for (int i = 0; i < extra->n_device; ++i) {
                    auto split = extra->splits[i];
                    if (!split) continue;
                    GGML_ASSERT(split->ne[1]%n_interleave == 0);
                    ggml_cuda_set_device(i);
                    auto size = ggml_nbytes(split);
                    const char * buf_host = (const char *)data + cur_offset;
                    CUDA_CHECK(cudaMemcpyAsync(split->data, buf_host, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    cur_offset += size;
                }
            }
        }
    }
    else if (extra->split_dim == 2) {
        size_t cur_offset = 0;
        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            ggml_cuda_set_device(i);
            auto size = ggml_nbytes(split);
            const char * buf_host = (const char *)data + cur_offset;
            CUDA_CHECK(cudaMemcpyAsync(split->data, buf_host, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
            cur_offset += size;
        }
    }
    else {
        fprintf(stderr, "%s: not implemented for split dim %d\n", __func__, extra->split_dim);
        GGML_ABORT("fatal error");
    }

    for (int i = 0; i < extra->n_device; ++i) {
        if (!extra->splits[i]) continue;
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }

}

GGML_CALL static void ggml_backend_cuda_split_buffer_get_tensor([[maybe_unused]] ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
        void * data, size_t offset, size_t size) {
    // split tensors must always be read in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    if (!tensor->extra) return;

    // Inverse of split_buffer_set_tensor; refuses paths with no defined inverse.
    auto extra = (ggml_split_tensor_t *)tensor->extra;
    GGML_ASSERT(extra->n_device <= ggml_backend_cuda_get_device_count());

    // Repacked types are block-de-interleaved by set_tensor; no runtime inverse.
    {
        const ggml_type t = tensor->type;
        const bool is_repacked =
            t == GGML_TYPE_Q4_0_R8  || t == GGML_TYPE_Q5_0_R4  || t == GGML_TYPE_Q8_0_R8  ||
            t == GGML_TYPE_Q2_K_R4  || t == GGML_TYPE_Q3_K_R4  || t == GGML_TYPE_Q4_K_R4  ||
            t == GGML_TYPE_Q5_K_R4  || t == GGML_TYPE_Q6_K_R4  || t == GGML_TYPE_IQ4_NL_R4 ||
            t == GGML_TYPE_IQ4_XS_R8 || t == GGML_TYPE_Q6_0_R4;
        if (is_repacked) {
            GGML_ABORT("%s: get_tensor of repacked type %s is not invertible",
                       __func__, ggml_type_name(t));
        }
    }

    // Explicit-ranges form (non-contiguous expert assignments) is not invertible.
    void * extra_ptr = nullptr;
    memcpy(&extra_ptr, tensor->op_params, sizeof(extra_ptr));
    if (extra_ptr) {
        GGML_ABORT("%s: get_tensor with explicit ranges is not implemented", __func__);
    }

    if (extra->split_dim < 0) {
        // Replicated: read from first present device.
        GGML_ASSERT(ggml_is_contiguous(tensor));
        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaMemcpyAsync(data, split->data, ggml_nbytes(tensor),
                                       cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return;
        }
        GGML_ABORT("%s: no device holds a copy of the replicated tensor", __func__);
    }
    else if (extra->split_dim == 0) {
        // Row-split (concat along ne[0]).
        GGML_ASSERT(ggml_is_contiguous(tensor));
        auto tt = ggml_internal_get_type_traits(tensor->type);
        GGML_ASSERT(tt.row_meta_size == 0);
        std::vector<char> host_buffer;
        int64_t ne0_acc = 0;
        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            GGML_ASSERT(split->ne[0] % tt.blck_size == 0);
            const size_t split_row_size = ggml_row_size(split->type, split->ne[0]);
            const size_t dev_bytes      = (size_t)ggml_nrows(split) * split_row_size;
            if (host_buffer.size() < dev_bytes) host_buffer.resize(dev_bytes);
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaMemcpyAsync(host_buffer.data(), split->data, dev_bytes,
                                       cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            const size_t source_offset = (ne0_acc / tt.blck_size) * tt.type_size;
            for (int64_t i02 = 0; i02 < split->ne[2]; ++i02) {
                for (int64_t i01 = 0; i01 < split->ne[1]; ++i01) {
                    const char * src = host_buffer.data() + (i02*split->ne[1] + i01) * split_row_size;
                    char       * dst = (char *)data + i02*tensor->nb[2] + i01*tensor->nb[1] + source_offset;
                    memcpy(dst, src, split_row_size);
                }
            }
            ne0_acc += split->ne[0];
        }
    }
    else if (extra->split_dim == 1) {
        // Column/ne[1] split.
        const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
        if (tensor->ne[2] > 1) {
            std::vector<char> host_buffer;
            int64_t ne1_acc = 0;
            for (int i = 0; i < extra->n_device; ++i) {
                auto split = extra->splits[i];
                if (!split) continue;
                const size_t dev_bytes = ggml_nbytes(split);
                if (host_buffer.size() < dev_bytes) host_buffer.resize(dev_bytes);
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaMemcpyAsync(host_buffer.data(), split->data, dev_bytes,
                                           cudaMemcpyDeviceToHost, cudaStreamPerThread));
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                for (int64_t i02 = 0; i02 < split->ne[2]; ++i02) {
                    const char * src = host_buffer.data() + i02 * split->ne[1] * row_size;
                    char       * dst = (char *)data + i02*tensor->nb[2] + ne1_acc*tensor->nb[1];
                    memcpy(dst, src, split->ne[1] * row_size);
                }
                ne1_acc += split->ne[1];
            }
        } else {
            size_t cur_offset = 0;
            for (int i = 0; i < extra->n_device; ++i) {
                auto split = extra->splits[i];
                if (!split) continue;
                ggml_cuda_set_device(i);
                const size_t dev_bytes = ggml_nbytes(split);
                CUDA_CHECK(cudaMemcpyAsync((char *)data + cur_offset, split->data, dev_bytes,
                                           cudaMemcpyDeviceToHost, cudaStreamPerThread));
                cur_offset += dev_bytes;
            }
            for (int i = 0; i < extra->n_device; ++i) {
                if (!extra->splits[i]) continue;
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    else {
        GGML_ABORT("%s: not implemented for split_dim %d", __func__, extra->split_dim);
    }
}

GGML_CALL static void ggml_backend_cuda_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static struct ggml_backend_buffer_i ggml_backend_cuda_split_buffer_interface = {
    /* .get_name        = */ ggml_backend_cuda_split_buffer_get_name,
    /* .free_buffer     = */ ggml_backend_cuda_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_cuda_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_split_buffer_get_tensor,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_split_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda split buffer type

GGML_CALL static const char * ggml_backend_cuda_split_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Split";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_split_buffer_type_name;
}

GGML_CALL static ggml_backend_buffer_t ggml_backend_cuda_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_cuda_split_buffer_context * ctx = new ggml_backend_cuda_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_split_buffer_interface, ctx, size);
}

GGML_CALL static size_t ggml_backend_cuda_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

GGML_CALL static size_t ggml_backend_cuda_split_buffer_type_get_alloc_size([[maybe_unused]] ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (!tensor->extra) return 0;
    auto extra = (ggml_split_tensor_t *)tensor->extra;
    GGML_ASSERT(extra->n_device <= ggml_backend_cuda_get_device_count());

    size_t total_size = 0;
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        total_size += ggml_nbytes(split);
        auto ne0 = split->ne[0];
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            auto nblock = (ne0 + MATRIX_ROW_PADDING - 1)/MATRIX_ROW_PADDING;
            auto row_size = ggml_row_size(split->type, ne0);
            auto padded_row_size = ggml_row_size(split->type, nblock*MATRIX_ROW_PADDING);
            total_size += padded_row_size - row_size;
        }
    }
    return total_size;

}

GGML_CALL static bool ggml_backend_cuda_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_cuda_split_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_split_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_split_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_split_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_split_buffer_type_get_alloc_size,
    /* .is_host          = */ ggml_backend_cuda_split_buffer_type_is_host,
};

GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(const float * /*tensor_split*/) {
    static ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_cuda_split_buffer_type_interface,
        /* .context = */ new ggml_backend_cuda_split_buffer_type_context{}, //{tensor_split_arr},
    };
    return &buft;
}

// host buffer type

GGML_CALL static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

GGML_CALL static const char * ggml_backend_cuda_host_buffer_name(ggml_backend_buffer_t buffer) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buffer);
}

#ifdef __linux__
GGML_CALL static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaHostUnregister(buffer->context));
    munmap(buffer->context, buffer->size);
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    constexpr double k_warn_limit = 8.0;
    double size_GiB = size/(1024.*1024.*1024.);
    auto tim1 = ggml_time_us();
    if (size_GiB > k_warn_limit) {
        GGML_CUDA_LOG_INFO("\n\nAllocating %.2f GiB of pinned host memory, this may take a while.\n", size_GiB);
        GGML_CUDA_LOG_INFO("Using pinned host memory improves PP performance by a significant margin.\n");
        GGML_CUDA_LOG_INFO("But if it takes too long for your model and amount of patience, kill the process and run using\n\n");
        GGML_CUDA_LOG_INFO("GGML_CUDA_NO_PINNED=1 your_command_goes_here\n");
    }

    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        GGML_CUDA_LOG_WARN("%s: mmap of %.2f MiB failed\n", __func__, size/1024.0/1024.0);
        return nullptr;
    }

    // Whether to request the kernel to attempt to defragment memory to back the region with 2M hugepages.
    // Otherwise dependent on kernel settings:
    //   * enabled="always":  Hand over whatever 2M pages it has on hand and the rest will be 4k 
    //   * enabled="madvise": 4k pages
    //   * enabled="never":   4k pages
    // Potluck on performance. If there's not much defragmentation to do, then you win. Otherwise come back in an hour.
    // Defaults to disabled unless GGML_CUDA_HOST_MALLOC_THP is set.
    if (getenv("GGML_CUDA_HOST_MALLOC_THP") != nullptr) {
        madvise(ptr, size, MADV_HUGEPAGE);
    }

    // prefault the whole region. If the kernel knows how to do this then let it do so.
    // Might be worth spawning threads to speed up this process on huge allocations.
    int needs_manual_prefault = 1;
#ifdef MADV_POPULATE_WRITE
    needs_manual_prefault = madvise(ptr, size, MADV_POPULATE_WRITE);
#endif
    if (needs_manual_prefault) {
        char * p = (char *) ptr;
        for (size_t off = 0; off < size; off += 4096) {
            p[off] = 0;
        }
    }

    cudaError_t err = cudaHostRegister(ptr, size, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        cudaGetLastError(); // clear and retry without Mapped flag on restricted hosts
        err = cudaHostRegister(ptr, size, cudaHostRegisterPortable);
    }
    if (err != cudaSuccess) {
        cudaGetLastError(); // clear the error
        GGML_CUDA_LOG_WARN("%s: cudaHostRegister of %.2f MiB failed: %s\n", __func__,
                           size/1024.0/1024.0, cudaGetErrorString(err));
        munmap(ptr, size);
        return nullptr;
    }

    if (size_GiB > k_warn_limit) {
        auto tim2 = ggml_time_us();
        GGML_CUDA_LOG_INFO("    done allocating %.2f GiB in %.1f ms\n\n", size_GiB, 1e-3*(tim2-tim1));
    }
    return ptr;
}

#else // !__linux__
// WDDM limits the size of a single pinned allocation and the total pinned memory of a process.
// GGML_CUDA_PINNED_CAP_GIB caps the total; requests beyond the cap fall back to pageable memory.
static size_t g_cuda_pinned_bytes = 0;
static int    g_cuda_pinned_count = 0;

static size_t ggml_cuda_pinned_cap() {
    static const size_t cap = [] {
        const char * e = getenv("GGML_CUDA_PINNED_CAP_GIB");
        const long long v = e ? atoll(e) : 0;
        return v > 0 ? (size_t) v << 30 : SIZE_MAX;
    }();
    return cap;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }
    if (size > ggml_cuda_pinned_cap() - g_cuda_pinned_bytes) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_CUDA_LOG_INFO("%s: pinned cap %zu GiB: %.2f MiB request refused with %.2f GiB pinned "
                               "in %d buffers; requests that do not fit stay pageable\n", __func__,
                               ggml_cuda_pinned_cap() >> 30, size / 1024.0 / 1024.0,
                               g_cuda_pinned_bytes/(1024.*1024.*1024.), g_cuda_pinned_count);
        }
        return nullptr;
    }
    constexpr double k_warn_limit = 8.0;

    void * ptr = nullptr;
    double size_GiB = size/(1024.*1024.*1024.);
    auto tim1 = ggml_time_us();
    if (size_GiB > k_warn_limit) {
        GGML_CUDA_LOG_INFO("\n\nAllocating %.2f GiB of pinned host memory, this may take a while.\n", size_GiB);
        GGML_CUDA_LOG_INFO("Using pinned host memory improves PP performance by a significant margin.\n");
        GGML_CUDA_LOG_INFO("But if it takes too long for your model and amount of patience, kill the process and run using\n\n");
        GGML_CUDA_LOG_INFO("GGML_CUDA_NO_PINNED=1 your_command_goes_here\n");
    }
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (size_GiB > k_warn_limit) {
        auto tim2 = ggml_time_us();
        GGML_CUDA_LOG_INFO("    done allocating %.2f GiB in %.1f ms\n\n", size_GiB, 1e-3*(tim2-tim1));
    }
    if (err != cudaSuccess) {
        // clear the error
        cudaGetLastError();
        GGML_CUDA_LOG_WARN("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    g_cuda_pinned_bytes += size;
    g_cuda_pinned_count += 1;
    if (size >= ((size_t) 1 << 30)) {
        GGML_CUDA_LOG_INFO("%s: pinned %.2f MiB (buffer %d, total %.2f GiB)\n", __func__,
                           size / 1024.0 / 1024.0, g_cuda_pinned_count,
                           g_cuda_pinned_bytes/(1024.*1024.*1024.));
    }
    return ptr;
}

GGML_CALL static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
    g_cuda_pinned_bytes -= std::min(g_cuda_pinned_bytes, buffer->size);
    g_cuda_pinned_count -= g_cuda_pinned_count > 0 ? 1 : 0;
}

#endif // __linux__

// GGML_CUDA_HOST_CHUNK_GIB: split host weight buffers into pieces of at most this size,
// so that each piece can be pinned on its own
GGML_CALL static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    static const size_t chunk = [] {
        const char * e = getenv("GGML_CUDA_HOST_CHUNK_GIB");
        const long long v = e ? atoll(e) : 0;
        return v > 0 ? (size_t) v << 30 : SIZE_MAX;
    }();
    return chunk;

    GGML_UNUSED(buft);
}

GGML_CALL static size_t ggml_backend_cuda_host_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;

    GGML_UNUSED(buft);
}

GGML_CALL static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
        // a chunked buffer must not look CPU-typed: ~llama_model() calls get_base() on those
        if (buffer != nullptr && ggml_backend_cuda_host_buffer_type_get_max_size(buft) != SIZE_MAX) {
            buffer->buft = buft;
        }
        return buffer;
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.get_name = ggml_backend_cuda_host_buffer_name;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cuda_host_buffer_type_get_alignment,
            /* .get_max_size     = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_host_buffer_alloc(size_t size) {
    if (size == 0) return nullptr;
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_t buffer = ggml_backend_cuda_host_buffer_type_alloc_buffer(buft, size);
    GGML_ASSERT(!buffer || ggml_backend_buffer_get_size(buffer) == size);
    return buffer;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#ifndef GGML_CUDA_PEER_MAX_BATCH_SIZE
#define GGML_CUDA_PEER_MAX_BATCH_SIZE 128
#endif // GGML_CUDA_PEER_MAX_BATCH_SIZE

#define MUL_MAT_SRC1_COL_STRIDE 128

static __global__ void mul_mat_p021_f16_f32(
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nchannels_x, const int nchannels_y) {

    const half * x = (const half *) vx;

    const int row_x = blockDim.y*blockIdx.y + threadIdx.y;
    const int channel = blockDim.z*blockIdx.z + threadIdx.z;
    const int channel_x = channel / (nchannels_y / nchannels_x);

    const int nrows_y = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst = row_x;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x; col_x0 += blockDim.x) {
        const int col_x = col_x0 + threadIdx.x;

        if (col_x >= ncols_x) {
            break;
        }

        // x is transposed and permuted
        const int ix = row_x*nchannels_x*ncols_x + channel_x*ncols_x + col_x;
        const float xi = __half2float(x[ix]);

        const int row_y = col_x;

        // y is not transposed but permuted
        const int iy = channel*nrows_y + row_y;

        tmp += xi * y[iy];
    }

    // dst is not transposed and not permuted
    const int idst = channel*nrows_dst + row_dst;

    // sum up partial sums and write back result
    tmp = warp_reduce_sum(tmp);

    if (threadIdx.x == 0) {
        dst[idst] = tmp;
    }
}

static __global__ void mul_mat_vec_nc_f16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x, const int nrows_x,
    const int row_stride_x, const int channel_stride_x, const int channel_x_divisor) {

    const half * x = (const half *) vx;

    const int row_x     = blockDim.y*blockIdx.y + threadIdx.y;
    const int channel   = blockDim.z*blockIdx.z + threadIdx.z;
    const int channel_x = channel / channel_x_divisor;

    const int nrows_y   = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst   = row_x;

    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x; col_x0 += blockDim.x) {
        const int col_x = col_x0 + threadIdx.x;

        if (col_x >= ncols_x) {
            break;
        }

        const int row_y = col_x;

        const int ix = channel_x*channel_stride_x + row_x*row_stride_x + col_x;
        const int iy = channel*nrows_y + row_y;

        const float xi = __half2float(x[ix]);

        tmp += xi * y[iy];
    }

    // sum up partial sums and write back result
    tmp = warp_reduce_sum(tmp);

    if (threadIdx.x == 0) {
        dst[idst] = tmp;
    }
}

static void ggml_mul_mat_p021_f16_f32_cuda(
    const void * vx, const float * y, float * dst, const int ncols_x, const int nrows_x,
    const int nchannels_x, const int nchannels_y, cudaStream_t stream) {

    const dim3 block_nums(1, nrows_x, nchannels_y);
    const dim3 block_dims(WARP_SIZE, 1, 1);
    mul_mat_p021_f16_f32<<<block_nums, block_dims, 0, stream>>>(vx, y, dst, ncols_x, nrows_x, nchannels_x, nchannels_y);
}

static void ggml_mul_mat_vec_nc_f16_f32_cuda(
    const void * vx, const float * y, float * dst, const int ncols_x, const int nrows_x, const int row_stride_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_x, cudaStream_t stream) {

    const dim3 block_nums(1, nrows_x, nchannels_y);
    const dim3 block_dims(WARP_SIZE, 1, 1);
    mul_mat_vec_nc_f16_f32<<<block_nums, block_dims, 0, stream>>>
        (vx, y, dst, ncols_x, nrows_x, row_stride_x, channel_stride_x, nchannels_y/nchannels_x);
}

static cudaError_t ggml_cuda_cpy_tensor_2d(
    void * dst, const struct ggml_tensor * src, int64_t i3, int64_t i2, int64_t i1_low, int64_t i1_high, cudaStream_t stream) {

    GGML_ASSERT(ggml_backend_buffer_is_cuda(src->buffer));
    const char * src_ptr = (const char *) src->data;
    char       * dst_ptr = (char       *) dst;

    const int64_t ne0 = src->ne[0];
    const int64_t nb0 = src->nb[0];
    const int64_t nb1 = src->nb[1];
    const int64_t nb2 = src->nb[2];
    const int64_t nb3 = src->nb[3];
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t rs = ggml_row_size(type, ne0);
    const int64_t bs = ggml_blck_size(type);
    const int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == rs) {
        return cudaMemcpyAsync(dst_ptr, x, i1_diff*nb1, cudaMemcpyDeviceToDevice, stream);
    } else if (nb0 == ts) {
        // TODO: this only works if the row does not contain meta data
        return cudaMemcpy2DAsync(dst_ptr, ts*ne0/bs, x, nb1, ts*ne0/bs, i1_diff, cudaMemcpyDeviceToDevice, stream);
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*rs);
            // pretend the row is a matrix with cols=1
            // TODO: this only works if the row does not contain meta data
            cudaError_t r = cudaMemcpy2DAsync(rd, ts/bs, rx, nb0, ts/bs, ne0, cudaMemcpyDeviceToDevice, stream);
            if (r != cudaSuccess) {
                return r;
            }
        }
        return cudaSuccess;
    }
}

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
namespace {
// Experimental, qualified initial shape family. Algorithm IDs are selected by
// the installed library for the scalar geometry, never hard-coded per GPU.
static bool ese_bf16_batch_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("ESE_CUDA_BF16_STABLE_BATCH");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
struct ese_lt_layout {
    cublasLtMatrixLayout_t value = nullptr;
    ~ese_lt_layout() { if (value) cublasLtMatrixLayoutDestroy(value); }
    bool init(int64_t rows, int64_t columns, int64_t stride) {
        return cublasLtMatrixLayoutCreate(&value, CUDA_R_16BF, rows, columns, stride) == CUBLAS_STATUS_SUCCESS;
    }
    bool batch(int32_t count, int64_t stride) {
        return cublasLtMatrixLayoutSetAttribute(value, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutSetAttribute(value, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
    }
};
struct ese_bf16_batch_plan {
    ese_lt_layout a, b, c;
    cublasLtMatmulAlgo_t algorithm = {};
    size_t workspace = 0;
    bool strided = false;
};
struct ese_bf16_batch_state {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    std::map<std::pair<int64_t, int64_t>, std::unique_ptr<ese_bf16_batch_plan>> plans;
    bool ready = false;
    uint64_t calls = 0;
    ese_bf16_batch_state() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS) return;
        const cublasOperation_t trans = CUBLAS_OP_T;
        const size_t search_workspace = 8 * 1024 * 1024;
        const uint32_t alignment = 64;
        if (cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &search_workspace, sizeof(search_workspace)) != CUBLAS_STATUS_SUCCESS) return;
        for (auto attribute : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            if (cublasLtMatmulPreferenceSetAttribute(preference, attribute, &alignment, sizeof(alignment)) != CUBLAS_STATUS_SUCCESS) return;
        }
        ready = true;
    }
    ~ese_bf16_batch_state() {
        plans.clear();
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }
};
static std::mutex ese_bf16_batch_mutex;
static std::map<ggml_backend_cuda_context *, std::unique_ptr<ese_bf16_batch_state>> ese_bf16_batch_states;

static bool ese_bf16_batch_eligible(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * d) {
    if (!a || !b || !d || d->op != GGML_OP_MUL_MAT || a->type != GGML_TYPE_BF16 || b->type != GGML_TYPE_F32 ||
        d->type != GGML_TYPE_F32 || d->op_params[0] != GGML_PREC_DEFAULT ||
        a->ne[0] != 2560 || (a->ne[1] != 2560 && a->ne[1] != 10240) ||
        b->ne[0] != a->ne[0] || b->ne[1] < 2 || b->ne[1] > 8 || d->ne[0] != a->ne[1] || d->ne[1] != b->ne[1] ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(d) ||
        (uintptr_t(a->data) & 63) != 0) return false;
    for (const auto * tensor : {a, b, d}) {
        if (tensor->ne[2] != 1 || tensor->ne[3] != 1 || !tensor->buffer ||
            tensor->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) return false;
    }
    return true;
}
static std::unique_ptr<ese_bf16_batch_plan> ese_bf16_make_plan(ese_bf16_batch_state & state, int64_t rows, int64_t tokens) {
    constexpr int64_t width = 2560;
    ese_lt_layout sa, sb, sc;
    if (!sa.init(width, rows, width) || !sb.init(width, 1, width) || !sc.init(rows, 1, rows)) return nullptr;
    cublasLtMatmulHeuristicResult_t selected = {}; int found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(state.handle, state.operation, sa.value, sb.value, sc.value, sc.value,
            state.preference, 1, &selected, &found) != CUBLAS_STATUS_SUCCESS || found != 1 || selected.state != CUBLAS_STATUS_SUCCESS) return nullptr;
    auto plan = std::make_unique<ese_bf16_batch_plan>();
    if (!plan->a.init(width, rows, width) || !plan->b.init(width, tokens, width) || !plan->c.init(rows, tokens, rows)) return nullptr;
    cublasLtMatmulHeuristicResult_t supported = {};
    auto check = [&] {
        return cublasLtMatmulAlgoCheck(state.handle, state.operation, plan->a.value, plan->b.value, plan->c.value, plan->c.value,
                &selected.algo, &supported) == CUBLAS_STATUS_SUCCESS && supported.state == CUBLAS_STATUS_SUCCESS;
    };
    if (!check()) {
        cublasLtMatrixLayoutDestroy(plan->b.value); plan->b.value = nullptr;
        cublasLtMatrixLayoutDestroy(plan->c.value); plan->c.value = nullptr;
        if (!plan->b.init(width, 1, width) || !plan->c.init(rows, 1, rows) ||
            !plan->a.batch(tokens, 0) || !plan->b.batch(tokens, width) || !plan->c.batch(tokens, rows) || !check()) return nullptr;
        plan->strided = true;
    }
    // Bound all per-call scratch, not only the vendor's workspace.
    if (supported.workspaceSize + size_t(tokens) * (width + rows) * sizeof(nv_bfloat16) > 512 * 1024) return nullptr;
    plan->algorithm = selected.algo; plan->workspace = supported.workspaceSize;
    return plan;
}
static void ese_bf16_batch_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph) {
    if (!ese_bf16_batch_enabled()) return;
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return;
    std::lock_guard<std::mutex> lock(ese_bf16_batch_mutex);
    auto & owner = ese_bf16_batch_states[&ctx];
    if (!owner) owner = std::make_unique<ese_bf16_batch_state>();
    if (!owner->ready) return;
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto * node = graph->nodes[i];
        if (!ese_bf16_batch_eligible(ctx, node->src[0], node->src[1], node)) continue;
        const auto key = std::make_pair(node->ne[0], node->ne[1]);
        if (owner->plans.find(key) != owner->plans.end() || owner->plans.size() >= 32) continue;
        auto plan = ese_bf16_make_plan(*owner, key.first, key.second);
        if (std::getenv("ESE_CUDA_BF16_BATCH_TRACE")) {
            std::fprintf(stderr, "bf16_batch_plan: {\"cuda\":%d,\"rows\":%lld,\"tokens\":%lld,\"supported\":%s,\"strided\":%s,\"workspace\":%zu}\n",
                ctx.device, (long long) key.first, (long long) key.second, plan ? "true":"false", plan && plan->strided ? "true":"false", plan ? plan->workspace:0);
        }
        owner->plans.emplace(key, std::move(plan));
    }
}
static bool ese_bf16_batch_compute(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * d) {
    if (!ese_bf16_batch_enabled() || !ese_bf16_batch_eligible(ctx, a, b, d)) return false;
    ese_bf16_batch_state * state; ese_bf16_batch_plan * plan;
    {
        std::lock_guard<std::mutex> lock(ese_bf16_batch_mutex);
        auto owner = ese_bf16_batch_states.find(&ctx);
        if (owner == ese_bf16_batch_states.end()) return false;
        state = owner->second.get();
        auto found = state->plans.find(std::make_pair(d->ne[0], d->ne[1]));
        if (found == state->plans.end() || !found->second) return false;
        plan = found->second.get();
    }
    // Backend calls are serialized for each context, as for its existing pool
    // and cuBLAS handle. Separate contexts own separate plans and handles.
    const int64_t width = a->ne[0], rows = a->ne[1], tokens = b->ne[1];
    ggml_cuda_pool_alloc<nv_bfloat16> input(ctx.pool(), width * tokens), output(ctx.pool(), rows * tokens);
    ggml_cuda_pool_alloc<char> workspace(ctx.pool());
    if (plan->workspace) workspace.alloc(plan->workspace);
    ggml_get_to_bf16_cuda(GGML_TYPE_F32)(b->data, input.get(), tokens, width, ctx.stream());
    const float alpha = 1.f, beta = 0.f;
    const auto status = cublasLtMatmul(state->handle, state->operation, &alpha, a->data, plan->a.value,
        input.get(), plan->b.value, &beta, output.get(), plan->c.value, output.get(), plan->c.value,
        &plan->algorithm, workspace.get(), plan->workspace, ctx.stream());
    if (status != CUBLAS_STATUS_SUCCESS) return false;
    ggml_get_to_fp32_cuda(GGML_TYPE_BF16)(output.get(), static_cast<float *>(d->data), rows, tokens, ctx.stream());
    ++state->calls;
    return true;
}
} // namespace
static void ese_bf16_batch_cleanup(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(ese_bf16_batch_mutex);
    auto owner = ese_bf16_batch_states.find(ctx);
    if (owner != ese_bf16_batch_states.end()) {
        if (std::getenv("ESE_CUDA_BF16_BATCH_TRACE")) std::fprintf(stderr, "bf16_batch_context: cuda=%d plans=%zu calls=%llu\n",
            ctx->device, owner->second->plans.size(), (unsigned long long) owner->second->calls);
        ese_bf16_batch_states.erase(owner);
    }
}
#endif

static __global__ void k_small_mm_f32(
        const float * __restrict__ w, // [K, M] row-major (M rows of length K)
        const float * __restrict__ x, // [K, N] (N columns of length K)
        float       * __restrict__ y, // [ldc, N]
        const int K, const int M, const int64_t N, const int64_t ldc) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float xv[8];
    const float * xc = x + col * K;
    for (int k = 0; k < K; ++k) {
        xv[k] = xc[k];
    }
    float * yc = y + col * ldc;
    for (int m = 0; m < M; ++m) {
        const float * wm = w + m * K;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            s = fmaf(wm[k], xv[k], s);
        }
        yc[m] = s;
    }
}

static __global__ void k_hc_write_f32(
        const float * __restrict__ w0, // [K0, M]
        const float * __restrict__ x0, // [K0, N]
        const float * __restrict__ w1, // [K1, M]
        const float * __restrict__ x1, // [K1, N]
        float       * __restrict__ y,  // [M,  N]
        const int K0, const int K1, const int M, const int64_t N) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float xv0[8], xv1[8];
    const float * x0c = x0 + col * K0;
    const float * x1c = x1 + col * K1;
    for (int k = 0; k < K0; ++k) xv0[k] = x0c[k];
    for (int k = 0; k < K1; ++k) xv1[k] = x1c[k];
    float * yc = y + col * M;
    for (int m = 0; m < M; ++m) {
        const float * w0m = w0 + m * K0;
        const float * w1m = w1 + m * K1;
        float s = 0.0f;
        for (int k = 0; k < K0; ++k) s = fmaf(w0m[k], xv0[k], s);
        for (int k = 0; k < K1; ++k) s = fmaf(w1m[k], xv1[k], s);
        yc[m] = s;
    }
}

void ggml_cuda_op_mul_mat_cublas(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int64_t ldc = id == ctx.device ? ne0 : row_diff;

    // Fast tiny-K F32 matmul (NemoChonk 3-stream hc_read/hc_write & DSV4 4-stream HC):
    // bypasses cuBLAS handle/workspace overhead and streams at full HBM bandwidth!
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ne00 >= 1 && ne00 <= 8 && row_diff >= 1 && row_diff <= 8 &&
        ne00 == ne10 && src1_ncols > 0 && ggml_is_contiguous(src0)) {
        constexpr int kBlock = 256;
        const int64_t nblocks = (src1_ncols + kBlock - 1) / kBlock;
        if (nblocks <= 2147483647LL) {
            k_small_mm_f32<<<(unsigned) nblocks, kBlock, 0, stream>>>(
                    (const float *) src0_dd_i, src1_ddf_i, dst_dd_i,
                    (int) ne00, (int) row_diff, src1_ncols, ldc);
            return;
        }
    }

    const int compute_capability = ggml_cuda_info().devices[id].cc;

    if (compute_capability >= CC_AMPERE && src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) && row_diff == src0->ne[1] &&
            (dst->op_params[0] == GGML_PREC_DEFAULT || dst->op_params[0] == GGML_PREC_F32_ACC)) {

        ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src1->type);
            GGML_ASSERT(to_bf16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_bf16.alloc(ne);
            to_bf16_cuda(src1_ddf_i, src1_as_bf16.get(), src1_ncols, ne10, stream);
        }
        const nv_bfloat16 * src1_ptr = src1->type == GGML_TYPE_BF16 ? (const nv_bfloat16 *) src1_ddf_i : src1_as_bf16.get();
        const nv_bfloat16 * src0_ptr = (const nv_bfloat16 *)src0_dd_i;
        ggml_cuda_pool_alloc<nv_bfloat16> dst_bf16(ctx.pool(id));
        static const bool disable_bf16_direct_f32 = []() {
            const char * e = std::getenv("ESE_CUDA_DISABLE_BF16_DIRECT_F32");
            return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
        }();
        const bool direct_f32_out = dst->op_params[0] == GGML_PREC_F32_ACC ||
            (!disable_bf16_direct_f32 && dst->op_params[0] == GGML_PREC_DEFAULT);
        void * dst_ptr = direct_f32_out ? (void *) dst_dd_i : (void *) dst_bf16.alloc(row_diff*src1_ncols);

        const float alpha_f32 = 1.0f;
        const float beta_f32  = 0.0f;

        ctx.cublas_handle(id, stream);
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha_f32,  src0_ptr, CUDA_R_16BF, ne00,
                                 src1_ptr, CUDA_R_16BF, ne10,
                    &beta_f32,   dst_ptr,  direct_f32_out ? CUDA_R_32F : CUDA_R_16BF, ldc,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        if (!direct_f32_out) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
            to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff, src1_ncols, stream);
        }
        return;
    }

#ifdef GGML_CUDA_IQK_FORCE_BF16
    if (ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {
        to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src0->type);
        to_bf16_cuda_t to_bf16_cuda_1 = src1->type != GGML_TYPE_BF16 ? ggml_get_to_bf16_cuda(src1->type) : nullptr;
        if (to_bf16_cuda && (src1->type == GGML_TYPE_BF16 || to_bf16_cuda_1)) {
            size_t ne = row_diff*ne00;
            ggml_cuda_pool_alloc<nv_bfloat16> src0_as_bf16(ctx.pool(id), ne);
            to_bf16_cuda(src0_dd_i, src0_as_bf16.get(), row_diff, ne00, stream);

            ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));
            if (src1->type != GGML_TYPE_BF16) {
                size_t ne = src1_ncols*ne10;
                src1_as_bf16.alloc(ne);
                to_bf16_cuda_1(src1_ddf_i, src1_as_bf16.get(), src1_ncols, ne10, stream);
            }
            const nv_bfloat16 * src1_ptr = src1->type == GGML_TYPE_BF16 ? (const nv_bfloat16 *) src1_ddf_i : src1_as_bf16.get();
            const nv_bfloat16 * src0_ptr = src0_as_bf16.get();

            ggml_cuda_pool_alloc<nv_bfloat16> dst_bf16(ctx.pool(id), row_diff*src1_ncols);

            const float alpha_f32 = 1.0f;
            const float beta_f32  = 0.0f;

            ctx.cublas_handle(id, stream);
            CUBLAS_CHECK(
                    cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                        row_diff, src1_ncols, ne10,
                        &alpha_f32,  src0_ptr,       CUDA_R_16BF, ne00,
                        src1_ptr,       CUDA_R_16BF, ne10,
                        &beta_f32,   dst_bf16.get(), CUDA_R_16BF, ldc,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
            to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff, src1_ncols, stream);
            return;
        }
    }
#endif

    if (compute_capability >= CC_VOLTA && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || ggml_is_quantized(src0->type)) && ggml_is_contiguous(src0) && row_diff == src0->ne[1] &&
            (dst->op_params[0] == GGML_PREC_DEFAULT || dst->op_params[0] == GGML_PREC_F32_ACC)) {
        // convert src0 and src1 to fp16, multiply as fp16, convert dst to fp32 (or write F32 directly for GGML_PREC_F32_ACC)
        ggml_cuda_pool_alloc<half> src0_as_f16(ctx.pool(id));
        if (src0->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src0->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_cuda(src0_dd_i, src0_as_f16.get(), row_diff, ne00, stream);
        }
        const half * src0_ptr = src0->type == GGML_TYPE_F16 ? (const half *) src0_dd_i : src0_as_f16.get();

        ggml_cuda_pool_alloc<half> src1_as_f16(ctx.pool(id));
        if (src1->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src1->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_cuda(src1_ddf_i, src1_as_f16.get(), src1_ncols, ne10, stream);
        }
        const half * src1_ptr = src1->type == GGML_TYPE_F16 ? (const half *) src1_ddf_i : src1_as_f16.get();

        // A bound cuBLAS workspace lets Ampere pick an FP16 tensor-core
        // algorithm. A length-256 expert dot of exact FP16 values then misses
        // the representable result by 2^-11. Keep FP16 compute for wide tiles
        // and accumulate these short inner products in FP32.
        const bool short_k = ne10 <= 512 && src1_ncols <= 16 && row_diff <= 32;
        const bool f32_acc = dst->op_params[0] == GGML_PREC_F32_ACC || short_k;
        ggml_cuda_pool_alloc<half> dst_f16(ctx.pool(id));
        void * dst_ptr = f32_acc ? (void *) dst_dd_i : (void *) dst_f16.alloc(row_diff*src1_ncols);

        const half alpha_f16 = 1.0f;
        const half beta_f16 = 0.0f;
        const float alpha_f32 = 1.0f;
        const float beta_f32 = 0.0f;

        ctx.cublas_handle(id, stream);
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    f32_acc ? (const void *) &alpha_f32 : (const void *) &alpha_f16,
                                src0_ptr, CUDA_R_16F, ne00,
                                src1_ptr, CUDA_R_16F, ne10,
                    f32_acc ? (const void *) &beta_f32  : (const void *) &beta_f16,
                                dst_ptr,  f32_acc ? CUDA_R_32F : CUDA_R_16F, ldc,
                    f32_acc ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        if (!f32_acc) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
            to_fp32_cuda(dst_f16.get(), dst_dd_i, row_diff, src1_ncols, stream);
        }
    } else {
        ggml_cuda_pool_alloc<float> src0_ddq_as_f32(ctx.pool(id));
        ggml_cuda_pool_alloc<float> src1_ddq_as_f32(ctx.pool(id));

        if (src0->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src0->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_cuda(src0_dd_i, src0_ddq_as_f32.get(), row_diff, ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src1->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_cuda(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols, ne10, stream);
        }

        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        const float alpha = 1.0f;
        const float beta = 0.0f;

        ctx.cublas_handle(id, stream);
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11000
        if (dst->op_params[0] == GGML_PREC_F32) {
            // The shared handle enables TF32. An explicit F32 request must
            // retain full input precision even on Ampere and later devices.
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha, src0_ddf_i, CUDA_R_32F, ne00,
                            src1_ddf1_i, CUDA_R_32F, ne10,
                    &beta,  dst_dd_i, CUDA_R_32F, ldc,
                    CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        } else
#endif
        {
        CUBLAS_CHECK(
            cublasSgemm(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha, src0_ddf_i,  ne00,
                            src1_ddf1_i, ne10,
                    &beta,  dst_dd_i,    ldc));
        }
    }

    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);
}

static bool ggml_cuda_set_peer_access(int main_device) {
    ggml_cuda_set_device(main_device);

    bool all_enabled = true;
    for (int id_other = 0; id_other < ggml_backend_cuda_get_device_count(); ++id_other) {
        if (main_device == id_other) {
            continue;
        }

        int can_access_peer;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, main_device, id_other));
        if (can_access_peer) {
//~ #ifdef NDEBUG
            GGML_CUDA_LOG_INFO(" =========================== %s: Enabling Peer Access between Devices %d->%d\n", __func__, main_device, id_other);
//~ #endif //NDEBUG
            cudaError_t err = cudaDeviceEnablePeerAccess(id_other, 0);
            if (err != cudaErrorPeerAccessAlreadyEnabled) {
                CUDA_CHECK(err);
            } else {
                // reset the error
                (void)cudaGetLastError();
            }
        } else {
            all_enabled = false;
        }
    }
    return all_enabled;
}

static cudaError_t ggml_cuda_Memcpy2DPeerAsync(
    void * dst, int dstDevice, size_t dpitch, void * src, int srcDevice, size_t spitch, size_t width, size_t height, cudaStream_t stream) {

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    // cudaMemcpy2DAsync may fail with copies between vmm pools of different devices
    cudaMemcpy3DPeerParms p = {};
    p.dstDevice = dstDevice;
    p.dstPtr = make_cudaPitchedPtr(dst, dpitch, dpitch, height);
    p.srcDevice = srcDevice;
    p.srcPtr = make_cudaPitchedPtr(src, spitch, spitch, height);
    p.extent = make_cudaExtent(width, height, 1);
    return cudaMemcpy3DPeerAsync(&p, stream);
#else
    // HIP does not support cudaMemcpy3DPeerAsync or vmm pools
    GGML_UNUSED(dstDevice);
    GGML_UNUSED(srcDevice);
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, stream);
#endif // !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
}

void ggml_cuda_op_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, ggml_cuda_op_mul_mat_t op,
    quantize_cuda_t quantize_src1) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t nrows1 = ggml_nrows(src1);

    GGML_ASSERT(ne03 == ne13);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    const int64_t nb2 = dst->nb[2];
    const int64_t nb3 = dst->nb[3];

    GGML_ASSERT(ggml_backend_buffer_is_cuda(dst->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_cuda(src1->buffer));
    ggml_backend_cuda_buffer_context * src1_ctx = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
    ggml_backend_cuda_buffer_context * dst_ctx  = (ggml_backend_cuda_buffer_context *) dst->buffer->context;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || (src1->ne[2] == 1 && src1->ne[3] == 1));

    GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0);

    const int64_t i02_divisor = ne12 / ne02;

    const size_t src0_rs = ggml_row_size(src0->type, ne00);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    const int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    struct dev_data {
        int cc;

        ggml_cuda_pool_alloc<char>   src0_dd_alloc;
        ggml_cuda_pool_alloc<float> src1_ddf_alloc;
        ggml_cuda_pool_alloc<char>  src1_ddq_alloc;
        ggml_cuda_pool_alloc<float>   dst_dd_alloc;

        char  *  src0_dd = nullptr;
        float * src1_ddf = nullptr; // float
        char  * src1_ddq = nullptr; // q8_1
        float *   dst_dd = nullptr;

        int64_t  row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_CUDA_MAX_DEVICES];

    int used_devices = 0;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        dev[id].cc = ggml_cuda_info().devices[id].cc;

        // by default, use all rows
        dev[id].row_low  = 0;
        dev[id].row_high = ne01;

    }

    bool quantization_done = false;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if (id != ctx.device || dev[id].row_low == dev[id].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = id == src1_ctx->device;
        const bool  dst_on_device = id == dst_ctx->device;

        ggml_cuda_set_device(id);
        cudaStream_t stream = ctx.stream(id, 0);

        if (src0_is_contiguous) {
            dev[id].src0_dd = (char *) src0->data;
        } else {
            // If src0 is not contiguous it will be copied to a temporary buffer, it may then be necessary to clear padding.
            const size_t nbytes_data    = ggml_nbytes(src0);
            const size_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            dev[id].src0_dd = dev[id].src0_dd_alloc.alloc(ctx.pool(id), nbytes_data + nbytes_padding);
            ese_zero_bytes_cuda(dev[id].src0_dd, nbytes_data + nbytes_padding, stream);
        }

        // If src0 is on a temporary compute buffer (partial offloading) there may be some padding that needs to be cleared:
        if (ne00 % MATRIX_ROW_PADDING != 0 && ggml_is_quantized(src0->type) && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE && src0->view_src == nullptr) {
            const int64_t nbytes_data    = ggml_nbytes(src0);
            const int64_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            ese_zero_bytes_cuda(dev[id].src0_dd + nbytes_data, nbytes_padding, stream);
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[id].src1_ddf = (float *) src1->data;
        } else {
            dev[id].src1_ddf = dev[id].src1_ddf_alloc.alloc(ctx.pool(id), ggml_nelements(src1));
        }

        if (quantize_src1) {
            size_t src_1_ddq_size = nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs;
            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                src_1_ddq_size += get_mmq_x_max_host(dev[id].cc)*sizeof(block_q8_1_mmq);
            }
            dev[id].src1_ddq = dev[id].src1_ddq_alloc.alloc(ctx.pool(id), src_1_ddq_size);

            if (src1_on_device && (src1_is_contiguous || (src1->ne[1] == 1 && src1->ne[3] == 1 && src1->nb[0] == sizeof(float)))) {
                if (src1_is_contiguous) {
                    quantize_src1(dev[id].src1_ddf, dev[id].src1_ddq, ne10, ne11, ne12*ne13, src1_padded_col_size, src0->type, stream);
                } else {
                    //printf("Calling quantize_tensor_q8_1_cuda for %s\n", src0->name);
                    quantize_tensor_q8_1_cuda(src1, dev[id].src1_ddq, src0->type, stream);
                }
                CUDA_CHECK(cudaGetLastError());
                quantization_done = true;
            }
        }

        if (dst_on_device) {
            dev[id].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = ggml_nelements(dst);
            dev[id].dst_dd = dev[id].dst_dd_alloc.alloc(ctx.pool(id), size_dst_ddf);
        }
    }

    const int64_t src1_col_stride = ne11;
    // split-buffer src0 has data == NULL; per-device dispatch happens in the slow path below.
    const bool src0_is_split = src0->buffer && ggml_backend_buft_is_cuda_split(src0->buffer->buft);
    if (quantization_done && ne11 == 1 && ne12 > 1 && ne13 == 1 && ne02 == ne12 && ne02 == dst->ne[2] && !src0_is_split) {
        int id = ctx.device;
        char  *  src0_dd_i =  dev[id].src0_dd;
        float * src1_ddf_i = dev[id].src1_ddf;
        char  * src1_ddq_i = dev[id].src1_ddq;
        float *   dst_dd_i =   dev[id].dst_dd;
        cudaStream_t stream = ctx.stream(id, 0);
        ggml_cuda_op_mul_mat_vec_q_3D(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                dev[id].row_low, dev[id].row_high, ne11, src1_padded_col_size, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;

        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            if (id != ctx.device || dev[id].row_low == dev[id].row_high) {
                continue;
            }

            const bool src1_on_device = id == src1_ctx->device;
            const bool  dst_on_device = id == dst_ctx->device;
            const int64_t row_diff = dev[id].row_high - dev[id].row_low;

            ggml_cuda_set_device(id);
            cudaStream_t stream = ctx.stream(id, is);

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                size_t src1_ddq_i_offset = i0*ne11 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                    src1_ddq_i_offset += src1_col_0 * sizeof(block_q8_1_mmq);
                } else {
                    src1_ddq_i_offset += src1_col_0 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                }

                // for split tensors the data begins at i0 == i0_offset_low
                char  *  src0_dd_i =  dev[id].src0_dd + (i0/i02_divisor) * ne01*src0_rs;
                float * src1_ddf_i = dev[id].src1_ddf + (i0*ne11 + src1_col_0) * ne10;
                char  * src1_ddq_i = dev[id].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[id].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (id == ctx.device) {
                    dst_dd_i += dev[id].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (id != ctx.device) {
                        if (quantize_src1) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                                const size_t pitch = ne11*sizeof(block_q8_1_mmq);
                                const size_t width = src1_ncols*sizeof(block_q8_1_mmq);
                                const size_t height = src1_padded_col_size/(4*QK8_1);
                                CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(src1_ddq_i, id, pitch, src1_ddq_i_source, ctx.device, pitch, width, height, stream));
                            } else {
                                CUDA_CHECK(cudaMemcpyPeerAsync(
                                    src1_ddq_i, id, src1_ddq_i_source, ctx.device, src1_ncols*src1_padded_col_size*q8_1_ts/q8_1_bs, stream));
                            }
                        } else {
                            float * src1_ddf_i_source = (float *) src1->data;
                            src1_ddf_i_source += (i0*ne11 + src1_col_0) * ne10;
                            CUDA_CHECK(cudaMemcpyPeerAsync(src1_ddf_i, id, src1_ddf_i_source, ctx.device,
                                                            src1_ncols*ne10*sizeof(float), stream));
                        }
                    }
                } else if (src1_on_device && !src1_is_contiguous) {
                    if (!quantization_done) {
                        //printf("Copying %s\n", src1->name);
                        CUDA_CHECK(ggml_cuda_cpy_tensor_2d(
                                    src1_ddf_i, src1, i03, i02, src1_col_0, src1_col_0+src1_ncols, stream));
                    }
                } else {
                    GGML_ABORT("fatal error");
                }

                if (quantize_src1 && !src1_is_contiguous && !quantization_done) {
                    //printf("Quantizing %s\n", src1->name);
                    quantize_src1(src1_ddf_i, src1_ddq_i, ne10, src1_ncols, 1, src1_padded_col_size, src0->type, stream);
                    CUDA_CHECK(cudaGetLastError());
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i02 % i02_divisor == 0) {
                    CUDA_CHECK(ggml_cuda_cpy_tensor_2d(src0_dd_i, src0, i03, i02/i02_divisor, dev[id].row_low, dev[id].row_high, stream));
                }

                // do the computation
                op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[id].row_low, dev[id].row_high, src1_ncols, src1_padded_col_size, stream);
                CUDA_CHECK(cudaGetLastError());

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                    GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                    dhf_dst_i += src1_col_0*ne0;
                    CUDA_CHECK(cudaMemcpyAsync(dhf_dst_i, dst_dd_i, src1_ncols*ne0*sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }

            }
        }
    }
}

static void ggml_cuda_mul_mat_vec_p021(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_permuted(src0) && ggml_is_permuted(src1));
    GGML_ASSERT(ggml_backend_buffer_is_cuda(src0->buffer));
    GGML_ASSERT(src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]); // 0213 permutation
    GGML_ASSERT(src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]); // 0213 permutation
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];

    cudaStream_t main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    ggml_mul_mat_p021_f16_f32_cuda(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, ne02, ne12, main_stream);
}

static void ggml_cuda_mul_mat_vec_nc(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_is_permuted(src0));
    GGML_ASSERT(ggml_backend_buffer_is_cuda(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t nb01 = src0->nb[1];
    const int64_t nb02 = src0->nb[2];

    const int64_t ne12 = src1->ne[2];

    cudaStream_t main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    const int64_t row_stride_x = nb01 / sizeof(half);
    const int64_t channel_stride_x = nb02 / sizeof(half);

    ggml_mul_mat_vec_nc_f16_f32_cuda(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, row_stride_x, ne02, ne12, channel_stride_x, main_stream);
}

template <typename src_t, int NY>
static __device__ __forceinline__ void simple_gemm_T_accum(
        int n, int lane_or_tid, int stride, bool aligned16,
        const src_t * __restrict__ x, const float * __restrict__ y, size_t nb11,
        float (&sum)[NY]) {
    if constexpr (std::is_same_v<src_t, float>) {
        if (aligned16) {
            const float4 * x4 = (const float4 *)x;
            const int n4 = n >> 2;
            for (int j = lane_or_tid; j < n4; j += stride) {
                const float4 xv = x4[j];
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    const float4 yv = ((const float4 *)(y + iy * nb11))[j];
                    sum[iy] = fmaf(xv.x, yv.x, sum[iy]);
                    sum[iy] = fmaf(xv.y, yv.y, sum[iy]);
                    sum[iy] = fmaf(xv.z, yv.z, sum[iy]);
                    sum[iy] = fmaf(xv.w, yv.w, sum[iy]);
                }
            }
        } else {
            for (int j = lane_or_tid; j < n; j += stride) {
                const float xv = x[j];
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    sum[iy] = fmaf(xv, y[iy * nb11 + j], sum[iy]);
                }
            }
        }
    } else if constexpr (std::is_same_v<src_t, half>) {
        if (aligned16) {
            const uint4 * x8 = (const uint4 *)x;
            const int n8 = n >> 3;
            for (int j = lane_or_tid; j < n8; j += stride) {
                const uint4 raw = x8[j];
                const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                const float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
                const float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    const float4 * y4 = (const float4 *)(y + iy * nb11);
                    const float4 y0 = y4[2 * j + 0];
                    const float4 y1 = y4[2 * j + 1];
                    sum[iy] = fmaf(v0.x, y0.x, sum[iy]);
                    sum[iy] = fmaf(v0.y, y0.y, sum[iy]);
                    sum[iy] = fmaf(v1.x, y0.z, sum[iy]);
                    sum[iy] = fmaf(v1.y, y0.w, sum[iy]);
                    sum[iy] = fmaf(v2.x, y1.x, sum[iy]);
                    sum[iy] = fmaf(v2.y, y1.y, sum[iy]);
                    sum[iy] = fmaf(v3.x, y1.z, sum[iy]);
                    sum[iy] = fmaf(v3.y, y1.w, sum[iy]);
                }
            }
        } else {
            const half2 * x2 = (const half2 *)x;
            const int n2 = n >> 1;
            for (int j = lane_or_tid; j < n2; j += stride) {
                const float2 val = __half22float2(x2[j]);
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    const float2 yv = ((const float2 *)(y + iy * nb11))[j];
                    sum[iy] = fmaf(val.x, yv.x, sum[iy]);
                    sum[iy] = fmaf(val.y, yv.y, sum[iy]);
                }
            }
        }
    } else {
        if (aligned16) {
            const uint4 * x8 = (const uint4 *)x;
            const int n8 = n >> 3;
            for (int j = lane_or_tid; j < n8; j += stride) {
                const uint4 raw = x8[j];
                const float2 v0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&raw.x));
                const float2 v1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&raw.y));
                const float2 v2 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&raw.z));
                const float2 v3 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&raw.w));
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    const float4 * y4 = (const float4 *)(y + iy * nb11);
                    const float4 y0 = y4[2 * j + 0];
                    const float4 y1 = y4[2 * j + 1];
                    sum[iy] = fmaf(v0.x, y0.x, sum[iy]);
                    sum[iy] = fmaf(v0.y, y0.y, sum[iy]);
                    sum[iy] = fmaf(v1.x, y0.z, sum[iy]);
                    sum[iy] = fmaf(v1.y, y0.w, sum[iy]);
                    sum[iy] = fmaf(v2.x, y1.x, sum[iy]);
                    sum[iy] = fmaf(v2.y, y1.y, sum[iy]);
                    sum[iy] = fmaf(v3.x, y1.z, sum[iy]);
                    sum[iy] = fmaf(v3.y, y1.w, sum[iy]);
                }
            }
        } else {
            const nv_bfloat162 * x2 = (const nv_bfloat162 *)x;
            const int n2 = n >> 1;
            for (int j = lane_or_tid; j < n2; j += stride) {
                const float2 val = __bfloat1622float2(x2[j]);
#pragma unroll
                for (int iy = 0; iy < NY; ++iy) {
                    const float2 yv = ((const float2 *)(y + iy * nb11))[j];
                    sum[iy] = fmaf(val.x, yv.x, sum[iy]);
                    sum[iy] = fmaf(val.y, yv.y, sum[iy]);
                }
            }
        }
    }
}

template <typename src_t, int NY, int ROWS_PER_BLOCK>
static __global__ void k_simple_gemm_T_warp(
        int n, int nx, bool aligned16,
        const src_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ z,
        size_t nb01, size_t nb11, size_t nbd1) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int ix = blockIdx.x * ROWS_PER_BLOCK + warp_id;
    if (ix >= nx) {
        return;
    }
    float sum[NY] = {};
    simple_gemm_T_accum<src_t, NY>(n, lane_id, WARP_SIZE, aligned16, x + nb01 * ix, y, nb11, sum);
#pragma unroll
    for (int iy = 0; iy < NY; ++iy) {
        sum[iy] = warp_reduce_sum(sum[iy]);
        if (lane_id == 0) {
            z[iy * nbd1 + ix] = sum[iy];
        }
    }
}

template <typename src_t, int NY>
static __global__ void k_simple_gemm_T_block(
        int n, int nx, bool aligned16,
        const src_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ z,
        size_t nb01, size_t nb11, size_t nbd1) {
    const int ix = blockIdx.x;
    if (ix >= nx) {
        return;
    }
    float sum[NY] = {};
    simple_gemm_T_accum<src_t, NY>(n, threadIdx.x, blockDim.x, aligned16, x + nb01 * ix, y, nb11, sum);
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int nwarps  = blockDim.x / WARP_SIZE;
    __shared__ float tmp[32][NY];
#pragma unroll
    for (int iy = 0; iy < NY; ++iy) {
        sum[iy] = warp_reduce_sum(sum[iy]);
        if (lane_id == 0) {
            tmp[warp_id][iy] = sum[iy];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int iy = 0; iy < NY; ++iy) {
            float s = lane_id < nwarps ? tmp[lane_id][iy] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane_id == 0) {
                z[iy * nbd1 + ix] = s;
            }
        }
    }
}

template <typename src_t, int NY>
static void launch_simple_gemm_T_ny(
        int n, int nx, int nsm,
        const src_t * x, const float * y, float * z,
        size_t nb01, size_t nb11, size_t nbd1, cudaStream_t stream) {
    constexpr int vec_elems = std::is_same_v<src_t, float> ? 4 : 8;
    const bool aligned16 =
        (((uintptr_t)x & 15) == 0) &&
        (((uintptr_t)y & 15) == 0) &&
        (n % vec_elems == 0) &&
        (nx == 1 || ((nb01 * sizeof(src_t)) & 15) == 0) &&
        (NY == 1 || ((nb11 * sizeof(float)) & 15) == 0);
    const bool use_block_gemm =
        (nx < 2 * nsm) ||
        (n >= 1024 && (nx <= 256 || (nx <= 512 && nsm >= 64)));
    if (!use_block_gemm) {
        constexpr int ROWS_PER_BLOCK = 2;
        const int blocks = (nx + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        k_simple_gemm_T_warp<src_t, NY, ROWS_PER_BLOCK><<<blocks, ROWS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
                n, nx, aligned16, x, y, z, nb01, nb11, nbd1);
    } else {
        // Keep high warp occupancy across SMs for medium row counts (e.g. nx=64, 128, 256, 512)
        // where 2-row warp-per-row launches starve 38-68 SMs (e.g. 128 blocks x 2 warps = 3.8 warps/SM on 3080).
        const int nwarps =
            (nx <= 16 && n >= 1024) ? 16 :
            (nx <= nsm && n >= 1024) ? 8 :
            (nx <= 256 && n >= 1024) ? 4 :
            2;
        k_simple_gemm_T_block<src_t, NY><<<nx, nwarps * WARP_SIZE, 0, stream>>>(
                n, nx, aligned16, x, y, z, nb01, nb11, nbd1);
    }
}

template <typename src_t, int NY>
static __global__ void k_simple_gemm_T_block_pair(
        int n, int nx0, int nx1, bool aligned16_0, bool aligned16_1,
        const src_t * __restrict__ x0, const src_t * __restrict__ x1,
        const float * __restrict__ y,
        float * __restrict__ z0, float * __restrict__ z1,
        size_t nb01_0, size_t nb01_1, size_t nb11, size_t nbd1_0, size_t nbd1_1) {
    const int b = blockIdx.x;
    const bool second = b >= nx0;
    const int ix = second ? (b - nx0) : b;
    if (second && ix >= nx1) {
        return;
    }
    const src_t * x_row = second ? (x1 + nb01_1 * ix) : (x0 + nb01_0 * ix);
    const bool aligned16 = second ? aligned16_1 : aligned16_0;
    float * z_out = second ? z1 : z0;
    const size_t nbd1 = second ? nbd1_1 : nbd1_0;

    float sum[NY] = {};
    simple_gemm_T_accum<src_t, NY>(n, threadIdx.x, blockDim.x, aligned16, x_row, y, nb11, sum);
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int nwarps  = blockDim.x / WARP_SIZE;
    __shared__ float tmp[32][NY];
#pragma unroll
    for (int iy = 0; iy < NY; ++iy) {
        sum[iy] = warp_reduce_sum(sum[iy]);
        if (lane_id == 0) {
            tmp[warp_id][iy] = sum[iy];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int iy = 0; iy < NY; ++iy) {
            float s = lane_id < nwarps ? tmp[lane_id][iy] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane_id == 0) {
                z_out[iy * nbd1 + ix] = s;
            }
        }
    }
}

template <typename src_t, int NY>
static void launch_simple_gemm_T_pair_ny(
        int n, int nx0, int nx1, int nsm,
        const src_t * x0, const src_t * x1, const float * y,
        float * z0, float * z1,
        size_t nb01_0, size_t nb01_1, size_t nb11, size_t nbd1_0, size_t nbd1_1,
        cudaStream_t stream) {
    constexpr int vec_elems = std::is_same_v<src_t, float> ? 4 : 8;
    const bool y_ok = (((uintptr_t)y & 15) == 0) && (n % vec_elems == 0) &&
                      (NY == 1 || ((nb11 * sizeof(float)) & 15) == 0);
    const bool aligned16_0 = y_ok && (((uintptr_t)x0 & 15) == 0) &&
                             (nx0 == 1 || ((nb01_0 * sizeof(src_t)) & 15) == 0);
    const bool aligned16_1 = y_ok && (((uintptr_t)x1 & 15) == 0) &&
                             (nx1 == 1 || ((nb01_1 * sizeof(src_t)) & 15) == 0);
    const int total_nx = nx0 + nx1;
    const int nwarps =
        (total_nx <= 16 && n >= 1024) ? 16 :
        (total_nx <= nsm && n >= 1024) ? 8 :
        (total_nx <= 264 && n >= 1024) ? 4 :
        2;
    k_simple_gemm_T_block_pair<src_t, NY><<<total_nx, nwarps * WARP_SIZE, 0, stream>>>(
            n, nx0, nx1, aligned16_0, aligned16_1, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1);
}

template <typename src_t>
static void launch_simple_gemm_T_pair(
        int n, int nx0, int nx1, int ny, int nsm,
        const src_t * x0, const src_t * x1, const float * y,
        float * z0, float * z1,
        size_t nb01_0, size_t nb01_1, size_t nb11, size_t nbd1_0, size_t nbd1_1,
        cudaStream_t stream) {
    switch (ny) {
        case 1: launch_simple_gemm_T_pair_ny<src_t, 1>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 2: launch_simple_gemm_T_pair_ny<src_t, 2>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 3: launch_simple_gemm_T_pair_ny<src_t, 3>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 4: launch_simple_gemm_T_pair_ny<src_t, 4>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 5: launch_simple_gemm_T_pair_ny<src_t, 5>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 6: launch_simple_gemm_T_pair_ny<src_t, 6>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 7: launch_simple_gemm_T_pair_ny<src_t, 7>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        case 8: launch_simple_gemm_T_pair_ny<src_t, 8>(n, nx0, nx1, nsm, x0, x1, y, z0, z1, nb01_0, nb01_1, nb11, nbd1_0, nbd1_1, stream); break;
        default: GGML_ABORT("launch_simple_gemm_T_pair: unsupported ny=%d", ny);
    }
}

template <typename src_t>
static void launch_simple_gemm_T(
        int n, int nx, int ny, int nsm,
        const src_t * x, const float * y, float * z,
        size_t nb01, size_t nb11, size_t nbd1, cudaStream_t stream) {
    switch (ny) {
        case 1: launch_simple_gemm_T_ny<src_t, 1>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 2: launch_simple_gemm_T_ny<src_t, 2>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 3: launch_simple_gemm_T_ny<src_t, 3>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 4: launch_simple_gemm_T_ny<src_t, 4>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 5: launch_simple_gemm_T_ny<src_t, 5>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 6: launch_simple_gemm_T_ny<src_t, 6>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 7: launch_simple_gemm_T_ny<src_t, 7>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        case 8: launch_simple_gemm_T_ny<src_t, 8>(n, nx, nsm, x, y, z, nb01, nb11, nbd1, stream); break;
        default: GGML_ABORT("launch_simple_gemm_T: unsupported ny=%d", ny);
    }
}
static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type src0_type>
static void ggml_cuda_mul_mat_batched_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<src0_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(src0->type == src0_type);
    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    ctx.cublas_handle(ctx.device, main_stream);

    float * dst_ddf = (float *) dst->data;
    const size_t ts_src1 = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == ts_src1);
    int64_t s11 = nb11 / ts_src1;
    int64_t s12 = nb12 / ts_src1;
    int64_t s13 = nb13 / ts_src1;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // Handle src0
    src0_ptr = (const cuda_t *) src0->data;

    // Handle src1 - convert if necessary
    if (src1->type == src0_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        // Convert src1 to target type using traits conversion functions
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_alloc.alloc(ne_src1);

        const auto convert_func = traits::get_nc_converter(src1->type);
        GGML_ASSERT(convert_func != nullptr);
        convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
        src1_ptr = src1_alloc.get();
        s11 = ne10;
        s12 = ne11*s11;
        s13 = ne12*s12;

        is_src1_cont_2 = true;
    }

    // Setup destination buffer
    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_t;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();
    const float alpha_f32 = 1.0f;
    const float beta_f32 = 0.0f;

    if (dst->op_params[0] == GGML_PREC_DEFAULT) {
        if constexpr (src0_type == GGML_TYPE_F32) {
            dst_t = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_t = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    } else {
        dst_t = (char *) dst_ddf;
        cu_compute_type = CUBLAS_COMPUTE_32F;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11000
        if (dst->op_params[0] == GGML_PREC_F32) cu_compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#endif
        cu_data_type = CUDA_R_32F;
        alpha = &alpha_f32;
        beta = &beta_f32;
    }

    int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        //printf("Using cublasGemmStridedBatchedEx for %s\n", dst->name);
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, nb01/nb00, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11,       smb,     // strideB
                beta,     dst_t, cu_data_type,   ne0,       ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        //printf("Using cublasGemmBatchedEx for %s\n", dst->name);
        //printf("    src0: %ld x %ld x %ld x %ld; %zu x %zu x %zu x %zu\n",src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
        //printf("    src1: %ld x %ld x %ld x %ld; %zu x %zu x %zu x %zu\n",src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3], src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        size_t src1_stride_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        dim3 block_dims(threads_x, threads_y);

        dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_t,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                nb02, nb03,
                (src1->type == src0_type) ? nb12 : s12*src1_stride_size,
                (src1->type == src0_type) ? nb13 : s13*src1_stride_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, nb01/nb00,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (dst->op_params[0] == GGML_PREC_DEFAULT && cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, 1, main_stream);
    }
}

static void ggml_cuda_mul_mat_batched_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (dst->op_params[0] == GGML_PREC_F32 && src0->type != GGML_TYPE_F32) {
        // A full-F32 request must not round F32 activations to the weight's
        // half type before GEMM. Convert the weight source to F32 instead,
        // preserving its broadcast/strided geometry and the original input.
        const auto convert = batched_mul_mat_traits<GGML_TYPE_F32>::get_nc_converter(src0->type);
        GGML_ASSERT(convert != nullptr);
        ggml_cuda_pool_alloc<float> weight_f32(ctx.pool(), ggml_nelements(src0));
        const size_t element_bytes = ggml_type_size(src0->type);
        convert(src0->data, weight_f32.get(), src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[1]/element_bytes, src0->nb[2]/element_bytes, src0->nb[3]/element_bytes, ctx.stream());
        auto weight = *src0;
        weight.type = GGML_TYPE_F32;
        weight.data = weight_f32.get();
        weight.nb[0] = sizeof(float);
        for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) weight.nb[dim] = weight.nb[dim-1]*weight.ne[dim-1];
        ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F32>(ctx, &weight, src1, dst);
        return;
    }
    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32);

    switch (src0->type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("Unsupported type");
    }
}

struct ggml_cuda_q8_1_cache_slot {
    void *       buf               = nullptr;
    const char * src_ptr           = nullptr;
    size_t       src_bytes         = 0;
    int64_t      ne0               = 0;
    int64_t      nrows             = 0;
    int64_t      ne0_padded        = 0;
    uint64_t     last_use          = 0;
    int          produced_node_beg = -1;
    int          produced_node_end = -1;
    bool         valid             = false;
};

struct ggml_cuda_mmq_q8_1_cache_slot {
    void *             buf        = nullptr;
    const char *       src_ptr    = nullptr;
    size_t             src_bytes  = 0;
    int64_t            ne0        = 0;
    int64_t            ne1        = 0;
    size_t             nb1        = 0;
    int64_t            ne0_padded = 0;
    mmq_q8_1_ds_layout ds_layout  = MMQ_Q8_1_DS_LAYOUT_D4;
    uint64_t           last_use   = 0;
    bool               valid      = false;
};

struct ggml_cuda_q8_1_cache {
    static constexpr int    NUM_SLOTS           = 4;
    static constexpr size_t SLOT_BYTES          = 128 * 1024;
    static constexpr int    NUM_MMQ_SLOTS       = 2;
    static constexpr size_t MAX_MMQ_TOTAL_BYTES = 32u * 1024u * 1024u;
    ggml_cuda_q8_1_cache_slot     slots[NUM_SLOTS];
    ggml_cuda_mmq_q8_1_cache_slot mmq_slots[NUM_MMQ_SLOTS];
    size_t   mmq_slot_bytes = 0;
    int      mmq_num_slots  = 0;
    int      device  = -1;
    uint64_t use_seq = 0;
    bool     ready   = false;
    bool     active  = false;

    void ensure_allocated(int dev) {
        if (ready) return;
        device = dev;
        ggml_cuda_set_device(dev);
        void * mem = nullptr;
        cudaError_t err = cudaMalloc(&mem, SLOT_BYTES * NUM_SLOTS);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        for (int s = 0; s < NUM_SLOTS; ++s) {
            slots[s].buf = (char *)mem + s * SLOT_BYTES;
        }
        ready = true;
    }

    void reset() {
        for (int s = 0; s < NUM_SLOTS; ++s) {
            slots[s].valid             = false;
            slots[s].produced_node_beg = -1;
            slots[s].produced_node_end = -1;
        }
        for (int s = 0; s < NUM_MMQ_SLOTS; ++s) {
            mmq_slots[s].valid = false;
        }
        use_seq = 0;
    }

    void invalidate_range(const void * ptr, size_t bytes, int skip_node = -1) {
        if (!ptr || bytes == 0) return;
        const char * w_beg = (const char *)ptr;
        const char * w_end = w_beg + bytes;
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if (!slots[s].valid) continue;
            if (skip_node >= 0 &&
                skip_node >= slots[s].produced_node_beg &&
                skip_node <= slots[s].produced_node_end) {
                continue;
            }
            const char * s_beg = slots[s].src_ptr;
            const char * s_end = s_beg + slots[s].src_bytes;
            if (w_beg < s_end && s_beg < w_end) {
                slots[s].valid             = false;
                slots[s].produced_node_beg = -1;
                slots[s].produced_node_end = -1;
            }
        }
        for (int s = 0; s < mmq_num_slots; ++s) {
            if (!mmq_slots[s].valid) continue;
            const char * s_beg = mmq_slots[s].src_ptr;
            const char * s_end = s_beg + mmq_slots[s].src_bytes;
            if (w_beg < s_end && s_beg < w_end) {
                mmq_slots[s].valid = false;
            }
        }
    }

    void clear_produced_node(int node_idx) {
        if (node_idx < 0) return;
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if (slots[s].produced_node_end == node_idx) {
                slots[s].produced_node_beg = -1;
                slots[s].produced_node_end = -1;
            }
        }
    }

    void destroy() {
        if (ready && slots[0].buf) {
            ggml_cuda_set_device(device);
            (void)cudaFree(slots[0].buf);
        }
        for (int s = 0; s < NUM_SLOTS; ++s) {
            slots[s].buf               = nullptr;
            slots[s].valid             = false;
            slots[s].produced_node_beg = -1;
            slots[s].produced_node_end = -1;
        }
        for (int s = 0; s < NUM_MMQ_SLOTS; ++s) {
            mmq_slots[s].buf   = nullptr;
            mmq_slots[s].valid = false;
        }
        mmq_slot_bytes = 0;
        mmq_num_slots  = 0;
        ready  = false;
        active = false;
    }
};

static std::mutex ggml_cuda_q8_1_cache_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, std::unique_ptr<ggml_cuda_q8_1_cache>> ggml_cuda_q8_1_caches;

static bool ggml_cuda_q8_1_cache_enabled() {
    static const bool disabled = []() {
        const char * env = std::getenv("ESE_CUDA_DISABLE_Q8_1_CACHE");
        return env != nullptr && env[0] != '\0' && strcmp(env, "0") != 0;
    }();
    return !disabled;
}

static ggml_cuda_q8_1_cache * ggml_cuda_q8_1_cache_get(const ggml_backend_cuda_context & ctx, bool create) {
    if (!ggml_cuda_q8_1_cache_enabled()) return nullptr;
    std::lock_guard<std::mutex> lock(ggml_cuda_q8_1_cache_mutex);
    auto it = ggml_cuda_q8_1_caches.find(&ctx);
    if (it != ggml_cuda_q8_1_caches.end()) {
        return it->second.get();
    }
    if (!create) return nullptr;
    auto cache = std::make_unique<ggml_cuda_q8_1_cache>();
    ggml_cuda_q8_1_cache * ptr = cache.get();
    ggml_cuda_q8_1_caches.emplace(&ctx, std::move(cache));
    return ptr;
}

static void ggml_cuda_q8_1_cache_prepare(ggml_backend_cuda_context & ctx) {
    ggml_cuda_q8_1_cache * cache = ggml_cuda_q8_1_cache_get(ctx, true);
    if (cache) {
        cache->ensure_allocated(ctx.device);
    }
}

static void ggml_cuda_q8_1_cache_destroy(const ggml_backend_cuda_context & ctx) {
    std::unique_ptr<ggml_cuda_q8_1_cache> owned;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_q8_1_cache_mutex);
        auto it = ggml_cuda_q8_1_caches.find(&ctx);
        if (it == ggml_cuda_q8_1_caches.end()) return;
        owned = std::move(it->second);
        ggml_cuda_q8_1_caches.erase(it);
    }
    if (owned) {
        owned->destroy();
    }
}

static size_t ggml_cuda_tensor_byte_span(const ggml_tensor * t) {
    if (!t || !t->data) return 0;
    size_t span = ggml_nbytes(t);
    if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
        const size_t elem_bytes = ggml_row_size(t->type, t->ne[0]);
        const size_t strided_span = elem_bytes
            + (size_t)(t->ne[1] - 1) * t->nb[1]
            + (size_t)(t->ne[2] - 1) * t->nb[2]
            + (size_t)(t->ne[3] - 1) * t->nb[3];
        if (strided_span > span) span = strided_span;
    }
    return span;
}

static void ggml_cuda_q8_1_cache_invalidate_node(ggml_cuda_q8_1_cache & cache, const ggml_tensor * t, int node_idx) {
    if (!t || ggml_is_noop(t)) return;
    cache.invalidate_range(t->data, ggml_cuda_tensor_byte_span(t), node_idx);
    if (t->op == GGML_OP_CPY && t->src[1]) {
        cache.invalidate_range(t->src[1]->data, ggml_cuda_tensor_byte_span(t->src[1]), node_idx);
    } else if (t->op == GGML_OP_SET_ROWS && t->src[2]) {
        cache.invalidate_range(t->src[2]->data, ggml_cuda_tensor_byte_span(t->src[2]), node_idx);
    } else if (t->op == GGML_OP_SSM_CONV && t->src[0]) {
        cache.invalidate_range(t->src[0]->data, ggml_cuda_tensor_byte_span(t->src[0]), node_idx);
        if (t->op_params[0] == 2 && t->src[4]) {
            cache.invalidate_range(t->src[4]->data, ggml_cuda_tensor_byte_span(t->src[4]), node_idx);
        }
    } else if (t->op == GGML_OP_DELTA_NET) {
        if ((t->op_params[2] == -1 || t->op_params[2] == -2) && t->src[5]) {
            cache.invalidate_range(t->src[5]->data, ggml_cuda_tensor_byte_span(t->src[5]), node_idx);
            if (t->op_params[2] == -2 && t->src[7]) {
                cache.invalidate_range(t->src[7]->data, ggml_cuda_tensor_byte_span(t->src[7]), node_idx);
            }
        } else if (t->src[6]) {
            cache.invalidate_range(t->src[6]->data, ggml_cuda_tensor_byte_span(t->src[6]), node_idx);
        }
    }
    cache.clear_produced_node(node_idx);
}

struct ggml_cuda_q8_1_cache_scope {
    ggml_cuda_q8_1_cache *     cache = nullptr;
    ggml_cuda_pool_alloc<char> mmq_pool_buf;

    explicit ggml_cuda_q8_1_cache_scope(
            ggml_backend_cuda_context & ctx,
            const ggml_cgraph * cgraph = nullptr,
            bool allow_mmq_cache = false)
        : mmq_pool_buf(ctx.pool()) {
        cache = ggml_cuda_q8_1_cache_get(ctx, false);
        if (cache && cache->ready) {
            cache->reset();
            cache->active = true;
            if (allow_mmq_cache && cgraph != nullptr) {
                init_mmq_slots(ctx, cgraph);
            }
        } else {
            cache = nullptr;
        }
    }

    void init_mmq_slots(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
        static const bool disable_prefill_cache = []() {
            const char * env = std::getenv("ESE_CUDA_DISABLE_PREFILL_Q8_1_CACHE");
            return env != nullptr && env[0] != '\0' && strcmp(env, "0") != 0;
        }();
        if (disable_prefill_cache) return;

        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const int mmvq_max_bs = ggml_cuda_mmvq_max_batch_size(cc);
        const size_t pad_tail = (size_t) get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);

        std::unordered_map<const void *, int> seen_src1;
        size_t max_reused_bytes = 0;
        for (int k = 0; k < cgraph->n_nodes; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1]) continue;
            if (n->op_params[0] != GGML_PREC_DEFAULT) continue;
            const ggml_tensor * s0 = n->src[0];
            const ggml_tensor * s1 = n->src[1];
            if (!ggml_is_quantized(s0->type) || s1->type != GGML_TYPE_F32 || s1->data == nullptr) continue;
            if (s1->ne[2] != 1 || s1->ne[3] != 1 || s1->ne[1] <= mmvq_max_bs || !ggml_is_contiguous(s1)) continue;
            if (!ggml_cuda_should_use_mmq(s0->type, cc, s1->ne[1])) continue;
            if (ggml_cuda_can_mul_mat_nvfp4(s0, s1, cc)) continue;

            const int cnt = ++seen_src1[s1->data];
            if (cnt >= 2) {
                const int64_t ne10_padded = GGML_PAD(s1->ne[0], MATRIX_ROW_PADDING);
                const size_t q_bytes = (size_t)(ne10_padded / QK8_1) * sizeof(block_q8_1) * (size_t) s1->ne[1] + pad_tail;
                if (q_bytes <= ggml_cuda_q8_1_cache::MAX_MMQ_TOTAL_BYTES && q_bytes > max_reused_bytes) {
                    max_reused_bytes = q_bytes;
                }
            }
        }

        if (max_reused_bytes == 0) return;
        const size_t slot_bytes = (max_reused_bytes + 255u) & ~size_t(255u);
        const int n_slots = (slot_bytes * (size_t) ggml_cuda_q8_1_cache::NUM_MMQ_SLOTS <= ggml_cuda_q8_1_cache::MAX_MMQ_TOTAL_BYTES)
            ? ggml_cuda_q8_1_cache::NUM_MMQ_SLOTS : 1;
        try {
            char * base = mmq_pool_buf.alloc(slot_bytes * (size_t) n_slots);
            for (int s = 0; s < n_slots; ++s) {
                cache->mmq_slots[s].buf   = base + (size_t) s * slot_bytes;
                cache->mmq_slots[s].valid = false;
            }
            cache->mmq_slot_bytes = slot_bytes;
            cache->mmq_num_slots  = n_slots;
        } catch (const ggml_cuda_pool_allocation_error &) {
            // Gracefully skip prefill MMQ cache under tight pool memory budgets.
            cache->mmq_slot_bytes = 0;
            cache->mmq_num_slots  = 0;
        }
    }

    ~ggml_cuda_q8_1_cache_scope() {
        if (cache) {
            for (int s = 0; s < ggml_cuda_q8_1_cache::NUM_MMQ_SLOTS; ++s) {
                cache->mmq_slots[s].buf   = nullptr;
                cache->mmq_slots[s].valid = false;
            }
            cache->mmq_slot_bytes = 0;
            cache->mmq_num_slots  = 0;
            cache->reset();
            cache->active = false;
        }
    }

    void invalidate_range_nodes(const ggml_cgraph * cgraph, int i_beg, int i_end) {
        if (!cache) return;
        for (int k = i_beg; k <= i_end && k < cgraph->n_nodes; ++k) {
            ggml_cuda_q8_1_cache_invalidate_node(*cache, cgraph->nodes[k], k);
        }
    }
};

static bool ggml_cuda_has_upcoming_mmvq_consumer(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_tensor * dst) {
    if (!cgraph || !dst || !dst->data || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) return false;
    if (dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (dst->ne[0] <= 0 || (dst->ne[0] % MATRIX_ROW_PADDING) != 0) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int max_bs = ggml_cuda_mmvq_max_batch_size(cc);
    if (dst->ne[1] < 1 || dst->ne[1] > max_bs) return false;

    const char * d_beg = (const char *)dst->data;
    const char * d_end = d_beg + ggml_nbytes(dst);
    const int limit = std::min(cgraph->n_nodes, i + 24);
    for (int m = i + 1; m < limit; ++m) {
        const ggml_tensor * n = cgraph->nodes[m];
        if (!n || ggml_is_noop(n)) continue;
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
            n->src[1]->data == dst->data &&
            n->src[1]->ne[0] == dst->ne[0] &&
            n->src[1]->ne[1] == dst->ne[1] &&
            n->src[1]->ne[2] * n->src[1]->ne[3] == 1 &&
            n->op_params[0] == GGML_PREC_DEFAULT &&
            ggml_is_quantized(n->src[0]->type) &&
            ggml_cuda_mmvq_type_supported(n->src[0]->type)) {
            return true;
        }
        if ((n->op == GGML_OP_MOE_FUSED_UP_GATE || n->op == GGML_OP_FUSED_UP_GATE) &&
            n->src[0] && n->src[2] &&
            n->src[2]->data == dst->data &&
            n->src[2]->ne[0] == dst->ne[0] &&
            ggml_nrows(n->src[2]) == dst->ne[1] &&
            ggml_is_quantized(n->src[0]->type) &&
            ggml_cuda_mmvq_type_supported(n->src[0]->type)) {
            return true;
        }
        // Stop if this node overwrites dst->data.
        if (n->data) {
            const char * w_beg = (const char *)n->data;
            const char * w_end = w_beg + ggml_cuda_tensor_byte_span(n);
            if (w_beg < d_end && d_beg < w_end) return false;
        }
    }
    return false;
}

static int ggml_cuda_q8_1_cache_reserve_producer(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        ggml_cuda_q8_1_cache *& out_cache, void *& out_buf) {
    out_cache = nullptr;
    out_buf   = nullptr;
    ggml_cuda_q8_1_cache * cache = ggml_cuda_q8_1_cache_get(ctx, false);
    if (!cache || !cache->active || !cache->ready || !dst || !dst->data) return -1;
    const int64_t ne0 = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const int64_t ne0_padded = GGML_PAD(ne0, MATRIX_ROW_PADDING);
    const size_t quantized_size = (size_t)(ne0_padded / QK8_1) * sizeof(block_q8_1) * (size_t)nrows;
    if (quantized_size == 0 || quantized_size > ggml_cuda_q8_1_cache::SLOT_BYTES) return -1;
    cache->invalidate_range(dst->data, (size_t)ne0 * (size_t)nrows * sizeof(float));
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int s = 0; s < ggml_cuda_q8_1_cache::NUM_SLOTS; ++s) {
        if (!cache->slots[s].valid) {
            victim = s;
            break;
        }
        if (cache->slots[s].last_use < oldest) {
            oldest = cache->slots[s].last_use;
            victim = s;
        }
    }
    out_cache = cache;
    out_buf   = cache->slots[victim].buf;
    return victim;
}

static const ggml_tensor * ggml_cuda_find_upcoming_mmvq_reshaped_consumer(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int after_idx, const ggml_tensor * dst) {
    if (!cgraph || !dst || !dst->data || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) return nullptr;
    const int64_t total_ne = ggml_nelements(dst);
    if (total_ne <= 0) return nullptr;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int max_bs = ggml_cuda_mmvq_max_batch_size(cc);

    const char * d_beg = (const char *)dst->data;
    const char * d_end = d_beg + ggml_nbytes(dst);
    const int limit = std::min(cgraph->n_nodes, after_idx + 24);
    for (int m = after_idx + 1; m < limit; ++m) {
        const ggml_tensor * n = cgraph->nodes[m];
        if (!n || ggml_is_noop(n)) continue;
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
            n->src[1]->data == dst->data &&
            n->src[1]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(n->src[1]) &&
            n->src[1]->ne[2] * n->src[1]->ne[3] == 1 &&
            n->src[1]->ne[0] > 0 && (n->src[1]->ne[0] % MATRIX_ROW_PADDING) == 0 &&
            n->src[1]->ne[1] >= 1 && n->src[1]->ne[1] <= max_bs &&
            n->src[1]->ne[0] * n->src[1]->ne[1] == total_ne &&
            n->op_params[0] == GGML_PREC_DEFAULT &&
            ggml_is_quantized(n->src[0]->type) &&
            ggml_cuda_mmvq_type_supported(n->src[0]->type)) {
            return n->src[1];
        }
        if (n->data) {
            const char * w_beg = (const char *)n->data;
            const char * w_end = w_beg + ggml_cuda_tensor_byte_span(n);
            if (w_beg < d_end && d_beg < w_end) return nullptr;
        }
    }
    return nullptr;
}

static void ggml_cuda_q8_1_cache_commit_producer(
        ggml_cuda_q8_1_cache * cache, int slot_idx, const ggml_tensor * dst,
        int node_idx_beg, int node_idx_end = -1) {
    if (!cache || slot_idx < 0 || !dst) return;
    if (node_idx_end < 0) node_idx_end = node_idx_beg;
    auto & slot = cache->slots[slot_idx];
    const int64_t ne0 = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    slot.src_ptr           = (const char *)dst->data;
    slot.src_bytes         = (size_t)ne0 * (size_t)nrows * sizeof(float);
    slot.ne0               = ne0;
    slot.nrows             = nrows;
    slot.ne0_padded        = GGML_PAD(ne0, MATRIX_ROW_PADDING);
    slot.last_use          = ++cache->use_seq;
    slot.produced_node_beg = node_idx_beg;
    slot.produced_node_end = node_idx_end;
    slot.valid             = true;
}

static __global__ void k_strided_scaled_silu_quantize_q8_1(
        const char * __restrict__ src, void * __restrict__ vy,
        const int64_t ne0, const int64_t ne0_padded, const size_t nb01, const float scale) {
    const int64_t ix0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (ix0 >= ne0_padded) {
        return;
    }
    const int64_t ix1 = blockIdx.y;
    const int64_t i_padded = ix1 * ne0_padded + ix0;
    block_q8_1 * y = (block_q8_1 *)vy;
    const int64_t ib  = i_padded / QK8_1;
    const int64_t iqs = i_padded % QK8_1;

    float xi = 0.0f;
    if (ix0 < ne0) {
        const float x = ((const float *)(src + ix1 * nb01))[ix0] * scale;
        xi = x / (1.0f + expf(-x));
    }
    float amax = fabsf(xi);
    float sum  = xi;
    amax = warp_reduce_max(amax);
    sum  = warp_reduce_sum(sum);

    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
    y[ib].qs[iqs] = q;
    if (iqs == 0) {
        reinterpret_cast<half &>(y[ib].ds.x) = d;
        reinterpret_cast<half &>(y[ib].ds.y) = sum;
    }
}

static int ggml_cuda_try_fuse_cont_scale_silu_mmvq(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool has_cont = true) {
    static const bool batch_vectors = std::getenv("ESE_CUDA_DENSE_BATCH_VECTOR") != nullptr;
    const int min_nodes = has_cont ? 3 : 2;
    if (batch_vectors || !cgraph || i + min_nodes >= cgraph->n_nodes) return -1;

    const ggml_tensor * cont_node  = has_cont ? cgraph->nodes[i] : nullptr;
    const ggml_tensor * scale_node = cgraph->nodes[has_cont ? i + 1 : i];
    const ggml_tensor * silu_node  = cgraph->nodes[has_cont ? i + 2 : i + 1];
    if ((has_cont && !cont_node) || !scale_node || !silu_node) return -1;
    if (has_cont && cont_node->op != GGML_OP_CONT) return -1;
    if (scale_node->op != GGML_OP_SCALE || silu_node->op != GGML_OP_UNARY) return -1;
    if (has_cont && scale_node->src[0] != cont_node) return -1;
    if (silu_node->src[0] != scale_node) return -1;
    if ((ggml_unary_op)silu_node->op_params[0] != GGML_UNARY_OP_SILU) return -1;
    if (((cont_node ? cont_node->flags : 0) | scale_node->flags | silu_node->flags) & GGML_TENSOR_FLAG_OUTPUT) return -1;

    const ggml_tensor * src_strided = has_cont ? cont_node->src[0] : scale_node->src[0];
    if (!src_strided || src_strided->type != GGML_TYPE_F32 || silu_node->type != GGML_TYPE_F32) return -1;
    if (src_strided->ne[2] != 1 || src_strided->ne[3] != 1 || src_strided->nb[0] != sizeof(float)) return -1;
    if (!ggml_is_contiguous(silu_node)) return -1;

    float scale = 1.0f, bias = 0.0f;
    memcpy(&scale, (const float *)scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *)scale_node->op_params + 1, sizeof(float));
    if (bias != 0.0f) return -1;

    int mm_idx = has_cont ? i + 3 : i + 2;
    while (mm_idx < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[mm_idx])) ++mm_idx;
    if (mm_idx >= cgraph->n_nodes) return -1;

    ggml_tensor * mm_node = cgraph->nodes[mm_idx];
    if (!mm_node || mm_node->op != GGML_OP_MUL_MAT || mm_node->src[1] != silu_node) return -1;
    const ggml_tensor * src0 = mm_node->src[0];
    if (!src0 || !ggml_is_quantized(src0->type) || !ggml_cuda_mmvq_type_supported(src0->type)) return -1;
    if (src0->type == GGML_TYPE_F8_E4M3_KS || src0->type == GGML_TYPE_F8_E4M3_B128) return -1;
    if (mm_node->op_params[0] != GGML_PREC_DEFAULT || mm_node->type != GGML_TYPE_F32) return -1;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(mm_node)) return -1;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || silu_node->ne[2] != 1 || silu_node->ne[3] != 1) return -1;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (silu_node->ne[1] < 1 || silu_node->ne[1] > ggml_cuda_mmvq_max_batch_size(cc)) return -1;

    const auto on_ctx_dev = [&](const ggml_tensor * t) {
        if (!t) return false;
        const ggml_backend_buffer_t b = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
        if (!b || !ggml_backend_buffer_is_cuda(b) || ggml_backend_buft_is_cuda_split(b->buft)) return false;
        return ((const ggml_backend_cuda_buffer_context *)b->context)->device == ctx.device;
    };
    if (!on_ctx_dev(src_strided) || (has_cont && !on_ctx_dev(cont_node)) || !on_ctx_dev(scale_node) ||
        !on_ctx_dev(silu_node) || !on_ctx_dev(src0) || !on_ctx_dev(mm_node)) {
        return -1;
    }

    // Ensure cont_node, scale_node, and silu_node have no other readers in cgraph.
    for (int m = i + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * n = cgraph->nodes[m];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) continue;
            if (cont_node && src == cont_node && n == scale_node) continue;
            if (src == scale_node && n == silu_node)  continue;
            if (src == silu_node  && n == mm_node)    continue;
            if ((cont_node && src == cont_node) || src == scale_node || src == silu_node) return -1;
        }
    }

    const int64_t ne10 = silu_node->ne[0];
    const int64_t ne11 = silu_node->ne[1];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  quantized_size = (size_t)(ne10_padded / QK8_1) * sizeof(block_q8_1) * (size_t)ne11;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool(), quantized_size);
    const int64_t block_num_x = (ne10_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    k_strided_scaled_silu_quantize_q8_1<<<dim3((unsigned)block_num_x, (unsigned)ne11, 1), CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>(
            (const char *)src_strided->data, (void *)src1_quantized.get(),
            ne10, ne10_padded, src_strided->nb[1], scale);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_op_mul_mat_vec_q(ctx, src0, silu_node, mm_node,
            (const char *)src0->data, nullptr, src1_quantized.get(), (float *)mm_node->data,
            0, src0->ne[1], ne11, ne10_padded, stream);
    CUDA_CHECK(cudaGetLastError());
    return mm_idx;
}

static char * ggml_cuda_get_or_quantize_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        int64_t ne0,
        int64_t nrows,
        int64_t ne0_padded,
        size_t quantized_size,
        ggml_type type_x,
        cudaStream_t stream,
        ggml_cuda_pool_alloc<char> & fallback_alloc,
        bool allow_cache = true) {
    ggml_cuda_q8_1_cache * cache = allow_cache ? ggml_cuda_q8_1_cache_get(ctx, false) : nullptr;
    if (cache && cache->active && cache->ready &&
        stream == ctx.stream() &&
        src1->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src1) &&
        quantized_size <= ggml_cuda_q8_1_cache::SLOT_BYTES &&
        src1->data != nullptr &&
        ne0 > 0 && nrows > 0) {
        const char * src_ptr   = (const char *)src1->data;
        const size_t src_bytes = (size_t)ne0 * (size_t)nrows * sizeof(float);
        int victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (int s = 0; s < ggml_cuda_q8_1_cache::NUM_SLOTS; ++s) {
            auto & slot = cache->slots[s];
            if (slot.valid &&
                slot.src_ptr == src_ptr &&
                slot.ne0 == ne0 &&
                slot.nrows == nrows &&
                slot.ne0_padded == ne0_padded) {
                slot.last_use = ++cache->use_seq;
                return (char *)slot.buf;
            }
            if (!slot.valid) {
                if (oldest != 0) {
                    victim = s;
                    oldest = 0;
                }
            } else if (slot.last_use < oldest) {
                oldest = slot.last_use;
                victim = s;
            }
        }
        auto & slot = cache->slots[victim];
        quantize_row_q8_1_cuda((const float *)src1->data, slot.buf, ne0, nrows, 1, ne0_padded, type_x, stream);
        CUDA_CHECK(cudaGetLastError());
        slot.src_ptr    = src_ptr;
        slot.src_bytes  = src_bytes;
        slot.ne0        = ne0;
        slot.nrows      = nrows;
        slot.ne0_padded = ne0_padded;
        slot.last_use   = ++cache->use_seq;
        slot.valid      = true;
        return (char *)slot.buf;
    }

    char * dst_buf = fallback_alloc.alloc(quantized_size);
    quantize_row_q8_1_cuda((const float *)src1->data, (void *)dst_buf, ne0, nrows, 1, ne0_padded, type_x, stream);
    CUDA_CHECK(cudaGetLastError());
    return dst_buf;
}

static char * ggml_cuda_get_or_quantize_mmq_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        int64_t ne0,
        int64_t ne1,
        int64_t ne0_padded,
        size_t quantized_size,
        ggml_type type_x,
        cudaStream_t stream,
        ggml_cuda_pool_alloc<char> & fallback_alloc,
        bool allow_cache = true) {
    ggml_cuda_q8_1_cache * cache = allow_cache ? ggml_cuda_q8_1_cache_get(ctx, false) : nullptr;
    if (cache && cache->active && cache->mmq_num_slots > 0 &&
        stream == ctx.stream() &&
        src1->type == GGML_TYPE_F32 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src1) &&
        quantized_size <= cache->mmq_slot_bytes &&
        src1->data != nullptr &&
        ne0 > 0 && ne1 > 0) {
        const char * src_ptr   = (const char *) src1->data;
        const size_t nb1       = src1->nb[1];
        const size_t src_bytes = ggml_cuda_tensor_byte_span(src1);
        const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(type_x);
        int victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (int s = 0; s < cache->mmq_num_slots; ++s) {
            auto & slot = cache->mmq_slots[s];
            if (slot.valid &&
                slot.src_ptr == src_ptr &&
                slot.ne0 == ne0 &&
                slot.ne1 == ne1 &&
                slot.nb1 == nb1 &&
                slot.ne0_padded == ne0_padded &&
                slot.ds_layout == ds_layout) {
                slot.last_use = ++cache->use_seq;
                return (char *) slot.buf;
            }
            if (!slot.valid) {
                if (oldest != 0) {
                    victim = s;
                    oldest = 0;
                }
            } else if (slot.last_use < oldest) {
                oldest = slot.last_use;
                victim = s;
            }
        }
        auto & slot = cache->mmq_slots[victim];
        quantize_mmq_q8_1_cuda((const float *) src1->data, slot.buf, ne0, ne1, 1, ne0_padded, type_x, stream);
        CUDA_CHECK(cudaGetLastError());
        slot.src_ptr    = src_ptr;
        slot.src_bytes  = src_bytes;
        slot.ne0        = ne0;
        slot.ne1        = ne1;
        slot.nb1        = nb1;
        slot.ne0_padded = ne0_padded;
        slot.ds_layout  = ds_layout;
        slot.last_use   = ++cache->use_seq;
        slot.valid      = true;
        return (char *) slot.buf;
    }

    char * dst_buf = fallback_alloc.alloc(quantized_size);
    quantize_mmq_q8_1_cuda((const float *) src1->data, dst_buf, ne0, ne1, 1, ne0_padded, type_x, stream);
    CUDA_CHECK(cudaGetLastError());
    return dst_buf;
}

static int ggml_cuda_mul_mat_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cgraph * cgraph, int node_n, bool is_gemv) {

    auto stream = ctx.stream();

    auto fusion = ctx.fusion && src1->ne[1] == 1;

    auto ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    auto nb10_padded = ne10_padded*sizeof(block_q8_1)/QK8_1;
    auto quantized_size = nb10_padded*ggml_nrows(src1);
    if (!is_gemv) {
        quantized_size += get_mmq_x_max_host(ggml_cuda_info().devices[ctx.device].cc)*sizeof(block_q8_1_mmq);
    }
    ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
    char * src1_quantized_ptr = nullptr;
    if (is_gemv) {
        src1_quantized_ptr = ggml_cuda_get_or_quantize_q8_1(
                ctx, src1, src1->ne[0], src1->ne[1] * src1->ne[2], ne10_padded, quantized_size,
                src0->type, stream, src1_quantized, cgraph != nullptr);

        // The code below handles the case when Q, K, V have a bias applied after the respective matrix multiplication.
        // In that case the graph contains mul_mat(Q) -> mul_mat(K) -> mul_mat(V) -> add(Q) -> add(K) -> add(V)
        if (fusion && cgraph && node_n + 5 < cgraph->n_nodes &&
            cgraph->nodes[node_n+1]->op == GGML_OP_MUL_MAT &&
            cgraph->nodes[node_n+2]->op == GGML_OP_MUL_MAT &&
            ggml_cuda_mmvq_type_supported(cgraph->nodes[node_n+1]->src[0]->type) &&
            ggml_cuda_mmvq_type_supported(cgraph->nodes[node_n+2]->src[0]->type) &&
            cgraph->nodes[node_n+3]->op == GGML_OP_ADD &&
            cgraph->nodes[node_n+4]->op == GGML_OP_ADD &&
            cgraph->nodes[node_n+5]->op == GGML_OP_ADD &&
            cgraph->nodes[node_n+0] == cgraph->nodes[node_n+3]->src[0] &&
            cgraph->nodes[node_n+1] == cgraph->nodes[node_n+4]->src[0] &&
            cgraph->nodes[node_n+2] == cgraph->nodes[node_n+5]->src[0]) {
            for (int i = 0; i < 3; ++i) {
                auto src0_i = cgraph->nodes[node_n+i]->src[0];
                ggml_cuda_op_mul_mat_vec_q_biased(ctx, src0_i, src1, cgraph->nodes[node_n+i], cgraph->nodes[node_n+i+3]->src[1],
                        (const char *)src0_i->data, nullptr, src1_quantized_ptr, (float *)cgraph->nodes[node_n+i]->data,
                        0, src0_i->ne[1], src1->ne[1], ne10_padded, stream);
                CUDA_CHECK(cudaGetLastError());
            }
            node_n += 5;
        } else if (fusion && cgraph && node_n + 1 < cgraph->n_nodes &&
                   cgraph->nodes[node_n+1]->op == GGML_OP_ADD &&
                   dst == cgraph->nodes[node_n+1]->src[0] &&
                   dst->ne[0] == cgraph->nodes[node_n+1]->src[1]->ne[0] &&
                   cgraph->nodes[node_n+1]->src[1]->type == GGML_TYPE_F32 &&
                   ggml_nrows(cgraph->nodes[node_n+1]->src[1]) == 1) {
            // We have a bias applied after the matrix multiplication and we can fuse it
            ggml_cuda_op_mul_mat_vec_q_biased(ctx, dst->src[0], src1, cgraph->nodes[node_n+1], cgraph->nodes[node_n+1]->src[1],
                 (const char *)dst->src[0]->data, nullptr, src1_quantized_ptr, (float *)cgraph->nodes[node_n+1]->data,
                 0, dst->src[0]->ne[1], src1->ne[1], ne10_padded, stream);
            ++node_n;
        } else {
            ggml_cuda_op_mul_mat_vec_q(ctx, src0, src1, dst, (const char *)src0->data, nullptr, src1_quantized_ptr, (float *)dst->data,
                    0, src0->ne[1], src1->ne[1], ne10_padded, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        src1_quantized_ptr = ggml_cuda_get_or_quantize_mmq_q8_1(
                ctx, src1, src1->ne[0], src1->ne[1], ne10_padded, quantized_size,
                src0->type, stream, src1_quantized, cgraph != nullptr);

        ggml_cuda_op_mul_mat_q(ctx, src0, src1, dst, (const char *)src0->data, nullptr, src1_quantized_ptr, (float *)dst->data,
                0, src0->ne[1], src1->ne[1], ne10_padded, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!cgraph) return node_n;

    const char * src1_beg = (const char *) src1->data;
    const char * src1_end = src1_beg + ggml_cuda_tensor_byte_span(src1);
    while (node_n + 1 < cgraph->n_nodes) {
        dst = cgraph->nodes[node_n+1];
        if (ggml_is_empty(dst) || dst->op == GGML_OP_RESHAPE || dst->op == GGML_OP_TRANSPOSE || dst->op == GGML_OP_VIEW
                               || dst->op == GGML_OP_PERMUTE || dst->op == GGML_OP_NONE) {
            ++node_n; continue;
        }
        const bool same_src1 = dst->src[1] == src1 || (dst->src[1] != nullptr &&
                dst->src[1]->data == src1->data &&
                dst->src[1]->type == src1->type &&
                dst->src[1]->ne[0] == src1->ne[0] &&
                dst->src[1]->ne[1] == src1->ne[1] &&
                dst->src[1]->ne[2] == src1->ne[2] &&
                dst->src[1]->ne[3] == src1->ne[3] &&
                dst->src[1]->nb[1] == src1->nb[1] &&
                ggml_is_contiguous(dst->src[1]));
        if (dst->op != GGML_OP_MUL_MAT || !same_src1 ||
                dst->op_params[0] != GGML_PREC_DEFAULT || !ggml_is_quantized(dst->src[0]->type) ||
                !ggml_is_contiguous(dst->src[0]) || !ggml_is_contiguous(dst)) break;
        if (!ggml_cuda_should_use_mmq(dst->src[0]->type, ggml_cuda_info().devices[ctx.device].cc, src1->ne[1])) break;
        if (!is_gemv && ggml_cuda_can_mul_mat_nvfp4(dst->src[0], src1, ggml_cuda_info().devices[ctx.device].cc)) break;
        if (!is_gemv && mmq_get_q8_1_ds_layout(src0->type) != mmq_get_q8_1_ds_layout(dst->src[0]->type)) break;
        const char * dst_beg = (const char *) dst->data;
        const char * dst_end = dst_beg + ggml_cuda_tensor_byte_span(dst);
        if (dst_beg < src1_end && src1_beg < dst_end) break;
        if (is_gemv) {
            if (fusion && node_n + 2 < cgraph->n_nodes &&
                cgraph->nodes[node_n+2]->op == GGML_OP_ADD &&
                dst == cgraph->nodes[node_n+2]->src[0] &&
                dst->ne[0] == cgraph->nodes[node_n+2]->src[1]->ne[0] &&
                cgraph->nodes[node_n+2]->src[1]->type == GGML_TYPE_F32 &&
                ggml_nrows(cgraph->nodes[node_n+2]->src[1]) == 1) {
                // We have a bias applied after the matrix multiplication and we can fuse it
                ggml_cuda_op_mul_mat_vec_q_biased(ctx, dst->src[0], src1, cgraph->nodes[node_n+2], cgraph->nodes[node_n+2]->src[1],
                        (const char *)dst->src[0]->data, nullptr, src1_quantized_ptr, (float *)cgraph->nodes[node_n+2]->data,
                        0, dst->src[0]->ne[1], src1->ne[1], ne10_padded, stream);
                ++node_n;
            } else {
                ggml_cuda_op_mul_mat_vec_q(ctx, dst->src[0], src1, dst, (const char *)dst->src[0]->data, nullptr, src1_quantized_ptr,
                        (float *)dst->data, 0, dst->src[0]->ne[1], src1->ne[1], ne10_padded, stream);
            }
        } else {
            ggml_cuda_op_mul_mat_q(ctx, dst->src[0], src1, dst, (const char *)dst->src[0]->data, nullptr, src1_quantized_ptr,
                    (float *)dst->data, 0, dst->src[0]->ne[1], src1->ne[1], ne10_padded, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        ++node_n;
    }

    return node_n;

}

template <typename src_t, int block_size = 256>
static __global__ void mul_mat_row(int n, const src_t * x, const char * input, char * output,
        size_t input_stride, size_t output_stride) {
    const float * y = (const float *)(input + blockIdx.x * input_stride);
    float * z = (float *)(output + blockIdx.x * output_stride);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += block_size) {
        float xi = ggml_cuda_cast<float, src_t>(x[i]);
        sum += xi * y[i];
    }
    sum = warp_reduce_sum(sum);
    if constexpr (block_size > WARP_SIZE) {
        __shared__ float tmp[block_size/WARP_SIZE];
        if (threadIdx.x % WARP_SIZE == 0) {
            tmp[threadIdx.x / WARP_SIZE] = sum;
        }
        __syncthreads();
        sum = threadIdx.x < block_size / WARP_SIZE ? tmp[threadIdx.x] : 0.0f;
        sum = warp_reduce_sum(sum);
    }
    if (threadIdx.x == 0) {
        z[0] = sum;
    }
}

static void mul_mat_1row(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, ggml_backend_cuda_context & ctx) {
    constexpr int kBlockSize = 256;
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    if (src0->type == GGML_TYPE_F16) {
        mul_mat_row<<<src1->ne[1], kBlockSize, 0, ctx.stream()>>>((int)src0->ne[0], (const half *)src0->data, (const char *)src1->data, (char *)dst->data, src1->nb[1], dst->nb[1]);
    }
    else if (src0->type == GGML_TYPE_BF16) {
        mul_mat_row<<<src1->ne[1], kBlockSize, 0, ctx.stream()>>>((int)src0->ne[0], (const nv_bfloat16 *)src0->data, (const char *)src1->data, (char *)dst->data, src1->nb[1], dst->nb[1]);
    }
    else if (src0->type == GGML_TYPE_F32) {
        mul_mat_row<<<src1->ne[1], kBlockSize, 0, ctx.stream()>>>((int)src0->ne[0], (const float *)src0->data, (const char *)src1->data, (char *)dst->data, src1->nb[1], dst->nb[1]);
    }
    else {
        GGML_ABORT("Fatal error");
    }
}

// Direct BF16-weight/F32-activation vocabulary projection. Four independent
// accumulators per lane keep the inner loop short; all accumulation and output
// stay F32, including on Turing. No full-sized F32 weight scratch is needed.
static __global__ void ese_bf16_head_f32(const uint16_t * weights, const float * input, float * output,
        int width, int rows, size_t input_stride, size_t output_stride) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const float * x = (const float *)((const char *)input + blockIdx.y * input_stride);
    const uint16_t * w = weights + size_t(row) * width;
    float a = 0, b = 0, c = 0, d = 0;
    for (int column = lane * 4; column < width; column += 128) {
        const uint2 packed = *(const uint2 *)(w + column);
        const float4 values = *(const float4 *)(x + column);
        a = fmaf(__uint_as_float(packed.x << 16), values.x, a);
        b = fmaf(__uint_as_float(packed.x & 0xffff0000u), values.y, b);
        c = fmaf(__uint_as_float(packed.y << 16), values.z, c);
        d = fmaf(__uint_as_float(packed.y & 0xffff0000u), values.w, d);
    }
    float sum = (a + b) + (c + d);
    sum = warp_reduce_sum(sum);
    if (lane == 0) ((float *)((char *)output + blockIdx.y * output_stride))[row] = sum;
}

template <typename weight_t, bool parallel = false>
static __global__ void explicit_float_projection(const char * weights, const char * input, char * output,
        int64_t width, int64_t rows, int64_t cols, int64_t batches2, int64_t batches3,
        size_t w1, size_t w2, size_t w3, size_t x1, size_t x2, size_t x3,
        size_t y1, size_t y2, size_t y3, int64_t repeat2, int64_t repeat3) {
    const int64_t index = parallel ? int64_t(blockIdx.x) * blockDim.y + threadIdx.y :
            int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * cols * batches2 * batches3) return;
    const int64_t row = index % rows, col = (index / rows) % cols;
    const int64_t b2 = (index / (rows * cols)) % batches2, b3 = index / (rows * cols * batches2);
    const weight_t * w = (const weight_t *)(weights + row * w1 + (b2 / repeat2) * w2 + (b3 / repeat3) * w3);
    const float * x = (const float *)(input + col * x1 + b2 * x2 + b3 * x3);
    double sum = 0.;
    for (int64_t k = parallel ? threadIdx.x : 0; k < width; k += parallel ? 32 : 1)
        sum += double(ggml_cuda_cast<float, weight_t>(w[k])) * double(x[k]);
    if constexpr (parallel) {
        // One warp owns an output dot. Double accumulation preserves the
        // cancellation-sensitive precision contract while coalescing loads
        // and spreading small row counts across enough blocks to use the GPU.
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset, 32);
    }
    if (!parallel || threadIdx.x == 0)
        ((float *)(output + col * y1 + b2 * y2 + b3 * y3))[row] = float(sum);
}

// Read original packed blocks in-place. No F32 weight matrix or quantized
// activation scratch is allocated, including for a complete vocabulary head.
template <ggml_type weight_type>
static __global__ void explicit_q6_projection(const char * weights, const char * input, char * output,
        int64_t width, int64_t rows, int64_t cols, int64_t batches2, int64_t batches3,
        size_t w1, size_t w2, size_t w3, size_t x1, size_t x2, size_t x3,
        size_t y1, size_t y2, size_t y3, int64_t repeat2, int64_t repeat3) {
    const int64_t index = int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (index >= rows * cols * batches2 * batches3) return;
    const int lane = threadIdx.x % 32;
    const int64_t row = index % rows, col = (index / rows) % cols;
    const int64_t b2 = (index / (rows * cols)) % batches2, b3 = index / (rows * cols * batches2);
    const char * w = weights + row * w1 + (b2 / repeat2) * w2 + (b3 / repeat3) * w3;
    const float * x = (const float *)(input + col * x1 + b2 * x2 + b3 * x3);
    double partial = 0;
    for (int column = lane; column < width; column += 32)
        partial += expert_f32_to_double(expert_f32_weight<weight_type>(w, column)) * expert_f32_to_double(x[column]);
    const double sum = expert_f32_reduce(partial);
    if (lane == 0) ((float *)(output + col * y1 + b2 * y2 + b3 * y3))[row] = expert_f64_to_float(sum);
}

static bool explicit_q6_layout(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y) {
    // Existing callers also request F32 accumulation. Keep their established
    // dispatch unless direct packed arithmetic is explicitly selected.
    static const bool enabled = [] {
        const char * direct = std::getenv("ESE_CUDA_Q6_DIRECT_F32");
        const char * qwen = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
        return (direct && std::strcmp(direct, "1") == 0) ||
               (qwen && std::strcmp(qwen, "1") == 0);
    }();
    const char * qwen = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
    const bool packed_type = w->type == GGML_TYPE_Q6_K ||
            (w->type == GGML_TYPE_IQ4_XS && qwen && std::strcmp(qwen, "1") == 0);
    return enabled && y->op_params[0] == GGML_PREC_F32 && packed_type &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
        w->ne[0] > 0 && w->ne[0] <= INT_MAX - 32 && w->ne[0] % QK_K == 0 &&
        w->nb[0] == ggml_type_size(w->type) && w->nb[1] >= ggml_row_size(w->type, w->ne[0]) &&
        x->nb[0] == sizeof(float) && y->nb[0] == sizeof(float) &&
        w->view_offs % 2 == 0 && w->nb[1] % 2 == 0 && w->nb[2] % 2 == 0 && w->nb[3] % 2 == 0 &&
        x->view_offs % 4 == 0 && x->nb[1] % 4 == 0 && x->nb[2] % 4 == 0 && x->nb[3] % 4 == 0 &&
        y->view_offs % 4 == 0 && y->nb[1] % 4 == 0 && y->nb[2] % 4 == 0 && y->nb[3] % 4 == 0 &&
        ggml_nelements(y) > 0 && ggml_nelements(y) <= int64_t(INT_MAX) * 4;
}

static void ggml_cuda_launch_explicit_projection(const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, bool scalar, int warps, cudaStream_t stream) {
    const int64_t count = ggml_nelements(dst);
    const dim3 grid(scalar ? (count + 127) / 128 : (count + warps - 1) / warps);
        const dim3 block = scalar ? dim3(128) : dim3(32, warps);
#define LAUNCH_EXPLICIT_FLOAT(type, parallel) explicit_float_projection<type, parallel><<<grid, block, 0, stream>>>( \
            (const char *)src0->data, (const char *)src1->data, (char *)dst->data, \
            src0->ne[0], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], \
            src0->nb[1], src0->nb[2], src0->nb[3], src1->nb[1], src1->nb[2], src1->nb[3], \
            dst->nb[1], dst->nb[2], dst->nb[3], src1->ne[2]/src0->ne[2], src1->ne[3]/src0->ne[3])
        if (scalar) {
            if (src0->type == GGML_TYPE_F32) { LAUNCH_EXPLICIT_FLOAT(float, false); }
            else if (src0->type == GGML_TYPE_BF16) { LAUNCH_EXPLICIT_FLOAT(nv_bfloat16, false); }
            else { LAUNCH_EXPLICIT_FLOAT(half, false); }
        } else {
            if (src0->type == GGML_TYPE_F32) { LAUNCH_EXPLICIT_FLOAT(float, true); }
            else if (src0->type == GGML_TYPE_BF16) { LAUNCH_EXPLICIT_FLOAT(nv_bfloat16, true); }
            else { LAUNCH_EXPLICIT_FLOAT(half, true); }
        }
#undef LAUNCH_EXPLICIT_FLOAT
        CUDA_CHECK(cudaGetLastError());

}

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
// Geometry alone changes: every output keeps the same lane products and
// double shuffle reduction. Keep plans bounded and process-local, so a new
// driver/backend build always recalibrates. The default remains four warps.
using ese_projection_key = std::array<int64_t, 4>;
static std::map<ese_projection_key, int> ese_projection_plans;
static bool ese_projection_autotune_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("ESE_CUDA_EXPLICIT_AUTOTUNE");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}
static bool ese_projection_tunable(const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    return dst->op == GGML_OP_MUL_MAT && dst->op_params[0] == GGML_PREC_F32 && w && x &&
        (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16) &&
        x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        w->op == GGML_OP_NONE && w->buffer && ggml_backend_buffer_is_cuda(w->buffer) &&
        w->ne[0] >= 1024 && w->ne[0] <= 65536 && w->ne[1] <= 256 &&
        w->ne[2] == 1 && w->ne[3] == 1 && x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst);
}
static ese_projection_key ese_projection_shape(int device, const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    return {device, w->type, w->ne[0], w->ne[1]};
}
static int ese_projection_warps(int device, const ggml_tensor * dst) {
    if (!ese_projection_autotune_enabled() || !ese_projection_tunable(dst)) return 4;
    std::lock_guard<std::mutex> lock(ggml_cuda_lock);
    const auto found = ese_projection_plans.find(ese_projection_shape(device, dst));
    return found == ese_projection_plans.end() ? 4 : found->second;
}
static void ese_projection_autotune(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    if (!ese_projection_autotune_enabled() || std::getenv("ESE_CUDA_SCALAR_EXPLICIT_PROJECTION")) return;
    // Do not allocate, synchronize or start a nested capture during another
    // backend's capture. Holding the existing lock prevents capture from
    // starting until this isolated calibration has released its scratch.
    std::lock_guard<std::mutex> lock(ggml_cuda_lock);
    if (ggml_cuda_lock_counter != 0) {
        // Freeze the reference choice for shapes first seen during a capture;
        // changing a plan later would leave an already cached graph stale.
        for (int n = 0; n < graph->n_nodes && ese_projection_plans.size() < 128; ++n)
            if (ese_projection_tunable(graph->nodes[n]))
                ese_projection_plans.emplace(ese_projection_shape(ctx.device, graph->nodes[n]), 4);
        return;
    }
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) return;
    for (int n = 0; n < graph->n_nodes; ++n) {
        const ggml_tensor * dst = graph->nodes[n];
        if (!ese_projection_tunable(dst) || !dst->src[0]->data || ese_projection_plans.size() >= 128 ||
                ((ggml_backend_cuda_buffer_context *) dst->src[0]->buffer->context)->device != ctx.device) continue;
        const auto key = ese_projection_shape(ctx.device, dst);
        if (ese_projection_plans.count(key)) continue;
        ese_projection_plans[key] = 4;
        const size_t k = dst->src[0]->ne[0], m = dst->src[0]->ne[1];
        float * scratch = nullptr;
        if (cudaMalloc(&scratch, (k + m)*sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            GGML_CUDA_LOG_WARN("explicit projection autotune: scratch allocation failed; retaining reference\n");
            continue;
        }
        ggml_tensor x = *dst->src[1], y = *dst;
        x.data = scratch; y.data = scratch + k;
        std::vector<float> input(k), reference(m), result(m);
        bool exact[4] = {true, true, true, true};
        const int candidates[4] = {1, 2, 4, 8};
        for (int pattern = 0; pattern < 4; ++pattern) {
            for (size_t i = 0; i < k; ++i) {
                const float value = float(int(i % 31) - 15) / 16.f;
                input[i] = pattern == 0 ? value : pattern == 1 ? value*32768.f :
                    pattern == 2 ? ((i & 1) ? -1024.f : 1024.f) : value*1e-7f;
            }
            CUDA_CHECK(cudaMemcpyAsync(x.data, input.data(), k*sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));
            ggml_cuda_launch_explicit_projection(dst->src[0], &x, &y, false, 4, ctx.stream());
            CUDA_CHECK(cudaMemcpyAsync(reference.data(), y.data, m*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            for (int c = 0; c < 4; ++c) {
                ggml_cuda_launch_explicit_projection(dst->src[0], &x, &y, false, candidates[c], ctx.stream());
                CUDA_CHECK(cudaMemcpyAsync(result.data(), y.data, m*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                exact[c] = exact[c] && memcmp(reference.data(), result.data(), m*sizeof(float)) == 0;
            }
        }
        double times[4] = {};
        cudaEvent_t begin, end;
        CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end));
        for (int c = 0; c < 4; ++c) {
            if (!exact[c]) { times[c] = INFINITY; continue; }
            cudaGraph_t calibration; cudaGraphExec_t executable;
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeRelaxed));
            for (int repeat = 0; repeat < 100; ++repeat)
                ggml_cuda_launch_explicit_projection(dst->src[0], &x, &y, false, candidates[c], ctx.stream());
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &calibration));
            CUDA_CHECK(cudaGraphInstantiate(&executable, calibration, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(executable, ctx.stream()));
            std::array<float, 5> samples;
            for (auto & sample : samples) {
                CUDA_CHECK(cudaEventRecord(begin, ctx.stream()));
                CUDA_CHECK(cudaGraphLaunch(executable, ctx.stream()));
                CUDA_CHECK(cudaEventRecord(end, ctx.stream()));
                CUDA_CHECK(cudaEventSynchronize(end));
                CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
            }
            std::sort(samples.begin(), samples.end()); times[c] = samples[2]*10.; // us per kernel
            CUDA_CHECK(cudaGraphExecDestroy(executable)); CUDA_CHECK(cudaGraphDestroy(calibration));
        }
        CUDA_CHECK(cudaEventDestroy(begin)); CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaFree(scratch));
        int best = 2;
        for (int c = 0; c < 4; ++c) if (times[c] < times[best]) best = c;
        if (times[best] < times[2]*0.95) ese_projection_plans[key] = candidates[best];
        GGML_CUDA_LOG_INFO("explicit projection autotune: device=%d type=%d width=%zu rows=%zu warps=%d reference_us=%.3f selected_us=%.3f exact=%d\n",
            ctx.device, int(dst->src[0]->type), k, m, ese_projection_plans[key], times[2],
            ese_projection_plans[key] == 4 ? times[2] : times[best], int(exact[best]));
    }
}
#endif

static bool explicit_scalar_layout(const ggml_tensor * src0,const ggml_tensor * src1,const ggml_tensor * dst) {
    return dst->op_params[0] == GGML_PREC_F32 && ggml_nrows(src0) == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
}

static bool explicit_small_layout(const ggml_tensor * src0,const ggml_tensor * src1,const ggml_tensor * dst) {
    return dst->op_params[0] == GGML_PREC_F32 && src0->ne[1] <= 256 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16) &&
        !ggml_is_transposed(src0) && src1->nb[0] == sizeof(float);
}

static bool direct_bf16_head_layout(const ggml_tensor * src0,const ggml_tensor * src1,const ggml_tensor * dst) {
    static const bool enabled = std::getenv("ESE_V41_DIRECT_BF16_HEAD") != nullptr;
    return enabled && src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[0] % 128 == 0 && src0->ne[1] >= 1024 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= 8 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        (std::strcmp(src0->name,"output")==0 || std::strcmp(src0->name,"mtp.2.markov_head")==0);
}

bool ggml_backend_cuda_explicit_matmul_workspace(ggml_backend_t backend,const ggml_tensor * tensor,uint64_t * bytes) {
    if(!backend || !ggml_backend_is_cuda(backend) || !tensor || !bytes ||
            tensor->op!=GGML_OP_MUL_MAT || tensor->op_params[0]!=GGML_PREC_F32) return false;
    const auto * w=tensor->src[0];const auto * x=tensor->src[1];
    if(!w || !x || !w->buffer || !ggml_backend_buffer_is_cuda(w->buffer) ||
            ggml_backend_buft_is_cuda_split(w->buffer->buft)) return false;
    if(explicit_q6_layout(w,x,tensor) || explicit_scalar_layout(w,x,tensor) || explicit_small_layout(w,x,tensor) ||
            direct_bf16_head_layout(w,x,tensor)) {
        *bytes=0;return true;
    }
    // With device-resident contiguous operands and F32 input, the ordinary
    // single-matrix cuBLAS path has only its weight materialization live.
    if(x->type!=GGML_TYPE_F32 || tensor->type!=GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(tensor) ||
            w->ne[2]!=1 || w->ne[3]!=1 || x->ne[2]!=1 || x->ne[3]!=1 ||
            !(w->type==GGML_TYPE_F32 || ggml_get_to_fp32_cuda(w->type))) return false;
    uint64_t count=uint64_t(ggml_nelements(w));
    if(count>UINT64_MAX/sizeof(float)) return false;
    *bytes=w->type==GGML_TYPE_F32?0:count*sizeof(float);
    return true;
}

bool ggml_backend_cuda_prepare_explicit_workspace(ggml_backend_t backend,uint64_t bytes) {
    if(!backend || !ggml_backend_is_cuda(backend) || bytes>SIZE_MAX) return false;
    if(bytes==0) return true;
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_pool_memory_stats stats={};
    if(!ggml_backend_cuda_get_pool_memory_stats(backend,ctx.device,&stats) || stats.active_bytes) return false;
    try {
        // Handle creation can allocate vendor storage. Do it before the caller
        // refreshes free-memory admission and reserves its graph arenas.
        ggml_cuda_set_device(ctx.device);
        ctx.cublas_handle();
        ggml_cuda_pool_alloc<char> storage(ctx.pool(),size_t(bytes));
        return true;
    } catch(const std::bad_alloc &) { return false; }
}

static int ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cgraph * cgraph, int node_n) {

    if (explicit_q6_layout(src0, src1, dst) && src0->buffer && ggml_backend_buffer_is_cuda(src0->buffer) &&
            src1->buffer && ggml_backend_buffer_is_cuda(src1->buffer) &&
            dst->buffer && ggml_backend_buffer_is_cuda(dst->buffer) &&
            !ggml_backend_buft_is_cuda_split(src0->buffer->buft)) {
#define LAUNCH_PACKED_HEAD(type) explicit_q6_projection<type><<<(ggml_nelements(dst) + 3) / 4, 128, 0, ctx.stream()>>>( \
                (const char *)src0->data, (const char *)src1->data, (char *)dst->data, \
                src0->ne[0], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], \
                src0->nb[1], src0->nb[2], src0->nb[3], src1->nb[1], src1->nb[2], src1->nb[3], \
                dst->nb[1], dst->nb[2], dst->nb[3], src1->ne[2] / src0->ne[2], src1->ne[3] / src0->ne[3])
        if (src0->type == GGML_TYPE_IQ4_XS) {
            LAUNCH_PACKED_HEAD(GGML_TYPE_IQ4_XS);
        } else {
            LAUNCH_PACKED_HEAD(GGML_TYPE_Q6_K);
        }
#undef LAUNCH_PACKED_HEAD
        CUDA_CHECK(cudaGetLastError());
        return node_n;
    }

    // A scalar gate's single-token path uses 256-thread FP32 accumulation.
    // Keep that exact reduction for each column of an explicit-F32 batch,
    // instead of rounding activations/output to BF16 or changing to doubles.
    if (explicit_scalar_layout(src0,src1,dst)) {
        mul_mat_1row(src0, src1, dst, ctx);
        return node_n;
    }

    if (explicit_small_layout(src0,src1,dst)) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
        // Same-binary scalar control for numerical and timing comparisons.
        static const bool force_scalar = std::getenv("ESE_CUDA_SCALAR_EXPLICIT_PROJECTION") != nullptr;
        const bool scalar = force_scalar || src0->ne[0] < 1024;
#else
        const bool scalar = true;
#endif
        int warps = 4;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
        if (!scalar) warps = ese_projection_warps(ctx.device, dst);
#endif
        ggml_cuda_launch_explicit_projection(src0, src1, dst, scalar, warps, ctx.stream());
        return node_n;
    }

    if (direct_bf16_head_layout(src0,src1,dst)) {
        ese_bf16_head_f32<<<dim3((src0->ne[1] + 3) / 4, src1->ne[1]), dim3(32, 4), 0, ctx.stream()>>>(
            (const uint16_t *)src0->data, (const float *)src1->data, (float *)dst->data,
            src0->ne[0], src0->ne[1], src1->nb[1], dst->nb[1]);
        return node_n;
    }

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    if (ese_bf16_batch_compute(ctx, src0, src1, dst)) return node_n;
#endif
    static const bool batch_vectors = std::getenv("ESE_CUDA_DENSE_BATCH_VECTOR") != nullptr;
    if (batch_vectors && src1->ne[1] > 1 && src1->ne[1] <= 8 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        for (int64_t token = 0; token < src1->ne[1]; ++token) {
            auto input = *src1, output = *dst;
            input.data = (char *)src1->data + token * src1->nb[1]; input.ne[1] = 1;
            input.nb[2] = input.nb[3] = input.nb[1];
            output.data = (char *)dst->data + token * dst->nb[1]; output.ne[1] = 1;
            output.nb[2] = output.nb[3] = output.nb[1]; output.src[1] = &input;
            ggml_cuda_mul_mat(ctx, src0, &input, &output, nullptr, 0);
        }
        return node_n;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    if (src0->type == GGML_TYPE_F8_E4M3_KS || src0->type == GGML_TYPE_F8_E4M3_B128) {
        return ggml_cuda_mul_mat_f8(ctx, src0, src1, dst, cgraph, node_n);
    }

    if ((src0->type == GGML_TYPE_F32 || ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && src0->ne[0] % 2 == 0)) &&
         src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src0->ne[1] >= 1 &&
         src0->ne[0] >= 256 && src0->ne[2]*src0->ne[3] == 1 && src1->ne[2]*src1->ne[3] == 1 &&
         src1->ne[1] >= 1 && src1->ne[1] <= 8) {
        const auto & dev_info = ggml_cuda_info().devices[ctx.device];
        const auto nsm = dev_info.nsm;
        const bool non_split = !(src0->buffer && ggml_backend_buft_is_cuda_split(src0->buffer->buft));
        const bool contig_rows = src0->nb[0] == ggml_type_size(src0->type) &&
                                 src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float);
        if (non_split && contig_rows) {
            if (ctx.fusion && cgraph) {
                int next_n = node_n + 1;
                while (next_n < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[next_n])) {
                    ++next_n;
                }
                if (next_n < cgraph->n_nodes && cgraph->nodes[next_n]->op == GGML_OP_MUL_MAT) {
                    const ggml_tensor * next_dst  = cgraph->nodes[next_n];
                    const ggml_tensor * next_src0 = next_dst->src[0];
                    const ggml_tensor * next_src1 = next_dst->src[1];
                    const int64_t total_nx = src0->ne[1] + (next_src0 ? next_src0->ne[1] : 0);
                    const auto on_ctx_dev = [&](const ggml_tensor * t) {
                        if (!t) return false;
                        const ggml_backend_buffer_t b = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
                        if (!b || !ggml_backend_buffer_is_cuda(b) || ggml_backend_buft_is_cuda_split(b->buft)) return false;
                        return ((const ggml_backend_cuda_buffer_context *)b->context)->device == ctx.device;
                    };
                    if (next_src0 && next_src1 &&
                        next_src1->data == src1->data &&
                        next_src1->type == GGML_TYPE_F32 &&
                        next_src1->ne[0] == src1->ne[0] &&
                        next_src1->ne[1] == src1->ne[1] &&
                        next_src1->ne[2] * next_src1->ne[3] == 1 &&
                        next_src1->nb[0] == sizeof(float) &&
                        next_src1->nb[1] == src1->nb[1] &&
                        next_src0->type == src0->type &&
                        next_src0->ne[0] == src0->ne[0] &&
                        next_src0->ne[1] >= 1 &&
                        next_src0->ne[2] * next_src0->ne[3] == 1 &&
                        next_src0->nb[0] == ggml_type_size(src0->type) &&
                        next_dst->type == GGML_TYPE_F32 &&
                        next_dst->nb[0] == sizeof(float) &&
                        dst->op_params[0] == GGML_PREC_DEFAULT &&
                        next_dst->op_params[0] == GGML_PREC_DEFAULT &&
                        (src0->ne[1] > 1 || next_src0->ne[1] > 1) &&
                        total_nx <= 512 &&
                        on_ctx_dev(src0) && on_ctx_dev(src1) && on_ctx_dev(dst) &&
                        on_ctx_dev(next_src0) && on_ctx_dev(next_dst)) {
                        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                            const char * a0 = (const char *)a->data;
                            const char * a1 = a0 + ggml_cuda_tensor_byte_span(a);
                            const char * b0 = (const char *)b->data;
                            const char * b1 = b0 + ggml_cuda_tensor_byte_span(b);
                            return a0 < b1 && b0 < a1;
                        };
                        if (!overlaps(dst, next_src0) && !overlaps(dst, src1) && !overlaps(dst, next_dst)) {
                            const size_t nbd1_0 = dst->nb[1] / sizeof(float);
                            const size_t nbd1_1 = next_dst->nb[1] / sizeof(float);
                            if (src0->type == GGML_TYPE_F32) {
                                launch_simple_gemm_T_pair<float>(src0->ne[0], src0->ne[1], next_src0->ne[1], src1->ne[1], nsm,
                                        (const float *)src0->data, (const float *)next_src0->data, (const float *)src1->data,
                                        (float *)dst->data, (float *)next_dst->data,
                                        src0->nb[1]/sizeof(float), next_src0->nb[1]/sizeof(float), src1->nb[1]/sizeof(float),
                                        nbd1_0, nbd1_1, ctx.stream());
                            } else if (src0->type == GGML_TYPE_F16) {
                                launch_simple_gemm_T_pair<half>(src0->ne[0], src0->ne[1], next_src0->ne[1], src1->ne[1], nsm,
                                        (const half *)src0->data, (const half *)next_src0->data, (const float *)src1->data,
                                        (float *)dst->data, (float *)next_dst->data,
                                        src0->nb[1]/sizeof(half), next_src0->nb[1]/sizeof(half), src1->nb[1]/sizeof(float),
                                        nbd1_0, nbd1_1, ctx.stream());
                            } else {
                                launch_simple_gemm_T_pair<nv_bfloat16>(src0->ne[0], src0->ne[1], next_src0->ne[1], src1->ne[1], nsm,
                                        (const nv_bfloat16 *)src0->data, (const nv_bfloat16 *)next_src0->data, (const float *)src1->data,
                                        (float *)dst->data, (float *)next_dst->data,
                                        src0->nb[1]/sizeof(nv_bfloat16), next_src0->nb[1]/sizeof(nv_bfloat16), src1->nb[1]/sizeof(float),
                                        nbd1_0, nbd1_1, ctx.stream());
                            }
                            return next_n;
                        }
                    }
                }
            }
            if (src0->ne[1] > 1) {
                const size_t nbd1 = dst->nb[1] / sizeof(float);
                if (src0->type == GGML_TYPE_F32) {
                    launch_simple_gemm_T<float>(src0->ne[0], src0->ne[1], src1->ne[1], nsm,
                            (const float *)src0->data, (const float *)src1->data, (float *)dst->data,
                            src0->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), nbd1, ctx.stream());
                } else if (src0->type == GGML_TYPE_F16) {
                    launch_simple_gemm_T<half>(src0->ne[0], src0->ne[1], src1->ne[1], nsm,
                            (const half *)src0->data, (const float *)src1->data, (float *)dst->data,
                            src0->nb[1]/sizeof(half), src1->nb[1]/sizeof(float), nbd1, ctx.stream());
                } else {
                    launch_simple_gemm_T<nv_bfloat16>(src0->ne[0], src0->ne[1], src1->ne[1], nsm,
                            (const nv_bfloat16 *)src0->data, (const float *)src1->data, (float *)dst->data,
                            src0->nb[1]/sizeof(nv_bfloat16), src1->nb[1]/sizeof(float), nbd1, ctx.stream());
                }
                return node_n;
            }
        }
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_q
    // (mul_mat_vec_q does not read past the end of a row).
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS instead of mul_mat_q.
    const size_t src0_nbytes = ggml_nbytes(src0);
    const size_t src0_alloc  = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
    const bool   src0_padded = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && src0_nbytes != src0_alloc;
    const bool bad_padding_clear = src0_padded && src0->view_src;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;

    bool use_dequantize_mul_mat_vec = ggml_cuda_dmmv_type_supported(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src0->ne[0] % (GGML_CUDA_DMMV_X*2) == 0 && src1->ne[1] == 1;
    bool          use_mul_mat_vec_q =  ggml_is_quantized(src0->type)
        && ggml_cuda_mmvq_type_supported(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[1] <= ggml_cuda_mmvq_max_batch_size(cc);
    bool              use_mul_mat_q =  ggml_is_quantized(src0->type) && !bad_padding_clear
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

#ifdef GGML_CUDA_USE_DMMV
    if (use_dequantize_mul_mat_vec && src0->ne[1] >= 16*src0->ne[0]) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_dequantize_mul_mat_vec, nullptr);
        return node_n;
    }
#endif

    // if mmvq is available it's a better choice than dmmv:
#ifndef GGML_CUDA_FORCE_DMMV
    use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && !use_mul_mat_vec_q;
#endif // GGML_CUDA_FORCE_DMMV

    bool any_gpus_with_slow_fp16 = false;

    use_mul_mat_q           = use_mul_mat_q           && ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[1]);
    any_gpus_with_slow_fp16 = any_gpus_with_slow_fp16 || !fast_fp16_available(cc);

    // Explicit F32 precision must not silently quantize activations to Q8_1.
    if (dst->op_params[0] == GGML_PREC_F32) {
        use_mul_mat_vec_q = false;
        use_mul_mat_q = false;
        use_dequantize_mul_mat_vec = false;
    }

    if (use_mul_mat_q && !use_mul_mat_vec_q && ggml_cuda_can_mul_mat_nvfp4(src0, src1, cc)) {
        return ggml_cuda_mul_mat_nvfp4(ctx, src0, src1, dst, cgraph, node_n);
    }

    if ((use_mul_mat_vec_q || use_mul_mat_q) && src1->ne[2]*src1->ne[3] == 1) {
        // This return does not go through ggml_cuda_op_mul_mat, which is where the padding is otherwise cleared.
        if (src0_padded && !use_mul_mat_vec_q) {
            ese_zero_bytes_cuda((char *) src0->data + src0_nbytes, src0_alloc - src0_nbytes, ctx.stream());
        }
        return ggml_cuda_mul_mat_q(ctx, src0, src1, dst, cgraph, node_n, use_mul_mat_vec_q);
    }

    if (ggml_nrows(src0) == 1 && ggml_nrows(src1) == 1) { // && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        mul_mat_1row(src0, src1, dst, ctx);
        return node_n;
    }
    bool debug = false; //src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32;

    // debug helpers
    //printf("src0: %8d %8d %8d %8d\n", src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
    //printf("src1: %8d %8d %8d %8d\n", src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
    //printf("src0 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src0), ggml_is_transposed(src0), ggml_type_name(src0->type), src0->name);
    //printf("src1 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src1), ggml_is_transposed(src1), ggml_type_name(src1->type), src1->name);

    if (any_gpus_with_slow_fp16 && src0->type == GGML_TYPE_F16 && ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
        if (debug) printf("%s(%s): using ggml_cuda_mul_mat_vec_p021\n", __func__, dst->name);
        // FP32 precision KQ single-batch for batch size 1 without FlashAttention
        ggml_cuda_mul_mat_vec_p021(ctx, src0, src1, dst);
    } else if (any_gpus_with_slow_fp16 && src0->type == GGML_TYPE_F16 && !ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1) {
        if (debug) printf("%s(%s): using ggml_cuda_mul_mat_vec_nc\n", __func__, dst->name);
        // FP32 precision KQV single-batch for batch size 1 without FlashAttention
        ggml_cuda_mul_mat_vec_nc(ctx, src0, src1, dst);
    } else if ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) && (src1->type == src0->type || !any_gpus_with_slow_fp16)
               && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2]*src1->ne[3] > 1) {
        if (debug) printf("%s(%s): ggml_cuda_mul_mat_batched_cublas\n", __func__, dst->name);
        // KQ + KQV multi-batch without FlashAttention
        ggml_cuda_mul_mat_batched_cublas(ctx, src0, src1, dst);
    } else if (use_dequantize_mul_mat_vec) {
        if (debug) printf("%s(%s): ggml_cuda_op_mul_mat(ggml_cuda_op_dequantize_mul_mat_vec)\n", __func__, dst->name);
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_dequantize_mul_mat_vec, nullptr);
    } else if (use_mul_mat_vec_q) {
        if (debug) printf("%s(%s): ggml_cuda_op_mul_mat(ggml_cuda_op_mul_mat_vec_q)\n", __func__, dst->name);
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_q, quantize_row_q8_1_cuda);
    } else if (use_mul_mat_q) {
        if (debug) printf("%s(%s): ggml_cuda_op_mul_mat(ggml_cuda_op_mul_mat_q)\n", __func__, dst->name);
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_q, quantize_mmq_q8_1_cuda);
    } else {
        if (debug) printf("%s(%s, %s): ggml_cuda_op_mul_mat(ggml_cuda_op_mul_mat_cublas)\n", __func__, dst->name, ggml_type_name(src0->type));
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_cublas, nullptr);
    }
    return node_n;
}

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

template <typename data_t = float>
static __global__ void k_copy_src_to_contiguous(const char * __restrict__ src_original, char * __restrict__ src_contiguous,
                                                  const mmid_row_mapping * __restrict__ row_mapping,
                                                  int64_t ne10, int64_t ne11, size_t nb11, size_t nb12) {
    int32_t i = blockIdx.x;

    const int32_t i11 = row_mapping[i].i1 % ne11;
    const int32_t i12 = row_mapping[i].i2;

    data_t * src_row_contiguous = (data_t *)(src_contiguous + i*nb11);
    const data_t * src_row_original = (const data_t *)(src_original + i11*nb11 + i12*nb12);

    for (int j = threadIdx.x; j < ne10; j += blockDim.x) {
        src_row_contiguous[j] = src_row_original[j];
    }
}

static __global__ void k_copy_dst_from_contiguous(char * __restrict__ dst_original, const char * __restrict__ dst_contiguous,
                                                  const mmid_row_mapping * __restrict__ row_mapping,
                                                  int64_t ne0,
                                                  size_t nb1, size_t nb2) {
    int32_t i = blockIdx.x;

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    const float * dst_row_contiguous = (const float *)(dst_contiguous + i*nb1);
    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

    for (int j = threadIdx.x; j < ne0; j += blockDim.x) {
        dst_row_original[j] = dst_row_contiguous[j];
    }
}

//static __global__ void k_quick_add(uint32_t n, uint32_t n_per_row, const float * src1, const float * src2, float * dst) {
//
//    for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
//        dst[j] = src1[j] + src2[j % n_per_row];
//    }
//}

static __global__ void k_quick_add(uint32_t n_per_row, const float * src1, const float * src2, float * dst) {

    uint32_t row = blockIdx.x;
    const float * src1_row = src1 + row*n_per_row;
    float * dst_row = dst + row*n_per_row;

    for (uint32_t j = threadIdx.x; j < n_per_row; j += blockDim.x) {
        dst_row[j] = src1_row[j] + src2[j];
    }
}

static inline bool prepare_row_mappigs(ggml_backend_cuda_context& ctx, int64_t n_as, int64_t n_ids,
        const ggml_tensor * ids, std::vector<int>& moe_counts, std::vector<int>& cum_moe_counts,
        ggml_cuda_pool_alloc<mmid_row_mapping>& dev_row_mapping) {

    GGML_ASSERT(moe_counts.empty() && cum_moe_counts.empty());

    auto stream = ctx.stream();

    std::vector<char> ids_host(ggml_nbytes(ids));
    const char * ids_dev = (const char *) ids->data;
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids_dev, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<mmid_row_mapping> rmapping(ids->ne[1]*n_ids);
    moe_counts.resize(n_as, 0);
    cum_moe_counts.resize(n_as + 1);

    bool is_ser = false;
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
            if (row_id_i >= 0 && row_id_i < n_as) ++moe_counts[row_id_i];
            else is_ser = true;
        }
    }
    cum_moe_counts[0] = 0;
    for (int i = 0; i < (int)n_as; ++i) {
        cum_moe_counts[i+1] = cum_moe_counts[i] + moe_counts[i];
    }

    dev_row_mapping.alloc(cum_moe_counts[n_as]);

    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
            if (row_id_i >= 0 && row_id_i < n_as) {
                rmapping[cum_moe_counts[row_id_i]++] = {(int)id, (int)iid1};
            }
        }
    }

    for (int i = 0; i < (int)n_as; ++i) cum_moe_counts[i] -= moe_counts[i];

    CUDA_CHECK(cudaMemcpyAsync(dev_row_mapping.get(), rmapping.data(),
                cum_moe_counts[n_as]*sizeof(mmid_row_mapping), cudaMemcpyHostToDevice, stream));
    //CUDA_CHECK(cudaStreamSynchronize(stream));

    return is_ser;
}

static __device__ __forceinline__ float2 ese_unpack_half2_bf16_or_f16(uint32_t pair, bool is_bf16) {
    if (is_bf16) {
        return make_float2(
            __uint_as_float((pair & 0xFFFFu) << 16),
            __uint_as_float(pair & 0xFFFF0000u));
    }
    const __half2 h = *reinterpret_cast<const __half2 *>(&pair);
    return __half22float2(h);
}

// Fast zero-sync vectorized BF16/F16 MUL_MAT_ID decode kernel (n_tokens <= 8, 100% CUDA Graph safe).
// Eliminates host-sync prepare_row_mappigs() and per-expert cuBLAS launch loops during decode.
template <bool IS_BF16>
__global__ static void gpu_expert_mul_mat_vec_fp16_bf16_id_kernel(
        const char    * __restrict__ src0_base,
        size_t          nb01,
        size_t          nb02,
        const char    * __restrict__ src1_base,
        size_t          nb11,
        size_t          nb12,
        int64_t         ne11,
        const int32_t * __restrict__ ids_base,
        size_t          ids_s1,
        char          * __restrict__ dst_base,
        size_t          dst_nb1,
        size_t          dst_nb2,
        int32_t         ne00,
        int32_t         ne01,
        int32_t         ne02) {
    const int32_t row   = (int32_t) (blockIdx.x * blockDim.y + threadIdx.y);
    const int32_t i_id  = (int32_t) blockIdx.y;
    const int32_t i_tok = (int32_t) blockIdx.z;
    if (row >= ne01) {
        return;
    }

    const int32_t expert = ids_base[(size_t) i_tok * ids_s1 + (size_t) i_id];
    float * out_ptr = reinterpret_cast<float *>(dst_base + (size_t) i_tok * dst_nb2 + (size_t) i_id * dst_nb1) + row;
    if (expert == -2) {
        return; // ESE 2-pass miss replay: preserve Pass-1 hit output without overwriting
    }
    if (expert < 0 || expert >= ne02) {
        if (threadIdx.x == 0) {
            *out_ptr = 0.0f;
        }
        return;
    }

    const uint4  * w_vec = reinterpret_cast<const uint4 *>(
            src0_base + (size_t) expert * nb02 + (size_t) row * nb01);
    const int32_t x_slot = (ne11 > 1) ? i_id : 0;
    const float4 * x_vec = reinterpret_cast<const float4 *>(
            src1_base + (size_t) i_tok * nb12 + (size_t) x_slot * nb11);

    const int32_t n8 = ne00 >> 3;
    float acc = 0.0f;
    for (int32_t k = (int32_t) threadIdx.x; k < n8; k += WARP_SIZE) {
        const uint4  wv = w_vec[k];
        const float4 x0 = x_vec[2 * k];
        const float4 x1 = x_vec[2 * k + 1];
        const float2 w0 = ese_unpack_half2_bf16_or_f16(wv.x, IS_BF16);
        const float2 w1 = ese_unpack_half2_bf16_or_f16(wv.y, IS_BF16);
        const float2 w2 = ese_unpack_half2_bf16_or_f16(wv.z, IS_BF16);
        const float2 w3 = ese_unpack_half2_bf16_or_f16(wv.w, IS_BF16);
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x0.z, acc);
        acc = fmaf(w1.y, x0.w, acc);
        acc = fmaf(w2.x, x1.x, acc);
        acc = fmaf(w2.y, x1.y, acc);
        acc = fmaf(w3.x, x1.z, acc);
        acc = fmaf(w3.y, x1.w, acc);
    }

    acc = warp_reduce_sum(acc);
    if (threadIdx.x == 0) {
        *out_ptr = acc;
    }
}

// Fast zero-sync vectorized fused BF16/F16 up+gate+activation decode kernel (n_tokens <= 8).
// Reads src1 once per token and evaluates both up and gate rows before applying SILU/GELU/SWIGLU_OAI.
template <bool IS_BF16, int UNARY_KIND>
__global__ static void gpu_expert_fused_up_gate_fp16_bf16_id_kernel(
        const char    * __restrict__ up_base,
        const char    * __restrict__ gate_base,
        size_t          nb01,
        size_t          nb02,
        const char    * __restrict__ src1_base,
        size_t          nb12,
        const int32_t * __restrict__ ids_base,
        size_t          ids_s1,
        char          * __restrict__ dst_base,
        size_t          dst_nb1,
        size_t          dst_nb2,
        int32_t         ne00,
        int32_t         n_ff,
        int32_t         ne02,
        float           limit) {
    const int32_t row   = (int32_t) (blockIdx.x * blockDim.y + threadIdx.y);
    const int32_t i_id  = (int32_t) blockIdx.y;
    const int32_t i_tok = (int32_t) blockIdx.z;
    if (row >= n_ff) {
        return;
    }

    const int32_t expert = ids_base[(size_t) i_tok * ids_s1 + (size_t) i_id];
    float * out_ptr = reinterpret_cast<float *>(dst_base + (size_t) i_tok * dst_nb2 + (size_t) i_id * dst_nb1) + row;
    if (expert == -2) {
        return; // ESE 2-pass miss replay: preserve Pass-1 hit output without overwriting
    }
    if (expert < 0 || expert >= ne02) {
        if (threadIdx.x == 0) {
            *out_ptr = 0.0f;
        }
        return;
    }

    const size_t row_off = (size_t) expert * nb02 + (size_t) row * nb01;
    const uint4  * wu_vec = reinterpret_cast<const uint4 *>(up_base + row_off);
    const uint4  * wg_vec = (UNARY_KIND == 3) ? nullptr : reinterpret_cast<const uint4 *>(gate_base + row_off);
    const float4 * x_vec  = reinterpret_cast<const float4 *>(src1_base + (size_t) i_tok * nb12);

    const int32_t n8 = ne00 >> 3;
    float acc_u = 0.0f;
    float acc_g = 0.0f;
    for (int32_t k = (int32_t) threadIdx.x; k < n8; k += WARP_SIZE) {
        const float4 x0 = x_vec[2 * k];
        const float4 x1 = x_vec[2 * k + 1];

        const uint4  uv = wu_vec[k];
        const float2 u0 = ese_unpack_half2_bf16_or_f16(uv.x, IS_BF16);
        const float2 u1 = ese_unpack_half2_bf16_or_f16(uv.y, IS_BF16);
        const float2 u2 = ese_unpack_half2_bf16_or_f16(uv.z, IS_BF16);
        const float2 u3 = ese_unpack_half2_bf16_or_f16(uv.w, IS_BF16);
        acc_u = fmaf(u0.x, x0.x, acc_u);
        acc_u = fmaf(u0.y, x0.y, acc_u);
        acc_u = fmaf(u1.x, x0.z, acc_u);
        acc_u = fmaf(u1.y, x0.w, acc_u);
        acc_u = fmaf(u2.x, x1.x, acc_u);
        acc_u = fmaf(u2.y, x1.y, acc_u);
        acc_u = fmaf(u3.x, x1.z, acc_u);
        acc_u = fmaf(u3.y, x1.w, acc_u);

        if constexpr (UNARY_KIND != 3) {
            const uint4  gv = wg_vec[k];
            const float2 g0 = ese_unpack_half2_bf16_or_f16(gv.x, IS_BF16);
            const float2 g1 = ese_unpack_half2_bf16_or_f16(gv.y, IS_BF16);
            const float2 g2 = ese_unpack_half2_bf16_or_f16(gv.z, IS_BF16);
            const float2 g3 = ese_unpack_half2_bf16_or_f16(gv.w, IS_BF16);
            acc_g = fmaf(g0.x, x0.x, acc_g);
            acc_g = fmaf(g0.y, x0.y, acc_g);
            acc_g = fmaf(g1.x, x0.z, acc_g);
            acc_g = fmaf(g1.y, x0.w, acc_g);
            acc_g = fmaf(g2.x, x1.x, acc_g);
            acc_g = fmaf(g2.y, x1.y, acc_g);
            acc_g = fmaf(g3.x, x1.z, acc_g);
            acc_g = fmaf(g3.y, x1.w, acc_g);
        }
    }

    acc_u = warp_reduce_sum(acc_u);
    if constexpr (UNARY_KIND != 3) {
        acc_g = warp_reduce_sum(acc_g);
    }
    if (threadIdx.x == 0) {
        constexpr float GELU_COEF_A    = 0.044715f;
        constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        float out = 0.0f;
        if constexpr (UNARY_KIND == 0) { // SILU
            if (limit >= 1e-6f) {
                const float g = fminf(acc_g / (1.0f + expf(-acc_g)), limit);
                out = fmaxf(-limit, fminf(limit, acc_u)) * g;
            } else {
                out = acc_g * acc_u / (1.0f + expf(-acc_g));
            }
        } else if constexpr (UNARY_KIND == 1) { // GELU
            out = 0.5f * acc_g * acc_u * (1.0f + tanhf(SQRT_2_OVER_PI * acc_g * (1.0f + GELU_COEF_A * acc_g * acc_g)));
        } else if constexpr (UNARY_KIND == 3) { // RELU^2 with optional softcap
            float v = acc_u;
            if (limit >= 1e-6f && limit < 1e20f) {
                v = limit * tanhf(v / limit);
            }
            out = v > 0.0f ? (v * v) : 0.0f;
        } else { // SWIGLU_OAI (alpha=1.702, limit=7.0)
            const float g = fminf(acc_g, 7.0f);
            const float u = fmaxf(-7.0f, fminf(7.0f, acc_u));
            out = (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
        }
        *out_ptr = out;
    }
}

static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * next) {
    // Legacy paired projection kernels quantize their activations. A following
    // explicit request must execute through its own precision dispatch.
    if (next && ggml_expert_f32_enabled(next)) next = nullptr;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    // Retain single-token quantized arithmetic while the scheduler batches
    // expert transfers. This opt-in mode avoids batch-size-dependent rounding
    // in sensitive BF16/QAT models.
    static const bool batch_vectors = std::getenv("ESE_CUDA_MOE_BATCH_VECTOR") != nullptr;
    if (batch_vectors && src1->ne[2] > 1 && src1->ne[2] <= 8 && src1->ne[3] == 1 &&
        ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 &&
        ggml_backend_buffer_is_cuda(src0->buffer) && ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer)) {
        for (int64_t token = 0; token < src1->ne[2]; ++token) {
            auto input = *src1, route = *ids, output = *dst;
            input.data = (char *)src1->data + token * src1->nb[2]; input.ne[2] = 1;
            input.nb[3] = input.nb[2];
            route.data = (char *)ids->data + token * ids->nb[1]; route.ne[1] = 1;
            route.nb[2] = route.nb[3] = route.nb[1];
            output.data = (char *)dst->data + token * dst->nb[2]; output.ne[2] = 1;
            output.nb[3] = output.nb[2]; output.src[1] = &input; output.src[2] = &route;
            ggml_cuda_mul_mat_id(ctx, &output, nullptr);
        }
        return false;
    }
    if ((src0->type == GGML_TYPE_F8_E4M3_KS || src0->type == GGML_TYPE_F8_E4M3_B128) && ggml_cuda_mul_mat_id_f8(ctx, dst)) return false;

    // Fast zero-sync BF16/F16 MUL_MAT_ID decode path (n_tokens <= 8, CUDA Graph safe).
    if ((src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
        src1->ne[2] >= 1 && src1->ne[2] <= 8 && src1->ne[3] == 1 &&
        (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) &&
        (src0->ne[0] % 8) == 0 &&
        src0->nb[0] == sizeof(uint16_t) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        ((reinterpret_cast<uintptr_t>(src0->data) & 15u) == 0) &&
        ((src0->nb[1] & 15u) == 0) && ((src0->nb[2] & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0) &&
        ((src1->nb[1] & 15u) == 0) && ((src1->nb[2] & 15u) == 0) &&
        ggml_backend_buffer_is_cuda(src0->buffer) &&
        ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(ids->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer)) {
        const int device_id = ctx.device;
        auto * src0_ctx = (ggml_backend_cuda_buffer_context *) src0->buffer->context;
        auto * src1_ctx = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
        auto * ids_ctx  = (ggml_backend_cuda_buffer_context *) ids->buffer->context;
        auto * dst_ctx  = (ggml_backend_cuda_buffer_context *) dst->buffer->context;
        if (src0_ctx->device == device_id && src1_ctx->device == device_id &&
            ids_ctx->device == device_id && dst_ctx->device == device_id) {
            cudaStream_t stream = ctx.stream(device_id, 0);
            const dim3 block(WARP_SIZE, 4);
            const dim3 grid((unsigned int) ((src0->ne[1] + 3) / 4), (unsigned int) ids->ne[0], (unsigned int) src1->ne[2]);
            const size_t ids_s1 = ids->nb[1] / sizeof(int32_t);
            const bool is_bf16 = (src0->type == GGML_TYPE_BF16);
            if (is_bf16) {
                gpu_expert_mul_mat_vec_fp16_bf16_id_kernel<true><<<grid, block, 0, stream>>>(
                        (const char *) src0->data, src0->nb[1], src0->nb[2],
                        (const char *) src1->data, src1->nb[1], src1->nb[2], src1->ne[1],
                        (const int32_t *) ids->data, ids_s1,
                        (char *) dst->data, dst->nb[1], dst->nb[2],
                        (int32_t) src0->ne[0], (int32_t) src0->ne[1], (int32_t) src0->ne[2]);
            } else {
                gpu_expert_mul_mat_vec_fp16_bf16_id_kernel<false><<<grid, block, 0, stream>>>(
                        (const char *) src0->data, src0->nb[1], src0->nb[2],
                        (const char *) src1->data, src1->nb[1], src1->nb[2], src1->ne[1],
                        (const int32_t *) ids->data, ids_s1,
                        (char *) dst->data, dst->nb[1], dst->nb[2],
                        (int32_t) src0->ne[0], (int32_t) src0->ne[1], (int32_t) src0->ne[2]);
            }
            CUDA_CHECK(cudaGetLastError());

            if (next && next->op == GGML_OP_MUL_MAT_ID && next->src[0]->type == src0->type &&
                src1 == next->src[1] && ids == next->src[2] && ggml_are_same_shape(src0, next->src[0]) &&
                ((reinterpret_cast<uintptr_t>(next->src[0]->data) & 15u) == 0) &&
                ((next->src[0]->nb[1] & 15u) == 0) && ((next->src[0]->nb[2] & 15u) == 0) &&
                ggml_backend_buffer_is_cuda(next->src[0]->buffer) &&
                ggml_backend_buffer_is_cuda(next->buffer)) {
                auto * next_src0_ctx = (ggml_backend_cuda_buffer_context *) next->src[0]->buffer->context;
                auto * next_dst_ctx  = (ggml_backend_cuda_buffer_context *) next->buffer->context;
                if (next_src0_ctx->device == device_id && next_dst_ctx->device == device_id) {
                    if (is_bf16) {
                        gpu_expert_mul_mat_vec_fp16_bf16_id_kernel<true><<<grid, block, 0, stream>>>(
                                (const char *) next->src[0]->data, next->src[0]->nb[1], next->src[0]->nb[2],
                                (const char *) src1->data, src1->nb[1], src1->nb[2], src1->ne[1],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) next->data, next->nb[1], next->nb[2],
                                (int32_t) next->src[0]->ne[0], (int32_t) next->src[0]->ne[1], (int32_t) next->src[0]->ne[2]);
                    } else {
                        gpu_expert_mul_mat_vec_fp16_bf16_id_kernel<false><<<grid, block, 0, stream>>>(
                                (const char *) next->src[0]->data, next->src[0]->nb[1], next->src[0]->nb[2],
                                (const char *) src1->data, src1->nb[1], src1->nb[2], src1->ne[1],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) next->data, next->nb[1], next->nb[2],
                                (int32_t) next->src[0]->ne[0], (int32_t) next->src[0]->ne[1], (int32_t) next->src[0]->ne[2]);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
            }
            return false;
        }
    }

    const bool mmvq_sparse_ext_id = ggml_cuda_mmvq_moe_grouped_enabled() &&
        src1->ne[2] > MMVQ_MAX_BATCH_SIZE && src1->ne[2] <= 64 &&
        ids->ne[0] >= 1 && ids->ne[0] <= 16 &&
        src1->ne[2] * ids->ne[0] <= 512 &&
        src1->ne[2] * ids->ne[0] <= 2 * src0->ne[2] &&
        ggml_cuda_mmvq_moe_grouped_supported(src0->type);
    if (((src1->ne[2] >= 1 && src1->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmvq_moe_batched_supported(src0->type)) ||
         mmvq_sparse_ext_id) && src1->ne[3] == 1 &&
        (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) &&
        ggml_is_contiguous(src1) &&
        ggml_backend_buffer_is_cuda(src0->buffer) &&
        ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer) &&
        src1->type == GGML_TYPE_F32) {
        int device_id = ctx.device;
        ggml_backend_cuda_buffer_context * src0_ctx = (ggml_backend_cuda_buffer_context *) src0->buffer->context;
        ggml_backend_cuda_buffer_context * src1_ctx = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx  = (ggml_backend_cuda_buffer_context *) dst->buffer->context;
        if (src0_ctx->device == device_id &&
            src1_ctx->device == device_id &&
            dst_ctx->device  == device_id) {
            GGML_ASSERT(src1->ne[0] % QK8_1 == 0);
            auto stream = ctx.stream(device_id, 0);
            const int64_t Ny = src1->ne[2];
            const int64_t src1_padded_col_size = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
            const int64_t src_1_ddq_size = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;

            ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
            const char * src1_quantized_ptr = ggml_cuda_get_or_quantize_q8_1(
                    ctx, src1, src1->ne[0], src1->ne[1] * Ny, src1_padded_col_size,
                    (size_t)src_1_ddq_size * (size_t)src1->ne[1] * (size_t)Ny, src0->type, stream, src1_quantized);

            const int64_t nb12    = src1->ne[1] > 1 ? src_1_ddq_size : 0;
            const int64_t nb1_tok = src1->ne[1] * src_1_ddq_size;
            ggml_cuda_pool_alloc<mmvq_moe_group> moe_groups(ctx.pool());
            int moe_n_groups_max = 0;
            if (Ny >= 2) {
                ggml_cuda_mmvq_build_moe_groups(ctx, ids, Ny, moe_groups, moe_n_groups_max, stream);
            }
            ggml_cuda_op_mul_mat_vec_q_id_batched(ctx, src0, src1, ids, dst, nullptr,
                    (const char *)src0->data, src1_quantized_ptr, (float *)dst->data,
                    Ny, nb12, nb1_tok, dst->nb[1], dst->nb[2], src1_padded_col_size, stream,
                    moe_n_groups_max > 0 ? moe_groups.get() : nullptr, moe_n_groups_max);
            CUDA_CHECK(cudaGetLastError());

            if (next && next->op == GGML_OP_MUL_MAT_ID && next->src[0]->type == src0->type && src1 == next->src[1] &&
                ids == next->src[2] && ggml_are_same_shape(src0, next->src[0]) &&
                ggml_backend_buffer_is_cuda(next->src[0]->buffer) &&
                ggml_backend_buffer_is_cuda(next->buffer)) {
                ggml_backend_cuda_buffer_context * next_src0_ctx = (ggml_backend_cuda_buffer_context *) next->src[0]->buffer->context;
                ggml_backend_cuda_buffer_context * next_dst_ctx  = (ggml_backend_cuda_buffer_context *) next->buffer->context;
                if (next_src0_ctx->device == device_id &&
                    next_dst_ctx->device  == device_id) {
                    ggml_cuda_op_mul_mat_vec_q_id_batched(ctx, next->src[0], src1, ids, next, nullptr,
                            (const char *)next->src[0]->data, src1_quantized_ptr, (float *)next->data,
                            Ny, nb12, nb1_tok, next->nb[1], next->nb[2], src1_padded_col_size, stream,
                            moe_n_groups_max > 0 ? moe_groups.get() : nullptr, moe_n_groups_max);
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
            }
            return false;
        }
    }

    ese_zero_bytes_cuda((char *)dst->data, ggml_nbytes(dst), ctx.stream());

    if (src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_quantized(src0->type) &&
        ggml_backend_buffer_is_cuda(src0->buffer) &&
        ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer) &&
        src1->type == GGML_TYPE_F32) {
        int device_id = ctx.device;
        ggml_backend_cuda_buffer_context * src0_ctx = (ggml_backend_cuda_buffer_context *) src0->buffer->context;
        ggml_backend_cuda_buffer_context * src1_ctx = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx  = (ggml_backend_cuda_buffer_context *) dst->buffer->context;
        if (src0_ctx->device == device_id &&
            src1_ctx->device == device_id &&
            dst_ctx->device  == device_id) {
            GGML_ASSERT(src1->ne[0] % QK8_1 == 0);
            // Fast TG path
            const int64_t n_ids = ids->ne[0];
            auto stream = ctx.stream(device_id, 0);

            auto local_dst = *dst;
            local_dst.ne[2] = n_ids;
            local_dst.ne[1] = local_dst.ne[3] = 1;
            local_dst.nb[2] = local_dst.nb[1];

            const int64_t src1_padded_col_size = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
            auto src_1_ddq_size = src1_padded_col_size*sizeof(block_q8_1)/QK8_1;
            auto local_src1 = *src1;
            local_src1.ne[1] = 1;
            local_src1.nb[1] = src_1_ddq_size;
            local_src1.nb[2] = src1->ne[1] > 1 ? src_1_ddq_size : 0;
            local_src1.nb[3] = local_src1.nb[2];

            ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
            char * src1_quantized_ptr = ggml_cuda_get_or_quantize_q8_1(
                    ctx, src1, src1->ne[0], src1->ne[1], src1_padded_col_size,
                    (size_t)src_1_ddq_size * (size_t)src1->ne[1], src0->type, stream, src1_quantized);
            local_src1.data = src1_quantized_ptr;

            ggml_cuda_op_mul_mat_vec_q_id(ctx, src0, &local_src1, ids, &local_dst, nullptr,
                (const char *)src0->data, nullptr, src1_quantized_ptr, (float *)dst->data,
                0, src0->ne[1], 1, src1_padded_col_size, stream);
            CUDA_CHECK(cudaGetLastError());

            if (next && next->op == GGML_OP_MUL_MAT_ID && next->src[0]->type == src0->type && src1 == next->src[1] &&
                ggml_are_same_shape(src0, next->src[0]) &&
                ggml_backend_buffer_is_cuda(next->src[0]->buffer) &&
                ggml_backend_buffer_is_cuda(next->buffer)) {
                ggml_backend_cuda_buffer_context * next_src0_ctx = (ggml_backend_cuda_buffer_context *) next->src[0]->buffer->context;
                ggml_backend_cuda_buffer_context * next_dst_ctx  = (ggml_backend_cuda_buffer_context *) next->buffer->context;
                if (next_src0_ctx->device == device_id &&
                    next_dst_ctx->device  == device_id) {
                    local_dst.data = next->data;
                    ggml_cuda_op_mul_mat_vec_q_id(ctx, next->src[0], &local_src1, ids, &local_dst, nullptr,
                        (const char *)next->src[0]->data, nullptr, src1_quantized_ptr, (float *)next->data,
                        0, src0->ne[1], 1, src1_padded_col_size, stream);
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
            }

            return false;
        }
    }

    // Compute row IDs in shared memory (mmq_ids_helper) requires n_tokens <= smpbo / 4.
    const bool can_indexed_mmq = ggml_cuda_can_compute_row_ids(ctx.device, src1->ne[2]);
    if (can_indexed_mmq &&
        (src1->ne[2] <= ctx.mmq_id_thresh*src0->ne[2] ||
         ggml_cuda_can_mul_mat_nvfp4_id(src0, src1, ggml_cuda_info().devices[ctx.device].cc)) &&
        ggml_is_quantized(src0->type) && ggml_cuda_can_use_mmq_id(src0->type, ggml_cuda_info().devices[ctx.device].cc, src1->ne[2])) {
        ggml_cuda_mul_mat_q_id(ctx, src0, src1, ids, dst, nullptr, nullptr);
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    ggml_tensor src0_row = *src0;
    ggml_tensor src1_row = *src1;
    ggml_tensor dst_row  = *dst;

    char * src0_original = (char *) src0->data;
    char * src1_original = (char *) src1->data;
    char * dst_original  = (char *)  dst->data;

    src0_row.ne[2] = 1;
    src0_row.ne[3] = 1;
    src0_row.nb[3] = nb02;
    src0_row.view_src = dst->src[0];

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[2] = nb1;
    dst_row.nb[3] = nb1;


    ggml_cuda_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool());
    std::vector<int> moe_counts, cum_moe_counts;
    bool is_ser = prepare_row_mappigs(ctx, n_as, n_ids, ids, moe_counts, cum_moe_counts, dev_row_mapping);
    if (is_ser) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    }

    ggml_cuda_pool_alloc<char> src1_contiguous(ctx.pool(), sizeof(float)*ggml_nelements(src1));
    ggml_cuda_pool_alloc<char>  dst_contiguous(ctx.pool(), sizeof(float)*ggml_nelements(dst));

    src1_row.data = src1_contiguous.get();
    dst_row.data  =  dst_contiguous.get();

    for (int64_t i02 = 0; i02 < n_as; i02++) {

        int64_t num_src1_rows = moe_counts[i02];

        if (num_src1_rows == 0) {
            continue;
        }

        size_t mapping_offset = cum_moe_counts[i02];

        {
            dim3 block_dims(std::min((unsigned int)ne10, 768u));
            dim3 grid_dims(num_src1_rows);
            k_copy_src_to_contiguous<<<grid_dims, block_dims, 0, stream>>>(
                    src1_original, src1_contiguous.get(), dev_row_mapping.get() + mapping_offset, ne10, ne11, nb11, nb12);
            CUDA_CHECK(cudaGetLastError());
        }

        src0_row.data = src0_original + i02*nb02;

        GGML_ASSERT(nb11 == sizeof(float)*ne10);
        GGML_ASSERT(nb1 == sizeof(float)*ne0);

        src1_row.ne[1] = num_src1_rows;
        src1_row.nb[1] = nb11;
        src1_row.nb[2] = num_src1_rows*nb11;
        src1_row.nb[3] = num_src1_rows*nb11;

        dst_row.ne[1] = num_src1_rows;
        dst_row.nb[1] = nb1;
        dst_row.nb[2] = num_src1_rows*nb1;
        dst_row.nb[3] = num_src1_rows*nb1;

        if (ggml_is_quantized(src0->type) &&
            ggml_cuda_can_use_mmq_id(src0->type, ggml_cuda_info().devices[ctx.device].cc, num_src1_rows)) {
            auto src1_padded_num_cols = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
            auto src1_padded_row_size = src1_padded_num_cols/ggml_blck_size(GGML_TYPE_Q8_1)*ggml_type_size(GGML_TYPE_Q8_1);
            auto src1_quantized_size  = src1_padded_row_size*num_src1_rows;
            if (true || num_src1_rows > MMVQ_MAX_BATCH_SIZE) {
                src1_quantized_size += get_mmq_x_max_host(ggml_cuda_info().devices[ctx.device].cc)*sizeof(block_q8_1_mmq);
                ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool(), src1_quantized_size);
                quantize_mmq_q8_1_cuda((const float *)src1_contiguous.get(), src1_quantized.get(), ne00, num_src1_rows, 1,
                        src1_padded_num_cols, src0->type, stream);
                src1_row.nb[1] = src1_padded_row_size;
                src1_row.nb[2] = src1_row.nb[3] = src1_row.nb[1]*num_src1_rows;
                ggml_cuda_mul_mat_q_id(ctx, &src0_row, &src1_row, nullptr, &dst_row, nullptr, src1_quantized.get());

                CUDA_CHECK(cudaGetLastError());
            } else {
                ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool(), src1_quantized_size);
                quantize_row_q8_1_cuda((const float *)src1_contiguous.get(), src1_quantized.get(), ne00, num_src1_rows, 1,
                        src1_padded_num_cols, src0->type, stream);
                src1_row.nb[1] = src1_padded_row_size;
                src1_row.nb[2] = src1_row.nb[3] = src1_row.nb[1]*num_src1_rows;
                ggml_cuda_op_mul_mat_vec_q(ctx, &src0_row, &src1_row, &dst_row, (const char *)src0_row.data, nullptr,
                        src1_quantized.get(), (float *)dst_row.data,
                        0, src0_row.ne[1], num_src1_rows, src1_padded_num_cols, stream);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            ggml_cuda_mul_mat(ctx, &src0_row, &src1_row, &dst_row, nullptr, 0);
        }

        {
            dim3 block_dims(std::min((unsigned int)ne0, 768u));
            dim3 grid_dims(num_src1_rows);
            k_copy_dst_from_contiguous<<<grid_dims, block_dims, 0, stream>>>(
                    dst_original, dst_contiguous.get(),
                    dev_row_mapping.get() + mapping_offset,
                    ne0,
                    nb1, nb2);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    return false;
}

static __global__ void ggml_cuda_relu_sqr_softcap_f32_kernel(
        const float * src,
        float * dst,
        const int64_t n,
        const float limit,
        const char * __restrict__ ids_data,
        const int64_t ids_nb0,
        const int64_t ids_nb1,
        const int64_t n_ff,
        const int64_t n_ids) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ids_data != nullptr) {
        const int64_t row = i / n_ff;
        const int64_t ie  = row % n_ids;
        const int64_t tok = row / n_ids;
        const int32_t i02 = *(const int32_t *) (ids_data + tok * ids_nb1 + ie * ids_nb0);
        if (i02 < 0) {
            return; // -2: preserve Pass-1 hit output; -1: already zeroed
        }
    }
    float x = src[i];
    if (limit >= 1e-6f) {
        x = limit * tanhf(x / limit);
    }
    dst[i] = x > 0.0f ? (x * x) : 0.0f;
}

static void ese_moe_union_diag_record(
        const ggml_tensor * ids,
        int64_t n_expert,
        int64_t n_tokens,
        cudaStream_t stream) {
    static const bool enabled = []() {
        const char * e = std::getenv("ESE_MOE_UNION_DIAG");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (!enabled || !ids || !ids->data || n_expert < 16 || n_tokens < 1 || n_tokens > 32) {
        return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    const int64_t k_exp = ids->ne[0];
    if (k_exp < 1 || k_exp > 16 || ids->type != GGML_TYPE_I32) {
        return;
    }
    struct DiagBucket {
        uint64_t calls = 0;
        double sum_u = 0.0;
        int min_u = 1000000;
        int max_u = 0;
        double sum_prefix_u[32] = {};
        double sum_adj_ov = 0.0;
        uint64_t adj_pairs = 0;
        int k_exp = 0;
        int n_expert = 0;
    };
    struct DiagState {
        std::mutex mu;
        DiagBucket by_T[33];
        ~DiagState() {
            bool any = false;
            for (int t = 1; t <= 32; ++t) if (by_T[t].calls > 0) any = true;
            if (!any) return;
            fprintf(stderr, "\n[ESE_MOE_UNION_DIAG] Active Unique Expert Union U(T) Summary:\n");
            for (int t = 1; t <= 32; ++t) {
                const auto & b = by_T[t];
                if (b.calls == 0) continue;
                const double mean_u = b.sum_u / (double) b.calls;
                const double eff_k = (double) (t * b.k_exp);
                const double reuse = 100.0 * (1.0 - mean_u / std::max(1.0, eff_k));
                const double adj_ov = b.adj_pairs > 0 ? (100.0 * b.sum_adj_ov / (double) b.adj_pairs) : 0.0;
                fprintf(stderr, "  T=%2d (E=%d, K=%d, calls=%llu): mean_U=%.2f (min=%d max=%d, %.1f%% reuse, adj_ov=%.1f%%)",
                        t, b.n_expert, b.k_exp, (unsigned long long) b.calls,
                        mean_u, b.min_u, b.max_u, reuse, adj_ov);
                if (t >= 2) {
                    fprintf(stderr, " | prefix_U:");
                    for (int p = 0; p < t && p < 16; ++p) {
                        fprintf(stderr, " %.1f", b.sum_prefix_u[p] / (double) b.calls);
                    }
                }
                fprintf(stderr, "\n");
            }
            fflush(stderr);
        }
    };
    static DiagState state;

    const size_t stride_bytes = ids->nb[1];
    std::vector<uint8_t> host_buf((size_t) n_tokens * stride_bytes);
    if (cudaMemcpyAsync(host_buf.data(), ids->data, host_buf.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return;
    }

    std::vector<uint8_t> seen((size_t) n_expert, 0);
    int prefix_u[32] = {};
    int cur_u = 0;
    double adj_sum = 0.0;
    uint64_t adj_cnt = 0;
    int prev_ids[16] = {};
    int prev_n = 0;

    for (int t = 0; t < (int) n_tokens; ++t) {
        const int32_t * row = reinterpret_cast<const int32_t *>(host_buf.data() + (size_t) t * stride_bytes);
        int cur_ids[16] = {};
        int cur_n = 0;
        for (int j = 0; j < (int) k_exp; ++j) {
            const int32_t e = row[j];
            if (e >= 0 && e < (int32_t) n_expert) {
                cur_ids[cur_n++] = e;
                if (!seen[(size_t) e]) {
                    seen[(size_t) e] = 1;
                    cur_u++;
                }
            }
        }
        prefix_u[t] = cur_u;
        if (t > 0 && cur_n > 0 && prev_n > 0) {
            int ov = 0;
            for (int a = 0; a < cur_n; ++a) {
                for (int b = 0; b < prev_n; ++b) {
                    if (cur_ids[a] == prev_ids[b]) { ov++; break; }
                }
            }
            adj_sum += (double) ov / (double) cur_n;
            adj_cnt++;
        }
        prev_n = cur_n;
        for (int a = 0; a < cur_n; ++a) prev_ids[a] = cur_ids[a];
    }

    std::lock_guard<std::mutex> lk(state.mu);
    auto & b = state.by_T[n_tokens];
    b.calls++;
    b.sum_u += (double) cur_u;
    if (cur_u < b.min_u) b.min_u = cur_u;
    if (cur_u > b.max_u) b.max_u = cur_u;
    for (int t = 0; t < (int) n_tokens && t < 32; ++t) {
        b.sum_prefix_u[t] += (double) prefix_u[t];
    }
    b.sum_adj_ov += adj_sum;
    b.adj_pairs += adj_cnt;
    b.k_exp = (int) k_exp;
    b.n_expert = (int) n_expert;
}

static int ggml_cuda_moe_up_gate_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cgraph * graph, int i, bool force_no_fuse_next = false) {
    ggml_tensor * next = (!force_no_fuse_next && i + 1 < graph->n_nodes) ? graph->nodes[i+1] : nullptr;
    if (next && ggml_expert_f32_enabled(next)) next = nullptr;
    ggml_tensor * hada = nullptr;
    if (next && next->op != GGML_OP_MUL_MAT_ID) {
        if (i + 2 < graph->n_nodes &&
            graph->nodes[i+1]->op == GGML_OP_HADAMARD &&
            graph->nodes[i+2]->op == GGML_OP_MUL_MAT_ID) {
            hada = graph->nodes[i+1];
            next = graph->nodes[i+2];
        }
    }

    const ggml_tensor * src0_1 = dst->src[0];
    const ggml_tensor * src0_2 = dst->src[1];
    const ggml_tensor * src0 = src0_1;
    const ggml_tensor * src1 = dst->src[2];
    const ggml_tensor * ids  = dst->src[3];
    ese_moe_union_diag_record(ids, src0_1->ne[2], src1->ne[2], ctx.stream());
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool f8 = src0_1->type == GGML_TYPE_F8_E4M3_KS || src0_1->type == GGML_TYPE_F8_E4M3_B128;
    if (f8) {
        const int last = ggml_cuda_moe_up_gate_f8(ctx, dst, graph, i, next, hada);
        if (last >= 0) return last;
    }

    // Fast zero-sync fused BF16/F16 up+gate+activation decode path (n_tokens <= 8, CUDA Graph safe).
    if ((src0_1->type == GGML_TYPE_BF16 || src0_1->type == GGML_TYPE_F16) &&
        (!src0_2 || (src0_2->type == src0_1->type && src0_2->nb[1] == src0_1->nb[1] && src0_2->nb[2] == src0_1->nb[2])) &&
        !dst->src[4] && !dst->src[5] &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
        src1->ne[1] == 1 && src1->ne[2] >= 1 && src1->ne[2] <= 8 && src1->ne[3] == 1 &&
        (src0_1->ne[0] % 8) == 0 &&
        src0_1->nb[0] == sizeof(uint16_t) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        ((reinterpret_cast<uintptr_t>(src0_1->data) & 15u) == 0) &&
        (!src0_2 || ((reinterpret_cast<uintptr_t>(src0_2->data) & 15u) == 0)) &&
        ((src0_1->nb[1] & 15u) == 0) && ((src0_1->nb[2] & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0) &&
        ((src1->nb[2] & 15u) == 0) &&
        ggml_backend_buffer_is_cuda(src0_1->buffer) &&
        (!src0_2 || ggml_backend_buffer_is_cuda(src0_2->buffer)) &&
        ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(ids->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer)) {
        const auto unary_op = (ggml_unary_op) dst->op_params[0];
        const bool is_unary_relu_sqr = (unary_op == GGML_UNARY_OP_RELU && src0_2 == nullptr);
        if (unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_GELU ||
            unary_op == GGML_UNARY_OP_SWIGLU_OAI || is_unary_relu_sqr) {
            const int device_id = ctx.device;
            auto * src0_1_ctx = (ggml_backend_cuda_buffer_context *) src0_1->buffer->context;
            auto * src0_2_ctx = src0_2 ? (ggml_backend_cuda_buffer_context *) src0_2->buffer->context : nullptr;
            auto * src1_ctx   = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
            auto * ids_ctx    = (ggml_backend_cuda_buffer_context *) ids->buffer->context;
            auto * dst_ctx    = (ggml_backend_cuda_buffer_context *) dst->buffer->context;
            if (src0_1_ctx->device == device_id && (!src0_2_ctx || src0_2_ctx->device == device_id) &&
                src1_ctx->device == device_id && ids_ctx->device == device_id && dst_ctx->device == device_id) {
                cudaStream_t stream = ctx.stream(device_id, 0);
                const int32_t n_ff = (int32_t) dst->ne[0];
                const char * up_base   = (src0_2 || is_unary_relu_sqr)
                    ? (const char *) src0_1->data
                    : ((const char *) src0_1->data + (size_t) n_ff * src0_1->nb[1]);
                const char * gate_base = is_unary_relu_sqr
                    ? nullptr
                    : (src0_2 ? (const char *) src0_2->data : (const char *) src0_1->data);
                const float limit = *(const float *) (dst->op_params + 1);
                const dim3 block(WARP_SIZE, 4);
                const dim3 grid((unsigned int) ((n_ff + 3) / 4), (unsigned int) ids->ne[0], (unsigned int) src1->ne[2]);
                const size_t ids_s1 = ids->nb[1] / sizeof(int32_t);
                const bool is_bf16 = (src0_1->type == GGML_TYPE_BF16);
                auto launch_ug = [&](auto bf_tag) {
                    constexpr bool BF = decltype(bf_tag)::value;
                    if (unary_op == GGML_UNARY_OP_SILU) {
                        gpu_expert_fused_up_gate_fp16_bf16_id_kernel<BF, 0><<<grid, block, 0, stream>>>(
                                up_base, gate_base, src0_1->nb[1], src0_1->nb[2],
                                (const char *) src1->data, src1->nb[2],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) dst->data, dst->nb[1], dst->nb[2],
                                (int32_t) src0_1->ne[0], n_ff, (int32_t) src0_1->ne[2], limit);
                    } else if (unary_op == GGML_UNARY_OP_GELU) {
                        gpu_expert_fused_up_gate_fp16_bf16_id_kernel<BF, 1><<<grid, block, 0, stream>>>(
                                up_base, gate_base, src0_1->nb[1], src0_1->nb[2],
                                (const char *) src1->data, src1->nb[2],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) dst->data, dst->nb[1], dst->nb[2],
                                (int32_t) src0_1->ne[0], n_ff, (int32_t) src0_1->ne[2], limit);
                    } else if (is_unary_relu_sqr) {
                        gpu_expert_fused_up_gate_fp16_bf16_id_kernel<BF, 3><<<grid, block, 0, stream>>>(
                                up_base, gate_base, src0_1->nb[1], src0_1->nb[2],
                                (const char *) src1->data, src1->nb[2],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) dst->data, dst->nb[1], dst->nb[2],
                                (int32_t) src0_1->ne[0], n_ff, (int32_t) src0_1->ne[2], limit);
                    } else {
                        gpu_expert_fused_up_gate_fp16_bf16_id_kernel<BF, 2><<<grid, block, 0, stream>>>(
                                up_base, gate_base, src0_1->nb[1], src0_1->nb[2],
                                (const char *) src1->data, src1->nb[2],
                                (const int32_t *) ids->data, ids_s1,
                                (char *) dst->data, dst->nb[1], dst->nb[2],
                                (int32_t) src0_1->ne[0], n_ff, (int32_t) src0_1->ne[2], limit);
                    }
                };
                if (is_bf16) launch_ug(std::true_type{});
                else         launch_ug(std::false_type{});
                CUDA_CHECK(cudaGetLastError());
                return i;
            }
        }
    }

    const bool mmvq_sparse_ext_ug = ggml_cuda_mmvq_moe_grouped_enabled() &&
        src1->ne[2] > 8 && src1->ne[2] <= 64 &&
        ids->ne[0] >= 1 && ids->ne[0] <= 16 &&
        src1->ne[2] * ids->ne[0] <= 512 &&
        src1->ne[2] * ids->ne[0] <= 2 * src0_1->ne[2] &&
        ggml_cuda_mmvq_moe_grouped_supported(src0_1->type) &&
        (!src0_2 || src0_1->type == src0_2->type);
    if (src1->ne[1] == 1 && (src1->ne[2] <= 8 || mmvq_sparse_ext_ug) && src1->ne[3] == 1 &&
        ggml_is_quantized(src0_1->type) &&
        (!src0_2 || ggml_is_quantized(src0_2->type)) &&
        ggml_backend_buffer_is_cuda(src0_1->buffer) &&
        (!src0_2 || ggml_backend_buffer_is_cuda(src0_2->buffer)) &&
        ggml_backend_buffer_is_cuda(src1->buffer) &&
        ggml_backend_buffer_is_cuda(dst->buffer) &&
        src1->type == GGML_TYPE_F32) {
        int device_id = ctx.device;
        ggml_backend_cuda_buffer_context * src0_1_ctx = (ggml_backend_cuda_buffer_context *) src0_1->buffer->context;
        ggml_backend_cuda_buffer_context * src0_2_ctx = src0_2 ? (ggml_backend_cuda_buffer_context *) src0_2->buffer->context : nullptr;
        ggml_backend_cuda_buffer_context * src1_ctx   = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx    = (ggml_backend_cuda_buffer_context *) dst->buffer->context;
        if (src0_1_ctx->device == device_id &&
            (!src0_2_ctx || src0_2_ctx->device == device_id) &&
            src1_ctx->device   == device_id &&
            dst_ctx->device    == device_id) {
            // Fast TG path
            const int64_t n_ids = ids->ne[0];
            auto stream = ctx.stream(device_id, 0);

            auto local_dst = *dst;
            local_dst.ne[2] = n_ids;
            local_dst.ne[1] = local_dst.ne[3] = 1;
            local_dst.nb[1] = local_dst.nb[2] = local_dst.nb[3] = local_dst.ne[0]*sizeof(float);

            auto local_src1 = *src1;
            local_src1.nb[2] = local_src1.nb[3] = 0;
            local_src1.ne[1] = local_src1.ne[2] = local_src1.ne[3] = 1;

            int Ny = src1->ne[2];

            const int64_t src1_padded_col_size = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
            ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
            GGML_ASSERT(src1->ne[0] % QK8_1 == 0);
            auto src_1_ddq_size = src1_padded_col_size*sizeof(block_q8_1)/QK8_1;
            // Note: no use is currently made of the quantization type passed into quantize_row_q8_1_cuda.
            //       If that were to change, we would need to adjust the code to handle src0_1->type != src0_2->type
            char * src1_quantized_ptr = ggml_cuda_get_or_quantize_q8_1(
                    ctx, src1, src1->ne[0], Ny, src1_padded_col_size,
                    (size_t)src_1_ddq_size * (size_t)Ny, src0_1->type, stream, src1_quantized);
            local_src1.data = src1_quantized_ptr;

            local_src1.nb[1] = src_1_ddq_size;

            bool fuse_next = next && next->op == GGML_OP_MUL_MAT_ID && ggml_is_quantized(next->src[0]->type) &&
                (Ny <= 8 || ggml_cuda_mmvq_moe_grouped_supported(next->src[0]->type)) &&
                ggml_backend_buffer_is_cuda(next->src[0]->buffer) &&
                ((ggml_backend_cuda_buffer_context *)next->src[0]->buffer->context)->device == device_id &&
                ggml_backend_buffer_is_cuda(next->buffer) &&
                ((ggml_backend_cuda_buffer_context *)next->buffer->context)->device == device_id;

            // MMVQ deliberately skips negative IDs. The single-launch batched MoE
            // kernel zeroes negative route positions inline; the per-token fallback
            // relies on cudaMemsetAsync.
            const bool batched_up_gate = ggml_cuda_mmvq_moe_batched_supported(src0_1->type);
            const bool batched_next    = fuse_next && ggml_cuda_mmvq_moe_batched_supported(next->src[0]->type);
            if (!batched_up_gate) ese_zero_bytes_cuda(dst->data, ggml_nbytes(dst), stream);
            if (fuse_next && !batched_next) ese_zero_bytes_cuda(next->data, ggml_nbytes(next), stream);

            auto unary_op = (ggml_unary_op)dst->op_params[0];
            float limit = *(const float *)(dst->op_params + 1);

            // Wave-3: build unique-expert groups ONCE on GPU for T = 2..8 and reuse across up_gate AND down_proj!
            ggml_cuda_pool_alloc<mmvq_moe_group> moe_groups(ctx.pool());
            int moe_n_groups_max = 0;
            if (Ny >= 2 && (batched_up_gate || batched_next)) {
                ggml_cuda_mmvq_build_moe_groups(ctx, ids, Ny, moe_groups, moe_n_groups_max, stream);
            }
            const mmvq_moe_group * moe_groups_ptr = moe_n_groups_max > 0 ? moe_groups.get() : nullptr;

            if (batched_up_gate) {
                if (src0_2) {
                    ggml_cuda_op_fused_mul_mat_vec_q_id_batched(ctx, src0_1, src1, ids, dst,
                            dst->src[4], dst->src[5],
                            (const char *)src0_1->data, (const char *)src0_2->data,
                            src1_quantized_ptr, (float *)dst->data,
                            Ny, src_1_ddq_size, dst->nb[1], dst->nb[2],
                            src1_padded_col_size, unary_op, limit, stream,
                            moe_groups_ptr, moe_n_groups_max);
                } else if (unary_op == GGML_UNARY_OP_RELU) {
                    ggml_cuda_op_mul_mat_vec_q_id_batched(ctx, src0_1, src1, ids, dst,
                            dst->src[4],
                            (const char *)src0_1->data, src1_quantized_ptr, (float *)dst->data,
                            Ny, 0, src_1_ddq_size, dst->nb[1], dst->nb[2],
                            src1_padded_col_size, stream,
                            moe_groups_ptr, moe_n_groups_max);
                    const int64_t n_el = ggml_nelements(dst);
                    const int64_t n_blk = (n_el + 255) / 256;
                    ggml_cuda_relu_sqr_softcap_f32_kernel<<<(uint32_t) n_blk, 256, 0, stream>>>(
                            (const float *)dst->data, (float *)dst->data, n_el, limit,
                            (const char *)ids->data, ids->nb[0], ids->nb[1], dst->ne[0], n_ids);
                } else {
                    auto local_src0_1 = *src0_1;
                    local_src0_1.ne[1] /= 2;
                    auto local_src0_2 = local_src0_1;
                    local_src0_2.data = (char *)local_src0_1.data + local_src0_1.ne[1]*local_src0_1.nb[1];
                    if (!dst->src[4]) {
                        ggml_cuda_op_fused_mul_mat_vec_q_id_batched(ctx, &local_src0_1, src1, ids, dst,
                                nullptr, nullptr,
                                (const char *)local_src0_2.data, (const char *)local_src0_1.data,
                                src1_quantized_ptr, (float *)dst->data,
                                Ny, src_1_ddq_size, dst->nb[1], dst->nb[2],
                                src1_padded_col_size, unary_op, limit, stream,
                                moe_groups_ptr, moe_n_groups_max);
                    } else {
                        GGML_ASSERT(!dst->src[5]);
                        auto local_bias_1 = *dst->src[4];
                        local_bias_1.ne[0] /= 2;
                        auto local_bias_2 = local_bias_1;
                        local_bias_2.data = (char *)local_bias_1.data + local_bias_1.ne[0]*local_bias_1.nb[0];
                        ggml_cuda_op_fused_mul_mat_vec_q_id_batched(ctx, &local_src0_1, src1, ids, dst,
                                &local_bias_2, &local_bias_1,
                                (const char *)local_src0_2.data, (const char *)local_src0_1.data,
                                src1_quantized_ptr, (float *)dst->data,
                                Ny, src_1_ddq_size, dst->nb[1], dst->nb[2],
                                src1_padded_col_size, unary_op, limit, stream,
                                moe_groups_ptr, moe_n_groups_max);
                    }
                }
                CUDA_CHECK(cudaGetLastError());
            } else {
                auto local_ids = *ids;
                local_ids.ne[1] = 1;

                for (int iy = 0; iy < Ny; ++iy) {
                    local_src1.data = src1_quantized_ptr + iy*src_1_ddq_size;
                    local_ids.data  = (char *)ids->data + iy*ids->nb[1];
                    local_dst.data  = (char *)dst->data + iy*dst->nb[2];
                    if (src0_2) {
                        ggml_cuda_op_fused_mul_mat_vec_q_id(ctx, src0_1, &local_src1, &local_ids, &local_dst,
                                dst->src[4], dst->src[5],
                                (const char *)src0_1->data, (const char *)src0_2->data,
                                (const float *)src1->data, (const char *)local_src1.data,
                                (float *)local_dst.data, 0, src0_1->ne[1], 1, src1_padded_col_size, unary_op, limit, stream);
                    } else if (unary_op == GGML_UNARY_OP_RELU) {
                        ggml_cuda_op_mul_mat_vec_q_id(ctx, src0_1, &local_src1, &local_ids, &local_dst,
                                dst->src[4],
                                (const char *)src0_1->data,
                                (const float *)src1->data, (const char *)local_src1.data,
                                (float *)local_dst.data, 0, src0_1->ne[1], 1, src1_padded_col_size, stream);
                        const int64_t n_el = ggml_nelements(&local_dst);
                        const int64_t n_blk = (n_el + 255) / 256;
                        ggml_cuda_relu_sqr_softcap_f32_kernel<<<(uint32_t) n_blk, 256, 0, stream>>>(
                                (const float *)local_dst.data, (float *)local_dst.data, n_el, limit,
                                (const char *)local_ids.data, local_ids.nb[0], 0, local_dst.ne[0], n_ids);
                    } else {
                        auto local_src0_1 = *src0_1;
                        local_src0_1.ne[1] /= 2;
                        auto local_src0_2 = local_src0_1;
                        local_src0_2.data = (char *)local_src0_1.data + local_src0_1.ne[1]*local_src0_1.nb[1];
                        if (!dst->src[4]) {
                            ggml_cuda_op_fused_mul_mat_vec_q_id(ctx, &local_src0_1, &local_src1, &local_ids, &local_dst,
                                    nullptr, nullptr,
                                    (const char *)local_src0_2.data, (const char *)local_src0_1.data,
                                    (const float *)src1->data, (const char *)local_src1.data,
                                    (float *)local_dst.data, 0, local_src0_1.ne[1], 1, src1_padded_col_size, unary_op, limit, stream);
                        } else {
                            GGML_ASSERT(!dst->src[5]);
                            auto local_bias_1 = *dst->src[4];
                            local_bias_1.ne[0] /= 2;
                            auto local_bias_2 = local_bias_1;
                            local_bias_2.data = (char *)local_bias_1.data + local_bias_1.ne[0]*local_bias_1.nb[0];
                            ggml_cuda_op_fused_mul_mat_vec_q_id(ctx, &local_src0_1, &local_src1, &local_ids, &local_dst,
                                    &local_bias_2, &local_bias_1,
                                    (const char *)local_src0_2.data, (const char *)local_src0_1.data,
                                    (const float *)src1->data, (const char *)local_src1.data,
                                    (float *)local_dst.data, 0, local_src0_1.ne[1], 1, src1_padded_col_size, unary_op, limit, stream);
                        }
                    }
                    CUDA_CHECK(cudaGetLastError());
                }
            }

            if (!fuse_next) return i;

            const int64_t dst_padded_col_size = GGML_PAD(dst->ne[0], MATRIX_ROW_PADDING);
            GGML_ASSERT(dst->ne[0] % QK8_1 == 0);
            auto dst_row_size = dst_padded_col_size*sizeof(block_q8_1)/QK8_1;
            auto dst_ddq_size = n_ids*dst_row_size;
            ggml_cuda_pool_alloc<char> dst_quantized(ctx.pool(), dst_ddq_size*Ny);
            int delta = 2;
            if (hada) {
                delta = 3;
                if (!(dst->ne[0] == dst_padded_col_size && ggml_cuda_op_hadamard_q8_1(ctx, hada, dst_quantized.get(), /*write_f32=*/false))) {
                    ggml_cuda_op_hadamard(ctx, hada);
                    quantize_row_q8_1_cuda((const float *)hada->data, (void *)dst_quantized.get(), dst->ne[0], n_ids*Ny, 1,
                            dst_padded_col_size, next->src[0]->type, stream);
                }
            } else {
                quantize_row_q8_1_cuda((const float *)dst->data, (void *)dst_quantized.get(), dst->ne[0], n_ids*Ny, 1,
                        dst_padded_col_size, next->src[0]->type, stream);
            }
            CUDA_CHECK(cudaGetLastError());

            int result = i + delta - 1;

            const bool fuse_add_id = i + delta < graph->n_nodes &&
                graph->nodes[i+delta]->op == GGML_OP_ADD_ID &&
                graph->nodes[i+delta]->src[0] == next &&
                graph->nodes[i+delta]->src[2] == ids;

            if (batched_next) {
                ggml_tensor * out_tensor = fuse_add_id ? graph->nodes[i+delta] : next;
                const ggml_tensor * bias_tensor = fuse_add_id ? graph->nodes[i+delta]->src[1] : nullptr;
                ggml_cuda_op_mul_mat_vec_q_id_batched(ctx, next->src[0], next->src[1], ids, out_tensor, bias_tensor,
                        (const char *)next->src[0]->data, dst_quantized.get(), (float *)out_tensor->data,
                        Ny, dst_row_size, dst_ddq_size,
                        next->ne[0] * sizeof(float), next->ne[0] * n_ids * sizeof(float),
                        dst_padded_col_size, stream,
                        moe_groups_ptr, moe_n_groups_max);
                CUDA_CHECK(cudaGetLastError());
                if (fuse_add_id) {
                    ++result;
                }
                return result;
            }

            local_dst.ne[2] = 1;

            auto local_next = *next;
            local_next.ne[2] = local_next.ne[1];
            local_next.ne[1] = local_next.ne[3] = 1;
            local_next.nb[2] = local_next.nb[1];

            local_src1 = *next->src[1];
            local_src1.ne[1] = local_src1.ne[2] = local_src1.ne[3] = 1;
            local_src1.nb[1] = local_src1.nb[2] = local_src1.nb[3] = dst_row_size;

            auto local_src0 = *next->src[0];
            local_src0.ne[2] = local_src0.ne[3] = 1;

            auto local_ids = *ids;
            local_ids.ne[1] = 1;

            for (int iy = 0; iy < Ny; ++iy) {
                local_ids.data  = (char *)ids->data + iy*ids->nb[1];
                auto this_dst_quantized = dst_quantized.get() + iy*dst_ddq_size;
                if (fuse_add_id) {
                    ggml_cuda_op_mul_mat_vec_q_id(ctx, &local_src0, &local_src1, &local_ids, &local_next, graph->nodes[i+delta]->src[1],
                            (const char *)next->src[0]->data, nullptr, this_dst_quantized, (float *)graph->nodes[i+delta]->data + iy*next->ne[0]*n_ids,
                            0, next->src[0]->ne[1], 1, dst_padded_col_size, stream);
                    if (iy == 0) {
                        ++result;
                    }
                } else {
                    ggml_cuda_op_mul_mat_vec_q_id(ctx, &local_src0, &local_src1, &local_ids, &local_next, nullptr,
                            (const char *)next->src[0]->data, nullptr, this_dst_quantized, (float *)next->data + iy*next->ne[0]*n_ids,
                            0, next->src[0]->ne[1], 1, dst_padded_col_size, stream);
                }
                CUDA_CHECK(cudaGetLastError());
            }

            return result;
        }
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    ggml_tensor dst_row = *dst;
    // dst_row is used as a synthetic MUL_MAT destination below. Do not pass
    // the fused MoE unary selector as a matrix-multiplication precision mode.
    dst_row.op = GGML_OP_MUL_MAT;
    dst_row.op_params[0] = GGML_PREC_DEFAULT;
    if (f8) dst_row.op_params[0] = GGML_PREC_DEFAULT;

    // The heuristics src1->ne[2] <= 32*src0->ne[2] to use the mul_mat_id implementation instead of the original version
    // is derived from
    //    * DeepSeek-Lite:  64 total, 6 active experts
    //    * GPT-OSS-20B  :  32 total, 4 active experts
    //    * Qwen3-30B-A3B: 128 total, 8 active experts
    // My original hypothesis was that it is dependent on the total/active experts ratio, but from these 3 it
    // looks like it really depends just on the total number of experts.
    // TODO: verify with more models, or perhaps make the magic constant '32' to be defined via a compile time define.
    // See ggml_cuda_mul_mat_id above: this fused gate/up path uses the same
    // indexed-MMQ kernels and needs the same batched fallback.
    const bool native = ggml_cuda_can_mul_mat_nvfp4_id(src0_1, src1, cc) && (!src0_2 || ggml_cuda_can_mul_mat_nvfp4_id(src0_2, src1, cc));
    const bool can_indexed_mmq = ggml_cuda_can_compute_row_ids(ctx.device, src1->ne[2]);
    if (can_indexed_mmq && (src1->ne[2] <= ctx.mmq_id_thresh*src0->ne[2] || native) &&
        ggml_is_quantized(src0_1->type) && (!src0_2 || src0_1->type == src0_2->type) && src1->ne[1] == 1 && src1->ne[3] == 1 &&
        ggml_cuda_can_use_mmq_id(src0_1->type, cc, src1->ne[2])) {

        const int64_t ne_get_rows = ne12 * n_ids;
        ggml_cuda_pool_alloc<int32_t> ids_device(ctx.pool(), ne_get_rows + ne_get_rows + n_as + 1);
        auto ids_src1 = ids_device.get();
        auto ids_dst  = ids_src1 + ne_get_rows;
        auto expert_bounds = ids_dst + ne_get_rows;

        // Gate/up sees one activation row per token broadcast to all selected experts.
        // Port the 1x quantize_src1 + 128-bit warp-per-block gather and fused up/gate->Q8_1
        // down path to resident all-GPU MoE prefill (opt-out via ESE_PREFILL_Q8_MODE or
        // GGML_CUDA_NO_MOE_QUANT_DEDUP).
        static const int prefill_q8_mode = []() -> int {
            const char * env = std::getenv("ESE_PREFILL_Q8_MODE");
            return (env && env[0]) ? std::atoi(env) : 3;
        }();
        static const bool disable_moe_quant_dedup = getenv("GGML_CUDA_NO_MOE_QUANT_DEDUP") != nullptr;

        const size_t  ts_src1         = ggml_type_size(src1->type);
        const int64_t src1_stride_tok = (int64_t) (src1->nb[2] / ts_src1);
        const int64_t ne10_padded     = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const int64_t n_ff            = dst->ne[0];
        const int64_t n_ff_padded     = GGML_PAD(n_ff, MATRIX_ROW_PADDING);
        const auto    unary_op        = (ggml_unary_op) dst->op_params[0];
        const float   limit           = *((const float *)(dst->op_params + 1));

        const bool use_1x_src1_gather =
            !native &&
            !disable_moe_quant_dedup &&
            ((prefill_q8_mode & 1) != 0) &&
            n_ids > 1 &&
            (ne10 % 4) == 0 &&
            (src1_stride_tok % 4) == 0 &&
            (ne10_padded % (4 * QK8_1)) == 0 &&
            ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0);

        const bool can_fuse_down_mmq =
            next && !hada && next->op == GGML_OP_MUL_MAT_ID &&
            next->src[1] == dst && next->src[2] == ids &&
            next->src[0]->ne[2] == src0_1->ne[2] &&
            ggml_backend_buffer_is_cuda(next->src[0]->buffer) &&
            ((const ggml_backend_cuda_buffer_context *) next->src[0]->buffer->context)->device == ctx.device &&
            ggml_backend_buffer_is_cuda(next->buffer) &&
            ((const ggml_backend_cuda_buffer_context *) next->buffer->context)->device == ctx.device &&
            ggml_is_quantized(next->src[0]->type) &&
            ggml_cuda_can_use_mmq_id(next->src[0]->type, cc, src1->ne[2]);

        const bool use_fused_down_q8 =
            can_fuse_down_mmq &&
            !native &&
            ((prefill_q8_mode & 2) != 0) &&
            !ggml_cuda_can_mul_mat_nvfp4_id(next->src[0], dst, cc) &&
            f8_readers(ctx, graph, dst) == 1 &&
            ggml_is_contiguous(dst) &&
            (n_ff % 4) == 0 &&
            (n_ff_padded % (4 * QK8_1)) == 0 &&
            (src0_2 != nullptr || unary_op != GGML_UNARY_OP_RELU || ((reinterpret_cast<uintptr_t>(dst->data) & 15u) == 0)) &&
            (unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_GELU ||
             unary_op == GGML_UNARY_OP_SWIGLU_OAI || unary_op == GGML_UNARY_OP_RELU);

        const bool dedup_moe_quant = !use_1x_src1_gather && !disable_moe_quant_dedup && n_ids > 1;

        // only_active_experts marks routes owned by another backend with an
        // out-of-range sentinel. The row compactor intentionally leaves those
        // entries unwritten, so provide a safe source row for the legacy
        // quantizer and -1 for the inverse map consumed by the broadcast path.
        if (!use_1x_src1_gather || !use_fused_down_q8) {
            CUDA_CHECK(cudaMemsetAsync(ids_src1, dedup_moe_quant ? 0xFF : 0,
                    ne_get_rows*sizeof(int32_t), stream));
        }
        CUDA_CHECK(cudaMemsetAsync(ids_dst, 0, ne_get_rows*sizeof(int32_t), stream));

        compute_row_ids((const int32_t *)ids->data, ids_src1, ids_dst, expert_bounds,
                ne02, ne12, n_ids, ne11, nb11, nb12, ids->nb[1], dedup_moe_quant, stream);

        const int64_t ne11_flat = ne12*n_ids;
        nvfp4_input input(ctx);
        ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
        if (native) {
            input.quantize(ctx, src1, ggml_get_input_scale(src0_1));
        } else {
            const size_t nbytes_src1_q8_1 = (size_t) ne11_flat * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1 +
                    (size_t) get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
            const size_t nbytes_down_q8_1 = use_fused_down_q8
                ? ((size_t) ne11_flat * (size_t) n_ff_padded * sizeof(block_q8_1) / QK8_1 +
                   (size_t) get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq))
                : 0u;
            src1_quantized.alloc(std::max(nbytes_src1_q8_1, nbytes_down_q8_1));

            if (use_1x_src1_gather) {
                quantize_mmq_q8_1_cuda_id_1x_gather(
                        ctx.pool(), (const float *) src1->data, ids_dst, expert_bounds, src1_quantized.get(),
                        src0_1->type, ne10, src1_stride_tok, ne10_padded, ne02, ne12, n_ids, stream);
            } else if (dedup_moe_quant) {
                quantize_mmq_q8_1_cuda_id_broadcast((const float *) src1->data, ids_src1, src1_quantized.get(),
                        src0_1->type, ne10, src1_stride_tok, ne10_padded, ne12, n_ids, stream);
            } else {
                quantize_mmq_q8_1_cuda_id((const float *)src1->data, ids_src1, src1_quantized.get(),
                        src0_1->type, ne10, src1->nb[1] / ts_src1, src1_stride_tok, src1_stride_tok,
                        ne10_padded, ne11_flat, 1, 1, stream);
            }
        }
        auto multiply = [&](const ggml_tensor * weight) {
            if (native) {
                ggml_cuda_gemm_nvfp4_id(ctx, weight, src1, &dst_row, ids_src1, ids_dst, expert_bounds,
                        input);
            } else {
                ggml_cuda_mul_mat_q_id(ctx, weight, src1, ids, &dst_row, (char *)ids_device.get(), src1_quantized.get());
            }
        };

        if (native && unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
            ggml_cuda_gemm_nvfp4_id(ctx, src0_1, src1, dst, ids_src1, ids_dst, expert_bounds,
                    input, true, src0_2, 1.702f, 7.0f);
        } else if (native && unary_op == GGML_UNARY_OP_SILU) {
            ggml_cuda_gemm_nvfp4_id(ctx, src0_1, src1, dst, ids_src1, ids_dst, expert_bounds,
                    input, true, src0_2, 0.0f, limit);
        } else if (src0_2) {
            ggml_cuda_pool_alloc<char> dst_up_contiguous(ctx.pool(), sizeof(float)*ggml_nelements(dst));
            ggml_cuda_pool_alloc<char> dst_gate_contiguous(ctx.pool(), sizeof(float)*ggml_nelements(dst));

            dst_row.data = dst_up_contiguous.get();
            multiply(src0_1);
            if (dst->src[4]) {
                ggml_cuda_add_id((const float *)dst_row.data, (const float *)dst->src[4]->data, (const int32_t *)ids->data,
                        (float *)dst_row.data, dst_row.ne[0], dst_row.ne[1], dst_row.ne[2], dst_row.ne[0], dst_row.ne[1],
                        dst->src[4]->ne[1], dst_row.nb[1], dst_row.nb[2], dst->src[4]->nb[1], ids->nb[1], stream);
                CUDA_CHECK(cudaGetLastError());
            }

            dst_row.data = dst_gate_contiguous.get();
            multiply(src0_2);
            if (dst->src[5]) {
                ggml_cuda_add_id((const float *)dst_row.data, (const float *)dst->src[5]->data, (const int32_t *)ids->data,
                        (float *)dst_row.data, dst_row.ne[0], dst_row.ne[1], dst_row.ne[2], dst_row.ne[0], dst_row.ne[1],
                        dst->src[5]->ne[1], dst_row.nb[1], dst_row.nb[2], dst->src[5]->nb[1], ids->nb[1], stream);
                CUDA_CHECK(cudaGetLastError());
            }

            if (use_fused_down_q8) {
                quantize_mmq_q8_1_cuda_fused_mul_unary(
                        (const float *) dst_gate_contiguous.get(), (const float *) dst_up_contiguous.get(),
                        src1_quantized.get(), ids_dst, expert_bounds,
                        next->src[0]->type, unary_op, /*two_comp=*/false,
                        ne02, n_ff, n_ff_padded, ne11_flat, limit, stream);
            } else if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32((const float *)dst_gate_contiguous.get(), (const float *)dst_up_contiguous.get(),
                            (float *)dst->data, ggml_nelements(dst), dst_row.ne[0], dst_row.ne[0], dst_row.ne[0],
                            1.702f, 7.0f, stream);
            } else {
                ggml_fused_mul_unary(ctx, unary_op, ggml_nelements(&dst_row),
                        (const float *)dst_gate_contiguous.get(), (const float *)dst_up_contiguous.get(),
                        (float *)dst->data, limit);
            }
        } else if (unary_op == GGML_UNARY_OP_RELU) {
            dst_row.data = dst->data;
            multiply(src0_1);
            if (dst->src[4]) {
                GGML_ASSERT(!dst->src[5]);
                ggml_cuda_add_id((const float *)dst_row.data, (const float *)dst->src[4]->data, (const int32_t *)ids->data,
                        (float *)dst_row.data, dst_row.ne[0], dst_row.ne[1], dst_row.ne[2], dst_row.ne[0], dst_row.ne[1],
                        dst->src[4]->ne[1], dst_row.nb[1], dst_row.nb[2], dst->src[4]->nb[1], ids->nb[1], stream);
                CUDA_CHECK(cudaGetLastError());
            }
            if (use_fused_down_q8) {
                quantize_mmq_q8_1_cuda_fused_mul_unary(
                        (const float *) dst->data, nullptr,
                        src1_quantized.get(), ids_dst, expert_bounds,
                        next->src[0]->type, unary_op, /*two_comp=*/false,
                        ne02, n_ff, n_ff_padded, ne11_flat, limit, stream);
            } else {
                const int64_t n_el = ggml_nelements(dst);
                const int64_t n_blk = (n_el + 255) / 256;
                ggml_cuda_relu_sqr_softcap_f32_kernel<<<(uint32_t) n_blk, 256, 0, stream>>>(
                        (const float *)dst->data, (float *)dst->data, n_el, limit,
                        (const char *)ids->data, ids->nb[0], ids->nb[1], dst->ne[0], n_ids);
            }
        } else {
            ggml_cuda_pool_alloc<char> dst_up_gate_contiguous(ctx.pool(), 2*sizeof(float)*ggml_nelements(dst));
            dst_row.ne[0] *= 2;
            dst_row.nb[1] *= 2;
            dst_row.nb[2] *= 2;
            dst_row.nb[3] *= 2;
            dst_row.data = dst_up_gate_contiguous.get();
            multiply(src0_1);
            if (dst->src[4]) {
                GGML_ASSERT(!dst->src[5]);
                ggml_cuda_add_id((const float *)dst_row.data, (const float *)dst->src[4]->data, (const int32_t *)ids->data,
                        (float *)dst_row.data, dst_row.ne[0], dst_row.ne[1], dst_row.ne[2], dst_row.ne[0], dst_row.ne[1],
                        dst->src[4]->ne[1], dst_row.nb[1], dst_row.nb[2], dst->src[4]->nb[1], ids->nb[1], stream);
                CUDA_CHECK(cudaGetLastError());
            }

            if (use_fused_down_q8) {
                quantize_mmq_q8_1_cuda_fused_mul_unary(
                        (const float *) dst_up_gate_contiguous.get(), nullptr,
                        src1_quantized.get(), ids_dst, expert_bounds,
                        next->src[0]->type, unary_op, /*two_comp=*/true,
                        ne02, n_ff, n_ff_padded, ne11_flat, limit, stream);
            } else if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32((const float *)dst_up_gate_contiguous.get(), (const float *)dst_up_gate_contiguous.get() + dst->ne[0],
                        (float *)dst->data, ggml_nelements(dst), dst->ne[0], src0_1->ne[1], src0_1->ne[1],
                        1.702f, 7.0f, stream);
            } else {
                ggml_fused_mul_unary(ctx, unary_op, ggml_nelements(dst), dst->ne[0],
                        (const float *)dst_up_gate_contiguous.get(), (float *)dst->data, limit);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        if (can_fuse_down_mmq) {
            if (use_fused_down_q8) {
                ggml_cuda_mul_mat_q_id(ctx, next->src[0], dst, ids, next, (char *) ids_device.get(), src1_quantized.get());
            } else {
                // Reuse expert_bounds and ids_dst from up+gate: down's input dst has ne[1] == n_ids,
                // so down's ids_src1 is identical to up+gate's ids_dst (saves full compute_row_ids!).
                CUDA_CHECK(cudaMemcpyAsync(ids_src1, ids_dst, (size_t) ne_get_rows * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream));
                ggml_cuda_mul_mat_q_id(ctx, next->src[0], dst, ids, next, (char *) ids_device.get(), nullptr);
            }
            return i+1;
        }

        return i;
    }

    ggml_tensor src0_1_row = *src0_1;
    ggml_tensor src0_2_row; if (src0_2) src0_2_row = *src0_2;
    ggml_tensor src1_row   = *src1;
    ggml_tensor final_dst;
    ggml_tensor final_src;

    char * src0_1_original = (char *) src0_1->data;
    char * src0_2_original = src0_2 ? (char *) src0_2->data : nullptr;
    char * src1_original   = (char *) src1->data;
    char * dst_original    = (char *)  dst->data;

    src0_1_row.ne[2] = 1;
    src0_1_row.ne[3] = 1;
    src0_1_row.nb[3] = nb02;
    src0_1_row.view_src = dst->src[0];
    if (src0_2) {
        src0_2_row.ne[2] = 1;
        src0_2_row.ne[3] = 1;
        src0_2_row.nb[3] = nb02;
        src0_2_row.view_src = dst->src[1];
    }

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[2] = nb1;
    dst_row.nb[3] = nb1;

    bool fuse_down = next && !hada && next->op == GGML_OP_MUL_MAT_ID && next->src[1]->data == dst->data && next->src[2] == ids &&
        f8_readers(ctx, graph, next->src[1]) == 1;
    // The down result of an expert is written to next before the up/gate data of the remaining experts is read.
    // If the up/gate experts are copies of host tensors, next may have been allocated on top of them.
    for (int j = 0; fuse_down && j < GGML_MAX_SRC; ++j) {
        auto src = dst->src[j];
        fuse_down = !src || (const char *)src->data >= (const char *)next->data + ggml_nbytes(next) ||
                            (const char *)next->data >= (const char *)src->data + ggml_nbytes(src);
    }
    if (fuse_down) {
        final_dst = *next;
        final_dst.ne[1] = final_dst.ne[2] = final_dst.ne[3] = 1;
        final_dst.nb[2] = final_dst.nb[3] = final_dst.nb[1];
        final_src = *next->src[0];
        final_src.ne[2] = final_src.ne[3] = 1;
        final_src.nb[3] = final_src.nb[2];
        final_src.view_src = next->src[0];
    }

    ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
    bool use_quantized_src1 = false;
    int64_t src1_padded_num_cols = 0, src1_padded_row_size = 0, src1_quantized_size = 0;
    if (ggml_is_quantized(src0_1->type) && (!src0_2 || src0_1->type == src0_2->type) && src1->ne[1] == 1 && src1->ne[3] == 1) {
        if (ggml_cuda_can_use_mmq_id(src0_1->type, cc, src1->ne[2])) {
            src1_padded_num_cols = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
            src1_padded_row_size = src1_padded_num_cols/ggml_blck_size(GGML_TYPE_Q8_1)*ggml_type_size(GGML_TYPE_Q8_1);
            src1_quantized_size  = src1_padded_row_size*src1->ne[2] + get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
            src1_quantized.alloc(src1_quantized_size);
            use_quantized_src1 = true;
        }
    }
    ggml_cuda_pool_alloc<char> src1_contiguous(ctx.pool());
    if (!use_quantized_src1) {
        src1_contiguous.alloc(sizeof(float)*ggml_nelements(src1));
    }
    const bool is_single_relu_sqr = !src0_2 && ((ggml_unary_op) dst->op_params[0] == GGML_UNARY_OP_RELU);
    ggml_cuda_pool_alloc<char> dst_up_contiguous(ctx.pool()), dst_gate_contiguous(ctx.pool());
    if (src0_2 || is_single_relu_sqr) {
        dst_up_contiguous.alloc(sizeof(float)*ggml_nelements(dst));
        dst_gate_contiguous.alloc(sizeof(float)*ggml_nelements(dst));
    } else {
        dst_up_contiguous.alloc(2*sizeof(float)*ggml_nelements(dst));
        dst_gate_contiguous.alloc(sizeof(float)*ggml_nelements(dst));
    }
    src1_row.data = src1_contiguous.get();

    ggml_cuda_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool());
    std::vector<int> moe_counts, cum_moe_counts;

    bool is_ser = prepare_row_mappigs(ctx, n_as, n_ids, ids, moe_counts, cum_moe_counts, dev_row_mapping);
    if (is_ser) {
        if (fuse_down) {
            CUDA_CHECK(cudaMemsetAsync(next->data, 0, ggml_nbytes(next), stream));
        } else {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        }
    }

    ggml_cuda_pool_alloc<char> final_dst_contiguous(ctx.pool());
    if (fuse_down) {
        const int max_rows = *std::max_element(moe_counts.begin(), moe_counts.end());
        final_dst.data = final_dst_contiguous.alloc(sizeof(float)*next->ne[0]*max_rows);
        final_dst.src[1] = &dst_row;
    }

    for (int64_t i02 = 0; i02 < n_as; i02++) {
        int64_t num_src1_rows = moe_counts[i02];

        if (num_src1_rows == 0) continue;
        size_t mapping_offset = cum_moe_counts[i02];

        if (use_quantized_src1) {
            quantize_mmq_q8_1_id_cuda((const float *)src1->data, src1_quantized.get(), (const char *)(dev_row_mapping.get() + mapping_offset),
                    src1->ne[0], num_src1_rows, src1_padded_num_cols, src0_1->type, stream);
            CUDA_CHECK(cudaGetLastError());
            src1_row.data = src1_quantized.get();
        }
        else {
            dim3 block_dims(std::min((unsigned int)ne10, 768u));
            dim3 grid_dims(num_src1_rows);
            k_copy_src_to_contiguous<<<grid_dims, block_dims, 0, stream>>>(
                    src1_original, src1_contiguous.get(), dev_row_mapping.get() + mapping_offset, ne10, ne11, nb11, nb12);
            CUDA_CHECK(cudaGetLastError());
            src1_row.data = src1_contiguous.get();
        }

        src0_1_row.data = src0_1_original + i02*nb02;
        if (src0_2_original) src0_2_row.data = src0_2_original + i02*nb02;

        GGML_ASSERT(nb11 == sizeof(float)*ne10);
        GGML_ASSERT(nb1 == sizeof(float)*ne0);

        auto nb1l = nb1;
        if (!src0_2 && !is_single_relu_sqr) {
            nb1l = nb1*2;
            dst_row.ne[0] = dst->ne[0] * 2;
        }

        src1_row.ne[1] = num_src1_rows;
        src1_row.nb[1] = use_quantized_src1 ? src1_padded_row_size : nb11;
        src1_row.nb[2] = num_src1_rows*src1_row.nb[1];
        src1_row.nb[3] = num_src1_rows*src1_row.nb[1];

        dst_row.ne[1] = num_src1_rows;
        dst_row.nb[1] = nb1l;
        dst_row.nb[2] = num_src1_rows*nb1l;
        dst_row.nb[3] = num_src1_rows*nb1l;

        dst_row.data  =  dst_up_contiguous.get();
        if (use_quantized_src1) {
            ggml_cuda_mul_mat_q_id(ctx, &src0_1_row, &src1_row, nullptr, &dst_row, nullptr, src1_quantized.get());
        } else {
            ggml_cuda_mul_mat(ctx, &src0_1_row, &src1_row, &dst_row, nullptr, 0);
        }
        CUDA_CHECK(cudaGetLastError());

        if (dst->src[4]) {
            GGML_ASSERT(dst_row.ne[0] == dst->src[4]->ne[0]);
            dim3 block_dims(std::min(uint32_t(dst_row.ne[0]), 768u));
            dim3 grid_dims(num_src1_rows);
            k_quick_add<<<grid_dims, block_dims, 0, stream>>>(dst_row.ne[0], (const float *)dst_row.data,
                    (const float *)((const char *)dst->src[4]->data + i02*dst->src[4]->nb[1]), (float *)dst_row.data);
            CUDA_CHECK(cudaGetLastError());
        }

        auto unary_op = (ggml_unary_op)dst->op_params[0];
        float limit = *(const float *)(dst->op_params + 1);
        //printf("%s: using limit = %g\n", __func__, limit);
        if (src0_2) {
            dst_row.data  = dst_gate_contiguous.get();
            if (use_quantized_src1) {
                ggml_cuda_mul_mat_q_id(ctx, &src0_2_row, &src1_row, nullptr, &dst_row, nullptr, src1_quantized.get());
            } else {
                ggml_cuda_mul_mat(ctx, &src0_2_row, &src1_row, &dst_row, nullptr, 0);
            }
            CUDA_CHECK(cudaGetLastError());

            if (dst->src[5]) {
                dim3 block_dims(std::min(uint32_t(dst_row.ne[0]), 768u));
                dim3 grid_dims(num_src1_rows);
                k_quick_add<<<grid_dims, block_dims, 0, stream>>>(dst_row.ne[0], (const float *)dst_row.data,
                        (const float *)((const char *)dst->src[5]->data + i02*dst->src[5]->nb[1]), (float *)dst_row.data);
                CUDA_CHECK(cudaGetLastError());
            }
            if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32((const float *)dst_gate_contiguous.get(), (const float *)dst_up_contiguous.get(),
                        (float *)dst_gate_contiguous.get(), ggml_nelements(&dst_row), dst_row.ne[0],  dst_row.ne[0],  dst_row.ne[0],
                        1.702f, 7.0f, stream);
            } else {
                ggml_fused_mul_unary(ctx, (ggml_unary_op)dst->op_params[0], ggml_nelements(&dst_row),
                        (const float *)dst_gate_contiguous.get(), (const float *)dst_up_contiguous.get(),
                        (float *)dst_gate_contiguous.get(), limit);
            }
        } else if (is_single_relu_sqr) {
            const int64_t n_el = ggml_nelements(&dst_row);
            const int64_t n_blk = (n_el + 255) / 256;
            ggml_cuda_relu_sqr_softcap_f32_kernel<<<(uint32_t) n_blk, 256, 0, stream>>>(
                    (const float *)dst_up_contiguous.get(), (float *)dst_gate_contiguous.get(),
                    n_el, limit, nullptr, 0, 0, 0, 0);
            dst_row.data = dst_gate_contiguous.get();
        } else {
            if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
                ggml_swiglu_oai_cuda_f32((const float *)dst_up_contiguous.get(), (const float *)dst_up_contiguous.get() + dst->ne[0],
                        (float *)dst_gate_contiguous.get(), ggml_nelements(&dst_row)/2, dst->ne[0], src0_1->ne[1], src0_1->ne[1],
                        1.702f, 7.0f, stream);
            } else {
                ggml_fused_mul_unary(ctx, (ggml_unary_op)dst->op_params[0], ggml_nelements(&dst_row)/2, dst->ne[0],
                        (const float *)dst_up_contiguous.get(), (float *)dst_gate_contiguous.get(), limit);
            }
            dst_row.data = dst_gate_contiguous.get();
            dst_row.ne[0] /= 2;
            dst_row.nb[1] /= 2;
            dst_row.nb[2] /= 2;
            dst_row.nb[3] /= 2;
        }
        CUDA_CHECK(cudaGetLastError());

        if (fuse_down) {

            final_dst.ne[1] = num_src1_rows;
            final_dst.nb[1] = final_dst.ne[0]*sizeof(float);
            final_dst.nb[2] = final_dst.nb[3] = num_src1_rows*final_dst.nb[1];
            final_src.data = (char *)next->src[0]->data + i02*next->src[0]->nb[2];
            if (ggml_is_quantized(next->src[0]->type) &&
                ggml_cuda_can_use_mmq_id(final_src.type, cc, dst_row.ne[1])) {
                ggml_cuda_mul_mat_q_id(ctx, &final_src, &dst_row, nullptr, &final_dst, nullptr, nullptr);
            } else {
                ggml_cuda_mul_mat(ctx, &final_src, &dst_row, &final_dst, nullptr, 0);
            }
            CUDA_CHECK(cudaGetLastError());

            dim3 block_dims(std::min((unsigned int)next->ne[0], 768u));
            dim3 grid_dims(num_src1_rows);
            k_copy_dst_from_contiguous<<<grid_dims, block_dims, 0, stream>>>(
                    (char *)next->data, final_dst_contiguous.get(),
                    dev_row_mapping.get() + mapping_offset,
                    next->ne[0],
                    next->nb[1], next->nb[2]);
            CUDA_CHECK(cudaGetLastError());

        }
        else {

            dim3 block_dims(std::min((unsigned int)ne0, 768u));
            dim3 grid_dims(num_src1_rows);
            k_copy_dst_from_contiguous<<<grid_dims, block_dims, 0, stream>>>(
                    dst_original, dst_gate_contiguous.get(),
                    dev_row_mapping.get() + mapping_offset,
                    ne0,
                    nb1, nb2);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    return fuse_down ? i+1 : i;
}

static void ggml_cuda_up_gate_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0_1 = dst->src[0];
    const ggml_tensor * src0_2 = dst->src[1];
    const ggml_tensor * src1 = dst->src[2];

    GGML_ASSERT(ggml_is_quantized(src0_1->type));
    GGML_ASSERT(src0_1->type == src0_2->type);
    GGML_ASSERT(src1->ne[2] == 1);
    GGML_ASSERT(src1->ne[3] == 1);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    auto stream = ctx.stream();

    float limit = *(const float *)(dst->op_params + 1);

    auto ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    auto nb10_padded = ne10_padded*sizeof(block_q8_1)/QK8_1;
    auto quantized_size = nb10_padded*src1->ne[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool use_mmvq = src1->ne[1] <= ggml_cuda_mmvq_max_batch_size(cc);
    if (!use_mmvq) {
        quantized_size += get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
    }
    const bool use_mmq = ggml_cuda_should_use_mmq(src0_1->type, cc, src1->ne[1]);
    const bool native_up = !use_mmvq && ggml_cuda_can_mul_mat_nvfp4(src0_1, src1, cc);
    const bool native_gate = !use_mmvq && ggml_cuda_can_mul_mat_nvfp4(src0_2, src1, cc);
    const bool native_pair = native_up && native_gate && ggml_cuda_nvfp4_same_input_scale(src0_1, src0_2)
        && use_mmq;
    if (native_pair && dst->op_params[0] == GGML_UNARY_OP_SILU) {
        ggml_cuda_up_gate_nvfp4(ctx, src0_1, src0_2, src1, dst, limit);
        return;
    }
    ggml_cuda_pool_alloc<char> src1_quantized(ctx.pool());
    ggml_cuda_pool_alloc<float> dst_up(ctx.pool());
    if (use_mmvq) {
        const char * src1_quantized_ptr = ggml_cuda_get_or_quantize_q8_1(
                ctx, src1, src1->ne[0], src1->ne[1], ne10_padded, quantized_size,
                src0_1->type, stream, src1_quantized);

        static const bool fused_batch_vectors = [] {
            const char * value = std::getenv("ESE_CUDA_FUSED_BATCH_VECTOR");
            return value && strcmp(value, "1") == 0;
        }();
        const bool can_dense_fused_batch = src1->ne[1] > 1 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
                ggml_is_contiguous(src1) && src0_1->ne[2] == 1 && dst->ne[2] == 1 &&
                !dst->src[4] && !dst->src[5] &&
                (fused_batch_vectors || ggml_cuda_mmvq_moe_batched_supported(src0_1->type));
        if ((src1->ne[1] == 1 || can_dense_fused_batch) && src0_1->type == src0_2->type) {
            ggml_cuda_op_fused_mul_mat_vec_q_id(ctx, src0_1, src1, nullptr, dst,
                    dst->src[4], dst->src[5],
                    (const char *)src0_1->data, (const char *)src0_2->data, (const float *)src1->data, src1_quantized_ptr,
                    (float *)dst->data, 0, src0_1->ne[1], src1->ne[1], ne10_padded,
                    (ggml_unary_op)dst->op_params[0], limit, stream);
            return;
        }

        dst_up.alloc(ggml_nelements(dst));
        ggml_cuda_op_mul_mat_vec_q(ctx, src0_1, src1, dst, (const char *)src0_1->data, nullptr, src1_quantized_ptr, dst_up.get(),
                0, src0_1->ne[1], src1->ne[1], ne10_padded, stream);
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_op_mul_mat_vec_q(ctx, src0_2, src1, dst, (const char *)src0_2->data, nullptr, src1_quantized_ptr, (float *)dst->data,
                0, src0_2->ne[1], src1->ne[1], ne10_padded, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        if (!native_up && !native_gate) src1_quantized.alloc(quantized_size);
        dst_up.alloc(ggml_nelements(dst));

        if (native_pair) {
            ggml_cuda_mul_mat_nvfp4_pair(ctx, src0_1, src0_2, src1, dst_up.get(), (float *) dst->data);
        } else if (!native_up && !native_gate && use_mmq) {
            quantize_mmq_q8_1_cuda((const float *)src1->data, src1_quantized.get(), src1->ne[0], src1->ne[1], 1,
                    ne10_padded, src0_1->type, stream);
            CUDA_CHECK(cudaGetLastError());

            ggml_cuda_op_mul_mat_q(ctx, src0_1, src1, dst, (const char *)src0_1->data, nullptr, src1_quantized.get(), dst_up.get(),
                    0, src0_1->ne[1], src1->ne[1], ne10_padded, stream);
            CUDA_CHECK(cudaGetLastError());

            ggml_cuda_op_mul_mat_q(ctx, src0_2, src1, dst, (const char *)src0_2->data, nullptr, src1_quantized.get(), (float *)dst->data,
                    0, src0_2->ne[1], src1->ne[1], ne10_padded, stream);
            CUDA_CHECK(cudaGetLastError());
        } else {
            auto local_dst = *dst;
            local_dst.op_params[0] = GGML_PREC_DEFAULT;
            local_dst.data = dst_up.get();
            ggml_cuda_mul_mat(ctx, src0_1, src1, &local_dst, nullptr, 0);
            local_dst.data = dst->data;
            ggml_cuda_mul_mat(ctx, src0_2, src1, &local_dst, nullptr, 0);
        }
    }

    auto unary_op = (ggml_unary_op)dst->op_params[0];
    if (unary_op == GGML_UNARY_OP_SWIGLU_OAI) {
        ggml_swiglu_oai_cuda_f32((const float *)dst->data, (const float *)dst_up.get(),
                (float *)dst->data, ggml_nelements(dst), dst->ne[0],  dst->ne[0],  dst->ne[0],
                1.702f, 7.0f, stream);
    } else {
        //printf("%s: using limit = %g\n", __func__, limit);
        ggml_fused_mul_unary(ctx, unary_op, ggml_nelements(dst),
                (const float *)dst->data, dst_up.get(), (float *)dst->data, limit);
    }
    CUDA_CHECK(cudaGetLastError());

}

static int ggml_cuda_try_fuse_delta_net_qk_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = []() {
        const char * env = std::getenv("ESE_CUDA_DISABLE_DN_NORM_FUSE");
        return env != nullptr && env[0] != '\0' && strcmp(env, "0") != 0;
    }();
    if (disabled || !cgraph || i >= cgraph->n_nodes) return -1;

    const auto tensor_on_device = [&](const ggml_tensor * t) -> bool {
        if (!t) return false;
        const ggml_backend_buffer_t buf = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
        if (!buf || !ggml_backend_buffer_is_cuda(buf)) return false;
        return ((const ggml_backend_cuda_buffer_context *)buf->context)->device == ctx.device;
    };

    const auto parse_norm = [&](int idx, int expected_mode,
                                const ggml_tensor *& norm_node,
                                const ggml_tensor *& out_node,
                                const ggml_tensor *& raw_in,
                                float & eps,
                                float & out_scale,
                                int & mode,
                                int & next_idx) -> bool {
        if (idx >= cgraph->n_nodes) return false;
        const ggml_tensor * n0 = cgraph->nodes[idx];
        if (!n0 || n0->type != GGML_TYPE_F32 || !ggml_is_contiguous(n0)) return false;
        if (n0->op == GGML_OP_RMS_NORM) {
            if (expected_mode != 0 && expected_mode != 1) return false;
            if (idx + 1 >= cgraph->n_nodes) return false;
            const ggml_tensor * n1 = cgraph->nodes[idx + 1];
            if (!n1 || n1->op != GGML_OP_SCALE || n1->src[0] != n0 ||
                n1->type != GGML_TYPE_F32 || !ggml_are_same_shape(n0, n1) || !ggml_is_contiguous(n1)) {
                return false;
            }
            float sc = 1.0f, bias = 0.0f;
            memcpy(&eps,  (const float *)n0->op_params,     sizeof(float));
            memcpy(&sc,   (const float *)n1->op_params + 0, sizeof(float));
            memcpy(&bias, (const float *)n1->op_params + 1, sizeof(float));
            if (bias != 0.0f) return false;
            norm_node = n0;
            out_node  = n1;
            raw_in    = n0->src[0];
            out_scale = sc;
            mode      = 1;
            next_idx  = idx + 2;
            return true;
        }
        if (n0->op == GGML_OP_L2_NORM) {
            if (expected_mode != 0 && expected_mode != 2) return false;
            memcpy(&eps, (const float *)n0->op_params, sizeof(float));
            norm_node = n0;
            out_node  = n0;
            raw_in    = n0->src[0];
            out_scale = 1.0f;
            mode      = 2;
            next_idx  = idx + 1;
            return true;
        }
        return false;
    };

    const ggml_tensor * q_norm = nullptr;
    const ggml_tensor * q_out  = nullptr;
    const ggml_tensor * q_raw  = nullptr;
    float q_eps = 0.0f, q_scale = 1.0f;
    int norm_mode = 0;
    int pos = 0;
    if (!parse_norm(i, 0, q_norm, q_out, q_raw, q_eps, q_scale, norm_mode, pos)) return -1;

    while (pos < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[pos])) ++pos;

    const ggml_tensor * k_norm = nullptr;
    const ggml_tensor * k_out  = nullptr;
    const ggml_tensor * k_raw  = nullptr;
    float k_eps = 0.0f, k_scale = 1.0f;
    int k_mode = 0;
    if (!parse_norm(pos, norm_mode, k_norm, k_out, k_raw, k_eps, k_scale, k_mode, pos)) return -1;

    while (pos < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[pos])) ++pos;
    if (pos >= cgraph->n_nodes) return -1;

    // Optional fused gate (CONT? -> ADD -> SOFTPLUS -> MUL) + strided beta (CONT?)
    // immediately between k_norm and DELTA_NET (when merged_ba deferred expansion).
    static const bool disable_dn_ba = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_DN_BA_FUSE");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    const ggml_tensor * a_cont   = nullptr;
    const ggml_tensor * a_add_in = nullptr;
    const ggml_tensor * a_add    = nullptr;
    const ggml_tensor * a_sp     = nullptr;
    const ggml_tensor * a_mul    = nullptr;
    const ggml_tensor * b_cont   = nullptr;
    bool parsed_ba = false;
    if (!disable_dn_ba && cgraph->nodes[pos]->op != GGML_OP_DELTA_NET) {
        int p2 = pos;
        if (p2 < cgraph->n_nodes && cgraph->nodes[p2]->op == GGML_OP_CONT) {
            a_cont = cgraph->nodes[p2++];
            while (p2 < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[p2])) ++p2;
        }
        if (p2 + 2 < cgraph->n_nodes &&
            cgraph->nodes[p2]->op == GGML_OP_ADD &&
            cgraph->nodes[p2+1]->op == GGML_OP_UNARY &&
            (ggml_unary_op)cgraph->nodes[p2+1]->op_params[0] == GGML_UNARY_OP_SOFTPLUS &&
            cgraph->nodes[p2+1]->src[0] == cgraph->nodes[p2] &&
            cgraph->nodes[p2+2]->op == GGML_OP_MUL &&
            cgraph->nodes[p2+2]->src[0] == cgraph->nodes[p2+1]) {
            a_add = cgraph->nodes[p2];
            a_sp  = cgraph->nodes[p2+1];
            a_mul = cgraph->nodes[p2+2];
            a_add_in = a_add->src[0];
            p2 += 3;
            while (p2 < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[p2])) ++p2;
            if (p2 < cgraph->n_nodes && cgraph->nodes[p2]->op == GGML_OP_CONT) {
                b_cont = cgraph->nodes[p2++];
                while (p2 < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[p2])) ++p2;
            }
            if (p2 < cgraph->n_nodes && cgraph->nodes[p2]->op == GGML_OP_DELTA_NET) {
                const bool a_chain_ok = !a_cont || (a_add_in && a_add_in->data == a_cont->data);
                if (a_chain_ok) {
                    pos = p2;
                    parsed_ba = true;
                }
            }
        }
    }

    ggml_tensor * dn = cgraph->nodes[pos];
    if (!dn || dn->op != GGML_OP_DELTA_NET || dn->op_params[2] != 0) return -1;

    const ggml_tensor * q_in    = dn->src[0];
    const ggml_tensor * k_in    = dn->src[1];
    const ggml_tensor * v_in    = dn->src[2];
    const ggml_tensor * g_in    = dn->src[3];
    const ggml_tensor * beta_in = dn->src[4];
    if (!q_in || !k_in || !v_in || !g_in || !beta_in || q_in == k_in) return -1;

    const int64_t head_dim = q_in->ne[0];
    const int64_t n_tokens = q_in->ne[1];
    const int64_t n_heads  = v_in->ne[2];
    const int64_t n_seqs   = q_in->ne[3];
    if (head_dim != 128 || n_tokens < 1 || n_tokens > 8) return -1;
    const bool is_ik_kda = g_in->ne[0] == n_tokens && g_in->ne[1] == head_dim &&
                           (head_dim != n_tokens || g_in->nb[0] > g_in->nb[1]);
    const bool is_kda    = g_in->ne[0] == head_dim && g_in->ne[1] == n_tokens;
    if (is_ik_kda || is_kda) return -1;

    if (!tensor_on_device(q_norm) || !tensor_on_device(q_out) || !tensor_on_device(q_raw) ||
        !tensor_on_device(k_norm) || !tensor_on_device(k_out) || !tensor_on_device(k_raw) ||
        !tensor_on_device(dn)) {
        return -1;
    }

    const ggml_tensor * a_raw   = nullptr;
    const ggml_tensor * dt_bias = nullptr;
    const ggml_tensor * ssm_a   = nullptr;
    const ggml_tensor * b_raw   = nullptr;
    size_t anb1 = 0, bnb1 = 0;
    if (parsed_ba) {
        if (n_seqs != 1) return -1;
        if (g_in->data != a_mul->data) return -1;
        a_raw   = a_cont ? a_cont->src[0] : a_add->src[0];
        dt_bias = a_add->src[1];
        ssm_a   = a_mul->src[1];
        if (!a_raw || !dt_bias || !ssm_a) return -1;
        if (a_raw->type != GGML_TYPE_F32 || dt_bias->type != GGML_TYPE_F32 || ssm_a->type != GGML_TYPE_F32) return -1;
        if (a_raw->nb[0] != sizeof(float) || (a_raw->nb[1] % sizeof(float)) != 0) return -1;
        if (a_raw->ne[0] != n_heads || a_raw->ne[1] != n_tokens || a_raw->ne[2] != 1 || a_raw->ne[3] != 1) return -1;
        if (!ggml_is_contiguous(dt_bias) || ggml_nrows(dt_bias) != 1 || dt_bias->ne[0] != n_heads) return -1;
        if (!ggml_is_contiguous(ssm_a)   || ggml_nrows(ssm_a)   != 1 || ssm_a->ne[0]   != n_heads) return -1;
        anb1 = a_raw->nb[1] / sizeof(float);

        if (b_cont) {
            if (beta_in->data != b_cont->data) return -1;
            b_raw = b_cont->src[0];
            if (!b_raw || b_raw->type != GGML_TYPE_F32 || b_raw->nb[0] != sizeof(float) || (b_raw->nb[1] % sizeof(float)) != 0) return -1;
            if (b_raw->ne[0] != n_heads || b_raw->ne[1] != n_tokens || b_raw->ne[2] != 1 || b_raw->ne[3] != 1) return -1;
            bnb1 = b_raw->nb[1] / sizeof(float);
        } else {
            b_raw = beta_in;
            if (b_raw->type != GGML_TYPE_F32) return -1;
            if (n_tokens > 1 && !ggml_is_contiguous(b_raw)) return -1;
            bnb1 = (size_t)n_heads;
        }
        if (!tensor_on_device(a_raw) || !tensor_on_device(dt_bias) || !tensor_on_device(ssm_a) || !tensor_on_device(b_raw)) {
            return -1;
        }
        if ((a_cont && !tensor_on_device(a_cont)) || !tensor_on_device(a_add) || !tensor_on_device(a_sp) || !tensor_on_device(a_mul) ||
            (b_cont && !tensor_on_device(b_cont))) {
            return -1;
        }
    }

    const auto extract_raw_strides = [&](const ggml_tensor * dn_in, const ggml_tensor * norm_out,
                                         const ggml_tensor * raw_in,
                                         size_t & nb1_f, size_t & nb2_f, size_t & nb3_f) -> bool {
        if (!raw_in || raw_in->type != GGML_TYPE_F32 || raw_in->nb[0] != sizeof(float)) return false;
        if (dn_in == norm_out) {
            if (raw_in->ne[0] != dn_in->ne[0] || raw_in->ne[1] != dn_in->ne[1] ||
                raw_in->ne[2] != dn_in->ne[2] || raw_in->ne[3] != dn_in->ne[3]) {
                return false;
            }
            if ((raw_in->nb[1] % sizeof(float)) != 0 || (raw_in->nb[2] % sizeof(float)) != 0 ||
                (raw_in->nb[3] % sizeof(float)) != 0) {
                return false;
            }
            nb1_f = raw_in->nb[1] / sizeof(float);
            nb2_f = raw_in->nb[2] / sizeof(float);
            nb3_f = raw_in->nb[3] / sizeof(float);
        } else if (dn_in->op == GGML_OP_PERMUTE && dn_in->src[0] == norm_out &&
                   dn_in->ne[1] == 1 && raw_in->ne[2] == 1 &&
                   raw_in->ne[0] == dn_in->ne[0] && raw_in->ne[1] == dn_in->ne[2] &&
                   raw_in->ne[3] == dn_in->ne[3] &&
                   dn_in->nb[1] == norm_out->nb[2] && dn_in->nb[2] == norm_out->nb[1] &&
                   dn_in->nb[3] == norm_out->nb[3]) {
            if ((raw_in->nb[1] % sizeof(float)) != 0 || (raw_in->nb[2] % sizeof(float)) != 0 ||
                (raw_in->nb[3] % sizeof(float)) != 0) {
                return false;
            }
            nb1_f = raw_in->nb[2] / sizeof(float);
            nb2_f = raw_in->nb[1] / sizeof(float);
            nb3_f = raw_in->nb[3] / sizeof(float);
        } else {
            return false;
        }
        return (((uintptr_t)raw_in->data & 15) == 0) &&
               ((nb1_f & 3) == 0) && ((nb2_f & 3) == 0) && ((nb3_f & 3) == 0);
    };

    ggml_cuda_delta_net_qk_norm cfg;
    cfg.q_raw       = (const float *)q_raw->data;
    cfg.k_raw       = (const float *)k_raw->data;
    cfg.q_eps       = q_eps;
    cfg.q_out_scale = q_scale;
    cfg.k_eps       = k_eps;
    cfg.k_out_scale = k_scale;
    cfg.norm_mode   = norm_mode;
    if (parsed_ba) {
        cfg.a_raw   = (const float *)a_raw->data;
        cfg.dt_bias = (const float *)dt_bias->data;
        cfg.ssm_a   = (const float *)ssm_a->data;
        cfg.anb1    = anb1;
        cfg.b_raw   = (const float *)b_raw->data;
        cfg.bnb1    = bnb1;
        cfg.fuse_ba = true;
    }
    if (!extract_raw_strides(q_in, q_out, q_raw, cfg.qnb1, cfg.qnb2, cfg.qnb3)) return -1;
    if (!extract_raw_strides(k_in, k_out, k_raw, cfg.knb1, cfg.knb2, cfg.knb3)) return -1;

    // Ensure none of the skipped intermediates are flagged output or read by anything else.
    const ggml_tensor * skipped[14] = {
        q_norm, q_out, q_in, k_norm, k_out, k_in,
        parsed_ba ? a_cont   : nullptr,
        parsed_ba ? (a_cont ? a_add_in : nullptr) : nullptr,
        parsed_ba ? a_add    : nullptr,
        parsed_ba ? a_sp     : nullptr,
        parsed_ba ? a_mul    : nullptr,
        parsed_ba ? g_in     : nullptr,
        parsed_ba ? b_cont   : nullptr,
        parsed_ba ? (b_cont ? beta_in : nullptr) : nullptr,
    };
    for (const ggml_tensor * t : skipped) {
        if (t && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return -1;
    }
    for (int m = i + 1; m < cgraph->n_nodes; ++m) {
        const ggml_tensor * n = cgraph->nodes[m];
        if (!n || n == dn) continue;
        // Skip internal edges within our fused chain (nodes in [i, pos)).
        if (m < pos) {
            bool is_internal_node = (n == q_out || n == q_in || n == k_out || n == k_in ||
                                     (parsed_ba && (n == a_add_in || n == a_add || n == a_sp || n == a_mul || n == g_in ||
                                                    n == b_cont || n == beta_in || ggml_is_noop(n))));
            if (is_internal_node) continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) continue;
            for (const ggml_tensor * t : skipped) {
                if (t && src == t) return -1;
            }
        }
    }

    const int j = ggml_delta_net_find_state_cpy(cgraph, pos);
    const ggml_tensor * state_cpy_dst = j >= 0 ? cgraph->nodes[j]->src[1] : nullptr;

    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        if (!a || !b || !a->data || !b->data) return false;
        const char * a_beg = (const char *)a->data;
        const char * a_end = a_beg + ggml_cuda_tensor_byte_span(a);
        const char * b_beg = (const char *)b->data;
        const char * b_end = b_beg + ggml_cuda_tensor_byte_span(b);
        return a_beg < b_end && b_beg < a_end;
    };
    if (overlaps(q_raw, dn) || overlaps(k_raw, dn) ||
        overlaps(q_raw, state_cpy_dst) || overlaps(k_raw, state_cpy_dst)) {
        return -1;
    }
    if (parsed_ba && (overlaps(a_raw, dn) || overlaps(dt_bias, dn) || overlaps(ssm_a, dn) || overlaps(b_raw, dn) ||
                      overlaps(a_raw, state_cpy_dst) || overlaps(dt_bias, state_cpy_dst) ||
                      overlaps(ssm_a, state_cpy_dst) || overlaps(b_raw, state_cpy_dst))) {
        return -1;
    }

    ggml_tensor fused = *dn;
    if (j >= 0) {
        fused.src[7] = cgraph->nodes[j]->src[1];
    }
    ggml_cuda_op_delta_net_fused_norm(ctx, &fused, cfg);
#ifdef USE_CUDA_GRAPH
    if (j >= 0 && ctx.cur_graph && ctx.cur_graph->use_cpy_indirection) {
        ctx.cur_graph->graph_cpynode_index++;
    }
#endif
    return j >= 0 ? j : pos;
}

static inline bool ops_are_same_device(const ggml_cgraph * cgraph, int first, int last) {
    if (last <= first) return true;
    int device = ((const ggml_backend_cuda_buffer_context *)cgraph->nodes[first]->buffer->context)->device;
    for (int i = first; i <= last; ++i) {
        auto node = cgraph->nodes[i];
        if (((const ggml_backend_cuda_buffer_context *)node->buffer->context)->device != device) return false;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!node->src[j] || !node->src[j]->buffer) continue;
            if (((const ggml_backend_cuda_buffer_context *)node->src[j]->buffer->context)->device != device) return false;
        }
    }
    return true;
}

static bool ggml_cuda_expert_f32_buffers_ready(ggml_backend_cuda_context & ctx, const ggml_tensor * op) {
    const bool fused = op->op == GGML_OP_MOE_FUSED_UP_GATE;
    const ggml_tensor * tensors[] = {op, op->src[0], fused ? op->src[1] : nullptr,
                                    op->src[fused ? 2 : 1], op->src[fused ? 3 : 2]};
    for (const auto * tensor : tensors) {
        if (!tensor) continue;
        if (!tensor->buffer || !tensor->data || !ggml_backend_buffer_is_cuda(tensor->buffer)) return false;
        const auto * buffer = (const ggml_backend_cuda_buffer_context *) tensor->buffer->context;
        if (buffer->device != ctx.device) return false;
    }
    return true;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst, const ggml_cgraph * cgraph, int & i) {

#if IK_PRINT_TIMING
    int64_t tim1 = ggml_time_us();
#endif

    if (ggml_is_noop(dst)) {
        return true;
    }

    // In case we forget to do that in some kernel.
    ggml_cuda_set_device(ctx.device);

    auto next = i < cgraph->n_nodes - 1 ? cgraph->nodes[i+1] : nullptr;

    auto fusion = ctx.fusion;

    //printf("%4d %s(%s) on device %d. time = %ld\n", i, ggml_op_name(dst->op), dst->name, ctx.device, ggml_time_us());
    switch (dst->op) {
        case GGML_OP_MAP_CUSTOM1:
            if (ggml_qat_mode(dst) < 0) return false;
            ggml_cuda_op_qat(ctx, dst);
            break;
        case GGML_OP_MAP_CUSTOM3:
            if (!ggml_dsv41_swiglu_qat_limit(dst, nullptr)) return false;
            ggml_cuda_op_dsv41_swiglu_qat(ctx, dst);
            break;
        case GGML_OP_REDUCE:
            ggml_cuda_op_reduce(ctx, dst);
            break;
        case GGML_OP_BLEND:
            ggml_cuda_op_blend(ctx, dst);
            break;
        case GGML_OP_FAKE_CPY:
            break;
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_HADAMARD: {
            bool emitted_q8 = false;
            static const bool disable_hada_q8 = []() {
                const char * e = std::getenv("ESE_CUDA_DISABLE_HADA_Q8_FUSE");
                return e != nullptr && e[0] != '\0' && e[0] != '0';
            }();
            if (fusion && !disable_hada_q8) {
                const ggml_tensor * q8_consumer = ggml_cuda_has_upcoming_mmvq_consumer(ctx, cgraph, i, dst)
                    ? dst
                    : ggml_cuda_find_upcoming_mmvq_reshaped_consumer(ctx, cgraph, i, dst);
                if (q8_consumer) {
                    ggml_cuda_q8_1_cache * cache = nullptr;
                    void * q8_buf = nullptr;
                    const int slot_idx = ggml_cuda_q8_1_cache_reserve_producer(ctx, q8_consumer, cache, q8_buf);
                    if (slot_idx >= 0 && ggml_cuda_op_hadamard_q8_1(ctx, dst, q8_buf, /*write_f32=*/true)) {
                        ggml_cuda_q8_1_cache_commit_producer(cache, slot_idx, q8_consumer, i);
                        emitted_q8 = true;
                    }
                }
            }
            if (!emitted_q8) {
                ggml_cuda_op_hadamard(ctx, dst);
            }
            break;
        }
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i+2]->op == GGML_OP_CPY &&
                ggml_cuda_cpy_2(ctx, dst->src[0], cgraph->nodes[i+2]->src[0], dst->src[1], cgraph->nodes[i+2]->src[1])) {
                i += 2;
            } else {
                ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            }
            break;
        case GGML_OP_CONT:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_SUM_ROWS &&
                cgraph->nodes[i+2]->op == GGML_OP_TRANSPOSE &&
                dst->src[0]->op == GGML_OP_TRANSPOSE) {
                ggml_cuda_op_sum_rows_nc(ctx, cgraph->nodes[i+1]);
                i += 2;
            } else if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+2]->op == GGML_OP_UNARY &&
                cgraph->nodes[i+1]->src[0] == dst &&
                cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(cgraph->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const int fused_mm = ggml_cuda_try_fuse_cont_scale_silu_mmvq(ctx, cgraph, i);
                if (fused_mm >= 0) {
                    i = fused_mm;
                } else if (ops_are_same_device(cgraph, i, i+2) &&
                           ggml_cuda_op_cont_scale_unary(ctx, cgraph->nodes[i+2])) {
                    i += 2;
                } else {
                    ggml_cuda_dup(ctx, dst);
                }
            } else if (fusion && !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                i + 3 < cgraph->n_nodes) {
                int j = i + 1;
                ggml_tensor * add_in = dst;
                if (cgraph->nodes[j]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[j]->src[0] == dst &&
                    !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    add_in = cgraph->nodes[j];
                    ++j;
                }
                bool fused_sp = false;
                if (j + 2 < cgraph->n_nodes &&
                    cgraph->nodes[j]->op == GGML_OP_ADD &&
                    cgraph->nodes[j]->src[0] == add_in &&
                    !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    cgraph->nodes[j+1]->op == GGML_OP_UNARY &&
                    (ggml_unary_op)cgraph->nodes[j+1]->op_params[0] == GGML_UNARY_OP_SOFTPLUS &&
                    cgraph->nodes[j+1]->src[0] == cgraph->nodes[j] &&
                    !(cgraph->nodes[j+1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    cgraph->nodes[j+2]->op == GGML_OP_MUL &&
                    cgraph->nodes[j+2]->src[0] == cgraph->nodes[j+1] &&
                    ops_are_same_device(cgraph, i, j + 2)) {
                    bool reused = false;
                    for (int k = j + 3; k < cgraph->n_nodes && !reused; ++k) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (n->src[s] == dst || n->src[s] == add_in ||
                                n->src[s] == cgraph->nodes[j] || n->src[s] == cgraph->nodes[j+1]) {
                                reused = true;
                                break;
                            }
                        }
                    }
                    if (!reused && ggml_cuda_fused_softplus_strided(ctx, cgraph->nodes[j+2], dst->src[0])) {
                        i = j + 2;
                        fused_sp = true;
                    }
                }
                if (!fused_sp) {
                    // Match DeltaNet strided z output gate:
                    // CONT(z_view) -> RESHAPE(z_2d) -> [noop]* -> FUSED_RMS_NORM -> FUSED_MUL_UNARY(SIGMOID)
                    bool fused_rn_sig = false;
                    if (cgraph->nodes[i+1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i+1]->src[0] == dst &&
                        !(cgraph->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        ggml_tensor * z_2d = cgraph->nodes[i+1];
                        int k = i + 2;
                        while (k < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[k])) {
                            ++k;
                        }
                        if (k + 1 < cgraph->n_nodes &&
                            cgraph->nodes[k]->op == GGML_OP_FUSED_RMS_NORM &&
                            cgraph->nodes[k]->op_params[1] == 0 &&
                            !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            cgraph->nodes[k+1]->op == GGML_OP_FUSED_MUL_UNARY &&
                            (ggml_unary_op)cgraph->nodes[k+1]->op_params[0] == GGML_UNARY_OP_SIGMOID &&
                            cgraph->nodes[k+1]->src[0] == z_2d &&
                            cgraph->nodes[k+1]->src[1] == cgraph->nodes[k] &&
                            ops_are_same_device(cgraph, i, k + 1)) {
                            const ggml_tensor * gate_src = dst->src[0];
                            const ggml_tensor * norm_node = cgraph->nodes[k];
                            ggml_tensor * mul_node = cgraph->nodes[k+1];
                            const char * d_beg = (const char *) mul_node->data;
                            const char * d_end = d_beg + ggml_nbytes(mul_node);
                            const char * g_beg = (const char *) gate_src->data;
                            const size_t g_span = gate_src->ne[1] > 0
                                ? (size_t)(gate_src->ne[1] - 1) * gate_src->nb[1] + (size_t)gate_src->ne[0] * sizeof(float)
                                : 0;
                            const char * g_end = g_beg + g_span;
                            const char * x_beg = (const char *) norm_node->src[0]->data;
                            const char * x_end = x_beg + ggml_nbytes(norm_node->src[0]);
                            const char * y_beg = (const char *) norm_node->src[1]->data;
                            const char * y_end = y_beg + ggml_nbytes(norm_node->src[1]);
                            const bool bad_overlap =
                                (d_beg < g_end && g_beg < d_end) ||
                                (d_beg < y_end && y_beg < d_end) ||
                                (d_beg != x_beg && d_beg < x_end && x_beg < d_end);
                            bool reused = bad_overlap;
                            for (int m = k + 2; m < cgraph->n_nodes && !reused; ++m) {
                                const ggml_tensor * n = cgraph->nodes[m];
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    if (n->src[s] == dst || n->src[s] == z_2d || n->src[s] == norm_node) {
                                        reused = true;
                                        break;
                                    }
                                }
                            }
                            if (!reused) {
                                const int mul_idx = k + 1;
                                const ggml_tensor * q8_consumer = (mul_node->ne[0] == 128 && WARP_SIZE == QK8_1)
                                    ? ggml_cuda_find_upcoming_mmvq_reshaped_consumer(ctx, cgraph, mul_idx, mul_node)
                                    : nullptr;
                                ggml_cuda_q8_1_cache * q8_cache = nullptr;
                                void * q8_buf = nullptr;
                                const int q8_slot = q8_consumer
                                    ? ggml_cuda_q8_1_cache_reserve_producer(ctx, q8_consumer, q8_cache, q8_buf)
                                    : -1;
                                bool emitted_q8 = false;
                                if (ggml_cuda_op_fused_rms_norm_mul_sigmoid(ctx, norm_node, gate_src, mul_node, q8_buf, &emitted_q8)) {
                                    if (emitted_q8 && q8_slot >= 0) {
                                        ggml_cuda_q8_1_cache_commit_producer(q8_cache, q8_slot, q8_consumer, i, mul_idx);
                                    }
                                    i = mul_idx;
                                    fused_rn_sig = true;
                                }
                            }
                        }
                    }
                    if (!fused_rn_sig) {
                        ggml_cuda_dup(ctx, dst);
                    }
                }
            } else {
                ggml_cuda_dup(ctx, dst);
            }
            break;
        case GGML_OP_ADD:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_ADD &&
                cgraph->nodes[i+2]->op == GGML_OP_FUSED_RMS_NORM &&
                cgraph->nodes[i+2]->op_params[1] == 0 &&
                ggml_is_contiguous(dst->src[0]) &&
                ggml_is_contiguous(dst->src[1]) &&
                dst->src[0]->type == GGML_TYPE_F32 &&               // with split mode "attn" we can end up having f16
                ggml_are_same_shape(dst->src[0], dst->src[1]) &&
                dst == cgraph->nodes[i+1]->src[0] &&
                ggml_is_contiguous(cgraph->nodes[i+1]->src[1]) &&
                ggml_are_same_shape(dst, cgraph->nodes[i+1]->src[1]) &&
                cgraph->nodes[i+1] == cgraph->nodes[i+2]->src[0] &&
                ops_are_same_device(cgraph, i, i+2)) {
                ggml_cuda_op_fused_add_add_rms_norm(ctx, dst, cgraph->nodes[i+1], cgraph->nodes[i+2]);
                i += 2;
            }
            else if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_UNARY &&
                (ggml_unary_op)cgraph->nodes[i+1]->op_params[0] == GGML_UNARY_OP_SOFTPLUS &&
                cgraph->nodes[i+2]->op == GGML_OP_MUL &&
                cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                cgraph->nodes[i+1]->src[0] == cgraph->nodes[i] &&
                ggml_nrows(cgraph->nodes[i+0]->src[1]) == 1 &&
                ggml_nrows(cgraph->nodes[i+2]->src[1]) == 1) {
                if (i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i+3]->op == GGML_OP_CLAMP &&
                    cgraph->nodes[i+3]->src[0] == cgraph->nodes[i+2] &&
                    cgraph->nodes[i+3]->type == GGML_TYPE_F32 &&
                    !(cgraph->nodes[i+2]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ops_are_same_device(cgraph, i, i+3)) {
                    ggml_cuda_fused_softplus(ctx, cgraph->nodes[i+2], cgraph->nodes[i+3]);
                    i += 3;
                } else {
                    ggml_cuda_fused_softplus(ctx, cgraph->nodes[i+2]);
                    i += 2;
                }
            }
            else if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_FUSED_RMS_NORM &&
                cgraph->nodes[i+1]->op_params[1] == 0 &&
                dst->src[0]->type == GGML_TYPE_F32 &&
                dst->src[1]->type == GGML_TYPE_F32 &&
                dst->type == GGML_TYPE_F32 &&
                cgraph->nodes[i+1]->src[1]->type == GGML_TYPE_F32 &&
                cgraph->nodes[i+1]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(dst) &&
                ggml_is_contiguous(dst->src[0]) &&
                ggml_is_contiguous(dst->src[1]) &&
                ggml_are_same_shape(dst->src[0], dst->src[1]) &&
                ggml_are_same_shape(dst->src[0], dst) &&
                dst->ne[0] == cgraph->nodes[i+1]->src[1]->ne[0] &&
                (dst->ne[0] % WARP_SIZE) == 0 &&
                ggml_nrows(cgraph->nodes[i+1]->src[1]) == 1 &&
                dst == cgraph->nodes[i+1]->src[0] &&
                cgraph->nodes[i+1]->data != dst->data &&
                ops_are_same_device(cgraph, i, i+1)) {
                const char * rms_d   = (const char *) cgraph->nodes[i+1]->data;
                const char * add_d   = (const char *) dst->data;
                const char * s0_d    = (const char *) dst->src[0]->data;
                const char * s1_d    = (const char *) dst->src[1]->data;
                const size_t nbytes  = ggml_nbytes(dst);
                auto partial_or_hit  = [&](const char * a, const char * b) {
                    return (a < b + nbytes && b < a + nbytes);
                };
                if (!partial_or_hit(rms_d, add_d) &&
                    (!partial_or_hit(rms_d, s0_d) || rms_d == s0_d) &&
                    (!partial_or_hit(rms_d, s1_d) || rms_d == s1_d) &&
                    (!partial_or_hit(add_d, s0_d) || add_d == s0_d) &&
                    (!partial_or_hit(add_d, s1_d) || add_d == s1_d)) {
                    ggml_cuda_op_fused_add_rms_norm(ctx, dst, cgraph->nodes[i+1]);
                    ++i;
                } else {
                    ggml_cuda_op_add(ctx, dst);
                }
            } else {
                ggml_cuda_op_add(ctx, dst);
            }
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_MULTI_ADD:
            if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+1]->src[0] == dst) {
                ggml_cuda_op_multi_add(ctx, cgraph->nodes[i+1]);
                ++i;
            } else {
                ggml_cuda_op_multi_add(ctx, dst);
            }
            break;
        case GGML_OP_MUL_MULTI_ADD:
            ggml_cuda_op_mul_multi_add(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_UNARY &&
                cgraph->nodes[i+2]->op == GGML_OP_MUL &&
                (ggml_unary_op)cgraph->nodes[i+1]->op_params[0] == GGML_UNARY_OP_EXP &&
                cgraph->nodes[i+1]->src[0] == dst &&
                cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                cgraph->nodes[i+2]->src[1] == dst->src[1]) {
                ggml_cuda_fused_mul_exp_mul(ctx, cgraph->nodes[i+2]);
                i += 2;
                //printf("mul(%s) -> exp(%s) -> mul(%s), %d, %d, %zu, %zu; %ld x %ld x %ld x %ld - %ld x %ld x %ld x %ld\n", dst->name, cgraph->nodes[i+1]->name, cgraph->nodes[i+2]->name,
                //        ggml_is_contiguous(dst->src[0]), ggml_is_contiguous(dst->src[1]), ggml_nelements(dst->src[0]), ggml_nelements(dst->src[1]),
                //        dst->src[0]->ne[0], dst->src[0]->ne[1], dst->src[0]->ne[2], dst->src[0]->ne[3],
                //        dst->src[1]->ne[0], dst->src[1]->ne[1], dst->src[1]->ne[2], dst->src[1]->ne[3]);
            } else {
                //printf("mul(%s): %d, %d, %d, %ld x %ld x %ld x %ld * %ld x %ld x %ld x %ld\n", dst->name, ggml_is_contiguous(dst->src[0]), ggml_is_contiguous(dst->src[1]), ggml_is_contiguous(dst),
                //        dst->src[0]->ne[0], dst->src[0]->ne[1], dst->src[0]->ne[2], dst->src[0]->ne[3],
                //        dst->src[1]->ne[0], dst->src[1]->ne[1], dst->src[1]->ne[2], dst->src[1]->ne[3]);
                ggml_cuda_op_mul(ctx, dst);
            }
            break;
        case GGML_OP_FMA:
            ggml_cuda_op_fma(ctx, dst);
            break;
        case GGML_OP_FUSED_MUL_UNARY: {
            bool fused_hc = false;
            if (fusion &&
                (ggml_unary_op) dst->op_params[0] == GGML_UNARY_OP_SIGMOID &&
                !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_ADD &&
                !(cgraph->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (cgraph->nodes[i+1]->src[0] == dst || cgraph->nodes[i+1]->src[1] == dst)) {
                int k = i + 2;
                while (k < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[k])) {
                    ++k;
                }
                if (k < cgraph->n_nodes &&
                    cgraph->nodes[k]->op == GGML_OP_HC_POST &&
                    cgraph->nodes[k]->op_params[0] == 2 &&
                    cgraph->nodes[k]->src[0] == cgraph->nodes[i+1] &&
                    ops_are_same_device(cgraph, i, k)) {
                    const ggml_tensor * add_node = cgraph->nodes[i+1];
                    ggml_tensor * hc_node = cgraph->nodes[k];
                    const ggml_tensor * routed = (add_node->src[0] == dst) ? add_node->src[1] : add_node->src[0];
                    const char * d_beg = (const char *) hc_node->data;
                    const char * d_end = d_beg + ggml_nbytes(hc_node);
                    auto overlaps_buf = [&](const ggml_tensor * t, bool allow_exact) {
                        const char * t_beg = (const char *) t->data;
                        const char * t_end = t_beg + ggml_nbytes(t);
                        if (allow_exact && t_beg == d_beg) return false;
                        return d_beg < t_end && t_beg < d_end;
                    };
                    bool reused =
                        overlaps_buf(dst->src[0], false) ||
                        overlaps_buf(dst->src[1], false) ||
                        overlaps_buf(routed, false) ||
                        overlaps_buf(hc_node->src[1], false) ||
                        overlaps_buf(hc_node->src[2], true);
                    for (int m = k + 1; m < cgraph->n_nodes && !reused; ++m) {
                        const ggml_tensor * n = cgraph->nodes[m];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (n->src[s] == dst || n->src[s] == add_node) {
                                reused = true;
                                break;
                            }
                        }
                    }
                    if (!reused) {
                        static const bool disable_hc_rms = []() {
                            const char * e = std::getenv("ESE_CUDA_DISABLE_HC_RMS_FUSE");
                            return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
                        }();
                        if (!disable_hc_rms) {
                            int r = k + 1;
                            while (r < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[r])) {
                                ++r;
                            }
                            if (r < cgraph->n_nodes &&
                                cgraph->nodes[r]->op == GGML_OP_FUSED_RMS_NORM &&
                                cgraph->nodes[r]->src[0] && cgraph->nodes[r]->src[1] &&
                                cgraph->nodes[r]->src[0]->data == hc_node->data &&
                                ops_are_same_device(cgraph, i, r)) {
                                ggml_tensor * rms_node = cgraph->nodes[r];
                                const char * rd_beg = (const char *) rms_node->data;
                                const char * rd_end = rd_beg + ggml_nbytes(rms_node);
                                auto overlaps_rms = [&](const ggml_tensor * t, bool allow_exact) {
                                    const char * t_beg = (const char *) t->data;
                                    const char * t_end = t_beg + ggml_cuda_tensor_byte_span(t);
                                    if (allow_exact && t_beg == rd_beg) return false;
                                    return rd_beg < t_end && t_beg < rd_end;
                                };
                                const bool bad_rms =
                                    overlaps_rms(hc_node, false) ||
                                    overlaps_rms(hc_node->src[1], false) ||
                                    overlaps_rms(hc_node->src[2], true) ||
                                    overlaps_rms(dst->src[0], false) ||
                                    overlaps_rms(dst->src[1], false) ||
                                    overlaps_rms(routed, false) ||
                                    overlaps_rms(rms_node->src[1], false);
                                if (!bad_rms) {
                                    ggml_cuda_q8_1_cache * q8_cache = nullptr;
                                    void * q8_buf = nullptr;
                                    const int q8_slot = ggml_cuda_has_upcoming_mmvq_consumer(ctx, cgraph, r, rms_node)
                                        ? ggml_cuda_q8_1_cache_reserve_producer(ctx, rms_node, q8_cache, q8_buf)
                                        : -1;
                                    if (ggml_cuda_op_hc_post_ffn_rms_fused(ctx, dst, add_node, hc_node, rms_node, q8_buf)) {
                                        if (q8_slot >= 0) {
                                            ggml_cuda_q8_1_cache_commit_producer(q8_cache, q8_slot, rms_node, i, r);
                                        }
                                        i = r;
                                        fused_hc = true;
                                    }
                                }
                            }
                        }
                        if (!fused_hc && ggml_cuda_op_hc_post_ffn_fused(ctx, dst, add_node, hc_node)) {
                            i = k;
                            fused_hc = true;
                        }
                    }
                }
            }
            if (!fused_hc) {
                bool emitted_q8 = false;
                const ggml_unary_op fmu_op = (ggml_unary_op) dst->op_params[0];
                if (fusion && WARP_SIZE == QK8_1 &&
                        (fmu_op == GGML_UNARY_OP_SIGMOID || fmu_op == GGML_UNARY_OP_SILU ||
                         fmu_op == GGML_UNARY_OP_RELU    || fmu_op == GGML_UNARY_OP_GELU) &&
                        dst->src[1] && ggml_are_same_shape(dst->src[0], dst->src[1])) {
                    const ggml_tensor * q8_consumer = ggml_cuda_find_upcoming_mmvq_reshaped_consumer(ctx, cgraph, i, dst);
                    if (q8_consumer) {
                        ggml_cuda_q8_1_cache * cache = nullptr;
                        void * q8_buf = nullptr;
                        const int slot_idx = ggml_cuda_q8_1_cache_reserve_producer(ctx, q8_consumer, cache, q8_buf);
                        if (slot_idx >= 0 && ggml_cuda_op_fused_mul_sigmoid_q8_1(ctx, dst, q8_buf)) {
                            ggml_cuda_q8_1_cache_commit_producer(cache, slot_idx, q8_consumer, i);
                            emitted_q8 = true;
                        }
                    }
                }
                if (!emitted_q8) {
                    ggml_cuda_op_fused_mul_unary(ctx, dst);
                }
            }
            break;
        }
        case GGML_OP_MULTI_ADD_UNARY: {
            bool emitted_q8 = false;
            if (fusion && ggml_cuda_has_upcoming_mmvq_consumer(ctx, cgraph, i, dst)) {
                ggml_cuda_q8_1_cache * cache = nullptr;
                void * q8_buf = nullptr;
                const int slot_idx = ggml_cuda_q8_1_cache_reserve_producer(ctx, dst, cache, q8_buf);
                if (slot_idx >= 0 && ggml_cuda_op_multi_add_unary_q8_1(ctx, dst, q8_buf)) {
                    ggml_cuda_q8_1_cache_commit_producer(cache, slot_idx, dst, i);
                    emitted_q8 = true;
                }
            }
            if (!emitted_q8) {
                ggml_cuda_op_multi_add_unary(ctx, dst);
            }
            break;
        }
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_UNARY:
            //printf("unary(%s, %s)\n", dst->name, ggml_unary_op_name((ggml_unary_op)dst->op_params[0]));
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    if (fusion && i + 5 < cgraph->n_nodes &&
                        cgraph->nodes[i+1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i+2]->op == GGML_OP_ADD &&
                        cgraph->nodes[i+3]->op == GGML_OP_ARGSORT &&
                        cgraph->nodes[i+4]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i+5]->op == GGML_OP_GET_ROWS && ops_are_same_device(cgraph, i, i+5)) {
                        cuda_glm45moe_experts(ctx, cgraph->nodes[i+5], cgraph->nodes[i+4]);
                        i += 5;
                    }
                    else if (fusion && i + 4 < cgraph->n_nodes &&
                        cgraph->nodes[i+1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i+2]->op == GGML_OP_ADD &&
                        cgraph->nodes[i+3]->op == GGML_OP_GROUPED_TOPK &&
                        cgraph->nodes[i+4]->op == GGML_OP_GET_ROWS && ops_are_same_device(cgraph, i, i+4)) {
                        cuda_bailingmoev2_experts(ctx, cgraph->nodes[i+4], cgraph->nodes[i+3]);
                        i += 4;
                    } else if (fusion && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i+1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i+2]->op == GGML_OP_ADD && ops_are_same_device(cgraph, i, i+2)) {
                        ggml_cuda_op_biased_sigmoid(ctx, cgraph->nodes[i+2]);
                        i += 2;
                    } else {
                        ggml_cuda_op_sigmoid(ctx, dst);
                    }
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                case GGML_UNARY_OP_SQRT_SOFTPLUS:
                    ggml_cuda_op_sqrt_softplus(ctx, dst);
                    break;
                default:
                    return -1;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            if (fusion) {
                const int last = ggml_cuda_try_fuse_delta_net_qk_norm(ctx, cgraph, i);
                if (last >= 0) {
                    i = last;
                    break;
                }
            }
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i+2]->op == GGML_OP_CPY &&
                ggml_cuda_concat_cpy(ctx, dst, cgraph->nodes[i+2])) {
                i += 2;
            } else {
                ggml_cuda_op_concat(ctx, dst);
            }
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            if (fusion) {
                const int last = ggml_cuda_try_fuse_delta_net_qk_norm(ctx, cgraph, i);
                if (last >= 0) {
                    i = last;
                    break;
                }
            }
            if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+1]->src[0] == dst &&
                !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                dst->type == GGML_TYPE_F32 &&
                cgraph->nodes[i+1]->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(dst, cgraph->nodes[i+1]) &&
                ggml_is_contiguous(dst) &&
                ggml_is_contiguous(cgraph->nodes[i+1]) &&
                ops_are_same_device(cgraph, i, i+1)) {
                float out_scale = 1.0f;
                float out_bias  = 0.0f;
                memcpy(&out_scale, (const float *) cgraph->nodes[i+1]->op_params + 0, sizeof(float));
                memcpy(&out_bias,  (const float *) cgraph->nodes[i+1]->op_params + 1, sizeof(float));
                bool reused = (out_bias != 0.0f);
                for (int k = i + 2; k < cgraph->n_nodes && !reused; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (n->src[s] == dst) {
                            reused = true;
                            break;
                        }
                    }
                }
                if (!reused) {
                    ggml_cuda_op_rms_norm(ctx, dst, cgraph->nodes[i+1], out_scale);
                    ++i;
                    break;
                }
            }
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_FUSED_RMS_NORM:
            if (const int last = ggml_cuda_f8_norm_chain(ctx, dst, cgraph, i); last >= 0) {
                i = last;
                break;
            }
            {
                auto tensor_not_reused_after = [&](const ggml_tensor * t, int after_idx) -> bool {
                    if (!t || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
                    for (int k = after_idx + 1; k < cgraph->n_nodes; ++k) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (n->src[s] == t) return false;
                        }
                    }
                    return true;
                };
                if (fusion && i + 4 < cgraph->n_nodes &&
                    dst->op_params[1] < 2 &&
                    (cgraph->nodes[i+1]->op == GGML_OP_VIEW || cgraph->nodes[i+1]->op == GGML_OP_RESHAPE) &&
                    cgraph->nodes[i+2]->op == GGML_OP_FUSED_RMS_NORM &&
                    cgraph->nodes[i+2]->op_params[1] < 2 &&
                    cgraph->nodes[i+3]->op == GGML_OP_ROPE_FAST &&
                    cgraph->nodes[i+4]->op == GGML_OP_ROPE_FAST &&
                    cgraph->nodes[i+3]->src[0] == dst &&
                    cgraph->nodes[i+4]->src[0] == cgraph->nodes[i+2] &&
                    tensor_not_reused_after(dst, i + 4) &&
                    tensor_not_reused_after(cgraph->nodes[i+2], i + 4) &&
                    ggml_cuda_op_fused_rms_rope_fast(ctx, cgraph->nodes[i+3], cgraph->nodes[i+4])) {
                    i += 4;
                    break;
                }
                if (fusion && i + 4 < cgraph->n_nodes &&
                    dst->op_params[1] < 2 &&
                    cgraph->nodes[i+1]->op == GGML_OP_ROPE_FAST &&
                    (cgraph->nodes[i+2]->op == GGML_OP_RESHAPE || cgraph->nodes[i+2]->op == GGML_OP_VIEW) &&
                    cgraph->nodes[i+3]->op == GGML_OP_FUSED_RMS_NORM &&
                    cgraph->nodes[i+3]->op_params[1] < 2 &&
                    cgraph->nodes[i+4]->op == GGML_OP_ROPE_FAST &&
                    cgraph->nodes[i+1]->src[0] == dst &&
                    cgraph->nodes[i+4]->src[0] == cgraph->nodes[i+3] &&
                    tensor_not_reused_after(dst, i + 4) &&
                    tensor_not_reused_after(cgraph->nodes[i+3], i + 4) &&
                    ggml_cuda_op_fused_rms_rope_fast(ctx, cgraph->nodes[i+1], cgraph->nodes[i+4])) {
                    i += 4;
                    break;
                }
                if (fusion && i + 1 < cgraph->n_nodes &&
                    dst->op_params[1] < 2 &&
                    cgraph->nodes[i+1]->op == GGML_OP_ROPE_FAST &&
                    cgraph->nodes[i+1]->src[0] == dst &&
                    tensor_not_reused_after(dst, i + 1) &&
                    ggml_cuda_op_fused_rms_rope_fast_single(ctx, cgraph->nodes[i+1])) {
                    i += 1;
                    break;
                }
            }
            if (fusion && i + 2 < cgraph->n_nodes &&
                (cgraph->nodes[i+1]->op == GGML_OP_VIEW || cgraph->nodes[i+1]->op == GGML_OP_RESHAPE) &&
                cgraph->nodes[i+2]->op == GGML_OP_FUSED_RMS_NORM &&
                cgraph->nodes[i+2]->op_params[1] < 2 &&
                dst->ne[2] == 1 && cgraph->nodes[i+2]->ne[2] == 1) {
                ggml_cuda_op_fused_rms_rms_norm(ctx, dst, cgraph->nodes[i+2]);
                i += 2;
            }
            else {
                int inow = i;
                // First try rms -> add -> rms
                // This doesn't always work because the second rms result may get allocated on top of the
                // first rms source
                if (fusion && i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i+1]->op == GGML_OP_ADD &&
                    cgraph->nodes[i+2]->op == GGML_OP_FUSED_RMS_NORM &&
                    dst->src[0]->type != GGML_TYPE_Q8_0 && // In case someone has decided to use Q8_0 as the graph reduce type
                    cgraph->nodes[i+1]->src[0] == dst &&
                    cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                    ggml_are_same_shape(dst, cgraph->nodes[i+1]->src[1]) &&
                    cgraph->nodes[i+0]->op_params[1] < 2 &&
                    cgraph->nodes[i+2]->op_params[1] < 2) {
                    auto src0 = (const char *)dst->src[0]->data;
                    auto src0_end = src0 + ggml_nbytes(dst->src[0]);
                    auto add1 = (const char *)cgraph->nodes[i+1]->data;
                    auto rms2 = (const char *)cgraph->nodes[i+2]->data;
                    auto nbytes = ggml_nbytes(dst);
                    bool overlap1 = add1 > src0 && add1 < src0_end;
                    bool overlap2 = add1 + nbytes > src0 && add1 + nbytes < src0_end;
                    bool overlap3 = add1 <= src0 && add1 + nbytes >= src0_end && !(add1 == src0 && add1 + nbytes == src0_end);
                    bool overlap4 = rms2 > src0 && rms2 < src0_end;
                    bool overlap5 = rms2 + nbytes > src0 && rms2 + nbytes < src0_end;
                    bool overlap6 = rms2 <= src0 && rms2 + nbytes >= src0_end && !(rms2 == src0 && rms2 + nbytes == src0_end);
                    if (!overlap1 && !overlap2 && !overlap3 && !overlap4 && !overlap5 && !overlap6) {
                        ggml_cuda_op_fused_rms_add_rms(ctx, cgraph->nodes[i+2]);
                        i += 2;
                    }
                }
                // If that did not work, try rms -> add
                if (fusion && inow == i && i + 1 < cgraph->n_nodes &&
                    cgraph->nodes[i+0]->op_params[1] < 2 &&
                    dst->src[0]->type != GGML_TYPE_Q8_0 && // In case someone has decided to use Q8_0 as the graph reduce type
                    cgraph->nodes[i+1]->op == GGML_OP_ADD &&
                    cgraph->nodes[i+1]->src[0] == dst &&
                    ggml_are_same_shape(dst, cgraph->nodes[i+1]->src[1])) {
                    ggml_cuda_op_fused_rms_add(ctx, cgraph->nodes[i+1]);
                    i += 1;
                }
                if (fusion && inow == i && i + 1 < cgraph->n_nodes &&
                    dst->op_params[1] == 0 &&
                    !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    cgraph->nodes[i+1]->op == GGML_OP_FUSED_MUL_UNARY &&
                    (ggml_unary_op)cgraph->nodes[i+1]->op_params[0] == GGML_UNARY_OP_SIGMOID &&
                    cgraph->nodes[i+1]->src[1] == dst &&
                    ops_are_same_device(cgraph, i, i + 1)) {
                    ggml_tensor * mul_node = cgraph->nodes[i+1];
                    const ggml_tensor * gate_src = mul_node->src[0];
                    const char * d_beg = (const char *) mul_node->data;
                    const char * d_end = d_beg + ggml_nbytes(mul_node);
                    const char * g_beg = (const char *) gate_src->data;
                    const char * g_end = g_beg + ggml_nbytes(gate_src);
                    const char * x_beg = (const char *) dst->src[0]->data;
                    const char * x_end = x_beg + ggml_nbytes(dst->src[0]);
                    const char * y_beg = (const char *) dst->src[1]->data;
                    const char * y_end = y_beg + ggml_nbytes(dst->src[1]);
                    bool reused =
                        (d_beg < g_end && g_beg < d_end) ||
                        (d_beg < y_end && y_beg < d_end) ||
                        (d_beg != x_beg && d_beg < x_end && x_beg < d_end);
                    for (int m = i + 2; m < cgraph->n_nodes && !reused; ++m) {
                        const ggml_tensor * n = cgraph->nodes[m];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (n->src[s] == dst) {
                                reused = true;
                                break;
                            }
                        }
                    }
                    if (!reused) {
                        const int mul_idx = i + 1;
                        const ggml_tensor * q8_consumer = (mul_node->ne[0] == 128 && WARP_SIZE == QK8_1)
                            ? ggml_cuda_find_upcoming_mmvq_reshaped_consumer(ctx, cgraph, mul_idx, mul_node)
                            : nullptr;
                        ggml_cuda_q8_1_cache * q8_cache = nullptr;
                        void * q8_buf = nullptr;
                        const int q8_slot = q8_consumer
                            ? ggml_cuda_q8_1_cache_reserve_producer(ctx, q8_consumer, q8_cache, q8_buf)
                            : -1;
                        bool emitted_q8 = false;
                        if (ggml_cuda_op_fused_rms_norm_mul_sigmoid(ctx, dst, gate_src, mul_node, q8_buf, &emitted_q8)) {
                            if (emitted_q8 && q8_slot >= 0) {
                                ggml_cuda_q8_1_cache_commit_producer(q8_cache, q8_slot, q8_consumer, i, mul_idx);
                            }
                            i = mul_idx;
                        }
                    }
                }
                if (inow == i) {
                    bool emitted_q8 = false;
                    if (fusion && ggml_cuda_has_upcoming_mmvq_consumer(ctx, cgraph, i, dst)) {
                        ggml_cuda_q8_1_cache * cache = nullptr;
                        void * q8_buf = nullptr;
                        const int slot_idx = ggml_cuda_q8_1_cache_reserve_producer(ctx, dst, cache, q8_buf);
                        if (slot_idx >= 0 && ggml_cuda_op_fused_rms_norm_q8_1(ctx, dst, q8_buf)) {
                            ggml_cuda_q8_1_cache_commit_producer(cache, slot_idx, dst, i);
                            emitted_q8 = true;
                        }
                    }
                    if (!emitted_q8) {
                        ggml_cuda_op_fused_rms_norm(ctx, dst);
                    }
                }
            }
            break;
        case GGML_OP_FUSED_RMS_RMS_ADD:
            ggml_cuda_op_fused_rms_rms_add(ctx, dst);
            break;
        case GGML_OP_FUSED_NORM:
            ggml_cuda_op_fused_rms_norm(ctx, dst, true);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                GGML_CUDA_LOG_ERROR("%s: cannot compute %s: src0->ne[3] = %" PRId64 ", src1->ne[3] = %" PRId64 " - fallback to CPU\n", __func__, dst->name, dst->src[0]->ne[3], dst->src[1]->ne[3]);
                return false;
            } else {
                bool fused_hc_write = false;
                // Fused hyper-connection write: ADD(MUL_MAT(mix [K0,M], streams [K0,N]), MUL_MAT(w [K1,M], u [K1,N]))
                // Collapses 2 cuBLAS GEMMs + 1 ADD into 1 bandwidth-optimal kernel (saves 160 launches/tok on NemoChonk!).
                if (fusion && i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i+1]->op == GGML_OP_MUL_MAT &&
                    cgraph->nodes[i+2]->op == GGML_OP_ADD &&
                    !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(cgraph->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ops_are_same_device(cgraph, i, i+2)) {
                    ggml_tensor * m0 = dst;
                    ggml_tensor * m1 = cgraph->nodes[i+1];
                    ggml_tensor * ad = cgraph->nodes[i+2];
                    if (((ad->src[0] == m0 && ad->src[1] == m1) || (ad->src[0] == m1 && ad->src[1] == m0)) &&
                        m0->type == GGML_TYPE_F32 && m1->type == GGML_TYPE_F32 && ad->type == GGML_TYPE_F32 &&
                        m0->src[0]->type == GGML_TYPE_F32 && m0->src[1]->type == GGML_TYPE_F32 &&
                        m1->src[0]->type == GGML_TYPE_F32 && m1->src[1]->type == GGML_TYPE_F32 &&
                        !ggml_backend_buft_is_cuda_split(m0->src[0]->buffer->buft) &&
                        !ggml_backend_buft_is_cuda_split(m1->src[0]->buffer->buft) &&
                        m0->src[0]->ne[0] >= 1 && m0->src[0]->ne[0] <= 8 &&
                        m0->src[0]->ne[1] >= 1 && m0->src[0]->ne[1] <= 8 &&
                        m1->src[0]->ne[0] >= 1 && m1->src[0]->ne[0] <= 8 &&
                        m1->src[0]->ne[1] == m0->src[0]->ne[1] &&
                        m0->src[1]->ne[1] == m1->src[1]->ne[1] &&
                        m0->src[0]->ne[2] == 1 && m0->src[0]->ne[3] == 1 &&
                        m0->src[1]->ne[2] == 1 && m0->src[1]->ne[3] == 1 &&
                        m1->src[0]->ne[2] == 1 && m1->src[0]->ne[3] == 1 &&
                        m1->src[1]->ne[2] == 1 && m1->src[1]->ne[3] == 1 &&
                        ggml_is_contiguous(m0->src[0]) && ggml_is_contiguous(m0->src[1]) &&
                        ggml_is_contiguous(m1->src[0]) && ggml_is_contiguous(m1->src[1]) &&
                        ggml_is_contiguous(ad) && ggml_are_same_shape(m0, ad) &&
                        ad->data != m0->src[1]->data && ad->data != m1->src[1]->data) {
                        const int64_t N = m0->src[1]->ne[1];
                        constexpr int kBlock = 256;
                        const int64_t nblocks = (N + kBlock - 1) / kBlock;
                        if (N > 0 && nblocks <= 2147483647LL) {
                            k_hc_write_f32<<<(unsigned) nblocks, kBlock, 0, ctx.stream()>>>(
                                    (const float *) m0->src[0]->data, (const float *) m0->src[1]->data,
                                    (const float *) m1->src[0]->data, (const float *) m1->src[1]->data,
                                    (float *) ad->data,
                                    (int) m0->src[0]->ne[0], (int) m1->src[0]->ne[0],
                                    (int) m0->src[0]->ne[1], N);
                            i += 2;
                            fused_hc_write = true;
                        }
                    }
                }
                if (!fused_hc_write) {
                    i = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst, cgraph, i);
                }
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (ggml_expert_f32_enabled(dst)) {
                if (!ggml_cuda_expert_f32_supported_layout(dst) || !ggml_cuda_expert_f32_buffers_ready(ctx, dst)) return false;
                ggml_cuda_expert_f32(dst, ctx.stream());
                break;
            }
            if (ggml_cuda_mul_mat_id(ctx, dst, next)) ++i;
            break;
        case GGML_OP_MOE_FUSED_UP_GATE:
            if (ggml_expert_f32_enabled(dst)) {
                if (!ggml_cuda_expert_f32_supported_layout(dst) || !ggml_cuda_expert_f32_buffers_ready(ctx, dst)) return false;
                ggml_cuda_expert_f32(dst, ctx.stream());
                break;
            }
            i = ggml_cuda_moe_up_gate_unary(ctx, dst, cgraph, i);
            break;
        case GGML_OP_FUSED_UP_GATE:
            ggml_cuda_up_gate_unary(ctx, dst);
            break;
        case GGML_OP_SCALE:
            if (fusion && i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_UNARY &&
                cgraph->nodes[i+2]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+1]->src[0] == cgraph->nodes[i+0] &&
                cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                cgraph->nodes[i+3]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i+4]->op == GGML_OP_FMA &&
                cgraph->nodes[i+3]->src[0] == cgraph->nodes[i+2] &&
                cgraph->nodes[i+4]->src[2] == cgraph->nodes[i+3] &&
                ggml_cuda_op_fma_sus(ctx, cgraph->nodes[i+4])) {
                i += 4;
            }
            else if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_UNARY &&
                cgraph->nodes[i+2]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+1]->src[0] == cgraph->nodes[i+0] &&
                cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                ggml_cuda_op_scale_unary_scale(ctx, cgraph->nodes[i+2])) {
                i += 2;
            }
            else if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_UNARY &&
                cgraph->nodes[i+1]->src[0] == dst) {
                const int fused_mm = ggml_cuda_try_fuse_cont_scale_silu_mmvq(ctx, cgraph, i, /*has_cont=*/false);
                if (fused_mm >= 0) {
                    i = fused_mm;
                } else if (ggml_cuda_op_scale_unary(ctx, cgraph->nodes[i+1])) {
                    i += 1;
                } else {
                    ggml_cuda_op_scale(ctx, dst);
                }
            } else {
                ggml_cuda_op_scale(ctx, dst);
            }
            break;
        case GGML_OP_SOFTCAP:
            ggml_cuda_op_softcap(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            if (fusion && i + 8 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_RESHAPE  &&
                cgraph->nodes[i+2]->op == GGML_OP_ADD &&
                cgraph->nodes[i+3]->op == GGML_OP_ARGSORT &&
                cgraph->nodes[i+4]->op == GGML_OP_VIEW     &&
                cgraph->nodes[i+5]->op == GGML_OP_GET_ROWS &&
                cgraph->nodes[i+6]->op == GGML_OP_RESHAPE  &&
                cgraph->nodes[i+7]->op == GGML_OP_SUM_ROWS &&
                cgraph->nodes[i+8]->op == GGML_OP_DIV) {
                ggml_cuda_op_topk_moe(ctx, cgraph->nodes[i], cgraph->nodes[i+8], cgraph->nodes[i+4], cgraph->nodes[i+2]->src[1]);
                i += 8;
            }
            else if (fusion && i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_RESHAPE  &&
                cgraph->nodes[i+2]->op == GGML_OP_ARGSORT  &&
                cgraph->nodes[i+3]->op == GGML_OP_VIEW     &&
                cgraph->nodes[i+4]->op == GGML_OP_GET_ROWS &&
                ggml_cuda_should_use_topk_moe(cgraph->nodes[i], cgraph->nodes[i+4]) &&
                ops_are_same_device(cgraph, i, i+4)) {
                if (i + 7 < cgraph->n_nodes &&
                    cgraph->nodes[i+5]->op == GGML_OP_RESHAPE  &&
                    cgraph->nodes[i+6]->op == GGML_OP_SUM_ROWS &&
                    cgraph->nodes[i+7]->op == GGML_OP_DIV) {
                    ggml_cuda_op_topk_moe(ctx, cgraph->nodes[i], cgraph->nodes[i+7], cgraph->nodes[i+3]);
                    i += 7;
                } else {
                    ggml_cuda_op_topk_moe(ctx, cgraph->nodes[i], cgraph->nodes[i+4], cgraph->nodes[i+3]);
                    i += 4;
                }
            } else {
                ggml_cuda_op_soft_max(ctx, dst);
            }
            break;
        case GGML_OP_SOFT_CAP_MAX:
            ggml_cuda_op_soft_cap_max(ctx, dst);
            break;
        case GGML_OP_ROPE:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i+2]->op == GGML_OP_ROPE &&
                ggml_cuda_op_rope_rope(ctx, dst, cgraph->nodes[i+2])) {
                i += 2;
            }
            else if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_ROPE &&
                ggml_cuda_op_rope_rope(ctx, dst, cgraph->nodes[i+1])) {
                i += 1;
            } else {
                ggml_cuda_op_rope(ctx, dst);
            }
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROPE_FAST:
            if (fusion && i + 3 < cgraph->n_nodes &&
               (cgraph->nodes[i+1]->op == GGML_OP_RESHAPE || cgraph->nodes[i+1]->op == GGML_OP_VIEW) &&
               (cgraph->nodes[i+2]->op == GGML_OP_RESHAPE || cgraph->nodes[i+2]->op == GGML_OP_VIEW) &&
                cgraph->nodes[i+3]->op == GGML_OP_ROPE_FAST &&
                ggml_cuda_op_fused_rope_fast(ctx, dst, cgraph->nodes[i+3])) {
                i += 3;
            }
            else if (fusion && i + 2 < cgraph->n_nodes &&
               (cgraph->nodes[i+1]->op == GGML_OP_RESHAPE || cgraph->nodes[i+1]->op == GGML_OP_VIEW) &&
                cgraph->nodes[i+2]->op == GGML_OP_ROPE_FAST &&
                ggml_cuda_op_fused_rope_fast(ctx, dst, cgraph->nodes[i+2])) {
                i += 2;
            }
            else if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_ROPE_FAST   &&
                ggml_cuda_op_fused_rope_fast(ctx, dst, cgraph->nodes[i+1])) {
                i += 1;
            }
            else {
                ggml_cuda_op_rope_fast(ctx, dst);
            }
            break;
        case GGML_OP_ROPE_CACHE:
            ggml_cuda_op_rope_cache(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            if (fusion && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i+2]->op == GGML_OP_DIV &&
                cgraph->nodes[i+1]->src[0] == dst &&
                cgraph->nodes[i+2]->src[1] == cgraph->nodes[i+1] &&
                cgraph->nodes[i+2]->src[0] == dst->src[0] && ops_are_same_device(cgraph, i, i+2)) {
                ggml_cuda_op_sum_rows_div(ctx, cgraph->nodes[i+2]);
                i += 2;
            }
            else if (fusion && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_DIV &&
                cgraph->nodes[i+1]->src[1] == dst &&
                cgraph->nodes[i+1]->src[0] == dst->src[0] && ops_are_same_device(cgraph, i, i+1)) {
                ggml_cuda_op_sum_rows_div(ctx, cgraph->nodes[i+1]);
                ++i;
            }
            else if (fusion && i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i+1]->op == GGML_OP_CLAMP &&
                    cgraph->nodes[i+2]->op == GGML_OP_DIV &&
                    cgraph->nodes[i+1]->src[0] == cgraph->nodes[i+0] &&
                    cgraph->nodes[i+2]->src[1] == cgraph->nodes[i+1] &&
                    cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+0]->src[0]) {
                ggml_cuda_op_sum_rows_div(ctx, cgraph->nodes[i+2]);
                i += 2;
            } else {
                ggml_cuda_op_sum_rows(ctx, dst);
            }
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            if (fusion && i + 5 < cgraph->n_nodes &&
                cgraph->nodes[i+1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i+2]->op == GGML_OP_GET_ROWS &&
                cgraph->nodes[i+3]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i+4]->op == GGML_OP_SOFT_MAX &&
                cgraph->nodes[i+5]->op == GGML_OP_RESHAPE && ops_are_same_device(cgraph, i, i+4)) {
                cuda_openai_experts(ctx, dst, cgraph->nodes[i+4]);
                i += 5;
            } else {
                ggml_cuda_op_argsort(ctx, dst);
            }
            break;
        case GGML_OP_ARGSORT_THRESH:
            ggml_cuda_op_argsort_thresh(ctx, dst);
            break;
        case GGML_OP_GROUPED_TOPK:
            ggml_cuda_op_grouped_topk(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            if (dst->op_params[0] == 1 || dst->op_params[0] == 2) {
                ggml_cuda_op_ssm_conv(ctx, dst);
            } else if (dst->src[3] == nullptr) {
                // Mamba-2 layout (Nemotron-H etc.)
                ggml_cuda_op_ssm_conv_m2(ctx, dst);
            } else if (fusion &&
                dst->type == GGML_TYPE_F32 &&
                dst->src[0]->ne[2] == 1 &&
                dst->src[3]->ne[0] == 1 &&
                dst->src[2]->ne[0] == 4 &&
                !(dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const int64_t nr  = dst->src[0]->ne[1];
                const int64_t n_t = dst->src[1]->ne[1];
                ggml_tensor * silu_node = nullptr;
                ggml_tensor * state_cpy_dst = nullptr;
                int last_idx = i;

                // Match [SSM_CONV, VIEW(0..nr*n_t), UNARY(SILU)] (mirrors CPU ggml.c fusion)
                if (i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i+1]->op == GGML_OP_VIEW &&
                    cgraph->nodes[i+1]->src[0] == dst &&
                    cgraph->nodes[i+1]->view_offs == 0 &&
                    cgraph->nodes[i+1]->type == GGML_TYPE_F32 &&
                    !(cgraph->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_is_contiguous(cgraph->nodes[i+1]) &&
                    ggml_nelements(cgraph->nodes[i+1]) == nr * n_t &&
                    cgraph->nodes[i+2]->op == GGML_OP_UNARY &&
                    cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
                    (ggml_unary_op)cgraph->nodes[i+2]->op_params[0] == GGML_UNARY_OP_SILU &&
                    cgraph->nodes[i+2]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(cgraph->nodes[i+2]) &&
                    ops_are_same_device(cgraph, i, i+2)) {
                    const char * s_beg = (const char *) cgraph->nodes[i+2]->data;
                    const char * s_end = s_beg + ggml_nbytes(cgraph->nodes[i+2]);
                    auto overlaps = [&](const ggml_tensor * t) {
                        const char * t_beg = (const char *) t->data;
                        const char * t_end = t_beg + ggml_nbytes(t);
                        return s_beg < t_end && t_beg < s_end;
                    };
                    if (!overlaps(dst->src[0]) && !overlaps(dst->src[1]) && !overlaps(dst->src[2]) &&
                        (!dst->src[4] || !overlaps(dst->src[4]))) {
                        silu_node = cgraph->nodes[i+2];
                        last_idx  = i + 2;
                    }
                }

                // Match trailing in-place conv_state_cpy when n_t <= 32 (single token block per row)
                // and destination aliases src[0] (persistent conv_states slot).
                if (n_t <= 32) {
                    int k = last_idx + 1;
                    while (k < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[k])) {
                        ++k;
                    }
                    if (k < cgraph->n_nodes &&
                        cgraph->nodes[k]->op == GGML_OP_CPY &&
                        !(cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        ops_are_same_device(cgraph, i, k)) {
                        const ggml_tensor * csrc = cgraph->nodes[k]->src[0];
                        ggml_tensor * cdst = cgraph->nodes[k]->src[1];
                        if (csrc && cdst &&
                            csrc->op == GGML_OP_VIEW &&
                            csrc->view_src == dst &&
                            csrc->view_offs == (size_t)(1 + nr * n_t) * sizeof(float) &&
                            csrc->type == GGML_TYPE_F32 &&
                            csrc->ne[0] == 3 && csrc->ne[1] == nr &&
                            csrc->ne[2] == 1 && csrc->ne[3] == 1 &&
                            csrc->nb[0] == sizeof(float) &&
                            csrc->nb[1] == 4 * sizeof(float) &&
                            cdst->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(cdst) &&
                            ggml_nelements(cdst) == 3 * nr &&
                            cdst->data == dst->src[0]->data) {
                            state_cpy_dst = cdst;
                            last_idx = k;
                        }
                    }
                }

                ggml_cuda_op_ssm_conv(ctx, dst, silu_node, state_cpy_dst);
                if (state_cpy_dst != nullptr) {
#ifdef USE_CUDA_GRAPH
                    // Claim the cpy-indirection entry for the skipped conv_state_cpy node.
                    if (ctx.cur_graph && ctx.cur_graph->use_cpy_indirection) {
                        ctx.cur_graph->graph_cpynode_index++;
                    }
#endif
                }
                i = last_idx;
            } else {
                ggml_cuda_op_ssm_conv(ctx, dst);
            }
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_DELTA_NET: {
            if (dst->op_params[2] == -1 || dst->op_params[2] == -2) {
                ggml_cuda_op_delta_net(ctx, dst);
                break;
            }
            const int64_t head_dim = dst->src[0]->ne[0];
            const int64_t n_tokens = dst->src[0]->ne[1];
            const ggml_tensor * g  = dst->src[3];
            const bool is_ik_kda = dst->op_params[2] < 2 &&
                                   g->ne[0] == n_tokens && g->ne[1] == head_dim &&
                                   (head_dim != n_tokens || g->nb[0] > g->nb[1]);
            const auto op_delta_net = is_ik_kda ? ggml_cuda_op_kda : ggml_cuda_op_delta_net;
            const int j = fusion ? ggml_delta_net_find_state_cpy(cgraph, i) : -1;
            if (j >= 0) {
                ggml_tensor fused = *dst;
                fused.src[7] = cgraph->nodes[j]->src[1];
                op_delta_net(ctx, &fused);
#ifdef USE_CUDA_GRAPH
                // claim the entry of the copy that is not going to be launched
                if (ctx.cur_graph && ctx.cur_graph->use_cpy_indirection) {
                    ctx.cur_graph->graph_cpynode_index++;
                }
#endif
                i = j;
            } else {
                op_delta_net(ctx, dst);
            }
        } break;
        case GGML_OP_SINKHORN:
            ggml_cuda_op_sinkhorn(ctx, dst);
            break;
        case GGML_OP_LATENT_ATTN:
            ggml_cuda_op_latent_attn(ctx, dst);
            break;
        case GGML_OP_HC_PRE:
            ggml_cuda_op_hc_pre(ctx, dst);
            break;
        case GGML_OP_HC_POST: {
            bool fused_hc_rms = false;
            static const bool disable_hc_rms = []() {
                const char * e = std::getenv("ESE_CUDA_DISABLE_HC_RMS_FUSE");
                return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
            }();
            if (fusion && !disable_hc_rms &&
                dst->op_params[0] != 1 && (dst->op_params[0] == 2 || dst->src[3] == nullptr) &&
                dst->src[0] && dst->src[1] && dst->src[2]) {
                int r = i + 1;
                while (r < cgraph->n_nodes && ggml_is_noop(cgraph->nodes[r])) {
                    ++r;
                }
                if (r < cgraph->n_nodes &&
                    cgraph->nodes[r]->op == GGML_OP_FUSED_RMS_NORM &&
                    cgraph->nodes[r]->src[0] && cgraph->nodes[r]->src[1] &&
                    cgraph->nodes[r]->src[0]->data == dst->data &&
                    ops_are_same_device(cgraph, i, r)) {
                    ggml_tensor * rms_node = cgraph->nodes[r];
                    const char * rd_beg = (const char *) rms_node->data;
                    const char * rd_end = rd_beg + ggml_nbytes(rms_node);
                    auto overlaps_rms = [&](const ggml_tensor * t, bool allow_exact) {
                        const char * t_beg = (const char *) t->data;
                        const char * t_end = t_beg + ggml_cuda_tensor_byte_span(t);
                        if (allow_exact && t_beg == rd_beg) return false;
                        return rd_beg < t_end && t_beg < rd_end;
                    };
                    const bool bad_rms =
                        overlaps_rms(dst, false) ||
                        overlaps_rms(dst->src[0], false) ||
                        overlaps_rms(dst->src[1], false) ||
                        overlaps_rms(dst->src[2], true) ||
                        overlaps_rms(rms_node->src[1], false);
                    if (!bad_rms) {
                        ggml_cuda_q8_1_cache * q8_cache = nullptr;
                        void * q8_buf = nullptr;
                        const int q8_slot = ggml_cuda_has_upcoming_mmvq_consumer(ctx, cgraph, r, rms_node)
                            ? ggml_cuda_q8_1_cache_reserve_producer(ctx, rms_node, q8_cache, q8_buf)
                            : -1;
                        if (ggml_cuda_op_hc_post_rms_fused(ctx, dst, rms_node, q8_buf)) {
                            if (q8_slot >= 0) {
                                ggml_cuda_q8_1_cache_commit_producer(q8_cache, q8_slot, rms_node, i, r);
                            }
                            i = r;
                            fused_hc_rms = true;
                        }
                    }
                }
            }
            if (!fused_hc_rms) {
                ggml_cuda_op_hc_post(ctx, dst);
            }
            break;
        }
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_INDEXER_TOPK:
            ggml_cuda_op_indexer_topk(ctx, dst);
            break;
        case GGML_OP_MASK_TOPK:
            ggml_cuda_op_indexer_mask(ctx, dst);
            break;
        case GGML_OP_MASK_TO_IDX:
            ggml_cuda_op_mask_to_index(ctx, dst);
            break;
        case GGML_OP_DS4_COMP:
            ggml_cuda_op_ds4_comp(ctx, dst);
            break;
        default:
            return false;
    }

#if 0
    if (auto err = cudaStreamSynchronize(ctx.stream()); err != cudaSuccess) {
        GGML_CUDA_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }
#endif

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_CUDA_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

#if IK_PRINT_TIMING
    if (auto err = cudaStreamSynchronize(ctx.stream()); err != cudaSuccess) {
        GGML_CUDA_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }
    int64_t tim2 = ggml_time_us();
    printf("%s(%s): %d us\n", ggml_op_name(dst->op), dst->name, (int)(tim2 - tim1));
#endif

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

GGML_CALL static const char * ggml_backend_cuda_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

GGML_CALL int ggml_backend_cuda_get_device(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    return ((ggml_backend_cuda_context *) backend->context)->device;
}

bool ggml_backend_cuda_get_pool_memory_stats(ggml_backend_t backend, int device,
        ggml_cuda_pool_memory_stats * stats) {
    if (!backend || !stats || !ggml_backend_is_cuda(backend) || device < 0 ||
            device >= ggml_cuda_info().device_count) return false;
    const auto * ctx = static_cast<const ggml_backend_cuda_context *>(backend->context);
    const auto * pool = ctx->pools[device].get();
    ggml_cuda_pool_memory_stats result = {};
    result.allocation_budget_bytes = UINT64_MAX;
    if (pool) {
        const auto * tracked = static_cast<const ggml_cuda_pool_tracked *>(pool);
        result.allocation_budget_bytes = tracked->budget;
        result.budget_rejections = tracked->rejections;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_MUSA)
        // Factory and query share the immutable per-device selection predicate.
        if (ggml_cuda_pool_uses_vmm(device)) {
            const auto * vmm = static_cast<const ggml_cuda_pool_vmm *>(pool);
            result.physical_bytes = vmm->pool_size;
            result.active_bytes = vmm->pool_used;
            result.cached_bytes = vmm->pool_size - vmm->pool_used;
            result.virtual_reserved_bytes = vmm->pool_addr ? vmm->CUDA_POOL_VMM_MAX_SIZE : 0;
            result.peak_physical_bytes = vmm->pool_size; // Mapping never shrinks before destruction.
        } else
#endif
        {
            const auto * legacy = static_cast<const ggml_cuda_pool_leg *>(pool);
            result.physical_bytes = legacy->pool_size;
            for (const auto & buffer : legacy->buffer_pool) {
                if (buffer.ptr) result.cached_bytes += buffer.size;
            }
            result.active_bytes = legacy->pool_size - result.cached_bytes;
            result.peak_physical_bytes = legacy->peak_pool_size;
        }
    }
    *stats = result;
    return true;
}

bool ggml_backend_cuda_set_pool_memory_budget(ggml_backend_t backend, int device, uint64_t bytes) {
    ggml_cuda_pool_memory_stats stats = {};
    if (!ggml_backend_cuda_get_pool_memory_stats(backend,device,&stats) || stats.physical_bytes > bytes) return false;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    try {
        auto & pool = static_cast<ggml_cuda_pool_tracked &>(ctx->pool(device));
        pool.budget = bytes;
        return true;
    } catch (const std::bad_alloc &) { return false; }
}

bool ggml_backend_cuda_set_pool_shared_memory_budget(ggml_backend_t backend,int device,ggml_memory_budget_t ledger) {
    ggml_cuda_pool_memory_stats stats = {};
    if(!ggml_backend_cuda_get_pool_memory_stats(backend,device,&stats)) return false;
    auto * ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    try {
        auto & pool=static_cast<ggml_cuda_pool_tracked &>(ctx->pool(device));
        if(pool.ledger==ledger) return true;
        if(!ggml_memory_budget_reserve(ledger,stats.physical_bytes)) return false;
        ggml_memory_budget_retain(ledger);
        ggml_memory_budget_release(pool.ledger,pool.charged);
        ggml_memory_budget_free(pool.ledger);
        pool.ledger=ledger;pool.charged=ledger?stats.physical_bytes:0;
        return true;
    } catch(const std::bad_alloc &) { return false; }
}

GGML_CALL static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_q8_1_cache_destroy(*cuda_ctx);
    delete cuda_ctx;
    delete backend;
}

GGML_CALL static ggml_backend_buffer_type_t ggml_backend_cuda_get_default_buffer_type(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return ggml_backend_cuda_buffer_type(cuda_ctx->device);
}

GGML_CALL static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *)tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

GGML_CALL static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *)tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

GGML_CALL static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(src->buffer) || !ggml_backend_buffer_is_cuda(dst->buffer)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *)backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *)backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *)buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *)buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_CUDA_LOG_WARN("%s: backend and buffer devices do not match\n", __func__);
#endif
        return false;
    }

    // The stream belongs to the source backend's context, including the
    // same-backend and same-device branches. The caller may have just used a
    // different GPU (e.g. another layer's checkpoint or transfer stream).
    ggml_cuda_set_device(cuda_ctx_src->device);
    if (backend_src != backend_dst) {
        ggml_cuda_pool_alloc<half> tmp_src(cuda_ctx_src->pool());
        ggml_cuda_pool_alloc<half> tmp_dst(cuda_ctx_dst->pool());
        bool needs_f16_f32_copy = false;
        // copy on src stream
        if (cuda_ctx_src->device == cuda_ctx_dst->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            if (false && src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && dst->ne[1] >= 32) {
                //
                // The goal here is to reduce traffic between GPU's, which is entirely non-negligible
                // for prompt processing.
                // We cast the tensor to be copied to f16, copy the f16 data peer-to-peer
                // and then cast back to f32 on the destination side.
                // The cost for converting to/from f16 is much lower than the cost of copying
                // two times more data over PCI-E (well, at least the 30 GB/s PCI-E I have).
                // But for some reason the following is slower.
                // Can somebody tell me why?
                //

                ggml_cuda_set_device(cuda_ctx_dst->device);
                tmp_dst.alloc(ggml_nelements(dst));

                ggml_cuda_set_device(cuda_ctx_src->device);
                tmp_src.alloc(ggml_nelements(src));

                auto src_f16 = *src;
                src_f16.type = GGML_TYPE_F16;
                for (int i = 0; i < 4; ++i) src_f16.nb[i] /= 2;
                src_f16.data = tmp_src.get();

                ggml_cuda_cpy(*cuda_ctx_src, src, &src_f16, true);

                CUDA_CHECK(cudaMemcpyPeerAsync(tmp_dst.ptr, cuda_ctx_dst->device, src_f16.data, cuda_ctx_src->device, ggml_nbytes(&src_f16), cuda_ctx_src->stream()));

                needs_f16_f32_copy = true;

            } else {
                ggml_cuda_set_device(cuda_ctx_src->device);
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
            }
#endif
        }

        // record event on src stream after the copy
        ggml_cuda_set_device(cuda_ctx_src->device);
        if (!cuda_ctx_src->copy_event) {
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        ggml_cuda_set_device(cuda_ctx_dst->device);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
        if (needs_f16_f32_copy) {
            auto dst_f16 = *dst;
            dst_f16.type = GGML_TYPE_F16;
            for (int i = 0; i < 4; ++i) dst_f16.nb[i] /= 2;
            dst_f16.data = tmp_dst.get();
            ggml_cuda_cpy(*cuda_ctx_dst, &dst_f16, dst, true);
        }
    } else {
        // src and dst are on the same backend
        // printf("Why is this being invoked?\n");
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

struct ggml_cuda_d2d_batch_args {
    static constexpr int MAX_SLICES = 64;
    const uint4 * srcs[MAX_SLICES];
    uint4       * dsts[MAX_SLICES];
    uint32_t      nu4[MAX_SLICES];
    int           count;
};

static __global__ void k_batch_d2d_copy_u4(ggml_cuda_d2d_batch_args args) {
    const int s = blockIdx.y;
    if (s >= args.count) {
        return;
    }
    const uint32_t n   = args.nu4[s];
    const uint4 *  src = args.srcs[s];
    uint4 *        dst = args.dsts[s];
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t str = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n; i += str) {
        dst[i] = src[i];
    }
}

GGML_CALL bool ggml_backend_cuda_batch_d2d_copy_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * src_bufs,
        const void * const * srcs,
        const ggml_backend_buffer_t * dst_bufs,
        void * const * dsts,
        const size_t * nbytes,
        int count) {
    if (!backend || !ggml_backend_is_cuda(backend) || !src_bufs || !srcs || !dst_bufs || !dsts || !nbytes || count <= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < count; ++i) {
        const size_t nb = nbytes[i];
        if (nb == 0) {
            continue;
        }
        if (!src_bufs[i] || !dst_bufs[i] || !srcs[i] || !dsts[i]) {
            return false;
        }
        if (!ggml_backend_buffer_is_cuda(src_bufs[i]) || !ggml_backend_buffer_is_cuda(dst_bufs[i])) {
            return false;
        }
        ggml_backend_cuda_buffer_context * sb = (ggml_backend_cuda_buffer_context *) src_bufs[i]->context;
        ggml_backend_cuda_buffer_context * db = (ggml_backend_cuda_buffer_context *) dst_bufs[i]->context;
        if (sb->device != cuda_ctx->device || db->device != cuda_ctx->device) {
            return false;
        }
        const uintptr_t sp = (uintptr_t) srcs[i];
        const uintptr_t dp = (uintptr_t) dsts[i];
        if ((sp & 15u) != 0 || (dp & 15u) != 0 || (nb & 15u) != 0 || (nb >> 4) > UINT32_MAX) {
            return false;
        }
        if (sp < dp + nb && dp < sp + nb) {
            return false;
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    for (int off = 0; off < count; off += ggml_cuda_d2d_batch_args::MAX_SLICES) {
        ggml_cuda_d2d_batch_args args;
        args.count = 0;
        uint32_t max_nu4 = 0;
        const int end = std::min(count, off + ggml_cuda_d2d_batch_args::MAX_SLICES);
        for (int i = off; i < end; ++i) {
            if (nbytes[i] == 0) {
                continue;
            }
            const uint32_t nu4 = (uint32_t)(nbytes[i] >> 4);
            args.srcs[args.count] = (const uint4 *) srcs[i];
            args.dsts[args.count] = (uint4 *) dsts[i];
            args.nu4[args.count]  = nu4;
            ++args.count;
            if (nu4 > max_nu4) {
                max_nu4 = nu4;
            }
        }
        if (args.count == 0) {
            continue;
        }
        constexpr uint32_t threads = 256;
        uint32_t blocks_x = (max_nu4 + threads * 4 - 1) / (threads * 4);
        if (blocks_x < 1) {
            blocks_x = 1;
        } else if (blocks_x > 128) {
            blocks_x = 128;
        }
        k_batch_d2d_copy_u4<<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
    }
    return true;
}

struct ggml_cuda_dn_replay_batch_args {
    static constexpr int MAX_LAYERS = 64;
    float       * states[MAX_LAYERS];
    const float * logs[MAX_LAYERS];
    int           count;
    int           n_heads;
    int           n_steps;
};

static __global__ void k_batch_delta_net_replay_f32(ggml_cuda_dn_replay_batch_args args) {
    const int layer = blockIdx.y;
    if (layer >= args.count) {
        return;
    }
    constexpr int HEAD_DIM        = 128;
    constexpr int num_warps       = 8;
    constexpr int blocks_per_head = HEAD_DIM / num_warps;
    const int head_idx = blockIdx.x / blocks_per_head;
    const int sub_idx  = blockIdx.x % blocks_per_head;
    const int warp_id  = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int row_out  = sub_idx * num_warps + warp_id;

    float4 * row_ptr = reinterpret_cast<float4 *>(
        args.states[layer] + (size_t(head_idx) * HEAD_DIM + row_out) * HEAD_DIM);
    float4 s = row_ptr[lane];

    const float * log_base = args.logs[layer];
    for (int t = 0; t < args.n_steps; ++t) {
        const float * log_head = log_base + (size_t(t) * args.n_heads + head_idx) * 260;
        const float4 kv = reinterpret_cast<const float4 *>(log_head)[lane];
        const float sv  = log_head[128 + row_out];
        const float dec = log_head[256];
        s.x = fminf(fmaxf(fmaf(dec, s.x, sv * kv.x), -1e6f), 1e6f);
        s.y = fminf(fmaxf(fmaf(dec, s.y, sv * kv.y), -1e6f), 1e6f);
        s.z = fminf(fmaxf(fmaf(dec, s.z, sv * kv.z), -1e6f), 1e6f);
        s.w = fminf(fmaxf(fmaf(dec, s.w, sv * kv.w), -1e6f), 1e6f);
    }
    row_ptr[lane] = s;
}

GGML_CALL bool ggml_backend_cuda_batch_delta_net_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        int count,
        int n_heads,
        int n_steps) {
    if (!backend || !ggml_backend_is_cuda(backend) || !state_bufs || !states || !log_bufs || !logs ||
            count <= 0 || n_heads <= 0 || n_steps <= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < count; ++i) {
        if (!state_bufs[i] || !log_bufs[i] || !states[i] || !logs[i]) {
            return false;
        }
        if (!ggml_backend_buffer_is_cuda(state_bufs[i]) || !ggml_backend_buffer_is_cuda(log_bufs[i])) {
            return false;
        }
        ggml_backend_cuda_buffer_context * sb = (ggml_backend_cuda_buffer_context *) state_bufs[i]->context;
        ggml_backend_cuda_buffer_context * lb = (ggml_backend_cuda_buffer_context *) log_bufs[i]->context;
        if (sb->device != cuda_ctx->device || lb->device != cuda_ctx->device) {
            return false;
        }
        if (((uintptr_t) states[i] & 15u) != 0 || ((uintptr_t) logs[i] & 15u) != 0) {
            return false;
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    for (int off = 0; off < count; off += ggml_cuda_dn_replay_batch_args::MAX_LAYERS) {
        ggml_cuda_dn_replay_batch_args args;
        args.count   = std::min(count - off, ggml_cuda_dn_replay_batch_args::MAX_LAYERS);
        args.n_heads = n_heads;
        args.n_steps = n_steps;
        for (int i = 0; i < args.count; ++i) {
            args.states[i] = (float *) states[off + i];
            args.logs[i]   = (const float *) logs[off + i];
        }
        constexpr uint32_t threads = 256;
        const uint32_t blocks_x = (uint32_t) n_heads * 16u;
        k_batch_delta_net_replay_f32<<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
    }
    return true;
}

static __device__ __forceinline__ float bdn_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ uint16_t bdn_f32_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x00007FFFu + lsb) >> 16);
}

struct ggml_cuda_dn_replay_var_batch_args {
    static constexpr int MAX_ITEMS = 64;
    void        * states[MAX_ITEMS];
    const float * logs[MAX_ITEMS];
    int           n_steps[MAX_ITEMS];
    int           count;
    int           n_heads;
};

template <typename StateT>
static __global__ void k_batch_delta_net_replay_var(ggml_cuda_dn_replay_var_batch_args args) {
    const int item = blockIdx.y;
    if (item >= args.count) {
        return;
    }
    const int n_steps = args.n_steps[item];
    if (n_steps <= 0) {
        return;
    }
    constexpr int HEAD_DIM        = 128;
    constexpr int num_warps       = 8;
    constexpr int blocks_per_head = HEAD_DIM / num_warps;
    const int head_idx = blockIdx.x / blocks_per_head;
    const int sub_idx  = blockIdx.x % blocks_per_head;
    const int warp_id  = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int row_out  = sub_idx * num_warps + warp_id;

    StateT * row_base = reinterpret_cast<StateT *>(args.states[item]) + (size_t(head_idx) * HEAD_DIM + row_out) * HEAD_DIM;
    float4 s;
    if constexpr (sizeof(StateT) == 4) {
        s = reinterpret_cast<const float4 *>(row_base)[lane];
    } else {
        const uint2 v = reinterpret_cast<const uint2 *>(row_base)[lane];
        s = make_float4(
            bdn_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)),
            bdn_bf16_to_f32(static_cast<uint16_t>(v.x >> 16)),
            bdn_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)),
            bdn_bf16_to_f32(static_cast<uint16_t>(v.y >> 16)));
    }

    const float * log_base = args.logs[item];
    for (int t = 0; t < n_steps; ++t) {
        const float * log_head = log_base + (size_t(t) * args.n_heads + head_idx) * 260;
        const float4 kv = reinterpret_cast<const float4 *>(log_head)[lane];
        const float sv  = log_head[128 + row_out];
        const float dec = log_head[256];
        s.x = fminf(fmaxf(fmaf(dec, s.x, sv * kv.x), -1e6f), 1e6f);
        s.y = fminf(fmaxf(fmaf(dec, s.y, sv * kv.y), -1e6f), 1e6f);
        s.z = fminf(fmaxf(fmaf(dec, s.z, sv * kv.z), -1e6f), 1e6f);
        s.w = fminf(fmaxf(fmaf(dec, s.w, sv * kv.w), -1e6f), 1e6f);
    }

    if constexpr (sizeof(StateT) == 4) {
        reinterpret_cast<float4 *>(row_base)[lane] = s;
    } else {
        const uint32_t lo = static_cast<uint32_t>(bdn_f32_to_bf16_rn(s.x)) | (static_cast<uint32_t>(bdn_f32_to_bf16_rn(s.y)) << 16);
        const uint32_t hi = static_cast<uint32_t>(bdn_f32_to_bf16_rn(s.z)) | (static_cast<uint32_t>(bdn_f32_to_bf16_rn(s.w)) << 16);
        reinterpret_cast<uint2 *>(row_base)[lane] = make_uint2(lo, hi);
    }
}

GGML_CALL bool ggml_backend_cuda_batch_delta_net_replay_var_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int n_heads,
        bool is_bf16) {
    if (!backend || !ggml_backend_is_cuda(backend) || !state_bufs || !states || !log_bufs || !logs ||
            !n_steps || count <= 0 || n_heads <= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const uintptr_t st_align_mask = is_bf16 ? 7u : 15u;
    for (int i = 0; i < count; ++i) {
        if (!state_bufs[i] || !log_bufs[i] || !states[i] || !logs[i] || n_steps[i] <= 0) {
            return false;
        }
        if (!ggml_backend_buffer_is_cuda(state_bufs[i]) || !ggml_backend_buffer_is_cuda(log_bufs[i])) {
            return false;
        }
        ggml_backend_cuda_buffer_context * sb = (ggml_backend_cuda_buffer_context *) state_bufs[i]->context;
        ggml_backend_cuda_buffer_context * lb = (ggml_backend_cuda_buffer_context *) log_bufs[i]->context;
        if (sb->device != cuda_ctx->device || lb->device != cuda_ctx->device) {
            return false;
        }
        if (((uintptr_t) states[i] & st_align_mask) != 0 || ((uintptr_t) logs[i] & 15u) != 0) {
            return false;
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    for (int off = 0; off < count; off += ggml_cuda_dn_replay_var_batch_args::MAX_ITEMS) {
        ggml_cuda_dn_replay_var_batch_args args;
        args.count   = std::min(count - off, ggml_cuda_dn_replay_var_batch_args::MAX_ITEMS);
        args.n_heads = n_heads;
        for (int i = 0; i < args.count; ++i) {
            args.states[i]  = states[off + i];
            args.logs[i]    = (const float *) logs[off + i];
            args.n_steps[i] = n_steps[off + i];
        }
        constexpr uint32_t threads = 256;
        const uint32_t blocks_x = (uint32_t) n_heads * 16u;
        if (is_bf16) {
            k_batch_delta_net_replay_var<uint16_t><<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
        } else {
            k_batch_delta_net_replay_var<float><<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
        }
    }
    return true;
}

struct ggml_cuda_conv_replay_batch_args {
    static constexpr int MAX_ITEMS = 64;
    float       * states[MAX_ITEMS];
    const float * logs[MAX_ITEMS];
    int           n_steps[MAX_ITEMS];
    int           count;
    int           state_len;
    int           width;
};

static __global__ void k_batch_conv_replay_f32(ggml_cuda_conv_replay_batch_args args) {
    const int row  = blockIdx.x * blockDim.x + threadIdx.x;
    const int item = blockIdx.y;
    if (row >= args.width || item >= args.count) {
        return;
    }
    const int n_step = args.n_steps[item];
    const int slen   = args.state_len;
    if (n_step <= 0 || slen <= 0) {
        return;
    }
    float * st = args.states[item] + (size_t) row * slen;
    const float * lg = args.logs[item];
    float tmp[16];
    for (int c = 0; c < slen; ++c) {
        const int idx = c + n_step;
        tmp[c] = (idx < slen) ? st[idx] : lg[(size_t)(idx - slen) * args.width + row];
    }
    for (int c = 0; c < slen; ++c) {
        st[c] = tmp[c];
    }
}

static __global__ void k_batch_ple_replay_f32(ggml_cuda_conv_replay_batch_args args) {
    const int ch   = blockIdx.x * blockDim.x + threadIdx.x;
    const int item = blockIdx.y;
    if (ch >= args.width || item >= args.count) {
        return;
    }
    const int n_step = args.n_steps[item];
    const int slen   = args.state_len;
    if (n_step <= 0 || slen <= 0) {
        return;
    }
    float * st = args.states[item];
    const float * lg = args.logs[item];
    // Ascending c is strictly race-free in-place since n_step >= 1 => c + n_step > c.
    for (int c = 0; c < slen; ++c) {
        const int idx = c + n_step;
        st[(size_t) c * args.width + ch] = (idx < slen)
            ? st[(size_t) idx * args.width + ch]
            : lg[(size_t)(idx - slen) * args.width + ch];
    }
}

GGML_CALL bool ggml_backend_cuda_batch_conv_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int d_conv,
        int conv_dim) {
    if (!backend || !ggml_backend_is_cuda(backend) || !state_bufs || !states || !log_bufs || !logs ||
            !n_steps || count <= 0 || d_conv < 2 || d_conv - 1 > 16 || conv_dim <= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < count; ++i) {
        if (!state_bufs[i] || !log_bufs[i] || !states[i] || !logs[i] || n_steps[i] <= 0) {
            return false;
        }
        if (!ggml_backend_buffer_is_cuda(state_bufs[i]) || !ggml_backend_buffer_is_cuda(log_bufs[i])) {
            return false;
        }
        ggml_backend_cuda_buffer_context * sb = (ggml_backend_cuda_buffer_context *) state_bufs[i]->context;
        ggml_backend_cuda_buffer_context * lb = (ggml_backend_cuda_buffer_context *) log_bufs[i]->context;
        if (sb->device != cuda_ctx->device || lb->device != cuda_ctx->device) {
            return false;
        }
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    for (int off = 0; off < count; off += ggml_cuda_conv_replay_batch_args::MAX_ITEMS) {
        ggml_cuda_conv_replay_batch_args args;
        args.count     = std::min(count - off, ggml_cuda_conv_replay_batch_args::MAX_ITEMS);
        args.state_len = d_conv - 1;
        args.width     = conv_dim;
        for (int i = 0; i < args.count; ++i) {
            args.states[i]  = (float *) states[off + i];
            args.logs[i]    = (const float *) logs[off + i];
            args.n_steps[i] = n_steps[off + i];
        }
        constexpr uint32_t threads = 256;
        const uint32_t blocks_x = ((uint32_t) conv_dim + threads - 1u) / threads;
        k_batch_conv_replay_f32<<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
    }
    return true;
}

GGML_CALL bool ggml_backend_cuda_batch_ple_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int channels,
        int state_len) {
    if (!backend || !ggml_backend_is_cuda(backend) || !state_bufs || !states || !log_bufs || !logs ||
            !n_steps || count <= 0 || channels <= 0 || state_len <= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < count; ++i) {
        if (!state_bufs[i] || !log_bufs[i] || !states[i] || !logs[i] || n_steps[i] <= 0) {
            return false;
        }
        if (!ggml_backend_buffer_is_cuda(state_bufs[i]) || !ggml_backend_buffer_is_cuda(log_bufs[i])) {
            return false;
        }
        ggml_backend_cuda_buffer_context * sb = (ggml_backend_cuda_buffer_context *) state_bufs[i]->context;
        ggml_backend_cuda_buffer_context * lb = (ggml_backend_cuda_buffer_context *) log_bufs[i]->context;
        if (sb->device != cuda_ctx->device || lb->device != cuda_ctx->device) {
            return false;
        }
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    for (int off = 0; off < count; off += ggml_cuda_conv_replay_batch_args::MAX_ITEMS) {
        ggml_cuda_conv_replay_batch_args args;
        args.count     = std::min(count - off, ggml_cuda_conv_replay_batch_args::MAX_ITEMS);
        args.state_len = state_len;
        args.width     = channels;
        for (int i = 0; i < args.count; ++i) {
            args.states[i]  = (float *) states[off + i];
            args.logs[i]    = (const float *) logs[off + i];
            args.n_steps[i] = n_steps[off + i];
        }
        constexpr uint32_t threads = 256;
        const uint32_t blocks_x = ((uint32_t) channels + threads - 1u) / threads;
        k_batch_ple_replay_f32<<<dim3(blocks_x, (uint32_t) args.count, 1), dim3(threads, 1, 1), 0, stream>>>(args);
    }
    return true;
}

static void ggml_cuda_gpu_expert_drain_prefill_seed(ggml_backend_cuda_context * cuda_ctx);
static bool ggml_cuda_has_active_gpu_expert_steps(const ggml_backend_cuda_context * cuda_ctx);

GGML_CALL static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_gpu_expert_drain_prefill_seed(cuda_ctx);

    // R3: Blocking-sync event mode frees a full host CPU core from CUDA spin-waiting when
    // host workers (hybrid CPU experts / io_uring bounce mailbox) need CPU cycles.
    // Env: ESE_CUDA_SYNC_MODE=auto|block|spin (default: auto).
    static const int sync_mode = []() -> int {
        const char * e = std::getenv("ESE_CUDA_SYNC_MODE");
        if (e != nullptr) {
            if (std::strcmp(e, "block") == 0 || std::strcmp(e, "1") == 0) return 2;
            if (std::strcmp(e, "spin")  == 0 || std::strcmp(e, "0") == 0) return 0;
        }
        return 1; // auto
    }();
    const bool use_blocking = (sync_mode == 2) ||
        (sync_mode == 1 && ggml_cuda_has_active_gpu_expert_steps(cuda_ctx));
    if (use_blocking) {
        if (cuda_ctx->blocking_sync_event == nullptr) {
            if (cudaEventCreateWithFlags(&cuda_ctx->blocking_sync_event,
                    cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                cuda_ctx->blocking_sync_event = nullptr;
            }
        }
        if (cuda_ctx->blocking_sync_event != nullptr) {
            CUDA_CHECK(cudaEventRecord(cuda_ctx->blocking_sync_event, cuda_ctx->stream()));
            CUDA_CHECK(cudaEventSynchronize(cuda_ctx->blocking_sync_event));
            GGML_UNUSED(backend);
            return;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH

static inline const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // Include graph structure and boundary shapes in the key so graphs rebuilt
    // in the same scheduler arena with different token counts (e.g. MTP
    // n_tokens=1 vs 2 vs 3) keep distinct CUDA graphs instead of colliding and
    // tripping the consecutive-update disable threshold.
    uint64_t h = (uint64_t)(uintptr_t) cgraph->nodes[0];
    auto mix = [&h](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix((uint64_t) cgraph->n_nodes);
    if (cgraph->n_nodes > 0) {
        const ggml_tensor * first = cgraph->nodes[0];
        const ggml_tensor * last  = cgraph->nodes[cgraph->n_nodes - 1];
        const ggml_tensor * mid   = cgraph->nodes[cgraph->n_nodes / 2];
        for (const ggml_tensor * t : {first, mid, last}) {
            mix((uint64_t) t->op);
            mix((uint64_t) t->ne[0]);
            mix((uint64_t) t->ne[1]);
            mix((uint64_t) t->ne[2]);
        }
    }
    if (h == 0) h = 1;
    return (const void *)(uintptr_t) h;
}

static inline ggml_cuda_graph * ggml_cuda_get_graph(ggml_backend_cuda_context & ctx, const void * key) {
    const int64_t time_now = ggml_time_us();
    static const bool disable_graph_eviction = getenv("GGML_CUDA_NO_GRAPH_EVICTION") != nullptr;

    // Prompt processing can build a fresh scheduler graph for every backend
    // split and ubatch. Do not retain CUDA graph state for one-shot pointer
    // keys indefinitely. This matches current upstream's bounded cache policy.
    if (!disable_graph_eviction && time_now - ctx.last_graph_eviction_sweep >= 5'000'000) {
        ctx.last_graph_eviction_sweep = time_now;
        for (auto it = ctx.cuda_graphs.begin(); it != ctx.cuda_graphs.end();) {
            if (time_now - it->second->last_used_time >= 10'000'000) {
                ggml_cuda_graph_forget_bindings(it->second.get());
                it = ctx.cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto & graph = ctx.cuda_graphs[key];
    if (!graph) {
        graph = std::make_unique<ggml_cuda_graph>();
    }
    graph->last_used_time = time_now;
    static const size_t default_max_graphs = []() -> size_t {
        if (getenv("GGML_CUDA_NO_GRAPH_EVICTION") != nullptr) {
            return 0u;
        }
        const char * e = getenv("ESE_CUDA_MAX_CACHED_GRAPHS");
        if (e != nullptr && e[0] != '\0') {
            const long v = strtol(e, nullptr, 10);
            return v > 0 ? (size_t) v : 0u;
        }
        return 8u;
    }();
    const size_t eff_max_graphs = ctx.max_graphs > 0 ? size_t(ctx.max_graphs) : default_max_graphs;
    if (eff_max_graphs > 0) {
        graph->last_used_time = ggml_time_us();
        while (ctx.cuda_graphs.size() > eff_max_graphs) {
            auto lru = ctx.cuda_graphs.end();
            for (auto it = ctx.cuda_graphs.begin(); it != ctx.cuda_graphs.end(); ++it) {
                if (it->first == key) {
                    continue;
                }
                if (lru == ctx.cuda_graphs.end() || it->second->last_used_time < lru->second->last_used_time) {
                    lru = it;
                }
            }
            if (lru == ctx.cuda_graphs.end()) {
                break;
            }
            ggml_cuda_graph_forget_bindings(lru->second.get());
            ctx.cuda_graphs.erase(lru);
        }
    }
    return graph.get();
}

static bool check_node_graph_compatibility_and_refresh_copy_ops(ggml_cuda_graph * graph, ggml_cgraph * cgraph,
    bool use_cuda_graph, cudaStream_t stream, int device_id, int mmq_id_thresh) {

    // Loop over nodes in GGML graph to obtain info needed for CUDA graph
    graph->cpy_dest_ptrs.clear();

    if (use_cuda_graph && cgraph->uid != 0 && graph->cpy_scan_uid == cgraph->uid) {
        if (!graph->cpy_scan_graph_ok) {
            graph->use_cpy_indirection = false;
            return false;
        }
        graph->cpy_dest_ptrs.reserve(graph->cpy_node_indices.size());
        for (int idx : graph->cpy_node_indices) {
            ggml_tensor * node = cgraph->nodes[idx];
            graph->cpy_dest_ptrs.push_back((char *) node->src[1]->data);
        }
        graph->use_cpy_indirection = true;
        ggml_cuda_cpy_dest_ptrs_copy(graph, graph->cpy_dest_ptrs.data(), graph->cpy_dest_ptrs.size(), stream);
        return true;
    }

    graph->cpy_node_indices.clear();

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_is_noop(node)) continue;

        if (node->op == GGML_OP_REDUCE) {
            use_cuda_graph = false;
            break;
        }

        // Explicit expert kernels read routes directly on the device and
        // launch without host synchronization or temporary allocation.
        // The legacy indexed path's capture restrictions do not apply.
        if (ggml_expert_f32_enabled(node)) {
            if (!ggml_cuda_expert_f32_supported_layout(node)) {
                use_cuda_graph = false;
                break;
            }
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT_ID && (node->ne[2] != 1 || node->src[2]->ne[0] != 1)) {
            const ggml_tensor * src0 = node->src[0];
            const ggml_tensor * src1 = node->src[1];
            const ggml_tensor * ids  = node->src[2];
            const bool same_cuda_device =
                src0 && src1 && ids &&
                src0->buffer && src1->buffer && node->buffer &&
                ggml_backend_buffer_is_cuda(src0->buffer) &&
                ggml_backend_buffer_is_cuda(src1->buffer) &&
                ggml_backend_buffer_is_cuda(node->buffer) &&
                ((ggml_backend_cuda_buffer_context *) src0->buffer->context)->device == device_id &&
                ((ggml_backend_cuda_buffer_context *) src1->buffer->context)->device == device_id &&
                ((ggml_backend_cuda_buffer_context *) node->buffer->context)->device == device_id;
            const bool is_f8 = src0 && (src0->type == GGML_TYPE_F8_E4M3_KS || src0->type == GGML_TYPE_F8_E4M3_B128);
            const bool is_f16_bf16 = src0 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16);
            const bool device_side_mmvq_batched = same_cuda_device && !is_f8 &&
                src1->type == GGML_TYPE_F32 && (src1->ne[0] % QK8_1 == 0) &&
                src1->ne[3] == 1 &&
                (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) &&
                ggml_is_contiguous(src1) &&
                ((src1->ne[2] >= 1 && src1->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmvq_moe_batched_supported(src0->type)) ||
                 (ggml_cuda_mmvq_moe_grouped_enabled() && src1->ne[2] > MMVQ_MAX_BATCH_SIZE && src1->ne[2] <= 64 &&
                  ids->ne[0] >= 1 && ids->ne[0] <= 16 && src1->ne[2] * ids->ne[0] <= 512 &&
                  src1->ne[2] * ids->ne[0] <= 2 * src0->ne[2] && ggml_cuda_mmvq_moe_grouped_supported(src0->type)));
            const bool device_side_mmvq_single = same_cuda_device && !is_f8 &&
                src1->type == GGML_TYPE_F32 && (src1->ne[0] % QK8_1 == 0) &&
                src1->ne[1] <= MMVQ_MAX_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                ggml_is_quantized(src0->type);
            const bool device_side_f16_bf16 = same_cuda_device && is_f16_bf16 &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ids->type == GGML_TYPE_I32 && (src1->ne[0] % 8 == 0) &&
                src1->ne[2] >= 1 && src1->ne[2] <= 8 && src1->ne[3] == 1 &&
                (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                ggml_is_contiguous(ids) && ggml_is_contiguous(node);
            const int cc = ggml_cuda_info().devices[device_id].cc;
            const bool ids_on_cuda = ids && ids->buffer &&
                ggml_backend_buffer_is_cuda(ids->buffer) &&
                ((ggml_backend_cuda_buffer_context *) ids->buffer->context)->device == device_id;
            const bool device_side_mmq_id = same_cuda_device && ids_on_cuda && !is_f8 &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ids->type == GGML_TYPE_I32 && src1->ne[3] == 1 &&
                src1->ne[2] >= 1 && src1->ne[2] <= GGML_GPU_EXPERT_MAX_BATCH &&
                ggml_is_quantized(src0->type) &&
                ggml_cuda_can_compute_row_ids(device_id, (int) src1->ne[2]) &&
                (src1->ne[2] <= (int64_t) mmq_id_thresh * src0->ne[2] ||
                 ggml_cuda_can_mul_mat_nvfp4_id(src0, src1, cc)) &&
                ggml_cuda_can_use_mmq_id(src0->type, cc, src1->ne[2]);
            if (!device_side_mmvq_batched && !device_side_mmvq_single && !device_side_f16_bf16 && !device_side_mmq_id) {
                use_cuda_graph = false; // This node type is not supported by CUDA graph capture
#ifndef NDEBUG
                GGML_CUDA_LOG_DEBUG("%s(%s): disabling CUDA graphs due to unsupported node type %ld %ld\n",
                        __func__, node->src[0]->name, node->ne[2], node->src[2]->ne[0]);
#endif
            }
        }
        if (node->op == GGML_OP_MOE_FUSED_UP_GATE) {
            auto src0_1 = node->src[0];
            auto src0_2 = node->src[1];
            auto src1   = node->src[2];
            auto type_graph_ok = [](ggml_type t) -> bool {
                return ggml_is_quantized(t) || t == GGML_TYPE_BF16 || t == GGML_TYPE_F16;
            };
            auto ids_ug = node->src[3];
            const int cc = ggml_cuda_info().devices[device_id].cc;
            const bool ug_sparse_ext_ok = ggml_cuda_mmvq_moe_grouped_enabled() && ids_ug &&
                src1->ne[2] > 8 && src1->ne[2] <= 64 &&
                ids_ug->ne[0] >= 1 && ids_ug->ne[0] <= 16 &&
                src1->ne[2] * ids_ug->ne[0] <= 512 &&
                src1->ne[2] * ids_ug->ne[0] <= 2 * src0_1->ne[2] &&
                ggml_cuda_mmvq_moe_grouped_supported(src0_1->type) &&
                (!src0_2 || src0_1->type == src0_2->type);
            const bool ug_same_cuda =
                src0_1 && src1 && ids_ug &&
                src0_1->buffer && (!src0_2 || src0_2->buffer) && src1->buffer && ids_ug->buffer && node->buffer &&
                ggml_backend_buffer_is_cuda(src0_1->buffer) &&
                (!src0_2 || ggml_backend_buffer_is_cuda(src0_2->buffer)) &&
                ggml_backend_buffer_is_cuda(src1->buffer) &&
                ggml_backend_buffer_is_cuda(ids_ug->buffer) &&
                ggml_backend_buffer_is_cuda(node->buffer) &&
                ((ggml_backend_cuda_buffer_context *) src0_1->buffer->context)->device == device_id &&
                (!src0_2 || ((ggml_backend_cuda_buffer_context *) src0_2->buffer->context)->device == device_id) &&
                ((ggml_backend_cuda_buffer_context *) src1->buffer->context)->device == device_id &&
                ((ggml_backend_cuda_buffer_context *) ids_ug->buffer->context)->device == device_id &&
                ((ggml_backend_cuda_buffer_context *) node->buffer->context)->device == device_id;
            const bool ug_is_f8 = src0_1 && (src0_1->type == GGML_TYPE_F8_E4M3_KS || src0_1->type == GGML_TYPE_F8_E4M3_B128);
            const bool ug_native = src0_1 && ggml_cuda_can_mul_mat_nvfp4_id(src0_1, src1, cc) &&
                                   (!src0_2 || ggml_cuda_can_mul_mat_nvfp4_id(src0_2, src1, cc));
            const bool ug_mmq_id_ok = ug_same_cuda && !ug_is_f8 &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ids_ug->type == GGML_TYPE_I32 &&
                src1->ne[1] == 1 && src1->ne[2] >= 1 && src1->ne[2] <= GGML_GPU_EXPERT_MAX_BATCH && src1->ne[3] == 1 &&
                ggml_is_quantized(src0_1->type) && (!src0_2 || src0_1->type == src0_2->type) &&
                ggml_cuda_can_compute_row_ids(device_id, (int) src1->ne[2]) &&
                (src1->ne[2] <= (int64_t) mmq_id_thresh * src0_1->ne[2] || ug_native) &&
                ggml_cuda_can_use_mmq_id(src0_1->type, cc, src1->ne[2]);
            auto next_down_graph_ok = [&](const ggml_tensor * next_node) -> bool {
                if (src1->ne[2] <= 8) {
                    return type_graph_ok(next_node->src[0]->type);
                }
                if (ug_sparse_ext_ok && ggml_cuda_mmvq_moe_grouped_supported(next_node->src[0]->type)) {
                    return true;
                }
                if (ug_mmq_id_ok && next_node->src[0] && next_node->src[0]->buffer && next_node->buffer &&
                    ggml_backend_buffer_is_cuda(next_node->src[0]->buffer) &&
                    ((ggml_backend_cuda_buffer_context *) next_node->src[0]->buffer->context)->device == device_id &&
                    ggml_backend_buffer_is_cuda(next_node->buffer) &&
                    ((ggml_backend_cuda_buffer_context *) next_node->buffer->context)->device == device_id &&
                    ggml_is_quantized(next_node->src[0]->type) &&
                    ggml_cuda_can_use_mmq_id(next_node->src[0]->type, cc, src1->ne[2])) {
                    return true;
                }
                return false;
            };
            if (src1->ne[1] != 1 || src1->ne[2] < 1 || (src1->ne[2] > 8 && !ug_sparse_ext_ok && !ug_mmq_id_ok) || src1->ne[3] != 1 || src1->type != GGML_TYPE_F32 ||
                !type_graph_ok(src0_1->type) || (src0_2 && !type_graph_ok(src0_2->type))) {
                use_cuda_graph = false;
            } else {
                if (i < cgraph->n_nodes-1) {
                    auto next = cgraph->nodes[i+1];
                    if (next->op == GGML_OP_MUL_MAT_ID && !ggml_expert_f32_enabled(next) &&
                        next_down_graph_ok(next)) {
                        ++i;
                    }
                    else if (next->op == GGML_OP_HADAMARD && i < cgraph->n_nodes-2) {
                        next = cgraph->nodes[i+2];
                        if (next->op == GGML_OP_MUL_MAT_ID && !ggml_expert_f32_enabled(next) &&
                            next_down_graph_ok(next)) {
                            i += 2;
                        }
                    }
                }
            }
        }

        if (node->op == GGML_OP_CPY) {

            // Store the pointers which are updated for each token, such that these can be sent
            // to the device and accessed using indirection from CUDA graph
            graph->cpy_dest_ptrs.push_back((char *) node->src[1]->data);
            graph->cpy_node_indices.push_back(i);

            // store a pointer to each copy op CUDA kernel to identify it later
            void * ptr = ggml_cuda_cpy_fn(node->src[0], node->src[1]);
            if (!ptr) {
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_CUDA_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported copy op\n", __func__);
#endif
            }
        }
        if (!use_cuda_graph) {
            break;
        }
    }

    if (cgraph->uid != 0) {
        graph->cpy_scan_uid = cgraph->uid;
        graph->cpy_scan_graph_ok = use_cuda_graph;
    }

    if (use_cuda_graph) {
        graph->use_cpy_indirection = true;
        // copy pointers to GPU so they can be accessed via indirection within CUDA graph
        ggml_cuda_cpy_dest_ptrs_copy(graph, graph->cpy_dest_ptrs.data(), graph->cpy_dest_ptrs.size(), stream);
    } else {
        graph->use_cpy_indirection = false;
    }

    return use_cuda_graph;
}

static void set_ggml_graph_node_properties(ggml_tensor * node, ggml_graph_node_properties * graph_node_properties) {
    graph_node_properties->node_address = node->data;
    graph_node_properties->node_op = node->op;
    graph_node_properties->type = node->type;
    graph_node_properties->view_src = node->view_src;
    graph_node_properties->view_offs = node->view_offs;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        graph_node_properties->ne[i] = node->ne[i];
        graph_node_properties->nb[i] = node->nb[i];
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        graph_node_properties->src_address[i] = node->src[i] ? node->src[i]->data : nullptr;
    }
    memcpy(graph_node_properties->op_params, node->op_params, GGML_MAX_OP_PARAMS);
}

static bool ggml_graph_node_has_matching_properties(ggml_tensor * node, ggml_graph_node_properties * graph_node_properties) {
    if (node->data != graph_node_properties->node_address &&
          node->op != GGML_OP_CPY &&
          node->op != GGML_OP_VIEW) {
        return false;
    }

    if (node->op != graph_node_properties->node_op) {
        return false;
    }

    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (node->ne[i] != graph_node_properties->ne[i]) {
            return false;
        }
        if (node->nb[i] != graph_node_properties->nb[i]) {
            return false;
        }
    }

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] &&
            node->src[i]->data != graph_node_properties->src_address[i] &&
            node->op != GGML_OP_VIEW &&
            !(node->op == GGML_OP_CPY && i == 1)
        ) {
            return false;
        }
    }

    // Captured launches embed operation parameters, not just shapes/pointers.
    // In particular, reusing the same allocation for RoPE with a different
    // theta/YaRN configuration must update the CUDA graph. Comparing only
    // SCALE/LATENT_ATTN silently replayed the preceding rotation parameters.
    // GGML_OP_VIEW is a pointer-offset noop storing view_offs in op_params;
    // any non-CPY consumer that reads a shifted view will mismatch src_address.
    if (node->op != GGML_OP_VIEW && memcmp(graph_node_properties->op_params, node->op_params, GGML_MAX_OP_PARAMS) != 0) {
        return false;
    }

    return true;
}

static ggml_cuda_graph_tensor_layout cuda_graph_tensor_layout(const ggml_tensor * tensor) {
    ggml_cuda_graph_tensor_layout layout;
    if (!tensor) return layout;
    layout.present = true;
    layout.type = tensor->type;
    const auto buffer = tensor->buffer ? tensor->buffer : tensor->view_src ? tensor->view_src->buffer : nullptr;
    layout.buffer_type = buffer ? buffer->buft : nullptr;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        layout.ne[i] = tensor->ne[i]; layout.nb[i] = tensor->nb[i];
    }
    return layout;
}

static bool cuda_graph_same_layout(const ggml_cuda_graph_tensor_layout & a, const ggml_cuda_graph_tensor_layout & b) {
    if (a.present != b.present || a.type != b.type || a.buffer_type != b.buffer_type) return false;
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
        if (a.ne[i] != b.ne[i] || a.nb[i] != b.nb[i]) return false;
    return true;
}

static bool is_cuda_graph_update_required(ggml_cuda_graph * graph, ggml_cgraph * cgraph, uint64_t pool_epoch) {
    // Replaying a captured graph after a pool allocation/eviction/trim could dereference
    // stale or unmapped pool pointers, so invalidate the executable whenever pool_epoch advances.
    const bool pool_epoch_changed = (graph->instance != nullptr && graph->pool_epoch != pool_epoch);

    if (!pool_epoch_changed && cgraph->uid != 0 && graph->uid == cgraph->uid) {
        GGML_ASSERT(graph->ggml_graph_properties.size() == (size_t)cgraph->n_nodes);
        return false;
    }

    bool cuda_graph_update_required = false;

    if (graph->instance == nullptr) {
        cuda_graph_update_required = true;
    }

    std::vector<uint64_t> bindings;
    const auto remember_buffer = [&](const ggml_tensor * tensor) {
        if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_cuda(tensor->buffer)) return;
        const auto * context = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
        if (std::find(bindings.begin(), bindings.end(), context->allocation_id) == bindings.end()) {
            bindings.push_back(context->allocation_id);
        }
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const auto * node = cgraph->nodes[i];
        remember_buffer(node);
        for (const auto * source : node->src) remember_buffer(source);
    }
    bool bindings_changed;
    bool layout_changed = false;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_graph_binding_mutex);
        auto & previous = ggml_cuda_graph_bindings[graph];
        bindings_changed = previous != bindings;
        previous = std::move(bindings);
        auto & layouts = ggml_cuda_graph_layouts[graph];
        if (layouts.size() != size_t(cgraph->n_nodes)) {
            layout_changed = true;
            layouts.resize(cgraph->n_nodes);
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const auto * node = cgraph->nodes[i];
            auto & old = layouts[i];
            const auto output = cuda_graph_tensor_layout(node);
            layout_changed |= !cuda_graph_same_layout(old.output, output);
            old.output = output;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const auto source = cuda_graph_tensor_layout(node->src[j]);
                layout_changed |= !cuda_graph_same_layout(old.sources[j], source);
                old.sources[j] = source;
            }
            if (i < int(graph->ggml_graph_properties.size()) &&
                    node->op != graph->ggml_graph_properties[i].node_op) layout_changed = true;
            if (i < int(graph->ggml_graph_properties.size()) &&
                    (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_MOE_FUSED_UP_GATE)) {
                if (node->op == GGML_OP_MUL_MAT) {
                    layout_changed |= graph->ggml_graph_properties[i].op_params[0] != node->op_params[0];
                } else {
                    const int precision_slot = node->op == GGML_OP_MOE_FUSED_UP_GATE ? 2 : 0;
                    const bool previous_explicit = graph->ggml_graph_properties[i].op_params[precision_slot] == GGML_PREC_F32;
                    // Changing this policy replaces quantization/fused kernels
                    // with the direct expert kernels, so CUDA update topology is
                    // not compatible even when every tensor layout is identical.
                    layout_changed |= previous_explicit != ggml_expert_f32_enabled(node);
                }
            }
        }
    }
    if (bindings_changed || layout_changed || pool_epoch_changed) {
        cuda_graph_update_required = true;
        // Changed source geometry/type can select a different kernel/capture
        // topology even when output geometry and all data pointers match.
        // An executable bound to a freed/trimmed pool or allocation must be
        // instantiated again, even if cudaMalloc returned the identical address.
        // Persistent model/scratch allocations keep their IDs and graph replay.
        if (graph->instance) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
            graph->instance = nullptr;
        }
    }

    // Check if the graph size has changed
    if (graph->ggml_graph_properties.size() != (size_t)cgraph->n_nodes) {
        cuda_graph_update_required = true;
        // A reused arena address may identify a structurally different graph.
        // Recreate its executable rather than attempt an update across the
        // known node-count change and provoke a rejected CUDA API call.
        if (graph->instance) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
            graph->instance = nullptr;
        }
        graph->ggml_graph_properties.resize(cgraph->n_nodes);
    }

    // Loop over nodes in GGML graph to determine if CUDA graph update is required
    // and store properties to allow this comparison for the next token.
    // Use ggml_graph_node_has_matching_properties when an instance already exists
    // so rebuilt graphs that only advance GGML_OP_CPY KV-cache destinations reuse
    // cpy_dest_ptrs indirection instead of recapturing on every step.
    const bool check_existing = graph->instance != nullptr && !cuda_graph_update_required;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        const bool is_last = (i == cgraph->n_nodes - 1);
        if (check_existing) {
            const bool matched = ggml_graph_node_has_matching_properties(node, &graph->ggml_graph_properties[i])
                && (!is_last || node->data == graph->ggml_graph_properties[i].node_address);
            if (!matched) {
                cuda_graph_update_required = true;
                set_ggml_graph_node_properties(node, &graph->ggml_graph_properties[i]);
            }
        } else {
            ggml_graph_node_properties new_props;
            set_ggml_graph_node_properties(node, &new_props);
            if (memcmp(&graph->ggml_graph_properties[i], &new_props, sizeof(new_props)) != 0) {
                cuda_graph_update_required = true;
                memcpy(&graph->ggml_graph_properties[i], &new_props, sizeof(new_props));
            }
        }
    }

    graph->uid = cgraph->uid;

    return cuda_graph_update_required;
}

static void update_cuda_graph_executable(ggml_cuda_graph * graph) {

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_CUDA_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
static bool cuda_graph_capture_requires_fresh_instance(ggml_cuda_graph * graph) {
    size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph->graph, nullptr, &count));
    graph->nodes.resize(count);
    CUDA_CHECK(cudaGraphGetNodes(graph->graph, graph->nodes.data(), &count));
    graph->num_nodes = count;
    // Temporary pool/VMM storage is not an ordinary GGML tensor allocation.
    // CUDA cannot update memset/memcpy nodes across arbitrary mapping/context
    // changes. Re-instantiate these recaptures rather than deliberately incur
    // a rejected update. Unchanged graphs still replay, and kernel-only
    // recaptures keep the existing parameter-update path.
    for (const auto node : graph->nodes) {
        cudaGraphNodeType type;
        const cudaError_t err = cudaGraphNodeGetType(node, &type);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeEmpty) return true;
    }
    return false;
}
#endif
#endif

static constexpr int GGML_CUDA_FLASH_KV_COPY_STREAM = GGML_CUDA_MAX_STREAMS - 1;
static constexpr int GGML_CUDA_GPU_EXPERT_STREAM    = GGML_CUDA_MAX_STREAMS - 2;
static constexpr int GGML_CUDA_FLASH_KV_D2H_STREAM  = GGML_CUDA_MAX_STREAMS - 3;

struct ggml_cuda_flash_kv_state {
    std::vector<ggml_flash_kv_layer_step> steps;
    std::vector<uint8_t> step_h2d_enqueued;
    size_t next_step  = 0;
    size_t next_prime = 0;
    bool   step_waited = false;
    bool   step_d2h_waited = false;
    bool   step_desc_updated = false;
    bool   primed      = false;
    bool   slot_busy[2]         = { false, false };
    bool   d2h_slot_recorded[2] = { false, false };
    cudaEvent_t h2d_ready[2]     = { nullptr, nullptr };
    cudaEvent_t compute_done[2]  = { nullptr, nullptr };
    cudaEvent_t d2h_slot_done[2] = { nullptr, nullptr };
    cudaEvent_t d2h_done         = nullptr;

    // Pinned host bounce buffer for Phase 5B sparse Q readback (grows lazily, ~32-64 KiB).
    void * sparse_q_host       = nullptr;
    size_t sparse_q_host_bytes = 0;
    std::vector<ggml_flash_kv_copy_span> sparse_k_spans;
    std::vector<ggml_flash_kv_copy_span> sparse_v_spans;

    // ESE v0.7.0+: GPU-resident zero-sync MoE expert cache plan for the current pass.
    std::vector<ggml_gpu_expert_step> gpu_expert_steps;
    size_t      gpu_expert_next_step    = 0;
    bool        ge_step_forked          = false;
    bool        ge_step_two_pass        = false;
    bool        ge_step_transient       = false;
    bool        ge_step_done_inline     = false;
    bool        ge_pf_forked            = false;
    bool        ge_prefill_seed_pending = false;
    const ggml_gpu_expert_step * ge_hybrid_pending_step    = nullptr;
    const ggml_gpu_expert_step * ge_two_pass_pending_step  = nullptr;
    const ggml_gpu_expert_step * ge_transient_pending_step = nullptr;
    const ggml_gpu_expert_step * ge_micro_pending_step     = nullptr;
    int         ge_two_pass_first_idx   = -1;
    int         ge_transient_first_idx  = -1;
    int32_t     ge_transient_n_waves    = 0;
    int         ge_micro_first_idx      = -1;
    int32_t     ge_micro_n_passes       = 0;
    int32_t     ge_prefill_seed_layer   = -1;
    cudaEvent_t ge_route_ready          = nullptr;
    cudaEvent_t ge_gather_done          = nullptr;
    cudaEvent_t ge_ug_done              = nullptr;
    cudaEvent_t ge_pf_ready             = nullptr;
    cudaEvent_t ge_pf_done              = nullptr;
    bool        ge_step_matrix_pipe     = false;
};

struct ggml_cuda_flash_kv_d2h_cb_ctx {
    ggml_flash_kv_on_d2h_done_fn fn;
    void *  user_data;
    int32_t step_idx;
};

#if defined(CUDART_CB)
static void CUDART_CB ggml_cuda_flash_kv_d2h_trampoline(void * raw) {
#else
static void ggml_cuda_flash_kv_d2h_trampoline(void * raw) {
#endif
    auto * ctx = static_cast<ggml_cuda_flash_kv_d2h_cb_ctx *>(raw);
    if (ctx != nullptr) {
        if (ctx->fn != nullptr) {
            ctx->fn(ctx->user_data, ctx->step_idx);
        }
        delete ctx;
    }
}

static void ggml_cuda_flash_kv_destroy_state(ggml_backend_cuda_context * cuda_ctx) {
    if (!cuda_ctx || !cuda_ctx->flash_kv_state) {
        return;
    }
    ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    for (int s = 0; s < 2; ++s) {
        if (st->h2d_ready[s] != nullptr) {
            CUDA_CHECK(cudaEventDestroy(st->h2d_ready[s]));
            st->h2d_ready[s] = nullptr;
        }
        if (st->compute_done[s] != nullptr) {
            CUDA_CHECK(cudaEventDestroy(st->compute_done[s]));
            st->compute_done[s] = nullptr;
        }
        if (st->d2h_slot_done[s] != nullptr) {
            CUDA_CHECK(cudaEventDestroy(st->d2h_slot_done[s]));
            st->d2h_slot_done[s] = nullptr;
        }
    }
    if (st->d2h_done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->d2h_done));
        st->d2h_done = nullptr;
    }
    if (st->ge_route_ready != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->ge_route_ready));
        st->ge_route_ready = nullptr;
    }
    if (st->ge_gather_done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->ge_gather_done));
        st->ge_gather_done = nullptr;
    }
    if (st->ge_ug_done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->ge_ug_done));
        st->ge_ug_done = nullptr;
    }
    if (st->ge_pf_ready != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->ge_pf_ready));
        st->ge_pf_ready = nullptr;
    }
    if (st->ge_pf_done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(st->ge_pf_done));
        st->ge_pf_done = nullptr;
    }
    if (st->sparse_q_host != nullptr) {
        CUDA_CHECK(cudaFreeHost(st->sparse_q_host));
        st->sparse_q_host = nullptr;
        st->sparse_q_host_bytes = 0;
    }
    delete st;
    cuda_ctx->flash_kv_state = nullptr;
}

static ggml_cuda_flash_kv_state * ggml_cuda_flash_kv_ensure_state(ggml_backend_cuda_context * cuda_ctx) {
    ggml_cuda_set_device(cuda_ctx->device);
    if (cuda_ctx->flash_kv_state == nullptr) {
        cuda_ctx->flash_kv_state = new ggml_cuda_flash_kv_state();
    }
    ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    for (int s = 0; s < 2; ++s) {
        if (st->h2d_ready[s] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st->h2d_ready[s], cudaEventDisableTiming));
        }
        if (st->compute_done[s] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st->compute_done[s], cudaEventDisableTiming));
        }
        if (st->d2h_slot_done[s] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st->d2h_slot_done[s], cudaEventDisableTiming));
        }
    }
    if (st->d2h_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->d2h_done, cudaEventDisableTiming));
    }
    return st;
}

static void ggml_cuda_flash_kv_enqueue_h2d_dense(
        cudaStream_t copy_stream,
        const ggml_flash_kv_layer_step & st,
        cudaEvent_t ready_ev) {
    if (st.host_k != nullptr && st.stage_k != nullptr) {
        if (st.h2d_k_off > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.stage_k, 0, st.h2d_k_off, copy_stream));
        }
        if (st.h2d_k_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync((char *) st.stage_k + st.h2d_k_off,
                                       (const char *) st.host_k + st.h2d_k_off,
                                       st.h2d_k_bytes, cudaMemcpyHostToDevice, copy_stream));
        }
        const size_t h2d_k_end = st.h2d_k_off + st.h2d_k_bytes;
        if (st.clear_k_end > h2d_k_end) {
            CUDA_CHECK(cudaMemsetAsync((char *) st.stage_k + h2d_k_end, 0,
                                       st.clear_k_end - h2d_k_end, copy_stream));
        }
    }
    if (st.host_v != nullptr && st.stage_v != nullptr) {
        if (st.h2d_v_off > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.stage_v, 0, st.h2d_v_off, copy_stream));
        }
        if (st.h2d_v_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync((char *) st.stage_v + st.h2d_v_off,
                                       (const char *) st.host_v + st.h2d_v_off,
                                       st.h2d_v_bytes, cudaMemcpyHostToDevice, copy_stream));
        }
        const size_t h2d_v_end = st.h2d_v_off + st.h2d_v_bytes;
        if (st.clear_v_end > h2d_v_end) {
            CUDA_CHECK(cudaMemsetAsync((char *) st.stage_v + h2d_v_end, 0,
                                       st.clear_v_end - h2d_v_end, copy_stream));
        }
    }
    CUDA_CHECK(cudaEventRecord(ready_ev, copy_stream));
}

static void ggml_cuda_flash_kv_enqueue_h2d_sparse(
        cudaStream_t copy_stream,
        const ggml_flash_kv_layer_step & st,
        const ggml_flash_kv_copy_span * k_spans,
        int32_t n_k_spans,
        const ggml_flash_kv_copy_span * v_spans,
        int32_t n_v_spans,
        cudaEvent_t ready_ev) {
    if (st.host_k != nullptr && st.stage_k != nullptr) {
        for (int32_t i = 0; i < n_k_spans; ++i) {
            if (k_spans[i].nbytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync((char *) st.stage_k + k_spans[i].dst_off,
                                           (const char *) st.host_k + k_spans[i].src_off,
                                           k_spans[i].nbytes, cudaMemcpyHostToDevice, copy_stream));
            }
        }
        if (st.clear_k_end > st.sparse_compact_k_end) {
            CUDA_CHECK(cudaMemsetAsync((char *) st.stage_k + st.sparse_compact_k_end, 0,
                                       st.clear_k_end - st.sparse_compact_k_end, copy_stream));
        }
    }
    if (st.host_v != nullptr && st.stage_v != nullptr) {
        for (int32_t i = 0; i < n_v_spans; ++i) {
            if (v_spans[i].nbytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync((char *) st.stage_v + v_spans[i].dst_off,
                                           (const char *) st.host_v + v_spans[i].src_off,
                                           v_spans[i].nbytes, cudaMemcpyHostToDevice, copy_stream));
            }
        }
        if (st.clear_v_end > st.sparse_compact_v_end) {
            CUDA_CHECK(cudaMemsetAsync((char *) st.stage_v + st.sparse_compact_v_end, 0,
                                       st.clear_v_end - st.sparse_compact_v_end, copy_stream));
        }
    }
    CUDA_CHECK(cudaEventRecord(ready_ev, copy_stream));
}

static void ggml_cuda_flash_kv_enqueue_d2h(
        cudaStream_t copy_stream,
        const ggml_flash_kv_layer_step & st,
        cudaEvent_t d2h_slot_ev) {
    const size_t src_k_off = st.select_sparse != nullptr ? st.sparse_stage_k_off : st.write_k_off;
    const size_t src_v_off = st.select_sparse != nullptr ? st.sparse_stage_v_off : st.write_v_off;
    if (st.host_k != nullptr && st.stage_k != nullptr && st.write_k_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync((char *) st.host_k + st.write_k_off,
                                   (const char *) st.stage_k + src_k_off,
                                   st.write_k_bytes, cudaMemcpyDeviceToHost, copy_stream));
    }
    if (st.host_v != nullptr && st.stage_v != nullptr && st.write_v_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync((char *) st.host_v + st.write_v_off,
                                   (const char *) st.stage_v + src_v_off,
                                   st.write_v_bytes, cudaMemcpyDeviceToHost, copy_stream));
    }
    CUDA_CHECK(cudaEventRecord(d2h_slot_ev, copy_stream));
    if (st.on_d2h_done != nullptr) {
        auto * cb_ctx = new ggml_cuda_flash_kv_d2h_cb_ctx{ st.on_d2h_done, st.io_user_data, st.io_step_idx };
        CUDA_CHECK(cudaLaunchHostFunc(copy_stream, ggml_cuda_flash_kv_d2h_trampoline, cb_ctx));
    }
}

static void ggml_cuda_flash_kv_try_prime(
        ggml_cuda_flash_kv_state * fk,
        cudaStream_t copy_stream) {
    while (fk->next_prime < fk->steps.size()) {
        ggml_flash_kv_layer_step & cand = fk->steps[fk->next_prime];
        if (cand.gpu_sparse_cache != nullptr && cand.gpu_sparse_decode_active != 0u) {
            // Phase 6 GPU-resident sparse decode owns a dedicated compact VRAM cache and
            // does not touch copy_stream or the shared dense staging slots.
            fk->next_prime++;
            continue;
        }
        const int s = cand.slot & 1;
        if (fk->slot_busy[s]) {
            break;
        }
        if (cand.select_sparse != nullptr) {
            break;
        }
        if (cand.prepare_h2d != nullptr) {
            void * hk = cand.host_k;
            void * hv = cand.host_v;
            if (!cand.prepare_h2d(cand.io_user_data, cand.io_step_idx, /*nonblocking=*/1, &hk, &hv)) {
                break;
            }
            cand.host_k = hk;
            cand.host_v = hv;
        }
        if (fk->d2h_slot_recorded[s]) {
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, fk->d2h_slot_done[s], 0));
            fk->d2h_slot_recorded[s] = false;
        }
        ggml_cuda_flash_kv_enqueue_h2d_dense(copy_stream, cand, fk->h2d_ready[s]);
        fk->slot_busy[s] = true;
        fk->step_h2d_enqueued[fk->next_prime] = 1;
        fk->next_prime++;
    }
}

struct ggml_cuda_flash_kv_split_info {
    bool   has_any_step              = false;
    bool   needs_disable_cuda_graph  = false;
    size_t gpu_sparse_steps_in_split = 0;
};

static ggml_cuda_flash_kv_split_info ggml_cuda_inspect_split_flash_kv(
        const ggml_backend_cuda_context * cuda_ctx,
        const ggml_cgraph * cgraph) {
    ggml_cuda_flash_kv_split_info info;
    const ggml_cuda_flash_kv_state * fk = cuda_ctx->flash_kv_state;
    if (!fk || fk->next_step >= fk->steps.size()) {
        return info;
    }

    size_t idx = fk->next_step;
    for (int i = 0; i < cgraph->n_nodes && idx < fk->steps.size(); ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        const auto & cur = fk->steps[idx];
        const bool is_gpu_sparse = (cur.gpu_sparse_cache != nullptr && cur.gpu_sparse_decode_active == 1u);
        if (node == cur.k_cpy_node || node == cur.v_cpy_node || node == cur.last_node ||
            (cur.sparse_q_node != nullptr && node == cur.sparse_q_node)) {
            info.has_any_step = true;
            if (!is_gpu_sparse) {
                info.needs_disable_cuda_graph = true;
            }
            if (node == cur.last_node) {
                if (is_gpu_sparse) {
                    info.gpu_sparse_steps_in_split++;
                }
                idx++;
            }
        }
    }
    return info;
}

static void ggml_cuda_gpu_expert_drain_prefill_seed(ggml_backend_cuda_context * cuda_ctx) {
    if (!cuda_ctx || !cuda_ctx->flash_kv_state) {
        return;
    }
    ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    if (st->ge_prefill_seed_pending && st->ge_gather_done != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), st->ge_gather_done, 0));
        st->ge_prefill_seed_pending = false;
        st->ge_prefill_seed_layer   = -1;
    }
}

static bool ggml_cuda_has_active_gpu_expert_steps(const ggml_backend_cuda_context * cuda_ctx) {
    return cuda_ctx != nullptr && cuda_ctx->flash_kv_state != nullptr &&
           !cuda_ctx->flash_kv_state->gpu_expert_steps.empty();
}

static void ggml_cuda_gpu_expert_ensure_sync_resources(ggml_backend_cuda_context * cuda_ctx) {
    ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    if (!st || st->gpu_expert_steps.empty()) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (st->ge_route_ready == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->ge_route_ready, cudaEventDisableTiming));
    }
    if (st->ge_gather_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->ge_gather_done, cudaEventDisableTiming));
    }
    if (st->ge_ug_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->ge_ug_done, cudaEventDisableTiming));
    }
    if (st->ge_pf_ready == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->ge_pf_ready, cudaEventDisableTiming));
    }
    if (st->ge_pf_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st->ge_pf_done, cudaEventDisableTiming));
    }
    // Pre-create auxiliary overlap stream BEFORE any cudaStreamBeginCapture.
    (void) cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
}

struct ggml_cuda_gpu_expert_split_info {
    size_t n_steps                 = 0;
    bool   has_prefill_step        = false;
    bool   needs_disable_cuda_graph = false;
};

static ggml_cuda_gpu_expert_split_info ggml_cuda_inspect_split_gpu_expert_steps(
        const ggml_backend_cuda_context * cuda_ctx,
        const ggml_cgraph * cgraph) {
    ggml_cuda_gpu_expert_split_info info;
    const ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    if (!st || st->gpu_expert_next_step >= st->gpu_expert_steps.size()) {
        return info;
    }
    size_t idx = st->gpu_expert_next_step;
    for (int i = 0; i < cgraph->n_nodes && idx < st->gpu_expert_steps.size(); ++i) {
        const ggml_gpu_expert_step & step = st->gpu_expert_steps[idx];
        const bool uses_moe_anchor =
            step.mode == GGML_GPU_EXPERT_STEP_DECODE ||
            step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM ||
            step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED;
        const ggml_tensor * anchor = uses_moe_anchor
            ? step.first_moe_node
            : step.route_ready_node;
        if (anchor != nullptr && cgraph->nodes[i] == anchor) {
            if (step.mode != GGML_GPU_EXPERT_STEP_DECODE &&
                step.mode != GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD) {
                info.has_prefill_step         = true;
                info.needs_disable_cuda_graph = true;
            }
            if (step.cache != nullptr && !ggml_cuda_gpu_expert_step_is_graph_safe(step)) {
                info.needs_disable_cuda_graph = true;
            }
            idx++;
            info.n_steps++;
        }
    }
    return info;
}

static bool ggml_cuda_two_pass_buffers_on_device(int dev, const ggml_gpu_expert_step & step) {
    if (!step.first_moe_node || !step.second_moe_node) return false;
    const ggml_tensor * fnode = step.first_moe_node;
    const ggml_tensor * dnode = step.second_moe_node;
    const ggml_tensor * tensors[] = {
        fnode->src[0], fnode->src[1], fnode->src[2], fnode->src[3], fnode, dnode->src[0], dnode
    };
    for (const ggml_tensor * t : tensors) {
        if (t == nullptr) continue;
        if (!ggml_backend_buffer_is_cuda(t->buffer)) return false;
        const auto * bctx = (const ggml_backend_cuda_buffer_context *) t->buffer->context;
        if (bctx->device != dev) return false;
    }
    return true;
}

static void evaluate_and_capture_cuda_graph(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
    bool & graph_evaluated_or_captured, bool & use_cuda_graph, bool & cuda_graph_update_required,
    [[maybe_unused]] bool & capture_active, bool split_has_flash_kv) {
    // flag used to determine whether it is an integrated_gpu
    // TODO
    [[maybe_unused]] const bool integrated = false; //ggml_cuda_info().devices[cuda_ctx->device].integrated;

#ifdef USE_CUDA_GRAPH
    auto graph = use_cuda_graph ? ggml_cuda_get_graph(*cuda_ctx, ggml_cuda_graph_get_key(cgraph)) : nullptr;
#endif

#if IK_PRINT_TIMING
    printf("======================== %s: graph with %d nodes on device %d. time = %ld\n", __func__, cgraph->n_nodes, cuda_ctx->device, ggml_time_us());
#endif
    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            ggml_cuda_q8_1_cache_scope q8_cache_scope(*cuda_ctx, cgraph, !use_cuda_graph);
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];

                if (ggml_is_noop(node)) continue;

                ggml_cuda_flash_kv_state * ge_state = cuda_ctx->flash_kv_state;
                if (ge_state != nullptr && ge_state->gpu_expert_next_step < ge_state->gpu_expert_steps.size()) {
                    const ggml_gpu_expert_step & ge_step = ge_state->gpu_expert_steps[ge_state->gpu_expert_next_step];
                    if ((ge_step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM ||
                         ge_step.mode == GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED) &&
                        node == ge_step.first_moe_node) {
                        int second_idx = -1;
                        for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                            if (ggml_is_noop(cgraph->nodes[k])) continue;
                            if (cgraph->nodes[k] == ge_step.second_moe_node) {
                                second_idx = k;
                            }
                            break;
                        }
                        GGML_ASSERT(second_idx > i);
                        cudaStream_t copy_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                        const ggml_gpu_expert_step * next_ge_step =
                            (ge_state->gpu_expert_next_step + 1u < ge_state->gpu_expert_steps.size())
                            ? &ge_state->gpu_expert_steps[ge_state->gpu_expert_next_step + 1u]
                            : nullptr;
                        ggml_cuda_gpu_expert_prefill_stream_fused(
                                *cuda_ctx, ge_step, next_ge_step, node, cgraph->nodes[second_idx],
                                copy_stream);
                        ge_state->gpu_expert_next_step++;
                        q8_cache_scope.invalidate_range_nodes(cgraph, i, second_idx);
                        i = second_idx;
                        continue;
                    }
                    if (ge_step.mode == GGML_GPU_EXPERT_STEP_DECODE && node == ge_step.first_moe_node) {
                        if (ge_state->ge_prefill_seed_pending && ge_state->ge_gather_done != nullptr) {
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_gather_done, 0));
                            ge_state->ge_prefill_seed_pending = false;
                            ge_state->ge_prefill_seed_layer   = -1;
                        }
                        if (ge_state->ge_step_forked) {
                            if (ge_state->ge_step_transient) {
                                // Split Hot-L1 + Transient Miss-Stream: keep Wave 0 DMA in flight on
                                // aux_stream while compute_stream executes Pass 0 Hot-L1 hits!
                                ge_state->ge_transient_pending_step = &ge_step;
                                ge_state->ge_transient_first_idx    = i;
                                ge_state->ge_step_done_inline       = false;
                                ge_state->ge_pf_forked              = false;
                            } else if (ge_state->ge_step_two_pass) {
                                // ESE v2.2.0 Pillar 4: keep aux_stream miss gather in flight while
                                // compute_stream executes Pass-1 L1 hits immediately; Pass 2 joins
                                // ge_gather_done and replays misses right after second_moe_node!
                                ge_state->ge_two_pass_pending_step = &ge_step;
                                ge_state->ge_two_pass_first_idx    = i;
                                ge_state->ge_step_done_inline      = false;
                                ge_state->ge_pf_forked             = false;
                            } else {
                                ggml_cuda_gpu_expert_wait_prefetch_host(ge_step.cache);
                                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_gather_done, 0));
                                ge_state->ge_step_forked      = false;
                                ge_state->ge_step_two_pass    = false;
                                ge_state->ge_step_transient   = false;
                                ge_state->ge_step_done_inline = false;
                                ge_state->ge_pf_forked        = false;
                            }
                        } else if (ge_state->ge_step_done_inline) {
                            ge_state->ge_step_done_inline = false;
                            if (ge_state->ge_step_transient) {
                                ge_state->ge_transient_pending_step = &ge_step;
                                ge_state->ge_transient_first_idx    = i;
                            }
                        } else {
                            if (ge_state->ge_pf_forked && ge_state->ge_pf_done != nullptr) {
                                ggml_cuda_gpu_expert_wait_prefetch_host(ge_step.cache);
                                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_pf_done, 0));
                                ge_state->ge_pf_forked = false;
                            }
                            static const bool disable_ge_overlap_inline = []() {
                                const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_OVERLAP");
                                return e != nullptr && std::strcmp(e, "1") == 0;
                            }();
                            const bool moe_pair_ok_here =
                                ge_step.second_moe_node != nullptr &&
                                i + 1 < cgraph->n_nodes &&
                                cgraph->nodes[i + 1] == ge_step.second_moe_node &&
                                !(i + 2 < cgraph->n_nodes &&
                                  cgraph->nodes[i + 2]->op == GGML_OP_ADD_ID &&
                                  cgraph->nodes[i + 2]->src[0] == ge_step.second_moe_node) &&
                                ggml_cuda_two_pass_buffers_on_device(cuda_ctx->device, ge_step);
                            const int32_t tr_waves_here = moe_pair_ok_here
                                ? ggml_cuda_gpu_expert_transient_wave_count(ge_step)
                                : 0;
                            const bool can_tp_here =
                                tr_waves_here <= 0 &&
                                !disable_ge_overlap_inline &&
                                ge_state->ge_route_ready != nullptr &&
                                ge_state->ge_gather_done != nullptr &&
                                ggml_cuda_gpu_expert_can_two_pass(ge_step) &&
                                moe_pair_ok_here;
                            const int32_t n_micro = (tr_waves_here > 0)
                                ? 1
                                : ggml_cuda_gpu_expert_micro_pass_count(ge_step);
                            if (tr_waves_here > 0) {
                                if (!disable_ge_overlap_inline &&
                                    ge_state->ge_route_ready != nullptr &&
                                    ge_state->ge_gather_done != nullptr) {
                                    cudaStream_t aux_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                    ggml_cuda_gpu_expert_prepare_transient_async(
                                            ge_step, cuda_ctx->stream(), aux_stream,
                                            ge_state->ge_route_ready, ge_state->ge_gather_done);
                                    ge_state->ge_step_forked = true;
                                } else {
                                    ggml_cuda_gpu_expert_prepare_transient_async(
                                            ge_step, cuda_ctx->stream(), cuda_ctx->stream(), nullptr, nullptr);
                                    ge_state->ge_step_forked = false;
                                }
                                ge_state->ge_step_transient         = true;
                                ge_state->ge_transient_pending_step = &ge_step;
                                ge_state->ge_transient_first_idx    = i;
                                ge_state->ge_transient_n_waves      = tr_waves_here;
                            } else if (n_micro > 1 && ge_step.second_moe_node != nullptr &&
                                i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1] == ge_step.second_moe_node &&
                                ggml_cuda_two_pass_buffers_on_device(cuda_ctx->device, ge_step)) {
                                ggml_cuda_gpu_expert_prepare_micro_pass(ge_step, 0, n_micro, cuda_ctx->stream());
                                ge_state->ge_micro_pending_step = &ge_step;
                                ge_state->ge_micro_first_idx    = i;
                                ge_state->ge_micro_n_passes     = n_micro;
                            } else if (can_tp_here) {
                                const bool use_mp = ggml_cuda_gpu_expert_is_matrix_pipelined(ge_step) &&
                                                    ge_state->ge_ug_done != nullptr;
                                cudaStream_t aux_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                ggml_cuda_gpu_expert_prepare_decode_async(
                                        ge_step, cuda_ctx->stream(), aux_stream,
                                        ge_state->ge_route_ready, ge_state->ge_gather_done, /*two_pass=*/true,
                                        use_mp ? ge_state->ge_ug_done : nullptr);
                                ge_state->ge_step_forked           = true;
                                ge_state->ge_step_two_pass         = true;
                                ge_state->ge_step_matrix_pipe      = use_mp;
                                ge_state->ge_two_pass_pending_step = &ge_step;
                                ge_state->ge_two_pass_first_idx    = i;
                            } else {
                                ggml_cuda_gpu_expert_prepare(ge_step, cuda_ctx->stream());
                            }
                        }
                        if (ge_state->ge_micro_pending_step == nullptr &&
                            ge_state->ge_transient_pending_step == nullptr &&
                            ge_step.second_moe_node != nullptr && ggml_cuda_gpu_expert_is_hybrid_step(ge_step)) {
                            ge_state->ge_hybrid_pending_step = &ge_step;
                        }
                        ge_state->gpu_expert_next_step++;
                    }
                }

                ggml_cuda_flash_kv_state * fk = split_has_flash_kv ? cuda_ctx->flash_kv_state : nullptr;
                ggml_flash_kv_layer_step * fk_step = nullptr;
                if (fk != nullptr && fk->next_step < fk->steps.size()) {
                    fk_step = &fk->steps[fk->next_step];
                    const int slot = fk_step->slot & 1;
                    const bool is_kv_write   = (node == fk_step->k_cpy_node || node == fk_step->v_cpy_node);
                    const bool is_last       = (node == fk_step->last_node);
                    const bool is_gpu_sparse = (fk_step->gpu_sparse_cache != nullptr && fk_step->gpu_sparse_decode_active == 1u);

                    if (is_gpu_sparse) {
                        // Phase 6 GPU-resident sparse decode: all kernels run on compute_stream
                        // right before FlashAttention (100% CUDA Graph capturable, zero host sync).
                        if (is_last && !fk->step_waited) {
                            ggml_cuda_flash_kv_sparse_decode_prepare(*fk_step, cuda_ctx->stream());
                            fk->step_waited = true;
                        }
                    } else if (fk_step->select_sparse != nullptr) {
                        // Phase 5B sparse Top-K step: if k_cpy/v_cpy precedes sparse_q_node,
                        // wait only for the prior step's D2H on `slot` before writing compact_store_head.
                        if (is_kv_write && !fk->step_h2d_enqueued[fk->next_step]) {
                            if (!fk->step_d2h_waited && fk->d2h_slot_recorded[slot]) {
                                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), fk->d2h_slot_done[slot], 0));
                                fk->step_d2h_waited = true;
                            }
                        }
                        if ((is_last || (is_kv_write && fk->step_h2d_enqueued[fk->next_step])) && !fk->step_waited) {
                            GGML_ASSERT(fk->step_h2d_enqueued[fk->next_step]);
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), fk->h2d_ready[slot], 0));
                            fk->step_waited = true;
                        }
                    } else if (!fk->step_waited && (is_kv_write || is_last)) {
                        if (!fk->step_h2d_enqueued[fk->next_step]) {
                            cudaStream_t copy_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_FLASH_KV_COPY_STREAM);
                            // Lightly flush queued GPU work before waiting on NVMe prefetch callback.
                            (void) cudaStreamQuery(cuda_ctx->stream());
                            (void) cudaStreamQuery(copy_stream);
                            if (fk_step->prepare_h2d != nullptr) {
                                void * hk = fk_step->host_k;
                                void * hv = fk_step->host_v;
                                fk_step->prepare_h2d(fk_step->io_user_data, fk_step->io_step_idx, /*nonblocking=*/0, &hk, &hv);
                                fk_step->host_k = hk;
                                fk_step->host_v = hv;
                            }
                            if (fk->d2h_slot_recorded[slot]) {
                                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, fk->d2h_slot_done[slot], 0));
                                fk->d2h_slot_recorded[slot] = false;
                            }
                            ggml_cuda_flash_kv_enqueue_h2d_dense(copy_stream, *fk_step, fk->h2d_ready[slot]);
                            fk->slot_busy[slot] = true;
                            fk->step_h2d_enqueued[fk->next_step] = 1;
                            if (fk->next_prime <= fk->next_step) {
                                fk->next_prime = fk->next_step + 1;
                            }
                            ggml_cuda_flash_kv_try_prime(fk, copy_stream);
                        }
                        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), fk->h2d_ready[slot], 0));
                        fk->step_waited = true;
                    }
                    // Final prefill ubatch VRAM->VRAM warm seeding: stage_k/stage_v hold 0..end_row-1
                    // in VRAM, update_desc_prefill already ran, and sparse_q_node (last prompt token Q)
                    // is live right before FlashAttention executes!
                    if (!is_gpu_sparse && is_last && fk_step->gpu_sparse_cache != nullptr &&
                        fk_step->gpu_sparse_decode_active == 2u && fk->step_desc_updated) {
                        ggml_cuda_flash_kv_sparse_prefill_seed(*fk_step, cuda_ctx->stream());
                    }
                }

                const int i_before = i;
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node, cgraph, i);
                if (!ok) {
                    GGML_CUDA_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                q8_cache_scope.invalidate_range_nodes(cgraph, i_before, i);

                if (ge_state != nullptr && ge_state->ge_micro_pending_step != nullptr) {
                    const ggml_gpu_expert_step * mp_step = ge_state->ge_micro_pending_step;
                    const ggml_tensor * down_node = mp_step->second_moe_node;
                    bool hit_down = false;
                    for (int k = i_before; k <= i; ++k) {
                        if (cgraph->nodes[k] == down_node) {
                            hit_down = true;
                            break;
                        }
                    }
                    if (hit_down) {
                        for (int32_t mp = 1; mp < ge_state->ge_micro_n_passes; ++mp) {
                            ggml_cuda_gpu_expert_prepare_micro_pass(*mp_step, mp, ge_state->ge_micro_n_passes, cuda_ctx->stream());
                            for (int p2 = ge_state->ge_micro_first_idx; p2 <= i; ++p2) {
                                const int p2_before = p2;
                                bool ok2 = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[p2], cgraph, p2);
                                GGML_ASSERT(ok2);
                                q8_cache_scope.invalidate_range_nodes(cgraph, p2_before, p2);
                            }
                        }
                        ge_state->ge_micro_pending_step = nullptr;
                        ge_state->ge_micro_first_idx    = -1;
                        ge_state->ge_micro_n_passes     = 0;
                    }
                }

                if (ge_state != nullptr && ge_state->ge_transient_pending_step != nullptr) {
                    const ggml_gpu_expert_step * tr_step = ge_state->ge_transient_pending_step;
                    const ggml_tensor * down_node = tr_step->second_moe_node;
                    bool hit_down = false;
                    for (int k = i_before; k <= i; ++k) {
                        if (cgraph->nodes[k] == down_node) {
                            hit_down = true;
                            break;
                        }
                    }
                    if (hit_down) {
                        if (!capture_active && !ggml_cuda_gpu_expert_step_is_graph_safe(*tr_step)) {
                            (void) cudaStreamQuery(cuda_ctx->stream());
                        }
                        ggml_cuda_gpu_expert_wait_prefetch_host(tr_step->cache);
                        if (ge_state->ge_step_forked && ge_state->ge_gather_done != nullptr) {
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_gather_done, 0));
                        }
                        ggml_tensor * ids_t = tr_step->first_moe_node->src[3];
                        void * orig_ids_data = ids_t->data;
                        void * miss_ids_data = ggml_cuda_gpu_expert_get_miss_remap_ptr(*tr_step);
                        GGML_ASSERT(miss_ids_data != nullptr);
                        ids_t->data = miss_ids_data;
                        // Wave 0: already gathered concurrently with Shared FFN + Pass 0 Hot-L1 hits.
                        for (int p2 = ge_state->ge_transient_first_idx; p2 <= i; ++p2) {
                            const int p2_before = p2;
                            bool ok2 = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[p2], cgraph, p2);
                            GGML_ASSERT(ok2);
                            q8_cache_scope.invalidate_range_nodes(cgraph, p2_before, p2);
                        }
                        // Waves 1..max_waves-1: stream remaining unique misses strictly through [s_hot..n_slots-1].
                        for (int32_t w = 1; w < ge_state->ge_transient_n_waves; ++w) {
                            ggml_cuda_gpu_expert_prepare_transient_wave(*tr_step, w, cuda_ctx->stream());
                            for (int p2 = ge_state->ge_transient_first_idx; p2 <= i; ++p2) {
                                const int p2_before = p2;
                                bool ok2 = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[p2], cgraph, p2);
                                GGML_ASSERT(ok2);
                                q8_cache_scope.invalidate_range_nodes(cgraph, p2_before, p2);
                            }
                        }
                        ids_t->data = orig_ids_data;
                        ge_state->ge_transient_pending_step = nullptr;
                        ge_state->ge_transient_first_idx    = -1;
                        ge_state->ge_transient_n_waves      = 0;
                        ge_state->ge_step_forked            = false;
                        ge_state->ge_step_transient         = false;
                    }
                }

                if (ge_state != nullptr && ge_state->ge_two_pass_pending_step != nullptr) {
                    const ggml_gpu_expert_step * tp_step = ge_state->ge_two_pass_pending_step;
                    const ggml_tensor * down_node = tp_step->second_moe_node;
                    bool hit_down = false;
                    for (int k = i_before; k <= i; ++k) {
                        if (cgraph->nodes[k] == down_node) {
                            hit_down = true;
                            break;
                        }
                    }
                    if (hit_down) {
                        // In non-graphed 3-tier bounce mode, flush Pass-1 hit kernels to GPU before
                        // waiting on the host bounce worker so GPU hit compute truly overlaps NVMe I/O!
                        if (!capture_active && !ggml_cuda_gpu_expert_step_is_graph_safe(*tp_step)) {
                            (void) cudaStreamQuery(cuda_ctx->stream());
                        }
                        ggml_tensor * ids_t = tp_step->first_moe_node->src[3];
                        void * orig_ids_data = ids_t->data;
                        void * miss_ids_data = ggml_cuda_gpu_expert_get_miss_remap_ptr(*tp_step);
                        GGML_ASSERT(miss_ids_data != nullptr);

                        if (ge_state->ge_step_matrix_pipe && ge_state->ge_ug_done != nullptr &&
                            ge_state->ge_two_pass_first_idx + 1 == i &&
                            cgraph->nodes[ge_state->ge_two_pass_first_idx]->op == GGML_OP_MOE_FUSED_UP_GATE) {
                            // ESE v2.3.0 R1 Matrix-Granularity Replay:
                            // Stage 0: await Up+Gate only and run fnode while Down finishes NVMe+DMA!
                            ggml_cuda_gpu_expert_wait_ug_host(tp_step->cache);
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_ug_done, 0));
                            ids_t->data = miss_ids_data;
                            const int f_idx = ge_state->ge_two_pass_first_idx;
                            (void) ggml_cuda_moe_up_gate_unary(*cuda_ctx, cgraph->nodes[f_idx], cgraph, f_idx, /*force_no_fuse_next=*/true);
                            q8_cache_scope.invalidate_range_nodes(cgraph, f_idx, f_idx);
                            if (!capture_active) {
                                (void) cudaStreamQuery(cuda_ctx->stream());
                            }
                            // Stage 1: await Down and run dnode!
                            ggml_cuda_gpu_expert_wait_prefetch_host(tp_step->cache);
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_gather_done, 0));
                            int d_idx = i;
                            bool ok2 = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[d_idx], cgraph, d_idx);
                            GGML_ASSERT(ok2);
                            q8_cache_scope.invalidate_range_nodes(cgraph, i, d_idx);
                            ids_t->data = orig_ids_data;
                        } else {
                            ggml_cuda_gpu_expert_wait_prefetch_host(tp_step->cache);
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_state->ge_gather_done, 0));
                            ids_t->data = miss_ids_data;
                            for (int p2 = ge_state->ge_two_pass_first_idx; p2 <= i; ++p2) {
                                const int p2_before = p2;
                                bool ok2 = ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[p2], cgraph, p2);
                                GGML_ASSERT(ok2);
                                q8_cache_scope.invalidate_range_nodes(cgraph, p2_before, p2);
                            }
                            ids_t->data = orig_ids_data;
                        }

                        ge_state->ge_two_pass_pending_step = nullptr;
                        ge_state->ge_two_pass_first_idx    = -1;
                        ge_state->ge_step_forked           = false;
                        ge_state->ge_step_two_pass         = false;
                        ge_state->ge_step_matrix_pipe      = false;
                    }
                }

                if (ge_state != nullptr && ge_state->ge_hybrid_pending_step != nullptr) {
                    const ggml_tensor * down_node = ge_state->ge_hybrid_pending_step->second_moe_node;
                    for (int k = i_before; k <= i; ++k) {
                        if (cgraph->nodes[k] == down_node) {
                            ggml_cuda_gpu_expert_finish_hybrid_cpu(*ge_state->ge_hybrid_pending_step, cuda_ctx->stream());
                            ge_state->ge_hybrid_pending_step = nullptr;
                            break;
                        }
                    }
                }

                // GPU-resident expert post-route hook:
                // - PREFILL_OBSERVE / PREFILL_SEED: tally routing histogram and (on final
                //   prefill ubatch) warm-seed top experts asynchronously on aux_stream.
                // - DECODE: fork resolve+UVA gather onto GGML_CUDA_GPU_EXPERT_STREAM so
                //   Dense/Shared FFN executes concurrently until joined at first_moe_node.
                if (ge_state != nullptr && !ge_state->ge_step_forked && !ge_state->ge_step_done_inline &&
                    ge_state->gpu_expert_next_step < ge_state->gpu_expert_steps.size()) {
                    static const bool disable_ge_overlap = []() {
                        const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_OVERLAP");
                        return e != nullptr && std::strcmp(e, "1") == 0;
                    }();
                    const ggml_gpu_expert_step & ge_step = ge_state->gpu_expert_steps[ge_state->gpu_expert_next_step];
                    if (ge_step.mode == GGML_GPU_EXPERT_STEP_PREFILL_OBSERVE ||
                        ge_step.mode == GGML_GPU_EXPERT_STEP_PREFILL_SEED) {
                        bool hit_route = false;
                        if (ge_step.route_ready_node != nullptr) {
                            for (int k = i_before; k <= i; ++k) {
                                if (cgraph->nodes[k] == ge_step.route_ready_node) {
                                    hit_route = true;
                                    break;
                                }
                            }
                        }
                        if (hit_route) {
                            cudaStream_t compute_stream = cuda_ctx->stream();
                            if (ge_step.mode == GGML_GPU_EXPERT_STEP_PREFILL_SEED &&
                                !disable_ge_overlap &&
                                ge_state->ge_route_ready != nullptr &&
                                ge_state->ge_gather_done != nullptr) {
                                if (ge_state->ge_prefill_seed_pending &&
                                    ge_state->ge_prefill_seed_layer == ge_step.layer_idx) {
                                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ge_state->ge_gather_done, 0));
                                    ge_state->ge_prefill_seed_pending = false;
                                    ge_state->ge_prefill_seed_layer   = -1;
                                }
                                cudaStream_t aux_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                ggml_cuda_gpu_expert_prepare_prefill_async(
                                        ge_step, compute_stream, aux_stream,
                                        ge_state->ge_route_ready, ge_state->ge_gather_done);
                                ge_state->ge_prefill_seed_pending = true;
                                ge_state->ge_prefill_seed_layer   = ge_step.layer_idx;
                            } else {
                                ggml_cuda_gpu_expert_prepare(ge_step, compute_stream);
                            }
                            ge_state->gpu_expert_next_step++;
                        }
                    } else if (ge_step.mode == GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD) {
                        bool hit_route = false;
                        if (ge_step.route_ready_node != nullptr) {
                            for (int k = i_before; k <= i; ++k) {
                                if (cgraph->nodes[k] == ge_step.route_ready_node) {
                                    hit_route = true;
                                    break;
                                }
                            }
                        }
                        if (hit_route) {
                            bool has_later_decode = false;
                            if (ge_state->gpu_expert_next_step + 1u < ge_state->gpu_expert_steps.size()) {
                                const ggml_gpu_expert_step & next_s =
                                    ge_state->gpu_expert_steps[ge_state->gpu_expert_next_step + 1u];
                                if (next_s.mode == GGML_GPU_EXPERT_STEP_DECODE &&
                                    next_s.layer_idx == ge_step.layer_idx &&
                                    next_s.first_moe_node != nullptr) {
                                    for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                                        if (cgraph->nodes[k] == next_s.first_moe_node) {
                                            has_later_decode = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (has_later_decode &&
                                ge_state->ge_pf_ready != nullptr &&
                                ge_state->ge_pf_done != nullptr) {
                                cudaStream_t compute_stream = cuda_ctx->stream();
                                cudaStream_t aux_stream     = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                ge_state->ge_pf_forked = ggml_cuda_gpu_expert_prefetch_lookahead_async(
                                        ge_step, compute_stream, aux_stream,
                                        ge_state->ge_pf_ready, ge_state->ge_pf_done);
                            }
                            ge_state->gpu_expert_next_step++;
                        }
                    } else if (ge_step.mode == GGML_GPU_EXPERT_STEP_DECODE &&
                        ge_step.route_ready_node != nullptr &&
                        ge_step.route_ready_node != ge_step.first_moe_node) {
                        bool hit_route = false;
                        for (int k = i_before; k <= i; ++k) {
                            if (cgraph->nodes[k] == ge_step.route_ready_node) {
                                hit_route = true;
                                break;
                            }
                        }
                        if (hit_route) {
                            // Verify first_moe_node is strictly later in this SAME split so any
                            // forked stream is guaranteed to join before cudaStreamEndCapture!
                            // Also verify that if R2 hybrid GPU+CPU will read first_moe_node->src[2] (x_in),
                            // x_in is NOT produced by a later node between route_ready_node and first_moe_node.
                            bool has_later_moe = false;
                            int  later_moe_idx = -1;
                            for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                                if (cgraph->nodes[k] == ge_step.first_moe_node) {
                                    has_later_moe = true;
                                    later_moe_idx = k;
                                    break;
                                }
                            }
                            const bool moe_pair_later_ok =
                                has_later_moe &&
                                ge_step.second_moe_node != nullptr &&
                                later_moe_idx + 1 < cgraph->n_nodes &&
                                cgraph->nodes[later_moe_idx + 1] == ge_step.second_moe_node &&
                                !(later_moe_idx + 2 < cgraph->n_nodes &&
                                  cgraph->nodes[later_moe_idx + 2]->op == GGML_OP_ADD_ID &&
                                  cgraph->nodes[later_moe_idx + 2]->src[0] == ge_step.second_moe_node) &&
                                ggml_cuda_two_pass_buffers_on_device(cuda_ctx->device, ge_step);
                            const int32_t tr_waves_later = moe_pair_later_ok
                                ? ggml_cuda_gpu_expert_transient_wave_count(ge_step)
                                : 0;
                            if (tr_waves_later <= 0 && has_later_moe && ggml_cuda_gpu_expert_micro_pass_count(ge_step) > 1) {
                                has_later_moe = false; // micro-pass overflow runs directly at first_moe_node
                            }
                            if (tr_waves_later <= 0 && has_later_moe && ge_step.first_moe_node != nullptr &&
                                ggml_cuda_gpu_expert_is_hybrid_step(ge_step)) {
                                const ggml_tensor * x_prod = ge_step.first_moe_node->src[2];
                                while (x_prod != nullptr && ggml_is_noop(x_prod) && x_prod->src[0] != nullptr) {
                                    x_prod = x_prod->src[0];
                                }
                                for (int k = i + 1; k < later_moe_idx; ++k) {
                                    if (cgraph->nodes[k] == x_prod) {
                                        has_later_moe = false;
                                        break;
                                    }
                                }
                            }
                            if (has_later_moe) {
                                cudaStream_t compute_stream = cuda_ctx->stream();
                                if (ge_state->ge_pf_forked && ge_state->ge_pf_done != nullptr) {
                                    ggml_cuda_gpu_expert_wait_prefetch_host(ge_step.cache);
                                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ge_state->ge_pf_done, 0));
                                    ge_state->ge_pf_forked = false;
                                }
                                if (tr_waves_later > 0) {
                                    if (!disable_ge_overlap &&
                                        ge_state->ge_route_ready != nullptr &&
                                        ge_state->ge_gather_done != nullptr) {
                                        cudaStream_t aux_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                        ggml_cuda_gpu_expert_prepare_transient_async(
                                                ge_step, compute_stream, aux_stream,
                                                ge_state->ge_route_ready, ge_state->ge_gather_done);
                                        ge_state->ge_step_forked       = true;
                                        ge_state->ge_step_transient    = true;
                                        ge_state->ge_transient_n_waves = tr_waves_later;
                                    } else {
                                        ggml_cuda_gpu_expert_prepare_transient_async(
                                                ge_step, compute_stream, compute_stream, nullptr, nullptr);
                                        ge_state->ge_step_done_inline  = true;
                                        ge_state->ge_step_transient    = true;
                                        ge_state->ge_transient_n_waves = tr_waves_later;
                                    }
                                } else if (!disable_ge_overlap &&
                                    ge_state->ge_route_ready != nullptr &&
                                    ge_state->ge_gather_done != nullptr) {
                                    const bool can_tp =
                                        ggml_cuda_gpu_expert_can_two_pass(ge_step) &&
                                        moe_pair_later_ok;
                                    const bool use_mp = can_tp &&
                                                        ggml_cuda_gpu_expert_is_matrix_pipelined(ge_step) &&
                                                        ge_state->ge_ug_done != nullptr;
                                    cudaStream_t aux_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                                    ggml_cuda_gpu_expert_prepare_decode_async(
                                            ge_step, compute_stream, aux_stream,
                                            ge_state->ge_route_ready, ge_state->ge_gather_done, can_tp,
                                            use_mp ? ge_state->ge_ug_done : nullptr);
                                    ge_state->ge_step_forked      = true;
                                    ge_state->ge_step_two_pass    = can_tp;
                                    ge_state->ge_step_matrix_pipe = use_mp;
                                } else {
                                    ggml_cuda_gpu_expert_prepare(ge_step, compute_stream);
                                    ge_state->ge_step_done_inline = true;
                                }
                            }
                        }
                    }
                }

                if (fk != nullptr && fk_step != nullptr) {
                    const bool is_gpu_sparse = (fk_step->gpu_sparse_cache != nullptr && fk_step->gpu_sparse_decode_active == 1u);

                    // Phase 6 prefill / short-context dense step: update GPU K min/max descriptors
                    // directly from post-RoPE FP32 k_cur right after k_cpy runs on compute_stream.
                    if (!is_gpu_sparse && fk_step->gpu_sparse_cache != nullptr &&
                        fk_step->gpu_sparse_n_tokens > 0u && !fk->step_desc_updated &&
                        fk_step->k_cpy_node != nullptr) {
                        for (int k = i_before; k <= i; ++k) {
                            if (cgraph->nodes[k] == fk_step->k_cpy_node) {
                                ggml_cuda_flash_kv_sparse_update_desc_prefill(*fk_step, cuda_ctx->stream());
                                fk->step_desc_updated = true;
                                break;
                            }
                        }
                    }

                    if (!is_gpu_sparse && fk_step->select_sparse != nullptr && fk_step->sparse_q_node != nullptr &&
                        !fk->step_h2d_enqueued[fk->next_step]) {
                        bool hit_q = false;
                        for (int k = i_before; k <= i; ++k) {
                            if (cgraph->nodes[k] == fk_step->sparse_q_node) {
                                hit_q = true;
                                break;
                            }
                        }
                        if (hit_q) {
                            const int slot = fk_step->slot & 1;
                            cudaStream_t compute_stream = cuda_ctx->stream();
                            cudaStream_t copy_stream    = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_FLASH_KV_COPY_STREAM);
                            const size_t q_bytes = ggml_nbytes(fk_step->sparse_q_node);
                            if (fk->sparse_q_host_bytes < q_bytes) {
                                if (fk->sparse_q_host != nullptr) {
                                    CUDA_CHECK(cudaFreeHost(fk->sparse_q_host));
                                    fk->sparse_q_host = nullptr;
                                    fk->sparse_q_host_bytes = 0;
                                }
                                const size_t alloc_b = std::max<size_t>(q_bytes, 65536u);
                                CUDA_CHECK(cudaHostAlloc(&fk->sparse_q_host, alloc_b, cudaHostAllocDefault));
                                fk->sparse_q_host_bytes = alloc_b;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(fk->sparse_q_host, fk_step->sparse_q_node->data,
                                                       q_bytes, cudaMemcpyDeviceToHost, compute_stream));
                            CUDA_CHECK(cudaStreamSynchronize(compute_stream));

                            constexpr int32_t k_max_spans = 4096;
                            if ((int32_t) fk->sparse_k_spans.size() < k_max_spans) {
                                fk->sparse_k_spans.resize(k_max_spans);
                                fk->sparse_v_spans.resize(k_max_spans);
                            }
                            void * hk = fk_step->host_k;
                            void * hv = fk_step->host_v;
                            int32_t n_k_spans = 0;
                            int32_t n_v_spans = 0;
                            fk_step->select_sparse(
                                    fk_step->io_user_data, fk_step->io_step_idx,
                                    fk->sparse_q_host, q_bytes,
                                    &hk, &hv,
                                    fk->sparse_k_spans.data(), &n_k_spans,
                                    fk->sparse_v_spans.data(), &n_v_spans,
                                    k_max_spans);
                            fk_step->host_k = hk;
                            fk_step->host_v = hv;
                            if (n_k_spans > 0 &&
                                fk->sparse_k_spans[n_k_spans - 1].dst_off == SIZE_MAX &&
                                fk->sparse_k_spans[n_k_spans - 1].nbytes == 0) {
                                fk_step->write_k_off = fk->sparse_k_spans[n_k_spans - 1].src_off;
                                --n_k_spans;
                            }
                            if (n_v_spans > 0 &&
                                fk->sparse_v_spans[n_v_spans - 1].dst_off == SIZE_MAX &&
                                fk->sparse_v_spans[n_v_spans - 1].nbytes == 0) {
                                fk_step->write_v_off = fk->sparse_v_spans[n_v_spans - 1].src_off;
                                --n_v_spans;
                            }

                            if (fk->d2h_slot_recorded[slot]) {
                                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, fk->d2h_slot_done[slot], 0));
                                fk->d2h_slot_recorded[slot] = false;
                            }
                            ggml_cuda_flash_kv_enqueue_h2d_sparse(
                                    copy_stream, *fk_step,
                                    fk->sparse_k_spans.data(), n_k_spans,
                                    fk->sparse_v_spans.data(), n_v_spans,
                                    fk->h2d_ready[slot]);
                            fk->slot_busy[slot] = true;
                            fk->step_h2d_enqueued[fk->next_step] = 1;
                            if (fk->next_prime <= fk->next_step) {
                                fk->next_prime = fk->next_step + 1;
                            }
                            ggml_cuda_flash_kv_try_prime(fk, copy_stream);
                        }
                    }

                    bool hit_last = false;
                    for (int k = i_before; k <= i; ++k) {
                        if (cgraph->nodes[k] == fk_step->last_node) {
                            hit_last = true;
                            break;
                        }
                    }
                    if (hit_last) {
                        if (is_gpu_sparse) {
                            ggml_cuda_flash_kv_sparse_decode_post_fa(*fk_step, cuda_ctx->stream());
                            const size_t next_idx = fk->next_step + 1;
                            if (fk->next_prime < next_idx) {
                                fk->next_prime = next_idx;
                            }
                            fk->next_step         = next_idx;
                            fk->step_waited       = false;
                            fk->step_d2h_waited   = false;
                            fk->step_desc_updated = false;
                        } else {
                            const int slot = fk_step->slot & 1;
                            cudaStream_t compute_stream = cuda_ctx->stream();
                            cudaStream_t copy_stream    = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_FLASH_KV_COPY_STREAM);
                            // 3-stream full-duplex Layer-Wise KV Pipelining: D2H of layer L runs on
                            // GGML_CUDA_FLASH_KV_D2H_STREAM concurrently with H2D of layer L+1 on copy_stream!
                            cudaStream_t d2h_stream     = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_FLASH_KV_D2H_STREAM);

                            CUDA_CHECK(cudaEventRecord(fk->compute_done[slot], compute_stream));
                            CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, fk->compute_done[slot], 0));

                            ggml_cuda_flash_kv_enqueue_d2h(d2h_stream, *fk_step, fk->d2h_slot_done[slot]);
                            fk->d2h_slot_recorded[slot] = true;
                            fk->slot_busy[slot] = false;

                            const size_t next_idx = fk->next_step + 1;
                            if (fk->next_prime < next_idx) {
                                fk->next_prime = next_idx;
                            }
                            ggml_cuda_flash_kv_try_prime(fk, copy_stream);

                            if (next_idx == fk->steps.size()) {
                                CUDA_CHECK(cudaEventRecord(fk->d2h_done, d2h_stream));
                                CUDA_CHECK(cudaStreamWaitEvent(compute_stream, fk->d2h_done, 0));
                            }

                            fk->next_step         = next_idx;
                            fk->step_waited       = false;
                            fk->step_d2h_waited   = false;
                            fk->step_desc_updated = false;
                        }
                    }
                }
            }
        }
#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (cuda_ctx->flash_kv_state != nullptr) {
                auto * ge_s = cuda_ctx->flash_kv_state;
                if (ge_s->ge_step_forked && ge_s->ge_gather_done != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_s->ge_gather_done, 0));
                    ge_s->ge_step_forked            = false;
                    ge_s->ge_step_two_pass          = false;
                    ge_s->ge_step_transient         = false;
                    ge_s->ge_two_pass_pending_step  = nullptr;
                    ge_s->ge_two_pass_first_idx     = -1;
                    ge_s->ge_transient_pending_step = nullptr;
                    ge_s->ge_transient_first_idx    = -1;
                    ge_s->ge_transient_n_waves      = 0;
                }
                if (ge_s->ge_pf_forked && ge_s->ge_pf_done != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ge_s->ge_pf_done, 0));
                    ge_s->ge_pf_forked = false;
                }
            }
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            capture_active = false;
            graph->pool_epoch = cuda_ctx->pool_epoch();
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (--ggml_cuda_lock_counter == 0) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
        if (graph->instance && cuda_graph_update_required && cuda_graph_capture_requires_fresh_instance(graph)) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
            graph->instance = nullptr;
        }
#endif
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            cudaError_t inst_err = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
            if (inst_err == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                for (auto it = cuda_ctx->cuda_graphs.begin(); it != cuda_ctx->cuda_graphs.end();) {
                    if (it->second.get() != graph) {
                        ggml_cuda_graph_forget_bindings(it->second.get());
                        it = cuda_ctx->cuda_graphs.erase(it);
                    } else {
                        ++it;
                    }
                }
                inst_err = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
            }
            if (inst_err == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                if (graph->graph != nullptr) {
                    (void) cudaGraphDestroy(graph->graph);
                    graph->graph = nullptr;
                }
                graph->disable_due_to_failed_graph_capture = true;
                use_cuda_graph = false;
                graph_evaluated_or_captured = false;
                return;
            }
            CUDA_CHECK(inst_err);
        } else if (cuda_graph_update_required) { // Update the existing executable only.
            update_cuda_graph_executable(graph);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

GGML_CALL static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    bool capture_active = false;

    try {

    ggml_cuda_set_device(cuda_ctx->device);
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    ese_projection_autotune(*cuda_ctx, cgraph);
#endif
    cuda_ctx->f8_readers.clear();

    const auto fk_split = ggml_cuda_inspect_split_flash_kv(cuda_ctx, cgraph);
    const bool split_has_flash_kv = fk_split.has_any_step;
    const auto ge_split = ggml_cuda_inspect_split_gpu_expert_steps(cuda_ctx, cgraph);
    const size_t gpu_expert_steps_in_split = ge_split.n_steps;

#ifdef USE_CUDA_GRAPH
    cuda_ctx->cur_graph = nullptr;

    static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);

    // Disable CUDA graphs in presence of env var, old GPU, use-case which is changing too rapidly,
    // or previous graph capture failure.
    // Also disable for splits with dense / host-callback FlashKV steps (cross-stream H2D/D2H events),
    // and prefill expert-seeding splits, while KEEPING CUDA Graphs ENABLED for Phase 6 pure
    // GPU-resident sparse decode and GPU-resident expert decode splits!
    bool use_cuda_graph = !disable_cuda_graphs_due_to_env && cuda_ctx->use_cuda_graph &&
                          !fk_split.needs_disable_cuda_graph && !ge_split.needs_disable_cuda_graph;

    ggml_cuda_graph * graph = nullptr;
    if (use_cuda_graph) {
        auto graph_key = ggml_cuda_graph_get_key(cgraph);
        graph = ggml_cuda_get_graph(*cuda_ctx, graph_key);
    }
    cuda_ctx->cur_graph = graph;

    bool cuda_graph_update_required = false;

    if (use_cuda_graph && graph->graph == nullptr) {
        // CUDA Graphs are supported on Volta and newer.  Keeping the older
        // Ampere-only cutoff needlessly leaves Turing devices launch-bound,
        // which is especially visible in heterogeneous layer splits.  The
        // opt-out permits a same-binary performance/correctness comparison.
        static const bool cuda_graphs_ampere_only = getenv("GGML_CUDA_GRAPHS_AMPERE_ONLY") != nullptr;
        const int minimum_graph_cc = cuda_graphs_ampere_only ? CC_AMPERE : CC_VOLTA;
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < minimum_graph_cc) {
            graph->disable_due_to_gpu_arch = true;
#ifndef NDEBUG
            GGML_CUDA_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
#endif
        }
    }

    if (use_cuda_graph && graph->disable_due_to_too_many_updates) {
        // R3 self-healing graph cooldown: after 32 ungraphed steps, allow re-capture in case
        // transient shape/address churn (e.g., speculative ramp or KV resize) has stabilized.
        if (++graph->disable_cooldown >= 32) {
            graph->disable_due_to_too_many_updates = false;
            graph->number_consecutive_updates      = 0;
            graph->disable_cooldown                = 0;
        }
    }

    if (use_cuda_graph && (
        graph->disable_due_to_gpu_arch ||
        graph->disable_due_to_too_many_updates ||
        graph->disable_due_to_failed_graph_capture)) {
        use_cuda_graph = false;
    }

    if (use_cuda_graph) {
        cuda_graph_update_required = is_cuda_graph_update_required(graph, cgraph, cuda_ctx->pool_epoch());

        use_cuda_graph = check_node_graph_compatibility_and_refresh_copy_ops(graph, cgraph, use_cuda_graph, cuda_ctx->stream(), cuda_ctx->device, cuda_ctx->mmq_id_thresh);

        // ESE v2.3.0 R3: Keyed Breakable CUDA Graphs (_GraphedBreak).
        // When a graph fails capture solely due to isolated GGML_OP_REDUCE nodes (e.g., multi-GPU
        // SPLIT_MODE_GRAPH tensor parallelism), partition around those breaks so every contiguous
        // Attention/FFN segment captures and replays as its own cached CUDA Graph!
        static const bool enable_breakable_graphs = []() {
            const char * e = std::getenv("ESE_CUDA_BREAKABLE_GRAPHS");
            return e == nullptr || (std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0);
        }();
        if (!use_cuda_graph && enable_breakable_graphs &&
            cgraph->n_nodes >= 24 && !split_has_flash_kv && gpu_expert_steps_in_split == 0 &&
            !graph->disable_due_to_gpu_arch && !graph->disable_due_to_too_many_updates &&
            !graph->disable_due_to_failed_graph_capture) {
            std::vector<int> break_indices;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                if (cgraph->nodes[k] && cgraph->nodes[k]->op == GGML_OP_REDUCE) {
                    break_indices.push_back(k);
                    if (break_indices.size() > 512u) break;
                }
            }
            if (!break_indices.empty() && break_indices.size() <= 512u) {
                int seg_start = 0;
                for (size_t bi = 0; bi <= break_indices.size(); ++bi) {
                    const int seg_end = (bi < break_indices.size()) ? break_indices[bi] : cgraph->n_nodes;
                    if (seg_end > seg_start) {
                        ggml_cgraph sub = {};
                        sub.size    = seg_end - seg_start;
                        sub.n_nodes = seg_end - seg_start;
                        sub.nodes   = cgraph->nodes + seg_start;
                        if (cgraph->uid != 0) {
                            uint64_t suid = cgraph->uid ^ ((uint64_t)(bi + 1) * 0x9e3779b97f4a7c15ULL);
                            sub.uid = suid != 0 ? suid : 1ULL;
                        } else {
                            sub.uid = 0;
                        }
                        const enum ggml_status sub_st = ggml_backend_cuda_graph_compute(backend, &sub);
                        if (sub_st != GGML_STATUS_SUCCESS) {
                            return sub_st;
                        }
                    }
                    if (bi < break_indices.size()) {
                        int bidx = break_indices[bi];
                        ggml_tensor * bnode = cgraph->nodes[bidx];
                        bool ok = ggml_cuda_compute_forward(*cuda_ctx, bnode, cgraph, bidx);
                        GGML_ASSERT(ok);
                    }
                    seg_start = seg_end + 1;
                }
                return GGML_STATUS_SUCCESS;
            }
        }

        // Disable CUDA graphs (from the next token) if the use-case is demanding too many consecutive graph updates.
        if (use_cuda_graph) {
            if (cuda_graph_update_required) {
                graph->number_consecutive_updates++;
            } else {
                graph->number_consecutive_updates = 0;
            }
        }

        if (graph->number_consecutive_updates >= 8) {
            graph->disable_due_to_too_many_updates = true;
            graph->disable_cooldown = 0;
            use_cuda_graph = false;
            cuda_ctx->cur_graph = nullptr;
#ifndef NDEBUG
            GGML_CUDA_LOG_DEBUG("%s: disabling CUDA graphs due to too many consecutive updates\n", __func__);
#endif
        }
    }

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    if (!use_cuda_graph || cuda_graph_update_required) ese_bf16_batch_prepare(*cuda_ctx, cgraph);
#endif
    if (!use_cuda_graph || cuda_graph_update_required) {
        ggml_cuda_q8_1_cache_prepare(*cuda_ctx);
        if (cuda_ctx->argmax_workspace == nullptr) {
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                if (cgraph->nodes[k] && cgraph->nodes[k]->op == GGML_OP_ARGMAX) {
                    (void) cuda_ctx->get_argmax_workspace();
                    break;
                }
            }
        }
    }
    // Upload dynamic per-step Phase 6 GPU-resident sparse pass arguments BEFORE
    // stream capture or cached cudaGraphLaunch so the graph exec replays without recapture.
    if (fk_split.gpu_sparse_steps_in_split > 0 && cuda_ctx->flash_kv_state != nullptr) {
        auto * fk = cuda_ctx->flash_kv_state;
        ggml_cuda_flash_kv_sparse_upload_pass_args(
                cuda_ctx->device,
                fk->steps.data() + fk->next_step,
                fk->steps.size() - fk->next_step,
                cuda_ctx->stream());
    }

    if (gpu_expert_steps_in_split > 0) {
        ggml_cuda_gpu_expert_ensure_sync_resources(cuda_ctx);
        if (cuda_ctx->flash_kv_state != nullptr) {
            auto * fk = cuda_ctx->flash_kv_state;
            if (!ge_split.has_prefill_step) {
                ggml_cuda_gpu_expert_prepare_decode_handoff(
                        fk->gpu_expert_steps.data() + fk->gpu_expert_next_step,
                        gpu_expert_steps_in_split,
                        cuda_ctx->stream());
            } else {
                cudaStream_t copy_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                ggml_cuda_gpu_expert_prefill_begin_pass(
                        fk->gpu_expert_steps.data() + fk->gpu_expert_next_step,
                        gpu_expert_steps_in_split,
                        cuda_ctx->stream(),
                        copy_stream);
            }
        }
    }

    if (use_cuda_graph && cuda_graph_update_required) {
        ggml_cuda_f8_lt_prepare(*cuda_ctx, cgraph);
        // Start CUDA graph capture
        // Why are we protecting an atomic_int with a mutex?
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ++ggml_cuda_lock_counter;
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        capture_active = true;
    }

    if (graph && !use_cuda_graph) {
        graph->use_cpy_indirection = false;
    }

#else
    bool use_cuda_graph = false;
    bool cuda_graph_update_required = false;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    ese_bf16_batch_prepare(*cuda_ctx, cgraph);
#endif
    ggml_cuda_q8_1_cache_prepare(*cuda_ctx);
    if (fk_split.gpu_sparse_steps_in_split > 0 && cuda_ctx->flash_kv_state != nullptr) {
        auto * fk = cuda_ctx->flash_kv_state;
        ggml_cuda_flash_kv_sparse_upload_pass_args(
                cuda_ctx->device,
                fk->steps.data() + fk->next_step,
                fk->steps.size() - fk->next_step,
                cuda_ctx->stream());
    }
    if (gpu_expert_steps_in_split > 0) {
        ggml_cuda_gpu_expert_ensure_sync_resources(cuda_ctx);
        if (cuda_ctx->flash_kv_state != nullptr) {
            auto * fk = cuda_ctx->flash_kv_state;
            if (!ge_split.has_prefill_step) {
                ggml_cuda_gpu_expert_prepare_decode_handoff(
                        fk->gpu_expert_steps.data() + fk->gpu_expert_next_step,
                        gpu_expert_steps_in_split,
                        cuda_ctx->stream());
            } else {
                cudaStream_t copy_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_GPU_EXPERT_STREAM);
                ggml_cuda_gpu_expert_prefill_begin_pass(
                        fk->gpu_expert_steps.data() + fk->gpu_expert_next_step,
                        gpu_expert_steps_in_split,
                        cuda_ctx->stream(),
                        copy_stream);
            }
        }
    }
#endif // USE_CUDA_GRAPH

    bool graph_evaluated_or_captured = false;
    const size_t saved_fk_next_step = cuda_ctx->flash_kv_state ? cuda_ctx->flash_kv_state->next_step : 0u;
    const size_t saved_fk_next_prime = cuda_ctx->flash_kv_state ? cuda_ctx->flash_kv_state->next_prime : 0u;
    const size_t saved_ge_next_step = cuda_ctx->flash_kv_state ? cuda_ctx->flash_kv_state->gpu_expert_next_step : 0u;

    evaluate_and_capture_cuda_graph(cuda_ctx, cgraph, graph_evaluated_or_captured, use_cuda_graph, cuda_graph_update_required,
                                   capture_active, split_has_flash_kv);
    if (!graph_evaluated_or_captured && !use_cuda_graph) {
        if (cuda_ctx->flash_kv_state != nullptr) {
            cuda_ctx->flash_kv_state->next_step            = saved_fk_next_step;
            cuda_ctx->flash_kv_state->next_prime           = saved_fk_next_prime;
            cuda_ctx->flash_kv_state->gpu_expert_next_step = saved_ge_next_step;
        }
        cuda_graph_update_required = false;
        evaluate_and_capture_cuda_graph(cuda_ctx, cgraph, graph_evaluated_or_captured, use_cuda_graph, cuda_graph_update_required,
                                       capture_active, split_has_flash_kv);
    }

    // When a cached CUDA Graph replayed directly without stepping through the node loop,
    // advance fk->next_step past the GPU-resident sparse steps owned by this split.
    if (use_cuda_graph && !cuda_graph_update_required && fk_split.gpu_sparse_steps_in_split > 0 &&
        cuda_ctx->flash_kv_state != nullptr) {
        auto * fk = cuda_ctx->flash_kv_state;
        fk->next_step = std::min(fk->steps.size(), fk->next_step + fk_split.gpu_sparse_steps_in_split);
        if (fk->next_prime < fk->next_step) {
            fk->next_prime = fk->next_step;
        }
    }
    if (use_cuda_graph && !cuda_graph_update_required && gpu_expert_steps_in_split > 0 &&
        cuda_ctx->flash_kv_state != nullptr) {
        auto * fk = cuda_ctx->flash_kv_state;
        fk->gpu_expert_next_step = std::min(
                fk->gpu_expert_steps.size(),
                fk->gpu_expert_next_step + gpu_expert_steps_in_split);
    }

    return GGML_STATUS_SUCCESS;
    } catch (const ggml_cuda_pool_allocation_error &) {
        if (ggml_cuda_flash_kv_state * fk = cuda_ctx->flash_kv_state) {
            fk->steps.clear();
            fk->step_h2d_enqueued.clear();
            fk->next_step = 0;
            fk->next_prime = 0;
            fk->step_waited = false;
            fk->step_d2h_waited = false;
            fk->step_desc_updated = false;
            fk->primed = false;
            fk->slot_busy[0] = fk->slot_busy[1] = false;
            fk->d2h_slot_recorded[0] = fk->d2h_slot_recorded[1] = false;
            for (const auto & s : fk->gpu_expert_steps) {
                if (s.cache != nullptr) {
                    ggml_cuda_gpu_expert_wait_prefetch_host(s.cache);
                    break;
                }
            }
            fk->gpu_expert_steps.clear();
            fk->gpu_expert_next_step = 0;
            fk->ge_step_forked            = false;
            fk->ge_step_two_pass          = false;
            fk->ge_step_transient         = false;
            fk->ge_step_matrix_pipe       = false;
            fk->ge_step_done_inline       = false;
            fk->ge_pf_forked              = false;
            fk->ge_hybrid_pending_step    = nullptr;
            fk->ge_two_pass_pending_step  = nullptr;
            fk->ge_two_pass_first_idx     = -1;
            fk->ge_transient_pending_step = nullptr;
            fk->ge_transient_first_idx    = -1;
            fk->ge_transient_n_waves      = 0;
            fk->ge_micro_pending_step     = nullptr;
            fk->ge_micro_first_idx        = -1;
            fk->ge_micro_n_passes         = 0;
        }
#ifdef USE_CUDA_GRAPH
        if (capture_active) {
            cudaGraph_t discarded = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &discarded));
            if (discarded) CUDA_CHECK(cudaGraphDestroy(discarded));
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (--ggml_cuda_lock_counter == 0) ggml_cuda_lock_cv.notify_all();
        }
#endif
        // Earlier nodes can have submitted work before admission fails. Drain
        // each already-created stream before exposing reusable pool backing.
        for (int device=0; device<ggml_cuda_info().device_count; ++device) {
            for (auto stream : cuda_ctx->streams[device]) if (stream) {
                ggml_cuda_set_device(device);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        ggml_cuda_set_device(cuda_ctx->device);
#ifdef USE_CUDA_GRAPH
        // Properties may already describe the failed capture. Forget only this
        // backend's failed graph so a retry cannot launch stale partial work.
        if (cuda_ctx->cur_graph) {
            for (auto it=cuda_ctx->cuda_graphs.begin(); it!=cuda_ctx->cuda_graphs.end(); ++it) {
                if (it->second.get()==cuda_ctx->cur_graph) {
                    ggml_cuda_graph_forget_bindings(cuda_ctx->cur_graph);
                    cuda_ctx->cuda_graphs.erase(it);
                    break;
                }
            }
            cuda_ctx->cur_graph = nullptr;
        }
#endif
        GGML_CUDA_LOG_WARN("%s: CUDA pool allocation rejected (capture=%d)\n", __func__, int(capture_active));
        return GGML_STATUS_ALLOC_FAILED;
    }
}

GGML_CALL static bool ggml_backend_cuda_supports_op(ggml_backend_t backend, const ggml_tensor * op) {
    if (ggml_expert_f32_enabled(op)) {
        if (!ggml_cuda_expert_f32_supported_layout(op)) return false;
        for (int source = 0; source < GGML_MAX_SRC; ++source) {
            if (op->src[source] && op->src[source]->buffer &&
                ggml_backend_buft_is_cuda_split(op->src[source]->buffer->buft)) return false;
        }
        return true;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // Non-mul_mat ops can't read a split-buffer parent (no data ptr); let the scheduler fall back to CPU.
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda_split(op->src[i]->buffer->buft)) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_LOG:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_MAP_CUSTOM1:
            return ggml_qat_mode(op) >= 0 && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_MAP_CUSTOM3:
            return ggml_dsv41_swiglu_qat_limit(op, nullptr) &&
                   op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                   op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[1]) &&
                   op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_STEP:
                    return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SWIGLU:
                case GGML_UNARY_OP_SWIGLU_OAI:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_SQRT_SOFTPLUS:
                case GGML_UNARY_OP_NEG:
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MULTI_ADD_UNARY: return true;
        case GGML_OP_FUSED_MUL_UNARY: return ggml_is_contiguous(op->src[0]);
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MOE_FUSED_UP_GATE:
        case GGML_OP_FUSED_UP_GATE:
            {
                bool is_fused_up_gate = op->op == GGML_OP_MOE_FUSED_UP_GATE || op->op == GGML_OP_FUSED_UP_GATE;
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = is_fused_up_gate ? op->src[2] : op->src[1];
                if (is_fused_up_gate && op->src[1] && a->type != op->src[1]->type) {
                    fprintf(stderr, "%s: returning false for GGML_OP_MOE_FUSED_UP_GATE because src0->type != src1->type\n", __func__);
                    return false;
                }
                //==================================================================
                //if (ggml_is_quantized(a->type) && ggml_is_quantized(b->type)) {
                //    return false;
                //}
                //==================================================================
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_is_quantized(a->type)) {
                    printf("%s: returning false for op %d because (case 1)\n", __func__, (int)op->op);
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT && a->ne[3] != b->ne[3]) {
                    return false;
                }
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q6_0:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4_KS:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_IQ2_KL:
                    case GGML_TYPE_IQ3_KS:
                    case GGML_TYPE_IQ4_KS:
                    case GGML_TYPE_IQ4_KSS:
                    case GGML_TYPE_IQ5_KS:
                    case GGML_TYPE_IQ2_K:
                    case GGML_TYPE_IQ2_KS:
                    case GGML_TYPE_IQ1_KT:
                    case GGML_TYPE_IQ2_KT:
                    case GGML_TYPE_IQ3_KT:
                    case GGML_TYPE_IQ4_KT:
                    case GGML_TYPE_IQ3_K:
                    case GGML_TYPE_IQ4_K:
                    case GGML_TYPE_IQ5_K:
                    case GGML_TYPE_IQ6_K:
                    case GGML_TYPE_IQ1_BN:
                    case GGML_TYPE_IQ2_BN:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_IQ2_K_R4:
                    case GGML_TYPE_IQ3_K_R4:
                    case GGML_TYPE_IQ4_K_R4:
                    case GGML_TYPE_IQ4_KS_R4:
                    case GGML_TYPE_IQ5_K_R4:
                    case GGML_TYPE_IQ5_KS_R4:
                    case GGML_TYPE_IQ1_S_R4:
                    case GGML_TYPE_IQ1_M_R4:
                    case GGML_TYPE_IQ3_KS_R16:
                    case GGML_TYPE_IQ4_KS_R16:
                    case GGML_TYPE_IQ5_KS_R16:
                    case GGML_TYPE_TQ2_T:
                    case GGML_TYPE_TQK6:
                    case GGML_TYPE_TQK7:
                    case GGML_TYPE_TQP5:
                    case GGML_TYPE_TQP6:
                    case GGML_TYPE_TQP7:
                    case GGML_TYPE_F8_E4M3_KS:
                    case GGML_TYPE_F8_E4M3_B128:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS:
            {
                if (op->type == op->src[0]->type) {
                    return true;
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_TURBO2_0:
                    case GGML_TYPE_TURBO3_0:
                    case GGML_TYPE_TURBO4_0:
                    case GGML_TYPE_TURBO8_0:
                    case GGML_TYPE_TURBO1_TCQ:
                    case GGML_TYPE_TURBO2_TCQ:
                    case GGML_TYPE_TURBO3_TCQ:
                    case GGML_TYPE_BC5_TMU:
                    case GGML_TYPE_BC6H:
                    case GGML_TYPE_NVFP4_KS:
                    case GGML_TYPE_F8_E4M3_KS:
                    case GGML_TYPE_F8_E4M3_B128:
                    case GGML_TYPE_MXFP8:
                        return true;
                    case GGML_TYPE_I32:
                        return op->src[0]->type == op->type;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                       op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                       op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                       op->type == GGML_TYPE_TURBO2_0 || op->type == GGML_TYPE_TURBO3_0 ||
                       op->type == GGML_TYPE_TURBO4_0 || op->type == GGML_TYPE_TURBO8_0 ||
                       op->type == GGML_TYPE_TURBO1_TCQ || op->type == GGML_TYPE_TURBO2_TCQ ||
                       op->type == GGML_TYPE_TURBO3_TCQ ||
                       op->type == GGML_TYPE_BC5_TMU || op->type == GGML_TYPE_BC6H) &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_BF16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && ggml_cuda_turbo_kv_type_supported(src1_type)) {
                    return op->src[0]->ne[0] % GGML_TURBO_KV_BLOCK_ELEMENTS == 0 &&
                           op->src[0]->nb[0] == sizeof(float) &&
                           ggml_are_same_shape(op->src[0], op->src[1]);
                }
                if (src0_type == GGML_TYPE_F32 && ggml_cuda_tmu_kv_type_supported(src1_type)) {
                    return op->src[0]->ne[0] % ggml_blck_size(src1_type) == 0 &&
                           op->src[0]->nb[0] == sizeof(float) &&
                           ggml_are_same_shape(op->src[0], op->src[1]);
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q6_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F16 && src1_type == GGML_TYPE_F16) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F16 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    // DSA lightning-indexer top_k indices (I32) copy/cont.
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3_KS || src0_type == GGML_TYPE_F8_E4M3_B128) {
                    return src1_type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                           ggml_are_same_shape(op->src[0], op->src[1]);
                }
                if (ggml_is_quantized(src0_type) && (src1_type == GGML_TYPE_F16 || src1_type == GGML_TYPE_F32)) {
                    return true;
                }
                if (ggml_is_contiguous(op->src[0]) && ggml_are_same_shape(op->src[0], op->src[1])) {
                    if (src1_type == GGML_TYPE_F16 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F32) {
                        return true;
                    }
                }
                if (ggml_are_same_shape(op->src[0], op->src[1]) && op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_Q8_0) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_REDUCE:
        case GGML_OP_BLEND:
        case GGML_OP_FAKE_CPY:
        case GGML_OP_ARGMAX:
            return true;
        case GGML_OP_HADAMARD: {
            if (!(op->op_params[0] == 64 || op->op_params[0] == 128 || op->op_params[0] == 256 || op->op_params[0] == 512 ||
                  op->op_params[0] == 1024 || op->op_params[0] == 2048 || op->op_params[0] == 4096)) return false;
            if (op->ne[0] % op->op_params[0] != 0) return false;
            if (op->type != GGML_TYPE_F32) return false;
            switch (op->src[0]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q6_0:
                case GGML_TYPE_IQ4_NL:
                    return true;
                default:
                    return false;
            }
        }
        case GGML_OP_DUP:
        case GGML_OP_REPEAT:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            return true;
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]) && op->ne[0] % WARP_SIZE == 0;
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_MULTI_ADD:
        case GGML_OP_MUL_MULTI_ADD:
        case GGML_OP_MUL:
        case GGML_OP_FMA:
        case GGML_OP_DIV:
        case GGML_OP_SUB:
        case GGML_OP_FUSED_RMS_NORM:
        case GGML_OP_FUSED_RMS_RMS_ADD:
        case GGML_OP_SCALE:
        case GGML_OP_SOFTCAP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_CLAMP:
        case GGML_OP_CONT:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_DIAG:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_CAP_MAX:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ROPE_FAST:
        case GGML_OP_ROPE_CACHE:
            return true;
        case GGML_OP_FUSED_NORM:
            return ggml_is_contiguous(op->src[0]);
        //case GGML_OP_ROPE:
        //    return ggml_is_contiguous(op->src[0]);
        case GGML_OP_ARGSORT:
            return true;
        case GGML_OP_ARGSORT_THRESH:
            // The CUDA bitonic argsort launches one thread per (padded) column, so the
            // row width rounded up to a power of 2 must fit in a single CUDA block (<=1024
            // threads). Wider rows (e.g. the DSA lightning-indexer scoring over a large
            // n_kv) would fail at launch with "invalid configuration argument"; report them
            // as unsupported so the scheduler falls back to the CPU argsort (no size limit).
            {
                int64_t ncols = op->src[0]->ne[0];
                int64_t ncols_pad = 1;
                while (ncols_pad < ncols) ncols_pad *= 2;
                return ncols_pad <= 1024;
            }
        case GGML_OP_IM2COL:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_GROUPED_TOPK:
        case GGML_OP_ACC:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
            return true;
        case GGML_OP_MEAN:
        case GGML_OP_CUMSUM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_TRI:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->type;
        case GGML_OP_FILL:
            return ggml_is_contiguous(op) && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_OP_SOLVE_TRI:
            return ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op) &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] == op->src[0]->ne[1] &&
                   op->src[0]->ne[1] == op->src[1]->ne[1] &&
                   op->src[0]->ne[2] == op->src[1]->ne[2] &&
                   op->src[0]->ne[3] == op->src[1]->ne[3];
        case GGML_OP_SSM_CONV:
            if (op->op_params[0] == 1) {
                return op->src[0] != nullptr && op->src[1] != nullptr &&
                       op->src[2] != nullptr && op->src[3] != nullptr &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       op->src[1]->type == GGML_TYPE_F32 &&
                       op->src[2]->type == GGML_TYPE_F32 &&
                       op->src[3]->type == GGML_TYPE_I32 &&
                       op->type == GGML_TYPE_F32 &&
                       op->src[0]->nb[0] == sizeof(float) &&
                       op->src[1]->nb[0] == sizeof(float) &&
                       op->src[2]->nb[0] == sizeof(float) &&
                       op->src[3]->nb[0] == sizeof(int32_t) &&
                       op->src[2]->ne[0] == op->src[0]->ne[0] + 1 &&
                       op->src[2]->ne[1] == op->src[0]->ne[1] &&
                       op->src[1]->ne[0] == op->src[0]->ne[1] &&
                       op->src[3]->ne[0] == op->src[1]->ne[1];
            }
            if (op->op_params[0] == 2) {
                return op->src[0] != nullptr && op->src[1] != nullptr &&
                       op->src[2] != nullptr && op->src[3] != nullptr &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       op->src[1]->type == GGML_TYPE_F32 &&
                       op->src[2]->type == GGML_TYPE_F32 &&
                       op->src[3]->type == GGML_TYPE_I32 &&
                       (op->src[4] == nullptr || op->src[4]->type == GGML_TYPE_F32) &&
                       op->type == GGML_TYPE_F32 &&
                       op->src[0]->nb[0] == sizeof(float) &&
                       op->src[1]->nb[0] == sizeof(float) &&
                       op->src[2]->nb[0] == sizeof(float) &&
                       op->src[3]->nb[0] == sizeof(int32_t) &&
                       op->src[2]->ne[0] == op->src[0]->ne[0] + 1 &&
                       op->src[2]->ne[1] == op->src[0]->ne[1] &&
                       op->src[1]->ne[0] == op->src[0]->ne[1] &&
                       op->src[3]->ne[0] >= 3 && (op->src[3]->ne[0] % 3) == 0;
            }
            if (op->src[3] == nullptr) {
                // Mamba-2 layout: sx = conv_x {d_conv - 1 + n_t, d_inner, n_s}, c = conv1d.weight.
                // The kernel is instantiated for d_conv 3/4/5/9/15 and requires d_inner % 128 == 0;
                // anything else has to run on the CPU instead of aborting in the launcher.
                const int64_t nc = op->src[1]->ne[0];
                const bool d_conv_ok = nc == 3 || nc == 4 || nc == 5 || nc == 9 || nc == 15;
                return d_conv_ok &&
                       op->src[0]->ne[1] % 128 == 0 &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       op->src[1]->type == GGML_TYPE_F32 &&
                       op->type == GGML_TYPE_F32 &&
                       op->src[0]->nb[0] == sizeof(float) &&
                       op->src[1]->nb[0] == sizeof(float) &&
                       op->src[0]->nb[1] == op->src[0]->ne[0] * sizeof(float);
            }
            return op->src[3] != nullptr &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   op->src[3]->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->src[1]->nb[0] == sizeof(float) &&
                   op->src[2]->nb[0] == sizeof(float) &&
                   op->src[3]->nb[0] == sizeof(int32_t) &&
                   op->src[2]->ne[0] == op->src[0]->ne[0] + 1 &&
                   op->src[2]->ne[1] == op->src[0]->ne[1] &&
                   op->src[1]->ne[0] == op->src[0]->ne[1] &&
                   op->src[3]->ne[0] == op->src[0]->ne[2];
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ((const int32_t *) op->op_params)[0];
            if (K < 1) {
                return false; // legacy layout runs on the CPU
            }
            // Mamba-2 only: the kernel instantiates d_state 64/96/128/256 and takes A as one scalar
            // per head with the contiguous stride the launcher dispatches on. Anything else -
            // including the legacy 2-D A - falls back to the CPU.
            if (op->src[3] == nullptr || op->src[3]->ne[0] != 1 || op->src[3]->nb[1] != sizeof(float)) {
                return false;
            }
            const int64_t d_state = op->src[0]->ne[0];
            return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0 &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        }
        case GGML_OP_DELTA_NET:
        case GGML_OP_INDEXER_TOPK:
        case GGML_OP_MASK_TOPK:
        case GGML_OP_MASK_TO_IDX:
        case GGML_OP_DS4_COMP:
            return true;
        case GGML_OP_HC_PRE:
        case GGML_OP_HC_POST:
            return true;
        case GGML_OP_SINKHORN: {
            const int sink_s = op->op_params[0];
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   sink_s >= 1 && sink_s <= 8 && op->src[0]->ne[0] == (int64_t) sink_s*sink_s;
        }
        case GGML_OP_LATENT_ATTN:
            return ggml_cuda_latent_attn_is_supported(op);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_fattn_is_supported(*cuda_ctx, op);
        default:
            return false;
    }

    GGML_UNUSED(backend);
}

GGML_CALL static bool ggml_backend_cuda_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    //printf("%s(%s, %s): %d, %d\n", __func__, ggml_backend_name(backend), ggml_backend_buft_name(buft), ggml_backend_buft_is_cuda_split(buft), ggml_backend_buft_is_cuda(buft));
    if (ggml_backend_buft_is_cuda_split(buft)) {
        return true;
    }

    if (ggml_backend_buft_is_cuda(buft)) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
        ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;
        return buft_ctx->device == cuda_ctx->device;
    }

    return false;
}

GGML_CALL static bool ggml_backend_cuda_offload_op(ggml_backend_t backend, const ggml_tensor * op) {
    auto ctx = (ggml_backend_cuda_context *)backend->context;
    int min_batch_size = ctx->offload_batch_size; // originally: GGML_CUDA_MIN_BATCH_OFFLOAD;

    // Why do we want to do this? The heuristics that the batch must have more than min_batch_size tokens to be worth it
    // offloading the required model weights comes from dense models. For MoE models, the average number of tokens
    // each expert deals with in a batch is (active_experts / total_experts) * batch_size. Hence, according to the
    // learned heuristics, we need (active_experts / total_experts) * batch_size >= min_batch_size.
    // Rearranging we get
    //
    //           batch_size * active_experts >= min_batch_size * total_experts
    //
    // as the condition for offloading model weights residing in RAM to the GPU.
    // In this case, the number of tokens is not as usual in op->ne[1] but rather in op->ne[2].
    if (op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_MOE_FUSED_UP_GATE) {
        if (ctx->offload_batch_size_per_byte >= 0) {
            auto src0 = op->src[0];
            auto row_size = ggml_row_size(src0->type, src0->ne[0]);
            min_batch_size = int(1.*ctx->offload_batch_size_per_byte*row_size/src0->ne[0]);
        }
        auto ids = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : op->src[3];
        int64_t batch_size = op->ne[2];
        if (batch_size < min_batch_size) return false;
        int64_t n_experts_tot    = op->src[0]->ne[2];
        int64_t n_experts_active = ids->ne[0];
        bool should_offload = batch_size*n_experts_active >= min_batch_size*n_experts_tot;
        return should_offload;
    }

    int64_t batch_size = op->ne[1];
    if (op->op == GGML_OP_SSM_CONV) {
        batch_size = op->src[1]->ne[1];
    } else if (op->op != GGML_OP_MUL_MAT) {
        batch_size = op->ne[3] > 1 ? op->ne[3] : op->ne[2] > 1 ? op->ne[2] : op->ne[1];
    }
    return batch_size >= min_batch_size && op->op != GGML_OP_GET_ROWS;

    // Original:
    //return (op->ne[1] >= min_batch_size && op->op != GGML_OP_GET_ROWS) ||
    //       (op->ne[2] >= min_batch_size && (op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_MOE_FUSED_UP_GATE));

    GGML_UNUSED(backend);
}

static ggml_backend_event_t ggml_backend_cuda_event_new(ggml_backend_t backend) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .backend = */ backend,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_event_free(ggml_backend_event_t event) {
    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));

    delete event;
}

static void ggml_backend_cuda_event_record(ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)event->backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(event->backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_event_synchronize(ggml_backend_event_t event) {
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .get_default_buffer_type = */ ggml_backend_cuda_get_default_buffer_type,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .supports_op             = */ ggml_backend_cuda_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_offload_op,
    /* .event_new               = */ ggml_backend_cuda_event_new,
    /* .event_free              = */ ggml_backend_cuda_event_free,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .event_synchronize       = */ ggml_backend_cuda_event_synchronize,
    /* .cpy_all_inputs          = */ ggml_backend_cuda_copy_all_inputs,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

struct cuda_params {
    int  fusion = GGML_CUDA_FUSION;
    int  offload_batch_size = GGML_CUDA_MIN_BATCH_OFFLOAD;
    int  offload_batch_size_per_byte = -1;
    int  mmq_id_thresh = 32;
    float fa_offset = 0.6931f;
    bool  fabsum = false;
#ifdef USE_CUDA_GRAPH
    bool use_cuda_graph = true;
    int  max_graphs = 0;
#else
    bool use_cuda_graph = false;
#endif
    bool enable_p2p = true;
};

static std::vector<std::string> string_split(const std::string& str, const std::string& delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

template <typename T> bool read_value(const std::string& val, T& result) {
    std::istringstream str(val);
    T tmp; str >> tmp;
    if (!str.fail()) {
        result = tmp;
        return true;
    }
    return false;
}

static cuda_params ggml_cuda_parse_params(const char * params_string) {
    cuda_params params{};
    if (!params_string) return params;
    auto values = string_split(std::string{params_string}, ",");
    if (values.empty()) return params;
    for (auto& value : values) {
        auto parsed = string_split(value, "=");
        bool is_good = false;
        if (parsed.size() == 2) {
            if (parsed[0] == "fusion") {
                is_good = read_value(parsed[1], params.fusion);
            }
            else if (parsed[0] == "offload-batch-size") {
                int tmp = 0;
                is_good = read_value(parsed[1], tmp);
                if (is_good) {
                    params.offload_batch_size = tmp;
                }
            }
            else if (parsed[0] == "offload-batch-size-per-byte") {
                is_good = read_value(parsed[1], params.offload_batch_size_per_byte);
            }
            else if (parsed[0] == "mmq-id-size") {
                is_good = read_value(parsed[1], params.mmq_id_thresh);
            }
            else if (parsed[0] == "fa-fabsum") {
                is_good = read_value(parsed[1], params.fabsum);
            }
            else if (parsed[0] == "enable-p2p") {
                is_good = read_value(parsed[1], params.enable_p2p);
            }
            else if (parsed[0] == "fa-offset") {
                float tmp;
                is_good = read_value(parsed[1], tmp);
                if (is_good) {
                    if (tmp < 0.0f || tmp > 3.0f) {
                        GGML_CUDA_LOG_WARN("%s: bad value for %s. It is %g, but must be in [0...3]\n", __func__, parsed[0].c_str(), tmp);
                    } else {
                        params.fa_offset = tmp;
                    }
                }
            }
#ifdef USE_CUDA_GRAPH
            else if (parsed[0] == "graphs") {
                is_good = read_value(parsed[1], params.use_cuda_graph);
            }
            else if (parsed[0] == "max-graphs") {
                is_good = read_value(parsed[1], params.max_graphs);
            }
#endif
        }
        if (!is_good) {
            GGML_CUDA_LOG_WARN("%s: invalid parameter %s (%d) -> ignored\n", __func__, value.c_str(), (int)parsed.size());
        }
    }
    return params;
}

GGML_CALL ggml_backend_t ggml_backend_cuda_init(int device, [[maybe_unused]] const void * param_string, const void * model) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_CUDA_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device, model);
    if (ctx == nullptr) {
        GGML_CUDA_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid      = */ ggml_backend_cuda_guid(),
        /* .interface = */ ggml_backend_cuda_interface,
        /* .context   = */ ctx
    };

    bool enable_p2p = true;
    if (param_string) {
        [[maybe_unused]] auto params = ggml_cuda_parse_params((const char *)param_string);
        if (params.fusion != ctx->fusion) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting fusion to %d\n", __func__, params.fusion);
            ctx->fusion             = params.fusion;
        }
        if (params.offload_batch_size != ctx->offload_batch_size) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting offload_batch_size to %d\n", __func__, params.offload_batch_size);
            ctx->offload_batch_size = params.offload_batch_size;
        }
        if (params.offload_batch_size_per_byte != ctx->offload_batch_size_per_byte) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting offload_batch_size_per_byte to %d\n", __func__, params.offload_batch_size_per_byte);
            ctx->offload_batch_size_per_byte = params.offload_batch_size_per_byte;
        }
        if (params.mmq_id_thresh != ctx->mmq_id_thresh) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting mmq_id_thresh to %d\n", __func__, params.mmq_id_thresh);
            ctx->mmq_id_thresh      = params.mmq_id_thresh;
        }
        if (params.fa_offset != ctx->fa_offset) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting fa_offset to %g\n", __func__, params.fa_offset);
            ctx->fa_offset = params.fa_offset;
        }
        if (params.fabsum != ctx->fabsum) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting fabsum to %d\n", __func__, params.fabsum);
            ctx->fabsum = params.fabsum;
        }
        enable_p2p = params.enable_p2p;
#ifdef USE_CUDA_GRAPH
        if (params.use_cuda_graph != ctx->use_cuda_graph) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting use_cuda_graph to %d\n", __func__, params.use_cuda_graph);
            ctx->use_cuda_graph = params.use_cuda_graph;
        }
        if (params.max_graphs != ctx->max_graphs) {
            GGML_CUDA_LOG_INFO(" =========================== %s: setting max_graphs to %d\n", __func__, params.max_graphs);
            ctx->max_graphs = params.max_graphs;
        }
#endif
    }

#ifdef GGML_USE_NCCL
    if (!enable_p2p) {
        printf("================== P2P disabled, but needed for NCCL\n");
        enable_p2p = true;
    }
#endif

#if !defined(GGML_CUDA_NO_PEER_COPY)
    if (enable_p2p) {
        ctx->p2p_enabled = ggml_cuda_set_peer_access(device);
    }
#endif

    return cuda_backend;
}

GGML_CALL bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

GGML_CALL int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

GGML_CALL void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    snprintf(description, description_size, "%s", prop.name);
}

GGML_CALL void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));
}

GGML_CALL bool ggml_backend_cuda_is_integrated(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return false;
    }
    return ggml_cuda_info().devices[device].integrated;
}

GGML_CALL float ggml_backend_cuda_probe_h2d_gbps(int device) {
    const int n_dev = ggml_backend_cuda_get_device_count();
    if (device < 0 || device >= n_dev || device >= GGML_CUDA_MAX_DEVICES) {
        return 0.0f;
    }
    static std::mutex probe_mtx;
    static float cached_gbps[GGML_CUDA_MAX_DEVICES] = { 0.0f };
    static bool  probed[GGML_CUDA_MAX_DEVICES]      = { false };

    std::lock_guard<std::mutex> lock(probe_mtx);
    if (probed[device]) {
        return cached_gbps[device];
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(device) != cudaSuccess) {
        cudaGetLastError();
        probed[device] = true;
        return 0.0f;
    }

    constexpr size_t probe_bytes = 2u * 1024u * 1024u; // 2 MiB
    constexpr int    n_iters     = 2;                  // 4 MiB timed (<6 ms even on PCIe x1)
    void * h_ptr = nullptr;
    void * d_ptr = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    float gbps = 0.0f;

    bool ok = (cudaHostAlloc(&h_ptr, probe_bytes, cudaHostAllocDefault) == cudaSuccess) &&
              (cudaMalloc(&d_ptr, probe_bytes) == cudaSuccess) &&
              (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) &&
              (cudaEventCreate(&ev0) == cudaSuccess) &&
              (cudaEventCreate(&ev1) == cudaSuccess);

    if (ok) {
        std::memset(h_ptr, 0x5A, probe_bytes);
        // Warmup transfer
        ok = (cudaMemcpyAsync(d_ptr, h_ptr, probe_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess) &&
             (cudaStreamSynchronize(stream) == cudaSuccess);
    }
    if (ok) {
        ok = (cudaEventRecord(ev0, stream) == cudaSuccess);
        for (int it = 0; ok && it < n_iters; ++it) {
            ok = (cudaMemcpyAsync(d_ptr, h_ptr, probe_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        }
        if (ok) {
            ok = (cudaEventRecord(ev1, stream) == cudaSuccess) &&
                 (cudaEventSynchronize(ev1) == cudaSuccess);
        }
        if (ok) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) {
                gbps = (float) ((double) probe_bytes * n_iters / ((double) ms * 1e6));
            }
        }
    }
    if (!ok) {
        cudaGetLastError();
    }

    if (ev1)    cudaEventDestroy(ev1);
    if (ev0)    cudaEventDestroy(ev0);
    if (stream) cudaStreamDestroy(stream);
    if (d_ptr)  cudaFree(d_ptr);
    if (h_ptr)  cudaFreeHost(h_ptr);
    if (prev_dev >= 0 && prev_dev != device) {
        cudaSetDevice(prev_dev);
    }

    cached_gbps[device] = gbps;
    probed[device]      = true;
    return gbps;
}

GGML_CALL void ggml_backend_cuda_set_flash_kv_plan(
        ggml_backend_t backend,
        const struct ggml_flash_kv_layer_step * steps,
        int n_steps) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (n_steps <= 0 || steps == nullptr) {
        ggml_cuda_flash_kv_state * fk = cuda_ctx->flash_kv_state;
        if (!fk) {
            return;
        }
        // Disarming after graph compute. Only synchronize if an abort/failure left
        // primed async DMA steps unconsumed on copy_stream.
        if (fk->primed && fk->next_step < fk->steps.size()) {
            ggml_cuda_set_device(cuda_ctx->device);
            cudaStream_t copy_stream = cuda_ctx->streams[cuda_ctx->device][GGML_CUDA_FLASH_KV_COPY_STREAM];
            if (copy_stream != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(copy_stream));
            }
            cudaStream_t d2h_stream = cuda_ctx->streams[cuda_ctx->device][GGML_CUDA_FLASH_KV_D2H_STREAM];
            if (d2h_stream != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
            }
            cudaStream_t compute_stream = cuda_ctx->streams[cuda_ctx->device][0];
            if (compute_stream != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            }
        }
        fk->steps.clear();
        fk->step_h2d_enqueued.clear();
        fk->next_step         = 0;
        fk->next_prime        = 0;
        fk->step_waited       = false;
        fk->step_d2h_waited   = false;
        fk->step_desc_updated = false;
        fk->primed            = false;
        fk->slot_busy[0]      = fk->slot_busy[1] = false;
        fk->d2h_slot_recorded[0] = fk->d2h_slot_recorded[1] = false;
        return;
    }

    ggml_cuda_flash_kv_state * fk = ggml_cuda_flash_kv_ensure_state(cuda_ctx);

    fk->steps.assign(steps, steps + n_steps);
    fk->step_h2d_enqueued.assign((size_t) n_steps, 0);
    fk->next_step         = 0;
    fk->next_prime        = 0;
    fk->step_waited       = false;
    fk->step_d2h_waited   = false;
    fk->step_desc_updated = false;
    fk->slot_busy[0]      = fk->slot_busy[1] = false;
    fk->d2h_slot_recorded[0] = fk->d2h_slot_recorded[1] = false;

    bool has_non_gpu_sparse = false;
    for (int i = 0; i < n_steps; ++i) {
        if (steps[i].gpu_sparse_cache == nullptr || steps[i].gpu_sparse_decode_active == 0u) {
            has_non_gpu_sparse = true;
            break;
        }
    }
    fk->primed = has_non_gpu_sparse;

    if (has_non_gpu_sparse) {
        cudaStream_t copy_stream = cuda_ctx->stream(cuda_ctx->device, GGML_CUDA_FLASH_KV_COPY_STREAM);
        // Non-blocking prime of initial slot 0 (and slot 1 if distinct and ready) so multi-GPU
        // pipelines and Phase 5A NVMe prefetch overlap H2D without ever stalling or deadlocking.
        ggml_cuda_flash_kv_try_prime(fk, copy_stream);
    }
}

GGML_CALL void ggml_backend_cuda_set_gpu_expert_plan(
        ggml_backend_t backend,
        const struct ggml_gpu_expert_step * steps,
        int n_steps) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (n_steps <= 0 || steps == nullptr) {
        if (ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state) {
            if (st->ge_prefill_seed_pending && st->ge_gather_done != nullptr) {
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), st->ge_gather_done, 0));
                st->ge_prefill_seed_pending = false;
                st->ge_prefill_seed_layer   = -1;
            }
            for (const auto & s : st->gpu_expert_steps) {
                if (s.cache != nullptr) {
                    ggml_cuda_gpu_expert_wait_prefetch_host(s.cache);
                    break;
                }
            }
            st->gpu_expert_steps.clear();
            st->gpu_expert_next_step = 0;
            st->ge_step_forked            = false;
            st->ge_step_two_pass          = false;
            st->ge_step_transient         = false;
            st->ge_step_matrix_pipe       = false;
            st->ge_step_done_inline       = false;
            st->ge_pf_forked              = false;
            st->ge_hybrid_pending_step    = nullptr;
            st->ge_two_pass_pending_step  = nullptr;
            st->ge_two_pass_first_idx     = -1;
            st->ge_transient_pending_step = nullptr;
            st->ge_transient_first_idx    = -1;
            st->ge_transient_n_waves      = 0;
            st->ge_micro_pending_step     = nullptr;
            st->ge_micro_first_idx        = -1;
            st->ge_micro_n_passes         = 0;
        }
        return;
    }
    if (cuda_ctx->flash_kv_state == nullptr) {
        cuda_ctx->flash_kv_state = new ggml_cuda_flash_kv_state();
    }
    ggml_cuda_flash_kv_state * st = cuda_ctx->flash_kv_state;
    st->gpu_expert_steps.assign(steps, steps + n_steps);
    st->gpu_expert_next_step      = 0;
    st->ge_step_forked            = false;
    st->ge_step_two_pass          = false;
    st->ge_step_transient         = false;
    st->ge_step_matrix_pipe       = false;
    st->ge_step_done_inline       = false;
    st->ge_pf_forked              = false;
    st->ge_hybrid_pending_step    = nullptr;
    st->ge_two_pass_pending_step  = nullptr;
    st->ge_two_pass_first_idx     = -1;
    st->ge_transient_pending_step = nullptr;
    st->ge_transient_first_idx    = -1;
    st->ge_transient_n_waves      = 0;
    st->ge_micro_pending_step     = nullptr;
    st->ge_micro_first_idx        = -1;
    st->ge_micro_n_passes         = 0;
}

GGML_CALL size_t ggml_backend_cuda_trim_pool(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return 0;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
#ifdef USE_CUDA_GRAPH
    for (const auto & entry : cuda_ctx->cuda_graphs) {
        ggml_cuda_graph_forget_bindings(entry.second.get());
    }
    cuda_ctx->cuda_graphs.clear();
    cuda_ctx->cur_graph = nullptr;
#endif
    size_t freed = 0;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (cuda_ctx->pools[d] != nullptr) {
            freed += cuda_ctx->pools[d]->trim();
        }
    }
    return freed;
}

GGML_CALL bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11100 || defined(GGML_USE_MUSA)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        cudaGetLastError();

        GGML_CUDA_LOG_WARN("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    return false;
#endif
}

GGML_CALL void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        cudaGetLastError();
    }
}

// backend registry
GGML_CALL static ggml_backend_t ggml_backend_reg_cuda_init(const char * params, void * user_data) {
    ggml_backend_t cuda_backend = ggml_backend_cuda_init((int) (intptr_t) user_data, nullptr, nullptr);
    return cuda_backend;

    GGML_UNUSED(params);
}

extern "C" GGML_CALL int ggml_backend_cuda_reg_devices();

GGML_CALL int ggml_backend_cuda_reg_devices() {
    int device_count = ggml_backend_cuda_get_device_count();
    //int device_count = 1; // DEBUG: some tools require delaying CUDA initialization
    for (int i = 0; i < device_count; i++) {
        char name[128];
        snprintf(name, sizeof(name), "%s%d", GGML_CUDA_NAME, i);
        ggml_backend_register(name, ggml_backend_reg_cuda_init, ggml_backend_cuda_buffer_type(i), (void *) (intptr_t) i);
    }
    return device_count;
}
