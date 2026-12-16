//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "reduce.cuh"
#include "ggml-common.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#ifdef GGML_USE_NCCL
// Private CUDA implementation helpers; no public backend API/layout change.
std::mutex & ggml_cuda_nccl_mutex();
bool ggml_cuda_nccl_initialize();
#endif

template <typename T, int block_size>
static __global__ void k_add(int nelem, const T * __restrict__ src, T * __restrict__ dst) {
    int i = blockIdx.x*block_size + threadIdx.x;
    if (i >= nelem) return;
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
#if __CUDA_ARCH__ >= CC_AMPERE
        dst[i] += src[i];
#else
        dst[i] = __float2bfloat16((float)src[i] + (float)dst[i]);
#endif
    } else {
        dst[i] += src[i];
    }
}

template <int block_size>
static __global__ void k_add(int nelem, const block_q8_0 * __restrict__ src, block_q8_0 * __restrict__ dst) {
    int i = blockIdx.x*block_size + threadIdx.x;
    if (i >= nelem) return;
    int ib = i / QK8_0;
    int iq = i % QK8_0;
    float x = (float)src[ib].d * src[ib].qs[iq] + (float)dst[ib].d * dst[ib].qs[iq];
    float ax = fabsf(x);
    float max = warp_reduce_max(ax);
    float d = max / 127;
    float id = d > 0 ? 1/d : 0;
    dst[ib].qs[iq] = roundf(x * id);
    if (threadIdx.x % WARP_SIZE == 0) {
        dst[ib].d = (half)d;
    }
}

template <typename T, int block_size>
static __global__ void k_add_sym(int nelem, T * src, T * dst) {
    int i = blockIdx.x*block_size + threadIdx.x;
    if (i >= nelem) return;
    dst[i] += src[i];
    src[i] = dst[i];
}

struct copy_task {
    void * ptrs[GGML_CUDA_MAX_DEVICES];
    int nptr;
    int nelem;
};

// Mapped Pinned-Host Low-Latency Consumer PCIe AllReduce (for !p2p_enabled multi-GPU rigs):
// Each GPU writes its small decode tensor (<= 64 KiB) to a 4-slot mapped pinned-host ring,
// publishes a monotonic arrival sequence number, spins until peers arrive, and reduces all
// peers directly in parallel in 1 PCIe roundtrip instead of 2 serial cudaMemcpyPeerAsync trips!
static constexpr int    ESE_HOST_AR_SLOTS      = 4;
static constexpr int    ESE_HOST_AR_MAX_DEVS   = 8;
static constexpr size_t ESE_HOST_AR_MAX_BYTES  = 65536; // 64 KiB per device per slot

struct ese_host_allreduce_ring {
    uint8_t *  host_data  = nullptr;
    uint32_t * host_flags = nullptr;
    uint32_t   seq        = 0;
    bool       ready      = false;
    std::mutex mtx;

    bool ensure_init() {
        if (ready) return true;
        std::lock_guard<std::mutex> lock(mtx);
        if (ready) return true;
        const size_t data_bytes = (size_t) ESE_HOST_AR_SLOTS * ESE_HOST_AR_MAX_DEVS * ESE_HOST_AR_MAX_BYTES;
        const size_t flag_bytes = (size_t) ESE_HOST_AR_MAX_DEVS * sizeof(uint32_t);
        cudaError_t e1 = cudaHostAlloc((void **) &host_data,  data_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e1 != cudaSuccess) {
            host_data = nullptr;
            return false;
        }
        cudaError_t e2 = cudaHostAlloc((void **) &host_flags, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e2 != cudaSuccess) {
            cudaFreeHost(host_data);
            host_data = nullptr;
            host_flags = nullptr;
            return false;
        }
        std::memset(host_flags, 0, flag_bytes);
        ready = true;
        return true;
    }
};

static ese_host_allreduce_ring & ese_get_host_allreduce_ring() {
    static ese_host_allreduce_ring ring;
    return ring;
}

template <typename T>
static __global__ void k_host_allreduce_mapped(
        T * __restrict__ local_buf,
        uint8_t * __restrict__ ring_slot_base,
        volatile uint32_t * __restrict__ arrival_flags,
        int rank,
        int nhave,
        int nelem,
        uint32_t seq) {
    T * my_slot = reinterpret_cast<T *>(ring_slot_base + (size_t) rank * ESE_HOST_AR_MAX_BYTES);
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        my_slot[i] = local_buf[i];
    }
    __syncthreads();
    __threadfence_system();

    if (threadIdx.x == 0) {
        arrival_flags[rank] = seq;
        __threadfence_system();
        for (int p = 0; p < nhave; ++p) {
            if (p == rank) continue;
            while (arrival_flags[p] < seq) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < nhave; ++p) {
            const T * peer_slot = reinterpret_cast<const T *>(ring_slot_base + (size_t) p * ESE_HOST_AR_MAX_BYTES);
            acc += (float) peer_slot[i];
        }
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            local_buf[i] = __float2bfloat16(acc);
        } else if constexpr (std::is_same_v<T, half>) {
            local_buf[i] = __float2half(acc);
        } else {
            local_buf[i] = acc;
        }
    }
}

template <typename T, int block_size>
static __global__ void k_reduce_add(copy_task task) {
    int i = blockIdx.x*block_size + threadIdx.x;
    if (i >= task.nelem) return;
    auto dst = (T *)task.ptrs[0];
    for (int j = 1; j < task.nptr; ++j) {
        auto src = (T *)task.ptrs[j];
        dst[i] += src[i];
    }
    for (int j = 1; j < task.nptr; ++j) {
        auto src = (T *)task.ptrs[j];
        src[i] = dst[i];
    }
}

template <typename T, int block_size, int nptr>
static __global__ void k_reduce_add_T(copy_task task) {
    int i = blockIdx.x*block_size + threadIdx.x;
    if (i >= task.nelem) return;
    auto dst = (T *)task.ptrs[0];
    #pragma unroll
    for (int j = 1; j < nptr; ++j) {
        auto src = (T *)task.ptrs[j];
        dst[i] += src[i];
    }
    #pragma unroll
    for (int j = 1; j < nptr; ++j) {
        auto src = (T *)task.ptrs[j];
        src[i] = dst[i];
    }
}

static void copy_missing_tensors(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int nhave, int ncopy, const int * idx, const int * copy_idx) {

    if (ncopy < 1) return;

    auto & info = ggml_cuda_info();
    auto it = info.all_ctx.find(ctx.model);
    if (it == info.all_ctx.end()) {
        GGML_ABORT("Fatal error");
    }
    auto & all_ctx = it->second;
    auto size = ggml_nbytes(dst);
    int isrc = 0;
    for (int ii = 0; ii < ncopy; ++ii) {
        int i = copy_idx[ii];
        int j = idx[isrc];
        isrc = (isrc + 1)%nhave;
        //printf("%s: copying from device %d to device %d: %p -> %p\n", __func__, j, i, dst->src[j]->data, dst->src[i]->data);
        ggml_cuda_set_device(j);
        CUDA_CHECK(cudaMemcpyPeerAsync(dst->src[i]->data, all_ctx[i]->device, dst->src[j]->data, all_ctx[j]->device,
                            size, all_ctx[j]->stream()));
        CUDA_CHECK(cudaEventRecord(all_ctx[j]->copy_event, all_ctx[j]->stream()));
    }
    isrc = 0;
    for (int ii = 0; ii < ncopy; ++ii) {
        int i = copy_idx[ii];
        int j = idx[isrc];
        isrc = (isrc + 1)%nhave;
        ggml_cuda_set_device(i);
        CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event, 0));
    }
    ggml_cuda_set_device(ctx.device);
}

void ggml_cuda_op_reduce([[maybe_unused]] ggml_backend_cuda_context & ctx, ggml_tensor * dst) {

    auto op = (ggml_op)dst->op_params[0];
    GGML_ASSERT(op == GGML_OP_ADD);
    int nreduce = dst->op_params[1];
    int nhave   = dst->op_params[2];
    GGML_ASSERT(dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32 ||
                dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(nhave >= 2 && nhave <= nreduce);
    if (dst->op_params[3] == 1) {
        // The dst tensor is just a container for the sources and the reduce op is turned off
        return;
    }
    if (dst->op_params[3] == 2) {
        const int destination = dst->op_params[4];
        GGML_ASSERT(destination >= 0 && destination < nreduce && dst->src[destination]);
        GGML_ASSERT(dst->data == dst->src[destination]->data);
        if (getenv("GGML_ESE_REDUCE_DEBUG")) {
            fprintf(stderr, "ggml CUDA ESE reduce: device=%d destination=%d dst=%p sources=",
                    ctx.device, destination, dst->data);
            for (int i = 0; i < nreduce; ++i) {
                cudaPointerAttributes attributes = {};
                int pointer_device = -1;
                if (dst->src[i] && cudaPointerGetAttributes(&attributes, dst->src[i]->data) == cudaSuccess) {
                    pointer_device = attributes.device;
                } else {
                    (void) cudaGetLastError();
                }
                fprintf(stderr, "%s%p@%d", i ? "," : "", dst->src[i] ? dst->src[i]->data : nullptr, pointer_device);
            }
            fprintf(stderr, "\n");
        }
        const int64_t nelem = ggml_nelements(dst);
        const int num_blocks = int((nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE);
        for (int i = 0; i < nreduce; ++i) {
            if (i == destination || !dst->src[i]) continue;
            GGML_ASSERT(dst->src[i]->type == dst->type && ggml_are_same_shape(dst, dst->src[i]));
            const void * source = dst->src[i]->data;
            if (dst->type == GGML_TYPE_F16) {
                k_add<half, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(
                        nelem, (const half *)source, (half *)dst->data);
            } else if (dst->type == GGML_TYPE_BF16) {
                k_add<nv_bfloat16, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(
                        nelem, (const nv_bfloat16 *)source, (nv_bfloat16 *)dst->data);
            } else if (dst->type == GGML_TYPE_Q8_0) {
                k_add<CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(
                        nelem, (const block_q8_0 *)source, (block_q8_0 *)dst->data);
            } else {
                k_add<float, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(
                        nelem, (const float *)source, (float *)dst->data);
            }
        }
        return;
    }

    auto & info = ggml_cuda_info();
    auto it = info.all_ctx.find(ctx.model);
    if (it == info.all_ctx.end()) {
        GGML_ABORT("Fatal error");
    }
    auto & all_ctx = it->second;
#ifdef GGML_USE_NCCL
    // Somehow I'm not able to figure out how to use NCCL correctly.
    // It does not work at all if not all GPUs participate in the reduce op, and we
    // get suboptimal prompt processing performance when we have more than 2 GPUs.
    // Hence, if enabled, we use NCCL only for the cases where it works and performs well.
#if __CUDA_ARCH__ >= CC_AMPERE
    constexpr bool bf16_supported = true;
#else
    constexpr bool bf16_supported = false;
#endif
    if (dst->type != GGML_TYPE_Q8_0 && nhave == nreduce && info.device_count == nreduce &&
            (nhave == 2 || dst->ne[1] < 32) &&
            (dst->type != GGML_TYPE_BF16 || bf16_supported)) {
        std::unique_lock<std::mutex> lock(ggml_cuda_nccl_mutex());
        if (ggml_cuda_nccl_initialize()) {
            const auto data_type = dst->type == GGML_TYPE_F32 ? ncclFloat :
                    dst->type == GGML_TYPE_BF16 ? ncclBfloat16 : ncclHalf;
            auto status = ncclGroupStart();
            if (status != ncclSuccess) {
                GGML_ABORT("ncclGroupStart failed: %s", ncclGetErrorString(status));
            }
            for (int i = 0; i < nreduce; ++i) {
                ggml_cuda_set_device(i);
                status = ncclAllReduce(dst->src[i] ? dst->src[i]->data : nullptr,
                        dst->src[i] ? dst->src[i]->data : nullptr,
                        ggml_nelements(dst), data_type, ncclSum, info.nccl_coms[i], all_ctx[i]->stream());
                if (status != ncclSuccess) {
                    GGML_ABORT("ncclAllReduce failed: %s", ncclGetErrorString(status));
                }
            }
            status = ncclGroupEnd();
            if (status != ncclSuccess) {
                GGML_ABORT("ncclGroupEnd failed: %s", ncclGetErrorString(status));
            }
            ggml_cuda_set_device(ctx.device);
            return;
        }
    }
#endif
    GGML_ASSERT(dst->data == dst->src[ctx.device]->data);
    auto nbytes = ggml_nbytes(dst);
    int idx[GGML_CUDA_MAX_DEVICES];
    int copy_idx[GGML_CUDA_MAX_DEVICES];
    int ncopy = 0;
    {
        int ii = 0;
        bool have_this_device = false;
        for (int i = 0; i < nreduce; ++i) {
            if (dst->op_params[4] & (1u << i)) {
                copy_idx[ncopy++] = i;
            }
            else {
                if (dst->src[i]) {
                    idx[ii++] = i;
                    if (i == ctx.device) have_this_device = true;
                }
            }
        }
        GGML_ASSERT(ii == nhave);
        GGML_ASSERT(have_this_device);
    }
    //
    // For prompt processing) the objective is to minimize the amount of data being exchanged between
    // the GPUs, even if this means we need to launch a larger number of kernels (we are bandwidth
    // bound rather than latency bound).
    // The following implements a ring communication+reduction that achieves this goal.
    // I would have thought that this is automatically done by NCCL, but it doesn't look that
    // way (or I simply don't understand how to use NCCL) as the ring implementation below achieves quite a bit
    // better performance compared to what I get with NCCL.
    //
    // We do the data reduction in stages. Let's N be the number of GPUs.
    // In each stage, each GPU sends 1/N'th of the data to a peer GPU in a ring fashion
    // (i.e. 0->1, 1->2, 2->3, ..., N-1 ->0). Each GPU then performs the addition with the
    // portion just received. After N-1 stages, each GPU ends up having the full sum for 1/N'th
    // of the data. We then do a second round of N-1 stages where each GPU sends a fully reduced
    // portion to its peer. The following shows how all this works for 2, 3, and 4 GPUs:
    // Worth noting that because in each round each GPU sends and receives data, we use the
    // bidirectional p2p bandwidth, which tends to be 2X the unidirectional bandwidth.
    //
    // Examples
    //
    // ======================== 2 devices:
    // stage 0:
    //   i = 0, peer = 1, ichunk = 0 -> copy part 0 from device 1, add -> device 0 has part 0 complete
    //   i = 1, peer = 0, ichunk = 1 -> copy part 1 from device 0, add -> device 1 has part 1 complete
    // second loop
    // stage 0
    //   i = 0, peer = 1, ichunk = 1 -> copy part 1 from device 1 -> device 0 has parts 0, 1 complete
    //   i = 1, peer = 0, ichunk = 0 -> copy part 0 from device 0 -> device 1 has parts 0, 1 complete
    //
    // ======================== 3 devices
    // stage 0
    //   i = 0, peer = 1, ichunk = 0 -> copy part 0 from device 1, add -> part 0 = 0+1
    //   i = 1, peer = 2, ichunk = 1 -> copy part 1 from device 2, add -> part 1 = 1+2
    //   i = 2, peer = 0, ichunk = 2 -> copy part 2 from device 0, add -> part 2 = 0+2
    // stage 1
    //   i = 0, peer = 1, ichunk = 1 -> copy part 1 from device 1, add -> part 1 = 0+1+2
    //   i = 1, peer = 2, ichunk = 2 -> copy part 2 from device 2, add -> part 2 = 0+1+2
    //   i = 2, peer = 0, ichunk = 0 -> copy part 0 from device 0, add -> part 0 = 0+1+2
    // second loop
    // stage 0
    //   i = 0, peer = 1, ichunk = 2 -> copy part 2 from device 1, device 0 now has parts 1, 2 complete
    //   i = 1, peer = 2, ichunk = 0 -> copy part 0 from device 2, device 1 now has parts 0, 2 complete
    //   i = 2, peer = 0, ichunk = 1 -> copy part 1 from device 0, device 2 now has parts 0, 1 complete
    // stage 1
    //   i = 0, peer = 1, ichunk = 0 -> copy part 0 from device 1, device 0 now has parts 0, 1, 2, complete
    //   i = 1, peer = 2, ichunk = 1 -> copy part 1 from device 2, device 1 now has parts 0, 1, 2, complete
    //   i = 2, peer = 0, ichunk = 2 -> copy part 2 from device 0, device 2 now has parts 0, 1, 2, complete
    //
    // ======================== 4 devices
    // stage 0
    //   i = 0, peer = 1, ichunk = 0 -> copy part 0 from device 1, add -> part 0 = 0+1
    //   i = 1, peer = 2, ichunk = 1 -> copy part 1 from device 2, add -> part 1 = 1+2
    //   i = 2, peer = 3, ichunk = 2 -> copy part 2 from device 3, add -> part 2 = 2+3
    //   i = 3, peer = 0, ichunk = 3 -> copy part 3 from device 0, add -> part 3 = 0+3
    // stage 1
    //   i = 0, peer = 1, ichunk = 1 -> copy part 1 from device 1, add -> part 1 = 0+1+2
    //   i = 1, peer = 2, ichunk = 2 -> copy part 2 from device 2, add -> part 2 = 1+2+3
    //   i = 2, peer = 3, ichunk = 3 -> copy part 3 from device 3, add -> part 3 = 0+2+3
    //   i = 3, peer = 0, ichunk = 0 -> copy part 0 from device 0, add -> part 0 = 0+1+3
    // stage 2
    //   i = 0, peer = 1, ichunk = 2 -> copy part 2 from device 1, add -> part 2 = 0+1+2+3
    //   i = 1, peer = 2, ichunk = 3 -> copy part 3 from device 2, add -> part 3 = 0+1+2+3
    //   i = 2, peer = 3, ichunk = 0 -> copy part 0 from device 3, add -> part 0 = 0+1+2+3
    //   i = 3, peer = 0, ichunk = 1 -> copy part 1 from device 0, add -> part 1 = 0+1+2+3
    // second loop
    // stage 0
    //   i = 0, peer = 1, ichunk = 3 -> copy part 3 from device 1, device 0 now has parts 2, 3
    //   i = 1, peer = 2, ichunk = 0 -> copy part 0 from device 2, device 1 now has parts 3, 0
    //   i = 2, peer = 3, ichunk = 1 -> copy part 1 from device 3, device 2 now has parts 0, 1
    //   i = 3, peer = 0, ichunk = 2 -> copy part 2 from device 0, device 3 now has parts 1, 2
    // stage 1
    //   i = 0, peer = 1, ichunk = 0 -> copy part 0 from device 1, device 0 now has parts 0, 2, 3
    //   i = 1, peer = 2, ichunk = 1 -> copy part 1 from device 2, device 1 now has parts 3, 0, 1
    //   i = 2, peer = 3, ichunk = 2 -> copy part 2 from device 3, device 2 now has parts 0, 1, 2
    //   i = 3, peer = 0, ichunk = 3 -> copy part 3 from device 0, device 3 now has parts 1, 2, 3
    // stage 2
    //   i = 0, peer = 1, ichunk = 1 -> copy part 1 from device 1, device 0 now has parts 0, 1, 2, 3
    //   etc.
    //
    if (dst->ne[1] >= 32) {
        auto nelem = ggml_nelements(dst);
        auto tt = ggml_internal_get_type_traits(dst->type);
        GGML_ASSERT(nelem % tt.blck_size == 0);
        auto nblocks = nelem / tt.blck_size;
        auto nblocks_per_device = (nblocks + nhave - 1)/nhave;
        auto nelem_per_device = nblocks_per_device * tt.blck_size;
        auto size_per_device  = nblocks_per_device * tt.type_size;
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            auto this_ctx = all_ctx[i];
            if (!this_ctx->copy_event || !this_ctx->compute_event || size_per_device > this_ctx->copy_size) {
                ggml_cuda_set_device(this_ctx->device);
                if (!this_ctx->copy_event) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&this_ctx->copy_event, cudaEventDisableTiming));
                }
                if (!this_ctx->compute_event) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&this_ctx->compute_event, cudaEventDisableTiming));
                }
                if (size_per_device > this_ctx->copy_size) {
                    if (this_ctx->copy_buffer) {
                        CUDA_CHECK(cudaFree(this_ctx->copy_buffer));
                    }
                    CUDA_CHECK(ggml_cuda_device_malloc(&this_ctx->copy_buffer, size_per_device, this_ctx->device));
                    this_ctx->copy_size = size_per_device;
                }
            }
        }
        for (int stage = 0; stage < nhave-1; ++stage) {
            int ichunk = stage;
            for (int ii = 0; ii < nhave; ++ii) {
                int i = idx[ii];
                int peer = idx[(ii+1)%nhave];
                auto this_nelem = std::min(nelem_per_device, nelem - ichunk*nelem_per_device);
                auto this_size  = (this_nelem / tt.blck_size) * tt.type_size;
                ggml_cuda_set_device(all_ctx[peer]->device);
                if (stage > 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(all_ctx[peer]->stream(), all_ctx[i]->compute_event, 0));
                }
                CUDA_CHECK(cudaMemcpyPeerAsync(all_ctx[i]->copy_buffer, all_ctx[i]->device,
                            (const char *)dst->src[peer]->data + ichunk*size_per_device, all_ctx[peer]->device,
                            this_size, all_ctx[peer]->stream()));
                CUDA_CHECK(cudaEventRecord(all_ctx[peer]->copy_event, all_ctx[peer]->stream()));
                ichunk = (ichunk + 1)%nhave;
            }
            ichunk = stage;
            for (int ii = 0; ii < nhave; ++ii) {
                int i = idx[ii];
                int peer = idx[(ii+1)%nhave];
                auto this_nelem = std::min(nelem_per_device, nelem - ichunk*nelem_per_device);
                ggml_cuda_set_device(all_ctx[i]->device);
                CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[peer]->copy_event, 0));
                int num_blocks = (this_nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE;
                if (dst->type == GGML_TYPE_F16) {
                    k_add<half, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(this_nelem,
                            (const half *)all_ctx[i]->copy_buffer, (half *)dst->src[i]->data + ichunk*nelem_per_device);
                } else if (dst->type == GGML_TYPE_Q8_0) {
                    k_add<CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(this_nelem,
                            (const block_q8_0 *)all_ctx[i]->copy_buffer, (block_q8_0 *)dst->src[i]->data + ichunk*nelem_per_device/tt.blck_size);
                } else if (dst->type == GGML_TYPE_BF16) {
                    k_add<nv_bfloat16, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(
                            this_nelem, (const nv_bfloat16 *)all_ctx[i]->copy_buffer,
                            (nv_bfloat16 *)dst->src[i]->data + ichunk*nelem_per_device);
                } else {
                    k_add<float, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(this_nelem,
                            (const float *)all_ctx[i]->copy_buffer, (float *)dst->src[i]->data + ichunk*nelem_per_device);
                }
                CUDA_CHECK(cudaEventRecord(all_ctx[i]->compute_event, all_ctx[i]->stream()));
                ichunk = (ichunk + 1)%nhave;
            }
        }
        for (int stage = 0; stage < nhave-1; ++stage) {
            int ichunk = (nhave - 1 + stage)%nhave;
            for (int ii = 0; ii < nhave; ++ii) {
                int i = idx[ii];
                int peer = idx[(ii+1)%nhave];
                auto this_nelem = std::min(nelem_per_device, nelem - ichunk*nelem_per_device);
                auto this_size  = (this_nelem / tt.blck_size) * tt.type_size;
                ggml_cuda_set_device(all_ctx[peer]->device);
                if (stage == 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(all_ctx[peer]->stream(), all_ctx[i]->compute_event, 0));
                }
                CUDA_CHECK(cudaMemcpyPeerAsync((char *)dst->src[i]->data + ichunk*size_per_device, all_ctx[i]->device,
                            (const char *)dst->src[peer]->data + ichunk*size_per_device, all_ctx[peer]->device,
                            this_size, all_ctx[peer]->stream()));
                CUDA_CHECK(cudaEventRecord(all_ctx[peer]->copy_event, all_ctx[peer]->stream()));
                ichunk = (ichunk + 1)%nhave;
            }
            for (int ii = 0; ii < nhave; ++ii) {
                int i = idx[ii];
                int peer = idx[(ii+1)%nhave];
                ggml_cuda_set_device(all_ctx[i]->device);
                CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[peer]->copy_event, 0));
            }
        }
        ggml_cuda_set_device(ctx.device);
        if (ncopy > 0) {
            copy_missing_tensors(ctx, dst, nhave, ncopy, idx, copy_idx);
        }
        return;
    }
    if (false && nhave == 4 && dst->ne[1] <= 8 && ctx.p2p_enabled) {
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            GGML_ASSERT(dst->src[i]->type == dst->type);
            GGML_ASSERT(ggml_are_same_shape(dst, dst->src[i]));
            ggml_cuda_set_device(i);
            if (!all_ctx[i]->copy_event) {
                CUDA_CHECK(cudaEventCreateWithFlags(&all_ctx[i]->copy_event, cudaEventDisableTiming));
            }
        }
        auto nelem = ggml_nelements(dst);
        for (int ii = 0; ii < nhave/2; ++ii) {
            int i = idx[2*ii+0];
            int nblocks = (nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE;
            copy_task task;
            task.nptr = nhave/2;
            task.nelem = nelem;
            task.ptrs[0] = (char *)dst->src[i]->data;
            int j = idx[2*ii+1];
            ggml_cuda_set_device(j);
            CUDA_CHECK(cudaEventRecord(all_ctx[j]->copy_event, all_ctx[j]->stream()));
            task.ptrs[1] = (char *)dst->src[j]->data;
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event));
            if (dst->type == GGML_TYPE_F16) {
                k_reduce_add_T<half, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
            } else {
                k_reduce_add_T<float, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
            }
        }
        for (int ii = 0; ii < nhave/2; ++ii) {
            int i = idx[2*ii+0];
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
        }
        for (int ii = 0; ii < nhave/2; ++ii) {
            int i = idx[2*ii+1];
            int nblocks = (nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE;
            copy_task task;
            task.nptr = nhave/2;
            task.nelem = nelem;
            task.ptrs[0] = (char *)dst->src[i]->data;
            int j = idx[(2*ii+2)%nhave];
            task.ptrs[1] = (char *)dst->src[j]->data;
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event));
            if (dst->type == GGML_TYPE_F16) {
                k_reduce_add_T<half, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
            } else {
                k_reduce_add_T<float, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblocks, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
            }
        }
        for (int ii = 0; ii < nhave/2; ++ii) {
            int i = idx[2*ii+1];
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
        }
        for (int ii = 0; ii < nhave/2; ++ii) {
            int i = idx[(2*ii+2)%nhave];
            ggml_cuda_set_device(i);
            int j = idx[2*ii+1];
            CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event));
        }
        ggml_cuda_set_device(ctx.device);
        if (ncopy > 0) {
            copy_missing_tensors(ctx, dst, nhave, ncopy, idx, copy_idx);
        }
        return;
    }
    if (dst->ne[1] < 32 && ctx.p2p_enabled) {
        GGML_ASSERT(dst->type != GGML_TYPE_Q8_0);
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            GGML_ASSERT(dst->src[i]->type == dst->type);
            GGML_ASSERT(ggml_are_same_shape(dst, dst->src[i]));
            ggml_cuda_set_device(i);
            if (!all_ctx[i]->copy_event) {
                CUDA_CHECK(cudaEventCreateWithFlags(&all_ctx[i]->copy_event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
        }
        //printf("Recorded events\n");
        auto nelem = ggml_nelements(dst);
        auto nelem8 = (nelem + 7)/8;
        auto nelem_per_device = 8*((nelem8 + nhave - 1)/nhave);
        //auto nelem_per_device = (nelem + nhave - 1)/nhave;
        auto elem_size = ggml_element_size(dst);
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            ggml_cuda_set_device(i);
            int this_nelem = std::min(nelem_per_device, nelem - ii*nelem_per_device);
            copy_task task;
            task.nptr = nhave;
            task.nelem = this_nelem;
            task.ptrs[0] = (char *)dst->src[i]->data + ii*nelem_per_device*elem_size;
            int k = 1;
            for (int jj = 0; jj < nhave; ++jj) {
                if (jj == ii) continue;
                int j = idx[jj];
                CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event));
                task.ptrs[k++] = (char *)dst->src[j]->data + ii*nelem_per_device*elem_size;
            }
            int nblock = (this_nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE;
            if (dst->type == GGML_TYPE_F16) {
                switch (nhave) {
                    case 2:
                        k_reduce_add_T<half, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    case 3:
                        k_reduce_add_T<half, CUDA_REDUCE_BLOCK_SIZE, 3><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    case 4:
                        k_reduce_add_T<half, CUDA_REDUCE_BLOCK_SIZE, 4><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    default:
                        k_reduce_add<half, CUDA_REDUCE_BLOCK_SIZE><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                }
            } else {
                switch (nhave) {
                    case 2:
                        k_reduce_add_T<float, CUDA_REDUCE_BLOCK_SIZE, 2><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    case 3:
                        k_reduce_add_T<float, CUDA_REDUCE_BLOCK_SIZE, 3><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    case 4:
                        k_reduce_add_T<float, CUDA_REDUCE_BLOCK_SIZE, 4><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                        break;
                    default:
                        k_reduce_add<float, CUDA_REDUCE_BLOCK_SIZE><<<nblock, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[i]->stream()>>>(task);
                }
            }
        }
        //printf("Submitted kernels\n");
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
        }
        //printf("Recorded events again\n");
        for (int ii = 0; ii < nhave; ++ii) {
            int i = idx[ii];
            ggml_cuda_set_device(i);
            for (int jj = 0; jj < nhave; ++jj) {
                if (jj == ii) continue;
                int j = idx[jj];
                CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), all_ctx[j]->copy_event));
            }
        }
        ggml_cuda_set_device(ctx.device);
        if (ncopy > 0) {
            copy_missing_tensors(ctx, dst, nhave, ncopy, idx, copy_idx);
        }
        return;
    }
    // Non-P2P consumer multi-GPU fast path: single-roundtrip mapped pinned-host AllReduce
    // for small decode tensors (<= 64 KiB, F32/F16/BF16, 2..8 GPUs). Avoids 2 serial
    // driver-staged cudaMemcpyPeerAsync roundtrips and cross-device event chains.
    static const bool disable_host_ar = []() {
        const char * ev = std::getenv("ESE_CUDA_DISABLE_HOST_ALLREDUCE");
        return ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0;
    }();
    if (!disable_host_ar && nhave >= 2 && nhave <= ESE_HOST_AR_MAX_DEVS &&
        nbytes > 0 && nbytes <= ESE_HOST_AR_MAX_BYTES &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16)) {
        bool capturing = false;
        for (int ii = 0; ii < nhave; ++ii) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(all_ctx[idx[ii]]->stream(), &st) == cudaSuccess &&
                st != cudaStreamCaptureStatusNone) {
                capturing = true;
                break;
            }
        }
        auto & ring = ese_get_host_allreduce_ring();
        if (!capturing && ring.ensure_init()) {
            uint32_t seq = 0;
            {
                std::lock_guard<std::mutex> lock(ring.mtx);
                seq = ++ring.seq;
                if (seq == 0) {
                    std::memset(ring.host_flags, 0, ESE_HOST_AR_MAX_DEVS * sizeof(uint32_t));
                    seq = ++ring.seq;
                }
            }
            const size_t slot_off = (size_t) (seq & (ESE_HOST_AR_SLOTS - 1)) * ESE_HOST_AR_MAX_DEVS * ESE_HOST_AR_MAX_BYTES;
            const int nelem_i = (int) ggml_nelements(dst);
            for (int ii = 0; ii < nhave; ++ii) {
                const int dev = idx[ii];
                GGML_ASSERT(dst->src[dev]->type == dst->type);
                GGML_ASSERT(ggml_are_same_shape(dst, dst->src[dev]));
                ggml_cuda_set_device(dev);
                uint8_t * dev_ring_base = nullptr;
                uint32_t * dev_flags = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer((void **) &dev_ring_base, ring.host_data + slot_off, 0));
                CUDA_CHECK(cudaHostGetDevicePointer((void **) &dev_flags, ring.host_flags, 0));
                if (dst->type == GGML_TYPE_F16) {
                    k_host_allreduce_mapped<half><<<1, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[dev]->stream()>>>(
                            (half *) dst->src[dev]->data, dev_ring_base, dev_flags, ii, nhave, nelem_i, seq);
                } else if (dst->type == GGML_TYPE_BF16) {
                    k_host_allreduce_mapped<nv_bfloat16><<<1, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[dev]->stream()>>>(
                            (nv_bfloat16 *) dst->src[dev]->data, dev_ring_base, dev_flags, ii, nhave, nelem_i, seq);
                } else {
                    k_host_allreduce_mapped<float><<<1, CUDA_REDUCE_BLOCK_SIZE, 0, all_ctx[dev]->stream()>>>(
                            (float *) dst->src[dev]->data, dev_ring_base, dev_flags, ii, nhave, nelem_i, seq);
                }
            }
            ggml_cuda_set_device(ctx.device);
            if (ncopy > 0) {
                copy_missing_tensors(ctx, dst, nhave, ncopy, idx, copy_idx);
            }
            return;
        }
    }

    auto required_size = nbytes*(nhave-1);
    if (required_size > ctx.copy_size) {
        if (ctx.copy_buffer) {
            CUDA_CHECK(cudaFree(ctx.copy_buffer));
        }
        CUDA_CHECK(ggml_cuda_device_malloc(&ctx.copy_buffer, required_size, ctx.device));
        ctx.copy_size = required_size;
    }
    auto ptr = (char *)ctx.copy_buffer;
    for (int ii = 0; ii < nhave; ++ii) {
        int i = idx[ii];
        GGML_ASSERT(dst->src[i]->type == dst->type);
        GGML_ASSERT(ggml_are_same_shape(dst, dst->src[i]));
        if (i == ctx.device) continue;
        ggml_cuda_set_device(i);
        CUDA_CHECK(cudaMemcpyPeerAsync(ptr, ctx.device, dst->src[i]->data, i, nbytes, all_ctx[i]->stream()));
        if (!all_ctx[i]->copy_event) {
            CUDA_CHECK(cudaEventCreateWithFlags(&all_ctx[i]->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
        ptr += nbytes;
    }
    auto nelem = ggml_nelements(dst);
    int num_blocks = (nelem + CUDA_REDUCE_BLOCK_SIZE - 1)/CUDA_REDUCE_BLOCK_SIZE;
    ggml_cuda_set_device(ctx.device);
    ptr = (char *)ctx.copy_buffer;
    for (int ii = 0; ii < nhave; ++ii) {
        int i = idx[ii];
        if (i == ctx.device) continue;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), all_ctx[i]->copy_event, 0));
        if (dst->type == GGML_TYPE_F16) {
            k_add<half, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(nelem, (const half *)ptr, (half *)dst->data);
        } else if (dst->type == GGML_TYPE_BF16) {
            k_add<nv_bfloat16, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(nelem,
                    (const nv_bfloat16*)ptr, (nv_bfloat16 *)dst->data);
        } else if (dst->type == GGML_TYPE_Q8_0) {
            k_add<CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(nelem, (const block_q8_0 *)ptr,
                    (block_q8_0 *)dst->data);
        } else {
            k_add<float, CUDA_REDUCE_BLOCK_SIZE><<<num_blocks, CUDA_REDUCE_BLOCK_SIZE, 0, ctx.stream()>>>(nelem, (const float *)ptr, (float *)dst->data);
        }
        ptr += nbytes;
    }
    if (!ctx.copy_event) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.copy_event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ctx.copy_event, ctx.stream()));
    for (int ii = 0; ii < nhave; ++ii) {
        int i = idx[ii];
        if (i == ctx.device) continue;
        ggml_cuda_set_device(i);
        CUDA_CHECK(cudaStreamWaitEvent(all_ctx[i]->stream(), ctx.copy_event, 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(dst->src[i]->data, i, dst->data, ctx.device, nbytes, all_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(all_ctx[i]->copy_event, all_ctx[i]->stream()));
    }
    ggml_cuda_set_device(ctx.device);
    for (int ii = 0; ii < nhave; ++ii) {
        int i = idx[ii];
        if (i == ctx.device) continue;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), all_ctx[i]->copy_event, 0));
    }
    if (ncopy > 0) {
        copy_missing_tensors(ctx, dst, nhave, ncopy, idx, copy_idx);
    }
}
