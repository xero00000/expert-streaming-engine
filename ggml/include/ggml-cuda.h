#pragma once

#include "ggml.h"
#include "ggml-backend.h"

struct ggml_flash_kv_layer_step;
struct ggml_cuda_flash_kv_sparse_cache;
struct ggml_cuda_flash_kv_sparse_layer_desc;
struct ggml_cuda_flash_kv_sparse_stats;

#ifdef GGML_USE_HIPBLAS
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_API GGML_CALL ggml_backend_t ggml_backend_cuda_init(int device, const void * params, const void * model);

GGML_API GGML_CALL bool ggml_backend_is_cuda(ggml_backend_t backend);
GGML_API GGML_CALL int  ggml_backend_cuda_get_device(ggml_backend_t backend);

// device buffer
GGML_API GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_API GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(const float * tensor_split);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_API GGML_CALL ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

// Allocate exactly size bytes of CUDA-pinned host storage. Unlike allocating
// through ggml_backend_cuda_host_buffer_type(), this never silently falls back
// to pageable CPU memory. A null result means pinned staging is unavailable.
GGML_API GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_host_buffer_alloc(size_t size);

GGML_API GGML_CALL int  ggml_backend_cuda_get_device_count(void);
GGML_API GGML_CALL void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_API GGML_CALL void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);
GGML_API GGML_CALL bool ggml_backend_cuda_is_integrated(int device);

GGML_API GGML_CALL bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_API GGML_CALL void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_API GGML_CALL void ggml_backend_cuda_log_set_callback(ggml_log_callback log_callback, void * user_data);

GGML_API GGML_CALL void ggml_backend_cuda_invalidate_graphs(const void * model);

// Release idle scratch memory held by the CUDA backend's device pool (returns freed bytes).
GGML_API GGML_CALL size_t ggml_backend_cuda_trim_pool(ggml_backend_t backend);

// Allocate context tensors on `device` backed by CUDA's stream-ordered memory pool
// (cudaMallocAsync/cudaFreeAsync when supported, automatic fallback to cudaMalloc)
// so live rolling VRAM slab resizing reuses mapped physical pages in ~15-20 ms.
GGML_API GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_ctx_tensors_pooled(
        struct ggml_context * ctx,
        int device);

// Control whether `device`'s default CUDA mempool retains freed slabs for immediate
// rolling reuse (hold=true) or syncs stream 0 and trims unused pages back to CUDA (hold=false).
GGML_API GGML_CALL void ggml_backend_cuda_mempool_set_hold(int device, bool hold);

// Zero-copy CUDA Virtual Memory Management (VMM) resizable slab for MoE expert caches.
// Reserves contiguous virtual address space for `max_bytes` and maps/unmaps 2 MiB granules
// in-place without changing the base device pointer or copying existing resident slices.
struct ggml_cuda_vmm_slab;
GGML_API GGML_CALL struct ggml_cuda_vmm_slab * ggml_backend_cuda_vmm_slab_create(
        int device, size_t max_bytes, size_t initial_bytes, void ** out_ptr);
GGML_API GGML_CALL bool ggml_backend_cuda_vmm_slab_resize(
        struct ggml_cuda_vmm_slab * slab, size_t new_bytes);
GGML_API GGML_CALL size_t ggml_backend_cuda_vmm_slab_mapped_bytes(
        const struct ggml_cuda_vmm_slab * slab);
GGML_API GGML_CALL bool ggml_backend_cuda_vmm_slab_zero_range(
        struct ggml_cuda_vmm_slab * slab, size_t offset, size_t nbytes);
GGML_API GGML_CALL void ggml_backend_cuda_vmm_slab_destroy(
        struct ggml_cuda_vmm_slab * slab);
GGML_API GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_wrap_vmm_slab_buffer(
        int device, struct ggml_cuda_vmm_slab * slab, struct ggml_tensor * tensor, size_t max_bytes);

GGML_API GGML_CALL size_t ggml_cuda_quantize(int device, enum ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice, const float * imatrix);

GGML_CALL bool ggml_backend_cuda_copy_all_inputs_to_cpu(ggml_backend_sched_t sched, ggml_backend_t backend, int n_inputs,
        ggml_tensor ** inputs, ggml_tensor ** input_copies, const ggml_tensor * node0, bool has_lru_cache);

// ESE FlashKV live streaming (Phase 4)
// Probe pinned host->device PCIe bandwidth in GB/s for `device` (cached per device).
GGML_API GGML_CALL float ggml_backend_cuda_probe_h2d_gbps(int device);

// Arm (n_steps > 0) or disarm (n_steps == 0) the live layer-pipelined KV streaming
// plan for the upcoming graph compute on `backend`.
GGML_API GGML_CALL void ggml_backend_cuda_set_flash_kv_plan(
        ggml_backend_t backend,
        const struct ggml_flash_kv_layer_step * steps,
        int n_steps);

// ESE FlashKV Phase 6: GPU-resident sparse KV page cache (UVA miss gather + CUDA Graph safe).
// Returns NULL if UVA pinned-host mapping is unavailable (caller falls back to Phase 5B).
GGML_API GGML_CALL struct ggml_cuda_flash_kv_sparse_cache * ggml_backend_cuda_flash_kv_sparse_create(
        const struct ggml_cuda_flash_kv_sparse_layer_desc * layers,
        int n_layers);

GGML_API GGML_CALL void ggml_backend_cuda_flash_kv_sparse_destroy(
        struct ggml_cuda_flash_kv_sparse_cache * cache);

GGML_API GGML_CALL void ggml_backend_cuda_flash_kv_sparse_clear(
        struct ggml_cuda_flash_kv_sparse_cache * cache);

GGML_API GGML_CALL void ggml_backend_cuda_flash_kv_sparse_invalidate_vram(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx);

GGML_API GGML_CALL void ggml_backend_cuda_flash_kv_sparse_upload_descriptors(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx,
        const void * k_min_f16,
        const void * k_max_f16,
        const uint8_t * page_valid,
        uint32_t n_pages);

GGML_API GGML_CALL void ggml_backend_cuda_flash_kv_sparse_get_stats(
        const struct ggml_cuda_flash_kv_sparse_cache * cache,
        struct ggml_cuda_flash_kv_sparse_stats * out_stats);

// ESE v2.0.0 Pillar 3B: Cross-GPU P2P FlashKV overflow page pool (NVLink / PCIe-P2P).
// Mirrors logical pages [0 .. peer_n_pages) into peer GPU VRAM so sparse misses gather
// VRAM->VRAM directly inside CUDA Graphs with zero host sync.
GGML_API GGML_CALL bool ggml_backend_cuda_flash_kv_sparse_set_peer_pool(
        struct ggml_cuda_flash_kv_sparse_cache * cache,
        int32_t layer_idx,
        int32_t peer_device,
        void * peer_vram_k,
        void * peer_vram_v,
        uint32_t peer_n_pages);

// ESE Hardware TMU Block-Compressed KV Cache (BC5_TMU & BC6H) single-copy cudaArray backing.
struct ggml_cuda_tmu_alloc_stats {
    size_t virtual_bytes;     // GGML tensor virtual address span (0 physical DRAM when virtual=true)
    size_t array_vram_bytes;  // Physical cudaArray VRAM bytes (BC5 / BC6H blocks)
    size_t scale_vram_bytes;  // Physical linear FP16 scale VRAM bytes (BC5_TMU only; 0 for BC6H)
    size_t linear_dup_bytes;  // Duplicate linear VRAM bytes (0 when single-copy VMM is active)
    int    n_tensors;
    bool   single_copy_vmm;
};

GGML_API GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_tmu_ctx_tensors(
        struct ggml_context * ctx,
        int device,
        struct ggml_cuda_tmu_alloc_stats * out_stats);

// Elastic single-copy TMU KV allocation: reserves virtual address spans for `max_rows`
// (fixing texture width_u4 once) while physically allocating cudaArray + d_scales only
// for `init_rows` so KV can grow GPU-direct in ~1 ms without reloading or re-quantizing.
GGML_API GGML_CALL ggml_backend_buffer_t ggml_backend_cuda_alloc_tmu_ctx_tensors_elastic(
        struct ggml_context * ctx,
        int device,
        uint32_t init_rows,
        uint32_t max_rows,
        struct ggml_cuda_tmu_alloc_stats * out_stats);

// Grow a virtual TMU KV tensor in-place (same base_ptr) via GPU-direct cudaMemcpy2DArrayToArray.
// Preserves 100% bit-exact BC5/BC6H blocks, FP16 scales, and RoPE-safe bounding boxes.
GGML_API GGML_CALL bool ggml_cuda_tmu_kv_resize_virtual(
        int device,
        void * base_ptr,
        size_t new_nbytes,
        int32_t new_n_rows,
        size_t * out_array_bytes,
        size_t * out_scale_bytes);

// Configure RoPE-safe low-frequency bounding-box index + adaptive sparse KV decode
// for a BC5_TMU key cache tensor (activated when ESE_TMU_SPARSE_KV=1 / --tmu-sparse-kv).
GGML_API GGML_CALL bool ggml_cuda_tmu_kv_configure_sparse_k(
        int device,
        void * base_ptr,
        int32_t head_dim,
        int32_t n_head_kv,
        int32_t n_rows,
        int32_t rope_dim,
        float rope_freq_base,
        float rope_freq_scale,
        bool is_neox_rope);

GGML_API GGML_CALL void ggml_cuda_tmu_kv_bench_cutlass_ab(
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
        float * out_us_cutlass);

#ifdef  __cplusplus
}
#endif
