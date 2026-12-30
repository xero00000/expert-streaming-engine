// SPDX-License-Identifier: MIT
#pragma once

#include "common.cuh"
#include "ggml-tmu-kv.h"

static inline bool ggml_cuda_tmu_kv_type_supported(ggml_type type) {
    return type == GGML_TYPE_BC5_TMU || type == GGML_TYPE_BC6H;
}

// Per-device persistent cudaArray + surf + tex + d_scales lifecycle hooks
// called by ggml_backend_cuda_buffer_i in ggml-cuda.cu.
bool ggml_cuda_tmu_kv_register_virtual(
        int device,
        ggml_type type,
        void * base_ptr,
        size_t nbytes,
        size_t * out_array_bytes,
        size_t * out_scale_bytes);

bool ggml_cuda_tmu_kv_register_virtual_elastic(
        int device,
        ggml_type type,
        void * base_ptr,
        size_t init_nbytes,
        size_t max_nbytes,
        size_t * out_array_bytes,
        size_t * out_scale_bytes);

void ggml_cuda_tmu_kv_unregister_range(
        int device,
        void * range_start,
        size_t range_bytes);

void ggml_cuda_tmu_kv_clear_range(
        int device,
        void * range_start,
        size_t range_bytes,
        uint8_t value);

void ggml_cuda_tmu_kv_memset_tensor(
        int device,
        ggml_tensor * tensor,
        uint8_t value,
        size_t offset,
        size_t size);

void ggml_cuda_tmu_kv_set_tensor(
        int device,
        ggml_tensor * tensor,
        const void * host_data,
        size_t offset,
        size_t size);

void ggml_cuda_tmu_kv_get_tensor(
        int device,
        const ggml_tensor * tensor,
        void * host_data,
        size_t offset,
        size_t size);

void ggml_cuda_tmu_kv_mark_dirty_from_linear(
        int device,
        const ggml_tensor * tensor);

// Tensor op implementations (CPY, SET_ROWS, GET_ROWS, FLASH_ATTN_EXT)
void ggml_cuda_tmu_kv_quantize(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * dst,
        char ** cdst_indirect = nullptr,
        int graph_cpynode_index = -1);

void * ggml_cuda_tmu_kv_quantize_fn(ggml_type dst_type);

void ggml_cuda_tmu_kv_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_tmu_kv_get_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_tmu_kv_dequantize_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst);

void ggml_cuda_tmu_kv_unpack_rotated_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        void * dst);

void ggml_cuda_tmu_kv_rotate_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        float * dst,
        bool inverse);

bool ggml_cuda_tmu_kv_fattn_is_supported(const ggml_tensor * dst);

void ggml_cuda_tmu_kv_flash_attn(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

extern "C" GGML_CALL bool ggml_cuda_tmu_kv_configure_sparse_k(
        int device,
        void * base_ptr,
        int32_t head_dim,
        int32_t n_head_kv,
        int32_t n_rows,
        int32_t rope_dim,
        float rope_freq_base,
        float rope_freq_scale,
        bool is_neox_rope);
