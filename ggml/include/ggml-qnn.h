#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// Qualcomm Hexagon HTP (NPU) QNN backend for Android / Snapdragon (e.g. SM8750 Hexagon v79).
// Dynamically loads libQnnHtp.so at runtime (no hard link dependency on QNN runtime libs).

GGML_API ggml_backend_t ggml_backend_qnn_init(int device);
GGML_API bool           ggml_backend_is_qnn(ggml_backend_t backend);
GGML_API int            ggml_backend_qnn_get_device_count(void);
GGML_API void           ggml_backend_qnn_get_device_description(int device, char * description, size_t description_size);
GGML_API void           ggml_backend_qnn_get_device_memory(int device, size_t * free, size_t * total);
GGML_API ggml_backend_buffer_type_t ggml_backend_qnn_buffer_type(int device);
GGML_API int                        ggml_backend_qnn_reg_devices(void);

// Direct Hexagon HTP FP16 / INT8 MatMul entry point for benchmarking & hybrid co-execution:
// Computes C[N, M] = B[N, K] @ A[M, K]^T on Hexagon HTP (returns true on success).
GGML_API bool ggml_qnn_htp_matmul_f16(
        ggml_backend_t backend,
        const ggml_fp16_t * A_mk,
        const ggml_fp16_t * B_nk,
        float * C_nm,
        int M, int N, int K);

#ifdef  __cplusplus
}
#endif
