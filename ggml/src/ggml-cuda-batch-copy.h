#pragma once

#include "ggml-backend.h"
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Launches a single batched vectorized device-to-device copy kernel (or chunked
// batches of 64 slices) on the CUDA backend's stream, replacing dozens of serial
// cudaMemcpyAsync driver calls during recurrent speculative prefix restore.
// Returns false without issuing copies if backend is not CUDA, any buffer does
// not reside on backend's CUDA device, or any slice is unaligned/overlapping,
// allowing callers to fall back safely to ggml_backend_tensor_copy_async.
GGML_API GGML_CALL bool ggml_backend_cuda_batch_d2d_copy_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * src_bufs,
        const void * const * srcs,
        const ggml_backend_buffer_t * dst_bufs,
        void * const * dsts,
        const size_t * nbytes,
        int count);

#ifdef __cplusplus
}
#endif
