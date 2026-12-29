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

// Launches a single batched in-place DeltaNet rank-1 state replay kernel on the
// CUDA backend's stream, replaying n_steps compact (k, sv_new, decay) records
// onto HEAD_DIM=128 recurrent states for deferred speculative prefix commit.
GGML_API GGML_CALL bool ggml_backend_cuda_batch_delta_net_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        int count,
        int n_heads,
        int n_steps);

// Multi-slot variable-step variant supporting both F32 (is_bf16=false) and
// BF16 (is_bf16=true) recurrent state matrices with per-item step counts.
GGML_API GGML_CALL bool ggml_backend_cuda_batch_delta_net_replay_var_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int n_heads,
        bool is_bf16);

// Multi-slot variable-step SSM conv1d state shift replay ([d_conv-1, conv_dim] F32)
// advancing each slot's rolling window by n_steps[i] logged input vectors.
GGML_API GGML_CALL bool ggml_backend_cuda_batch_conv_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int d_conv,
        int conv_dim);

// Multi-slot variable-step PLE conv state shift replay ([channels, state_len] F32)
// advancing each slot's rolling column history by n_steps[i] logged input columns.
GGML_API GGML_CALL bool ggml_backend_cuda_batch_ple_replay_async(
        ggml_backend_t backend,
        const ggml_backend_buffer_t * state_bufs,
        void * const * states,
        const ggml_backend_buffer_t * log_bufs,
        const void * const * logs,
        const int * n_steps,
        int count,
        int channels,
        int state_len);

#ifdef __cplusplus
}
#endif
