#include "ssm-conv.cuh"

#define CUDA_SSM_CONV_BLOCK_SIZE 256

template <int split_n_t, bool save_steps>
static __global__ void ssm_conv_single_seq_f32(
        const float * src0,
        const float * src1,
        const float * src2,
        float * dst_x,
        float * dst_state,
        [[maybe_unused]] float * saved,
        int nc,
        int nr,
        int n_t,
        int src0_s0,
        int src0_s1,
        int src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const int t0 = blockIdx.y * split_n_t;
    if (t0 >= n_t) {
        return;
    }

    const float * state_row = src0 + (size_t) row * src0_s1;
    const float * c_row = src2 + (size_t) row * nc;

    [[maybe_unused]] float * y;
    if constexpr (save_steps) {
        y = saved + ((size_t) t0 * nr + row) * (nc - 1);
    }

#pragma unroll
    for (int it = 0; it < split_n_t; ++it) {
        const int t = t0 + it;
        if (t >= n_t) {
            break;
        }

        const bool is_last = (t == n_t - 1);
        float * dst_row = is_last ? (dst_state + (size_t) row * nc) : nullptr;
        float sumf = 0.0f;
        for (int j = 0; j < nc; ++j) {
            const int idx = t + j;
            const float x = idx < nc - 1
                ? state_row[(size_t) idx * src0_s0]
                : src1[row + (size_t) (idx - (nc - 1)) * src1_s1];

            sumf += x * c_row[j];
            if constexpr (save_steps) {
                if (j > 0) {
                    y[j-1] = x;
                }
            }
            if (is_last) {
                dst_row[j] = x;
            }
        }

        dst_x[row + (size_t) t * nr] = sumf;

        if constexpr (save_steps) {
            y += (nc - 1)*nr;
        }
    }
}

template <int split_n_t, bool save_steps, bool fuse_silu, bool fuse_state_cpy>
static __global__ void ssm_conv_single_seq_f32_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        float * dst_x,
        float * dst_state,
        [[maybe_unused]] float * saved,
        [[maybe_unused]] float * dst_state_cpy,
        int nr,
        int n_t,
        int src0_s0,
        int src0_s1,
        int src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const int t0 = blockIdx.y * split_n_t;
    if (t0 >= n_t) {
        return;
    }

    [[maybe_unused]] float * y;
    if constexpr (save_steps) {
        y = saved + 3*(t0*nr + row);
    }

    // Preload initial conv state into registers so in-place fuse_state_cpy (n_t <= split_n_t)
    // is race-free and repeated token steps avoid re-reading src0 from global memory.
    const float * state_row = src0 + (size_t) row * src0_s1;
    const float s0 = state_row[0];
    const float s1 = state_row[(size_t) src0_s0];
    const float s2 = state_row[(size_t) 2 * src0_s0];

    const float * c_row = src2 + (size_t) row * 4;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

#pragma unroll
    for (int it = 0; it < split_n_t; ++it) {
        const int t = t0 + it;
        if (t >= n_t) {
            break;
        }

        const int i0 = t;
        const int i1 = t + 1;
        const int i2 = t + 2;
        const int i3 = t + 3;

        const float x0 = i0 < 3 ? (i0 == 0 ? s0 : (i0 == 1 ? s1 : s2)) : src1[row + (size_t) (i0 - 3) * src1_s1];
        const float x1 = i1 < 3 ? (i1 == 1 ? s1 : s2)                  : src1[row + (size_t) (i1 - 3) * src1_s1];
        const float x2 = i2 < 3 ? s2                                   : src1[row + (size_t) (i2 - 3) * src1_s1];
        const float x3 =                                                 src1[row + (size_t) (i3 - 3) * src1_s1];

        const float sumf = x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
        if constexpr (fuse_silu) {
            dst_x[row + (size_t) t * nr] = sumf / (1.0f + expf(-sumf));
        } else {
            dst_x[row + (size_t) t * nr] = sumf;
        }

        if constexpr (save_steps) {
            y[0] = x1;
            y[1] = x2;
            y[2] = x3;
            y += 3*nr;
        }

        if (t == n_t - 1) {
            float * dst_row = dst_state + (size_t) row * 4;
            dst_row[0] = x0;
            dst_row[1] = x1;
            dst_row[2] = x2;
            dst_row[3] = x3;
            if constexpr (fuse_state_cpy) {
                float * cpy_row = dst_state_cpy + (size_t) row * 3;
                cpy_row[0] = x1;
                cpy_row[1] = x2;
                cpy_row[2] = x3;
            }
        }
    }
}

static __global__ void ssm_conv_init_states_f32_nc4(
        const float * src0,
        float * state,
        int nr,
        int n_kv) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;

    if (row >= nr || seq >= n_kv) {
        return;
    }

    const float * src_row = src0 + (size_t) seq * nr * 3 + (size_t) row * 3;
    float * state_row = state + (size_t) seq * nr * 4 + (size_t) row * 4;

    state_row[1] = src_row[0];
    state_row[2] = src_row[1];
    state_row[3] = src_row[2];
}

static __global__ void ssm_conv_init_states_f32(
        const float * src0,
        float * state,
        int nc,
        int nr,
        int n_kv) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;

    if (row >= nr || seq >= n_kv) {
        return;
    }

    const float * src_row = src0 + (size_t) seq * nr * (nc - 1) + (size_t) row * (nc - 1);
    float * state_row = state + (size_t) seq * nr * nc + (size_t) row * nc;

    for (int i0 = 0; i0 < nc - 1; ++i0) {
        state_row[1 + i0] = src_row[i0];
    }
}

static __global__ void ssm_conv_validate_unique_seq_map(
        const int32_t * src3,
        int32_t * seq_ids,
        int32_t * seq_seen,
        int32_t * fast_path_ok,
        int n_t,
        int n_kv,
        int src3_nb1) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_t) {
        return;
    }

    const int32_t * sq = src3 + (size_t) t * src3_nb1;
    const int32_t seq0 = sq[0];
    if (seq0 < 0 || seq0 >= n_kv) {
        atomicExch(fast_path_ok, 0);
        return;
    }

    // Fast path supports one sequence per token (no copy-to-multiple-sequences routing).
    if (n_kv > 1) {
        const int32_t seq1 = sq[1];
        if (seq1 >= 0 && seq1 < n_kv) {
            atomicExch(fast_path_ok, 0);
            return;
        }
    }

    seq_ids[t] = seq0;
    if (atomicAdd(seq_seen + seq0, 1) != 0) {
        // Sequence is updated by multiple tokens in the same batch => recurrent dependency across t.
        atomicExch(fast_path_ok, 0);
    }
}

static __global__ void ssm_conv_multi_seq_unique_f32_kernel(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * seq_ids,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nc,
        int nr,
        int n_t,
        int src1_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] == 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;

    if (row >= nr || t >= n_t) {
        return;
    }

    const int seq = seq_ids[t];
    const float * src_state_row = src0 + (size_t) seq * nr * (nc - 1) + (size_t) row * (nc - 1);
    float * state_row = dst_state + (size_t) seq * nr * nc + (size_t) row * nc;
    const float * c_row = src2 + (size_t) row * nc;

    float sumf = 0.0f;
    for (int i0 = 0; i0 < nc - 1; ++i0) {
        const float v = src_state_row[i0];
        state_row[i0] = v;
        sumf += v * c_row[i0];
    }

    const float x = src1[row + (size_t) t * src1_nb1];
    state_row[nc - 1] = x;
    sumf += x * c_row[nc - 1];
    dst_x[row + (size_t) t * nr] = sumf;
}

static __global__ void ssm_conv_multi_seq_unique_f32_kernel_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * seq_ids,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nr,
        int n_t,
        int src1_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] == 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;

    if (row >= nr || t >= n_t) {
        return;
    }

    const int seq = seq_ids[t];
    const float * src_state_row = src0 + (size_t) seq * nr * 3 + (size_t) row * 3;
    float * state_row = dst_state + (size_t) seq * nr * 4 + (size_t) row * 4;
    const float * c_row = src2 + (size_t) row * 4;

    const float s0 = src_state_row[0];
    const float s1 = src_state_row[1];
    const float s2 = src_state_row[2];
    const float x  = src1[row + (size_t) t * src1_nb1];

    state_row[0] = s0;
    state_row[1] = s1;
    state_row[2] = s2;
    state_row[3] = x;

    dst_x[row + (size_t) t * nr] = s0 * c_row[0] + s1 * c_row[1] + s2 * c_row[2] + x * c_row[3];
}

static __global__ void ssm_conv_f32_kernel(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * src3,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nc,
        int nr,
        int n_t,
        int n_kv,
        int src1_nb1,
        int src3_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] != 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const float * c_row = src2 + (size_t) row * nc;

    for (int t = 0; t < n_t; ++t) {
        const int32_t * sq = src3 + (size_t) t * src3_nb1;
        const int seq0 = sq[0];

        if (seq0 < 0 || seq0 >= n_kv) {
            continue;
        }

        float * state_row = dst_state + (size_t) seq0 * nr * nc + (size_t) row * nc;
        const float * src_state_row;
        if (t == 0) {
            src_state_row = src0 + (size_t) seq0 * nr * (nc - 1) + (size_t) row * (nc - 1);
        } else {
            src_state_row = state_row + 1;
        }

        for (int i0 = 0; i0 < nc - 1; ++i0) {
            state_row[i0] = src_state_row[i0];
        }
        state_row[nc - 1] = src1[row + (size_t) t * src1_nb1];

        for (int i3 = 1; i3 < n_kv; ++i3) {
            const int seq = sq[i3];
            if (seq < 0 || seq >= n_kv) {
                break;
            }

            float * state_row_copy = dst_state + (size_t) seq * nr * nc + (size_t) row * nc;
            for (int i0 = 0; i0 < nc; ++i0) {
                state_row_copy[i0] = state_row[i0];
            }
        }

        float sumf = 0.0f;
        for (int i0 = 0; i0 < nc; ++i0) {
            sumf += state_row[i0] * c_row[i0];
        }
        dst_x[row + (size_t) t * nr] = sumf;
    }
}

template <bool has_multi_seq>
static __global__ void ssm_conv_f32_kernel_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * src3,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nr,
        int n_t,
        int n_kv,
        int src1_nb1,
        int src3_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] != 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const float * c_row = src2 + (size_t) row * 4;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

    for (int t = 0; t < n_t; ++t) {
        const int32_t * sq = src3 + (size_t) t * src3_nb1;
        const int seq0 = sq[0];

        if (seq0 < 0 || seq0 >= n_kv) {
            continue;
        }

        float * state_row = dst_state + (size_t) seq0 * nr * 4 + (size_t) row * 4;

        const float * src_state_row;
        if (t == 0) {
            src_state_row = src0 + (size_t) seq0 * nr * 3 + (size_t) row * 3;
        } else {
            src_state_row = state_row + 1;
        }

        const float s0 = src_state_row[0];
        const float s1 = src_state_row[1];
        const float s2 = src_state_row[2];
        const float x = src1[row + (size_t) t * src1_nb1];

        state_row[0] = s0;
        state_row[1] = s1;
        state_row[2] = s2;
        state_row[3] = x;

        if constexpr (has_multi_seq) {
            for (int i3 = 1; i3 < n_kv; ++i3) {
                const int seq = sq[i3];
                if (seq < 0 || seq >= n_kv) {
                    break;
                }

                float * state_row_copy = dst_state + (size_t) seq * nr * 4 + (size_t) row * 4;
                state_row_copy[0] = s0;
                state_row_copy[1] = s1;
                state_row_copy[2] = s2;
                state_row_copy[3] = x;
            }
        }

        dst_x[row + (size_t) t * nr] = s0 * c0 + s1 * c1 + s2 * c2 + x * c3;
    }
}

template <bool fuse_silu, bool read_only>
static __global__ void ssm_conv_indexed_multi_seq_f32_nc4(
        char * state_base,
        const float * __restrict__ src1,
        const float * __restrict__ src2,
        const int32_t * __restrict__ seq_ids,
        float * __restrict__ dst_x,
        int nr,
        int n_t,
        size_t state_nb2,
        size_t src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (row >= nr || t >= n_t) {
        return;
    }

    const int32_t raw_seq = seq_ids[t];
    const bool    reset   = (raw_seq & 0x40000000) != 0;
    const int32_t slot    = raw_seq & 0x3FFFFFFF;

    float * state_row = reinterpret_cast<float *>(state_base + (size_t) slot * state_nb2) + (size_t) row * 3;
    const float s0 = reset ? 0.0f : state_row[0];
    const float s1 = reset ? 0.0f : state_row[1];
    const float s2 = reset ? 0.0f : state_row[2];
    const float x  = src1[row + (size_t) t * src1_s1];

    if constexpr (!read_only) {
        state_row[0] = s1;
        state_row[1] = s2;
        state_row[2] = x;
    }

    const float * c_row = src2 + (size_t) row * 4;
    float sumf = s0 * c_row[0] + s1 * c_row[1] + s2 * c_row[2] + x * c_row[3];
    if constexpr (fuse_silu) {
        sumf = sumf / (1.0f + expf(-sumf));
    }
    dst_x[row + (size_t) t * nr] = sumf;
}

template <bool fuse_silu, bool read_only>
static __global__ void ssm_conv_indexed_multi_seq_f32(
        char * state_base,
        const float * __restrict__ src1,
        const float * __restrict__ src2,
        const int32_t * __restrict__ seq_ids,
        float * __restrict__ dst_x,
        int nc,
        int nr,
        int n_t,
        size_t state_nb2,
        size_t src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (row >= nr || t >= n_t) {
        return;
    }

    const int32_t raw_seq = seq_ids[t];
    const bool    reset   = (raw_seq & 0x40000000) != 0;
    const int32_t slot    = raw_seq & 0x3FFFFFFF;

    float * state_row = reinterpret_cast<float *>(state_base + (size_t) slot * state_nb2) + (size_t) row * (nc - 1);
    const float * c_row = src2 + (size_t) row * nc;
    const float x = src1[row + (size_t) t * src1_s1];

    float sumf = 0.0f;
    for (int j = 0; j < nc - 1; ++j) {
        const float sv = reset ? 0.0f : state_row[j];
        sumf += sv * c_row[j];
    }
    sumf += x * c_row[nc - 1];

    if constexpr (!read_only) {
        for (int j = 0; j < nc - 2; ++j) {
            state_row[j] = reset ? 0.0f : state_row[j + 1];
        }
        state_row[nc - 2] = x;
    }
    if constexpr (fuse_silu) {
        sumf = sumf / (1.0f + expf(-sumf));
    }
    dst_x[row + (size_t) t * nr] = sumf;
}

template <bool fuse_silu, bool read_only>
static __global__ void ssm_conv_indexed_runs_f32_nc4(
        char * state_base,
        const float * __restrict__ src1,
        const float * __restrict__ src2,
        const int32_t * __restrict__ runs,
        float * __restrict__ conv_log,
        float * __restrict__ dst_x,
        int nr,
        int n_runs,
        size_t state_nb2,
        size_t src1_s1,
        size_t log_s1,
        size_t log_s2,
        int log_max_steps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int r   = blockIdx.y;
    if (row >= nr || r >= n_runs) {
        return;
    }

    const int tok_start   = runs[3 * r + 0];
    const int tok_len     = runs[3 * r + 1];
    const int32_t raw_seq = runs[3 * r + 2];
    const bool reset      = (raw_seq & 0x40000000) != 0;
    const bool deferred   = (raw_seq & 0x20000000) != 0;
    const int32_t slot    = raw_seq & 0x1FFFFFFF;

    float * state_row = reinterpret_cast<float *>(state_base + (size_t) slot * state_nb2) + (size_t) row * 3;
    float s0 = reset ? 0.0f : state_row[0];
    float s1 = reset ? 0.0f : state_row[1];
    float s2 = reset ? 0.0f : state_row[2];

    const float * c_row = src2 + (size_t) row * 4;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

    float * log_slot = (deferred && conv_log != nullptr) ? (conv_log + (size_t) slot * log_s2 + row) : nullptr;

    for (int k = 0; k < tok_len; ++k) {
        const int tok = tok_start + k;
        const float x = src1[row + (size_t) tok * src1_s1];
        float sumf = s0 * c0 + s1 * c1 + s2 * c2 + x * c3;
        if constexpr (fuse_silu) {
            sumf = sumf / (1.0f + expf(-sumf));
        }
        dst_x[row + (size_t) tok * nr] = sumf;
        if (log_slot != nullptr && k < log_max_steps) {
            log_slot[(size_t) k * log_s1] = x;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if constexpr (!read_only) {
        if (!deferred) {
            state_row[0] = s0;
            state_row[1] = s1;
            state_row[2] = s2;
        }
    }
}

template <bool fuse_silu, bool read_only>
static __global__ void ssm_conv_indexed_runs_f32(
        char * state_base,
        const float * __restrict__ src1,
        const float * __restrict__ src2,
        const int32_t * __restrict__ runs,
        float * __restrict__ conv_log,
        float * __restrict__ dst_x,
        int nc,
        int nr,
        int n_runs,
        size_t state_nb2,
        size_t src1_s1,
        size_t log_s1,
        size_t log_s2,
        int log_max_steps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int r   = blockIdx.y;
    if (row >= nr || r >= n_runs) {
        return;
    }

    const int tok_start   = runs[3 * r + 0];
    const int tok_len     = runs[3 * r + 1];
    const int32_t raw_seq = runs[3 * r + 2];
    const bool reset      = (raw_seq & 0x40000000) != 0;
    const bool deferred   = (raw_seq & 0x20000000) != 0;
    const int32_t slot    = raw_seq & 0x1FFFFFFF;

    float * state_row = reinterpret_cast<float *>(state_base + (size_t) slot * state_nb2) + (size_t) row * (nc - 1);
    const float * c_row = src2 + (size_t) row * nc;
    float sbuf[16];
    for (int j = 0; j < nc - 1; ++j) {
        sbuf[j] = reset ? 0.0f : state_row[j];
    }

    float * log_slot = (deferred && conv_log != nullptr) ? (conv_log + (size_t) slot * log_s2 + row) : nullptr;

    for (int k = 0; k < tok_len; ++k) {
        const int tok = tok_start + k;
        const float x = src1[row + (size_t) tok * src1_s1];
        float sumf = 0.0f;
        for (int j = 0; j < nc - 1; ++j) {
            sumf += sbuf[j] * c_row[j];
        }
        sumf += x * c_row[nc - 1];
        if constexpr (fuse_silu) {
            sumf = sumf / (1.0f + expf(-sumf));
        }
        dst_x[row + (size_t) tok * nr] = sumf;
        if (log_slot != nullptr && k < log_max_steps) {
            log_slot[(size_t) k * log_s1] = x;
        }
        for (int j = 0; j < nc - 2; ++j) {
            sbuf[j] = sbuf[j + 1];
        }
        if (nc >= 2) {
            sbuf[nc - 2] = x;
        }
    }

    if constexpr (!read_only) {
        if (!deferred) {
            for (int j = 0; j < nc - 1; ++j) {
                state_row[j] = sbuf[j];
            }
        }
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_tensor * silu_dst, ggml_tensor * state_cpy_dst) {
    if (dst->op_params[0] == 2) {
        // 1-launch indexed multi-run depthwise conv1d + optional SiLU + optional deferred input log.
        GGML_ASSERT(silu_dst == nullptr && state_cpy_dst == nullptr);
        ggml_tensor * src0       = dst->src[0]; // s_all: [d_conv - 1, d_inner, n_slots]
        const ggml_tensor * src1 = dst->src[1]; // x: [d_inner, n_t]
        const ggml_tensor * src2 = dst->src[2]; // c: [d_conv, d_inner]
        const ggml_tensor * src3 = dst->src[3]; // runs: [3 * n_runs]
        ggml_tensor * src4       = dst->src[4]; // optional conv_log: [d_inner, max_steps, n_slots]

        const int nc     = (int) src2->ne[0];
        const int nr     = (int) src2->ne[1];
        const int n_runs = (int) (src3->ne[0] / 3);
        const bool fuse_silu = dst->op_params[1] != 0;
        const bool read_only = dst->op_params[2] != 0;

        GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                    src2->type == GGML_TYPE_F32 && src3->type == GGML_TYPE_I32 &&
                    dst->type  == GGML_TYPE_F32);
        GGML_ASSERT(src4 == nullptr || src4->type == GGML_TYPE_F32);
        GGML_ASSERT(src0->ne[0] == nc - 1 && src0->ne[1] == nr && src1->ne[0] == nr && n_runs > 0);
        GGML_ASSERT(dst->ne[0] == nr && dst->ne[1] == src1->ne[1]);

        const dim3 block_dims(CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
        const dim3 grid_dims((nr + CUDA_SSM_CONV_BLOCK_SIZE - 1) / CUDA_SSM_CONV_BLOCK_SIZE, n_runs, 1);
        const size_t src1_s1   = src1->nb[1] / sizeof(float);
        const size_t log_s1    = src4 ? (src4->nb[1] / sizeof(float)) : 0;
        const size_t log_s2    = src4 ? (src4->nb[2] / sizeof(float)) : 0;
        const int log_max_step = src4 ? (int) src4->ne[1] : 0;
        float * log_ptr        = src4 ? (float *) src4->data : nullptr;

        auto launch = [&](auto silu_tag, auto ro_tag) {
            constexpr bool FS = decltype(silu_tag)::value;
            constexpr bool RO = decltype(ro_tag)::value;
            if (nc == 4) {
                ssm_conv_indexed_runs_f32_nc4<FS, RO><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                        (char *) src0->data, (const float *) src1->data, (const float *) src2->data,
                        (const int32_t *) src3->data, log_ptr, (float *) dst->data,
                        nr, n_runs, src0->nb[2], src1_s1, log_s1, log_s2, log_max_step);
            } else {
                ssm_conv_indexed_runs_f32<FS, RO><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                        (char *) src0->data, (const float *) src1->data, (const float *) src2->data,
                        (const int32_t *) src3->data, log_ptr, (float *) dst->data,
                        nc, nr, n_runs, src0->nb[2], src1_s1, log_s1, log_s2, log_max_step);
            }
        };
        if (fuse_silu) {
            if (read_only) launch(std::true_type{}, std::true_type{});
            else           launch(std::true_type{}, std::false_type{});
        } else {
            if (read_only) launch(std::false_type{}, std::true_type{});
            else           launch(std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (dst->op_params[0] == 1) {
        // 1-launch CUDA-Graph-safe indexed multi-sequence depthwise conv1d + optional SiLU + in-place state update.
        GGML_ASSERT(silu_dst == nullptr && state_cpy_dst == nullptr);
        ggml_tensor * src0       = dst->src[0]; // s_all: [d_conv - 1, d_inner, n_slots]
        const ggml_tensor * src1 = dst->src[1]; // x: [d_inner, n_t]
        const ggml_tensor * src2 = dst->src[2]; // c: [d_conv, d_inner]
        const ggml_tensor * src3 = dst->src[3]; // seq_ids: [n_t]

        const int nc  = (int) src2->ne[0];
        const int nr  = (int) src2->ne[1];
        const int n_t = (int) src1->ne[1];
        const bool fuse_silu = dst->op_params[1] != 0;
        const bool read_only = dst->op_params[2] != 0;

        GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                    src2->type == GGML_TYPE_F32 && src3->type == GGML_TYPE_I32 &&
                    dst->type  == GGML_TYPE_F32);
        GGML_ASSERT(src0->ne[0] == nc - 1 && src0->ne[1] == nr && src1->ne[0] == nr && src3->ne[0] == n_t);
        GGML_ASSERT(dst->ne[0] == nr && dst->ne[1] == n_t);

        const dim3 block_dims(CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
        const dim3 grid_dims((nr + CUDA_SSM_CONV_BLOCK_SIZE - 1) / CUDA_SSM_CONV_BLOCK_SIZE, n_t, 1);
        const size_t src1_s1 = src1->nb[1] / sizeof(float);

        auto launch = [&](auto silu_tag, auto ro_tag) {
            constexpr bool FS = decltype(silu_tag)::value;
            constexpr bool RO = decltype(ro_tag)::value;
            if (nc == 4) {
                ssm_conv_indexed_multi_seq_f32_nc4<FS, RO><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                        (char *) src0->data, (const float *) src1->data, (const float *) src2->data,
                        (const int32_t *) src3->data, (float *) dst->data,
                        nr, n_t, src0->nb[2], src1_s1);
            } else {
                ssm_conv_indexed_multi_seq_f32<FS, RO><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                        (char *) src0->data, (const float *) src1->data, (const float *) src2->data,
                        (const int32_t *) src3->data, (float *) dst->data,
                        nc, nr, n_t, src0->nb[2], src1_s1);
            }
        };
        if (fuse_silu) {
            if (read_only) launch(std::true_type{}, std::true_type{});
            else           launch(std::true_type{}, std::false_type{});
        } else {
            if (read_only) launch(std::false_type{}, std::true_type{});
            else           launch(std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const ggml_tensor * src0 = dst->src[0]; // conv_state: [d_conv - 1, d_inner, n_kv]
    const ggml_tensor * src1 = dst->src[1]; // x: [d_inner, n_tokens]
    const ggml_tensor * src2 = dst->src[2]; // conv1d.weight: [d_conv, d_inner]
    const ggml_tensor * src3 = dst->src[3]; // state_seq: [n_kv, n_tokens]
    const ggml_tensor * src4 = dst->src[4]; // [d_conv - 1, d_inner, n_tokens]

    const int nc   = src2->ne[0];
    const int nr   = src0->ne[1];
    const int n_t  = src1->ne[1];
    const int n_kv = src0->ne[2];

    GGML_ASSERT((int64_t) nr * n_t + (int64_t) nc * nr * n_kv == ggml_nelements(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_F32);
    GGML_ASSERT(src3->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(int32_t));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(src2->nb[1] == src2->ne[0] * sizeof(float));
    GGML_ASSERT(src2->nb[2] == src2->ne[1] * src2->ne[0] * sizeof(float));

    GGML_ASSERT(src2->ne[0] == src0->ne[0] + 1);
    GGML_ASSERT(src2->ne[1] == src0->ne[1]);
    GGML_ASSERT(src1->ne[0] == src0->ne[1]);
    GGML_ASSERT(src3->ne[0] == src0->ne[2]);
    GGML_ASSERT(src3->ne[1] == src1->ne[1]);

    if (src4) {
        GGML_ASSERT(n_kv == 1);
        GGML_ASSERT(src4->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(src4) >= (nc - 1)*nr*n_t);
    }

    float * dst_data = (float *) dst->data;
    float * dst_x = dst_data;
    float * dst_state = dst_data + (size_t) nr * n_t;

    const dim3 block_dims(CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
    const dim3 row_grid((nr + CUDA_SSM_CONV_BLOCK_SIZE - 1) / CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
    ggml_cuda_pool_alloc<int32_t> fast_path_ok_d(ctx.pool());
    const int32_t * multi_seq_fast_path_ok = nullptr;

    // Fast path for single-sequence recurrent updates (Qwen3Next prompt/decode path).
    // In this case, outputs are independent given the initial conv state, so we parallelize over token blocks.
    if (n_kv == 1 && src3->ne[0] == 1) {
        GGML_ASSERT(n_t > 0);

        const int src0_s0 = src0->nb[0] / sizeof(float);
        const int src0_s1 = src0->nb[1] / sizeof(float);
        const int src1_s1 = src1->nb[1] / sizeof(float);

        constexpr int split_n_t = 32;
        const dim3 token_grid(row_grid.x, (n_t + split_n_t - 1) / split_n_t, 1);

        if (nc == 4) {
            float * out_x = silu_dst ? (float *) silu_dst->data : dst_x;
            float * cpy_d = state_cpy_dst ? (float *) state_cpy_dst->data : nullptr;
            const bool fuse_silu = silu_dst != nullptr;
            const bool fuse_cpy  = state_cpy_dst != nullptr;
            GGML_ASSERT(!fuse_cpy || n_t <= split_n_t);
            auto launch_nc4 = [&](auto save_tag, auto silu_tag, auto cpy_tag) {
                ssm_conv_single_seq_f32_nc4<split_n_t, decltype(save_tag)::value, decltype(silu_tag)::value, decltype(cpy_tag)::value>
                    <<<token_grid, block_dims, 0, ctx.stream()>>>(
                        (const float *) src0->data,
                        (const float *) src1->data,
                        (const float *) src2->data,
                        out_x, dst_state,
                        src4 ? (float *) src4->data : nullptr,
                        cpy_d,
                        nr, n_t,
                        src0_s0, src0_s1, src1_s1);
            };
            if (src4) {
                if (fuse_silu) {
                    if (fuse_cpy) launch_nc4(std::true_type{}, std::true_type{}, std::true_type{});
                    else          launch_nc4(std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    if (fuse_cpy) launch_nc4(std::true_type{}, std::false_type{}, std::true_type{});
                    else          launch_nc4(std::true_type{}, std::false_type{}, std::false_type{});
                }
            } else {
                if (fuse_silu) {
                    if (fuse_cpy) launch_nc4(std::false_type{}, std::true_type{}, std::true_type{});
                    else          launch_nc4(std::false_type{}, std::true_type{}, std::false_type{});
                } else {
                    if (fuse_cpy) launch_nc4(std::false_type{}, std::false_type{}, std::true_type{});
                    else          launch_nc4(std::false_type{}, std::false_type{}, std::false_type{});
                }
            }
            return;
        }

        GGML_ASSERT(silu_dst == nullptr && state_cpy_dst == nullptr);
        if (src4) {
            ssm_conv_single_seq_f32<split_n_t, true><<<token_grid, block_dims, 0, ctx.stream()>>>(
                    (const float *) src0->data,
                    (const float *) src1->data,
                    (const float *) src2->data,
                    dst_x, dst_state, (float *)src4->data,
                    nc, nr, n_t,
                    src0_s0, src0_s1, src1_s1);
        } else {
            ssm_conv_single_seq_f32<split_n_t, false><<<token_grid, block_dims, 0, ctx.stream()>>>(
                    (const float *) src0->data,
                    (const float *) src1->data,
                    (const float *) src2->data,
                    dst_x, dst_state, nullptr,
                    nc, nr, n_t,
                    src0_s0, src0_s1, src1_s1);
        }
        return;
    }

    GGML_ASSERT(silu_dst == nullptr && state_cpy_dst == nullptr);

    if (n_kv > 1) {
        const dim3 init_grid(row_grid.x, n_kv, 1);
        if (nc == 4) {
            ssm_conv_init_states_f32_nc4<<<init_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                dst_state,
                nr, n_kv);
        } else {
            ssm_conv_init_states_f32<<<init_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                dst_state,
                nc, nr, n_kv);
        }

        // Fast path for multi-sequence decode-like batches:
        // one token per unique sequence, no copy-to-multiple-sequences routing.
        ggml_cuda_pool_alloc<int32_t> seq_ids(ctx.pool(), n_t);
        ggml_cuda_pool_alloc<int32_t> seq_seen(ctx.pool(), n_kv);
        int32_t fast_path_ok = 1;
        fast_path_ok_d.alloc(1);

        CUDA_CHECK(cudaMemsetAsync(seq_seen.get(), 0, n_kv * sizeof(int32_t), ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(fast_path_ok_d.get(), &fast_path_ok, sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

        constexpr int seq_map_block_size = 256;
        const dim3 seq_map_grid((n_t + seq_map_block_size - 1) / seq_map_block_size, 1, 1);
        ssm_conv_validate_unique_seq_map<<<seq_map_grid, seq_map_block_size, 0, ctx.stream()>>>(
            (const int32_t *) src3->data,
            seq_ids.get(),
            seq_seen.get(),
            fast_path_ok_d.get(),
            n_t,
            n_kv,
            src3->nb[1] / sizeof(int32_t));
        CUDA_CHECK(cudaGetLastError());
        multi_seq_fast_path_ok = fast_path_ok_d.get();

        const dim3 token_grid(row_grid.x, n_t, 1);
        if (nc == 4) {
            ssm_conv_multi_seq_unique_f32_kernel_nc4<<<token_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                seq_ids.get(),
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nr, n_t,
                src1->nb[1] / sizeof(float));
        } else {
            ssm_conv_multi_seq_unique_f32_kernel<<<token_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                seq_ids.get(),
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nc, nr, n_t,
                src1->nb[1] / sizeof(float));
        }
    }

    if (nc == 4) {
        if (n_kv > 1) {
            ssm_conv_f32_kernel_nc4<true><<<row_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                (const int32_t *) src3->data,
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nr, n_t, n_kv,
                src1->nb[1] / sizeof(float),
                src3->nb[1] / sizeof(int32_t));
        } else {
            ssm_conv_f32_kernel_nc4<false><<<row_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                (const int32_t *) src3->data,
                nullptr,
                dst_x,
                dst_state,
                nr, n_t, n_kv,
                src1->nb[1] / sizeof(float),
                src3->nb[1] / sizeof(int32_t));
        }
    } else {
        ssm_conv_f32_kernel<<<row_grid, block_dims, 0, ctx.stream()>>>(
            (const float *) src0->data,
            (const float *) src1->data,
            (const float *) src2->data,
            (const int32_t *) src3->data,
            multi_seq_fast_path_ok,
            dst_x,
            dst_state,
            nc, nr, n_t, n_kv,
            src1->nb[1] / sizeof(float),
            src3->nb[1] / sizeof(int32_t));
    }
}
