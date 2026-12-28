#include "indexer_topk.cuh"
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include "mmq.cuh"
#include "quantize.cuh"
#include "convert.cuh"
#include "argsort.cuh"
#include "mma_new.cuh"

template <typename mask_t>
static __device__ __forceinline__ float indexer_mask_value(const mask_t * m, int col) {
    return (float)m[col];
}

template <>
__device__ __forceinline__ float indexer_mask_value(const int * m, int col) {
    return col < *m ? 0.0f : -INFINITY;
}

template <typename kq_t, typename mask_t>
static __global__ void k_fused_relu_mul_sum_rows(const kq_t * __restrict__ kq, const float * __restrict__ w, const mask_t * __restrict__ m, float * __restrict__ dst, const int ncols, const int nhead, size_t nbm) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    int64_t step = ncols*nhead;
    auto this_w  = w + blockIdx.x*nhead;
    auto this_m  = (const mask_t *)((const char *)m + nbm*row);

    for (int i = col; i < ncols; i += blockDim.x) {
        float sum = indexer_mask_value(this_m, i);
        auto this_kq = kq + blockIdx.x * step;
        for (int head = 0; head < nhead; ++head) {
            float relu = (float)this_kq[i];
            relu = relu > 0.0f ? relu : 0.0f;
            sum += relu * this_w[head];
            this_kq += ncols;
        }
        dst[ncols*row + i] = sum;
    }
}

template <typename kq_t, typename mask_t>
static __global__ void k_fused_relu_mul_sum_rows_2(const kq_t * __restrict__ kq, const float * __restrict__ w, const mask_t * __restrict__ m, float * __restrict__ dst, const int ncols, const int nhead, size_t nbm) {
    const int row = blockIdx.x;
    const int col = blockIdx.y*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }

    int64_t step = ncols*nhead;
    auto this_w  = w + blockIdx.x*nhead;
    auto this_m  = (const mask_t *)((const char *)m + nbm*row);

    float sum = indexer_mask_value(this_m, col);
    auto this_kq = kq + row * step;
    for (int head = 0; head < nhead; ++head) {
        float relu = (float)this_kq[col];
        relu = relu > 0.0f ? relu : 0.0f;
        sum += relu * this_w[head];
        this_kq += ncols;
    }
    dst[ncols*row + col] = sum;
}

template <typename kq_t, typename mask_t>
static __global__ void k_fused_relu_mul_sum_rows_3(const kq_t * __restrict__ kq, const float * __restrict__ w, const mask_t * __restrict__ m,
        const int * __restrict__ cell_idx, float * __restrict__ dst, const int ncols, int ncols_kq, const int nhead, size_t nbm) {
    const int row = blockIdx.x;
    const int col = blockIdx.y*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }

    int64_t step = ncols_kq*nhead;
    auto this_w  = w + blockIdx.x*nhead;
    auto this_m  = (const mask_t *)((const char *)m + nbm*row);

    int col_kq = cell_idx[col];

    float sum = indexer_mask_value(this_m, col);
    auto this_kq = kq + row * step;
    for (int head = 0; head < nhead; ++head) {
        float relu = (float)this_kq[col_kq];
        relu = relu > 0.0f ? relu : 0.0f;
        sum += relu * this_w[head];
        this_kq += ncols_kq;
    }
    dst[ncols*row + col] = sum;
}

template <bool k_q8_0, typename mask_t, bool blocks>
static __global__ void __launch_bounds__(8*WARP_SIZE, 2) k_indexer_score(const half2 * __restrict__ q, const char * __restrict__ k,
        const float * __restrict__ w, const mask_t * __restrict__ m, float * __restrict__ dst,
        const size_t nbk1, const size_t nbm, const int ncols, const int nrows, const int nhead, const int rows_per_block,
        const int ratio_arg, const int ntok_arg, const int nkcol_arg) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps   = 8;
    constexpr int D2       = 64;
    constexpr int D2_pad   = D2 + 4;
    constexpr int nc_warp  = WARP_SIZE;
    constexpr int nc_pad   = nc_warp + 8;
    constexpr int max_head = 64;

    __shared__ half2 q_s[max_head][D2_pad];
    __shared__ float kq_s[nwarps][tile_A::I][nc_pad];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    const int col0 = blockIdx.x*nwarps*nc_warp + warp*nc_warp;
    const int ratio = blocks ? ratio_arg : 1;
    const int ntok  = ntok_arg;
    const int nkcol = blocks ? nkcol_arg : ncols;

    for (int i = ntok*nhead*D2_pad + tid; i < max_head*D2_pad; i += nwarps*WARP_SIZE) {
        ((half2 *)q_s)[i] = make_half2(0.0f, 0.0f);
    }

    tile_B B[nc_warp/tile_B::I][D2/tile_B::J];
#pragma unroll
    for (int n = 0; n < nc_warp/tile_B::I; ++n) {
        const int col = col0 + n*tile_B::I + tile_B::get_i(0);
        if (col >= nkcol) {
            continue;
        }
        const char * k_row = k + col*nbk1;
#pragma unroll
        for (int ks = 0; ks < D2/tile_B::J; ++ks) {
#pragma unroll
            for (int l = 0; l < tile_B::ne; ++l) {
                const int i2 = ks*tile_B::J + tile_B::get_j(l);
                if constexpr (k_q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *)k_row + i2/(QK8_0/2);
                    const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0/2)];
                    B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                } else {
                    B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                }
            }
        }
    }

    const int col = col0 + lane;
    const int row_end = min(nrows, (blockIdx.y + 1)*rows_per_block);
    for (int row = blockIdx.y*rows_per_block; row < row_end; row += ntok) {
        const int nt = ntok > 1 ? min(ntok, row_end - row) : 1;
        __syncthreads();
        const int4 * q_row = (const int4 *)(q + (size_t)row*nhead*D2);
        for (int i = tid; i < nt*nhead*D2/4; i += nwarps*WARP_SIZE) {
            *(int4 *)&q_s[i/(D2/4)][4*(i%(D2/4))] = q_row[i];
        }
        __syncthreads();

        auto this_m = (const mask_t *)((const char *)m + nbm*row);
        float sum = !blocks && ntok == 1 && col < ncols ? indexer_mask_value(this_m, col) : 0.0f;
        if constexpr (!blocks && std::is_same_v<mask_t, int>) {
            if (ntok == 1) {
                if (col0 >= *this_m) {
                    if (col < ncols) {
                        dst[(size_t)ncols*row + col] = sum;
                    }
                    continue;
                }
            } else {
                int max_vis = 0;
                for (int t = 0; t < nt; ++t) {
                    const int v = *(const int *)((const char *)m + nbm*(row + t));
                    if (v > max_vis) max_vis = v;
                }
                if (col0 >= max_vis) {
                    if (col < ncols) {
                        for (int t = 0; t < nt; ++t) {
                            dst[(size_t)ncols*(row + t) + col] = -INFINITY;
                        }
                    }
                    continue;
                }
            }
        }
        const float * this_w = w + nhead*row;
        for (int h0 = 0; h0 < nt*nhead; h0 += tile_A::I) {
            tile_C C[nc_warp/tile_B::I];
#pragma unroll
            for (int ks = 0; ks < D2/tile_A::J; ++ks) {
                tile_A A;
                load_ldmatrix(A, &q_s[h0][ks*tile_A::J], D2_pad);
#pragma unroll
                for (int n = 0; n < nc_warp/tile_B::I; ++n) {
                    mma(C[n], A, B[n][ks]);
                }
            }
#pragma unroll
            for (int n = 0; n < nc_warp/tile_B::I; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; l += 2) {
                    *(float2 *)&kq_s[warp][tile_C::get_i(l)][n*tile_B::I + tile_C::get_j(l)] = make_float2(C[n].x[l], C[n].x[l + 1]);
                }
            }
            __syncwarp();
            if (ntok == 1) {
                const int nh = min(tile_A::I, nhead - h0);
                for (int h = 0; h < nh; ++h) {
                    float relu = kq_s[warp][h][lane];
                    relu = relu > 0.0f ? relu : 0.0f;
                    sum += relu * this_w[h0 + h];
                }
            } else {
                for (int t = 0; t < nt; ++t) {
                    float s = 0.0f;
                    for (int h = 0; h < nhead; ++h) {
                        float relu = kq_s[warp][t*nhead + h][lane];
                        relu = relu > 0.0f ? relu : 0.0f;
                        s += relu * this_w[t*nhead + h];
                    }
                    if constexpr (blocks) {
                        kq_s[warp][t][lane] = s;
                    } else if (col < ncols) {
                        auto t_m = (const mask_t *)((const char *)m + nbm*(row + t));
                        dst[(size_t)ncols*(row + t) + col] = indexer_mask_value(t_m, col) + s;
                    }
                }
            }
            __syncwarp();
        }
        if constexpr (blocks) {
            if (ntok == 1) {
                kq_s[warp][0][lane] = sum;
            }
            __syncwarp();
            for (int t = 0; t < nt; ++t) {
                auto t_m = (const mask_t *)((const char *)m + nbm*(row + t));
                float * t_dst = dst + (size_t)ncols*(row + t);
                for (int i = lane; i < nc_warp*ratio; i += WARP_SIZE) {
                    const int cell = col0*ratio + i;
                    if (cell < ncols) {
                        t_dst[cell] = indexer_mask_value(t_m, cell) + kq_s[warp][t][i/ratio];
                    }
                }
            }
        } else if (ntok == 1 && col < ncols) {
            dst[(size_t)ncols*row + col] = sum;
        }
    }
#else
    GGML_UNUSED(q); GGML_UNUSED(k); GGML_UNUSED(w); GGML_UNUSED(m); GGML_UNUSED(dst);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(nhead); GGML_UNUSED(rows_per_block);
    GGML_UNUSED(ratio_arg); GGML_UNUSED(ntok_arg); GGML_UNUSED(nkcol_arg);
    NO_DEVICE_CODE;
#endif // INT8_MMA_AVAILABLE
}

static constexpr int indexer_score_rows_per_block = 32;

template <typename mask_t>
static void indexer_score_cuda(const half2 * q, const ggml_tensor * k, const float * w, const mask_t * m,
        float * dst, size_t nbm, int ncols, int nrows, int nhead, int ratio, cudaStream_t stream) {
    constexpr int nwarps = 8;
    const int nkcol = k->ne[1];
    const int ntok = (nrows > 1 && 16 % nhead == 0 && nhead < 16) ? 16 / nhead : 1;
    const int rows_per_block = (ratio == 1 && ntok > 1) ? 64 : indexer_score_rows_per_block;
    const dim3 grid((nkcol + nwarps*WARP_SIZE - 1)/(nwarps*WARP_SIZE), (nrows + rows_per_block - 1)/rows_per_block, 1);
    const dim3 block(WARP_SIZE, nwarps, 1);
    if (ratio > 1) {
        if (k->type == GGML_TYPE_Q8_0) {
            k_indexer_score<true, mask_t, true><<<grid, block, 0, stream>>>(q, (const char *)k->data, w, m, dst, k->nb[1], nbm, ncols, nrows, nhead, rows_per_block, ratio, ntok, nkcol);
        } else {
            k_indexer_score<false, mask_t, true><<<grid, block, 0, stream>>>(q, (const char *)k->data, w, m, dst, k->nb[1], nbm, ncols, nrows, nhead, rows_per_block, ratio, ntok, nkcol);
        }
    } else if (k->type == GGML_TYPE_Q8_0) {
        k_indexer_score<true, mask_t, false><<<grid, block, 0, stream>>>(q, (const char *)k->data, w, m, dst, k->nb[1], nbm, ncols, nrows, nhead, rows_per_block, 1, ntok, nkcol);
    } else {
        k_indexer_score<false, mask_t, false><<<grid, block, 0, stream>>>(q, (const char *)k->data, w, m, dst, k->nb[1], nbm, ncols, nrows, nhead, rows_per_block, 1, ntok, nkcol);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void k_copy_topk(const int * __restrict__ sorted, int * dst, const int ncols, const int n_top_k) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    sorted += int64_t(ncols)*row;
    dst    += int64_t(n_top_k)*row;
    for (int i = col; i < n_top_k; i += blockDim.x) {
        dst[i] = sorted[i];
    }
}

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint32_t topk_float_to_key(float x) {
    const uint32_t b = __float_as_uint(x) == 0x80000000u ? 0u : __float_as_uint(x);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}

static __device__ __forceinline__ float topk_key_to_float(uint32_t k) {
    const uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(k ^ mask);
}

template <int block_size>
static __device__ __forceinline__ int topk_block_exclusive_sum(int v, int * scratch, int & total) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    int sum = v;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        const int t = __shfl_up_sync(0xffffffff, sum, offset, WARP_SIZE);
        if (lane >= offset) sum += t;
    }
    if (lane == WARP_SIZE - 1) scratch[warp] = sum;
    __syncthreads();
    int before = 0;
    total = 0;
#pragma unroll
    for (int w = 0; w < block_size/WARP_SIZE; ++w) {
        const int s = scratch[w];
        before += w < warp ? s : 0;
        total  += s;
    }
    __syncthreads();
    return before + sum - v;
}

// radix select of the k largest values per row, sorted by value (-0 equal to +0), lower column first on ties
template <int block_size>
static __global__ void k_topk_select(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int dst_stride, const int k, const int P) {
    constexpr int nbins = 256;
    constexpr int unroll = 4;
    extern __shared__ uint64_t sel[];

    const int tid = threadIdx.x;
    x   += int64_t(ncols)*blockIdx.x;
    dst += int64_t(dst_stride)*blockIdx.x;

    __shared__ int hist[nbins];
    __shared__ int scratch[block_size/WARP_SIZE];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;
    __shared__ int s_done;

    uint32_t prefix = 0, prefix_mask = 0;
    int rank = k;
    for (int shift = 32 - 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < nbins; i += block_size) hist[i] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < ncols; i0 += unroll*block_size) {
            uint32_t key[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                const int i = i0 + u*block_size + tid;
                key[u] = i < ncols ? topk_float_to_key(x[i]) : 0;
            }
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                const int i = i0 + u*block_size + tid;
                if (i < ncols && (key[u] & prefix_mask) == prefix) atomicAdd(&hist[(key[u] >> shift) & (nbins - 1)], 1);
            }
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            int local[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { local[j] = hist[nbins - 1 - 8*tid - j]; sum += local[j]; }
            int incl = sum;
#pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
                const int t = __shfl_up_sync(0xffffffff, incl, offset, WARP_SIZE);
                if (tid >= offset) incl += t;
            }
            int owner = incl >= rank ? tid : WARP_SIZE - 1;
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
                owner = min(owner, __shfl_xor_sync(0xffffffff, owner, offset, WARP_SIZE));
            }
            if (tid == owner) {
                int above = incl - sum, j = 0;
                for (; j < 7 && above + local[j] < rank; ++j) above += local[j];
                s_prefix = prefix | ((uint32_t)(nbins - 1 - 8*tid - j) << shift);
                s_rank   = rank - above;
                s_done   = (local[j] == s_rank) ? 1 : 0;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        rank   = s_rank;
        prefix_mask |= (uint32_t)(nbins - 1) << shift;
        if (s_done) break;
    }

    // prefix is now the key of the smallest selected value, and rank values equal to it are taken
    for (int i = k + tid; i < P; i += block_size) sel[i] = 0;
    int n_eq = 0, n_out = 0;
    for (int i0 = 0; i0 < ncols; i0 += unroll*block_size) {
        uint32_t key[unroll];
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            const int i = i0 + u*block_size + tid;
            key[u] = i < ncols ? topk_float_to_key(x[i]) : 0;
        }
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            const int i = i0 + u*block_size + tid;
            const bool gt = i < ncols && key[u] >  prefix;
            const bool eq = i < ncols && key[u] == prefix;
            int total;
            const int before = topk_block_exclusive_sum<block_size>((int(gt) << 16) | int(eq), scratch, total);
            const int eq_left = max(rank - n_eq, 0);
            if (gt || (eq && (before & 0xffff) < eq_left)) {
                sel[n_out + (before >> 16) + min(before & 0xffff, eq_left)] = (uint64_t(key[u]) << 32) | uint32_t(~i);
            }
            n_out += (total >> 16) + min(total & 0xffff, eq_left);
            n_eq  += total & 0xffff;
        }
    }

    for (int size = 2; size <= P; size *= 2) {
        for (int stride = size/2; stride > 0; stride /= 2) {
            __syncthreads();
            for (int i = tid; i < P/2; i += block_size) {
                const int lo = 2*i - (i & (stride - 1));
                const int hi = lo + stride;
                const uint64_t a = sel[lo], b = sel[hi];
                if ((a < b) == ((lo & size) == 0)) { sel[lo] = b; sel[hi] = a; }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += block_size) dst[i] = ~uint32_t(sel[i]);
}

#endif

bool ggml_cuda_select_top_k(const float * score, int * dst, int ncols, int nrows, int dst_stride, int n_top_k, cudaStream_t stream) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    constexpr int max_sorted = 4096; // P*8 bytes of shared memory (<= 32 KiB)
    if (nrows <= 0 || n_top_k <= 0 || n_top_k > ncols || n_top_k > max_sorted) {
        return false;
    }
    int P = 1;
    while (P < n_top_k) P *= 2;
    if (P > max_sorted) {
        return false;
    }
    k_topk_select<512><<<nrows, 512, P*sizeof(uint64_t), stream>>>(score, dst, ncols, dst_stride, n_top_k, P);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(score); GGML_UNUSED(dst); GGML_UNUSED(ncols); GGML_UNUSED(nrows);
    GGML_UNUSED(dst_stride); GGML_UNUSED(n_top_k); GGML_UNUSED(stream);
    return false;
#endif
}

// ============================================================================
// DoSA++ Sparse Indexer Acceleration (Query Folding + 4-Query Pooling +
// 1 Shared Candidate Gather & Exact Multi-Head ReLU Rerank)
// Opt-in via ESE_INDEXER_DOSA_PP=1 / --dosa-pp for long contexts (n_kv >= 16384).
// ============================================================================
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)

static bool dosa_pp_fast_enabled() {
    const char * e = std::getenv("ESE_INDEXER_DOSA_PP_FAST");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

static bool dosa_pp_enabled() {
    if (dosa_pp_fast_enabled()) {
        return true;
    }
    const char * e = std::getenv("ESE_INDEXER_DOSA_PP");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

static int dosa_pp_min_kv() {
    const char * e = std::getenv("ESE_INDEXER_DOSA_PP_MIN_KV");
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 512) return v;
    }
    return 16384;
}

static int dosa_pp_cand_mult() {
    const char * e = std::getenv("ESE_INDEXER_DOSA_PP_CAND_MULT");
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 2 && v <= 16) return v;
    }
    return 3;
}

static bool dosa_pp_allow_decode() {
    const char * e = std::getenv("ESE_INDEXER_DOSA_PP_DECODE");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

// Stage 1: Sample P=128 strided visible probe keys, measure empirical head ReLU
// activation rates across top-16 probes, and fold nhead queries into n_clusters
// compact folded vectors (1 for H<=8, 2 for H<=64 — packing 8-16 queries per MMA tile).
template <bool k_q8_0, typename mask_t>
static __global__ void k_dosa_pp_query_fold(
        const half2 * __restrict__ q,
        const char  * __restrict__ k,
        const float * __restrict__ w,
        const mask_t * __restrict__ m,
        half2 * __restrict__ q_fold,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nhead,
        const int n_clusters) {
    constexpr int D2 = 64;
    constexpr int P  = 128;
    constexpr int TOP_P = 16;

    __shared__ half2    q_s[64][D2];
    __shared__ float    w_s[64];
    __shared__ float    p_score[P];
    __shared__ uint64_t p_mask[P];
    __shared__ int      p_top_cnt[64];
    __shared__ int      p_valid_top;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int row  = blockIdx.x;

    const int4 * q_row = (const int4 *)(q + (size_t)row * nhead * D2);
    for (int i = tid; i < nhead * (D2 / 4); i += 256) {
        *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_row[i];
    }
    if (tid < nhead) {
        w_s[tid] = w[(size_t)row * nhead + tid];
        p_top_cnt[tid] = 0;
    }
    if (tid == 0) {
        p_valid_top = 0;
    }
    __syncthreads();

    auto this_m = (const mask_t *)((const char *)m + nbm * row);
    int probe_lim = ncols;
    if constexpr (std::is_same_v<mask_t, int>) {
        const int vis = *this_m;
        probe_lim = vis > 0 ? (vis < ncols ? vis : ncols) : 1;
    }

    const int i2_0 = 2 * lane;
    const int i2_1 = 2 * lane + 1;

    for (int p = warp; p < P; p += 8) {
        const int col = (int)(((int64_t)p * probe_lim) / P);
        const float mv = indexer_mask_value(this_m, col);
        if (isinf(mv) && mv < 0.0f) {
            if (lane == 0) {
                p_score[p] = -INFINITY;
                p_mask[p]  = 0ULL;
            }
            continue;
        }
        float2 k0f, k1f;
        const char * k_row = k + (size_t)col * nbk1;
        if constexpr (k_q8_0) {
            const block_q8_0 * b = (const block_q8_0 *)k_row + (lane >> 3);
            const int sub = (lane & 7) * 2;
            const char2 c0 = ((const char2 *)b->qs)[sub];
            const char2 c1 = ((const char2 *)b->qs)[sub + 1];
            const float d  = __half2float(b->d);
            k0f = make_float2(c0.x * d, c0.y * d);
            k1f = make_float2(c1.x * d, c1.y * d);
        } else {
            const half2 * kr = (const half2 *)k_row;
            k0f = __half22float2(kr[i2_0]);
            k1f = __half22float2(kr[i2_1]);
        }

        float score_p = mv;
        uint64_t pos_mask = 0ULL;
        for (int h = 0; h < nhead; ++h) {
            const float2 q0 = __half22float2(q_s[h][i2_0]);
            const float2 q1 = __half22float2(q_s[h][i2_1]);
            float dot = q0.x * k0f.x + q0.y * k0f.y + q1.x * k1f.x + q1.y * k1f.y;
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off, WARP_SIZE);
            }
            if (lane == 0 && dot > 0.0f) {
                pos_mask |= (1ULL << h);
                score_p  += dot * w_s[h];
            }
        }
        if (lane == 0) {
            p_score[p] = score_p;
            p_mask[p]  = pos_mask;
        }
    }
    __syncthreads();

    // Rank all P=128 probes (first 128 threads) and tally active head frequencies on top-16.
    if (tid < P) {
        const float my_s = p_score[tid];
        if (!(isinf(my_s) && my_s < 0.0f)) {
            int higher = 0;
            for (int j = 0; j < P; ++j) {
                const float sj = p_score[j];
                if (sj > my_s || (sj == my_s && j < tid)) {
                    ++higher;
                }
            }
            if (higher < TOP_P) {
                atomicAdd(&p_valid_top, 1);
                const uint64_t pm = p_mask[tid];
                for (int h = 0; h < nhead; ++h) {
                    if ((pm >> h) & 1ULL) {
                        atomicAdd(&p_top_cnt[h], 1);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int n_valid = p_valid_top;
    const float denom = n_valid > 0 ? float(n_valid) + 1.0f : 2.0f;
    // Reuse w_s[h] to store effective folding weight w_h * p_h
    if (tid < nhead) {
        const float ph = n_valid > 0 ? (float(p_top_cnt[tid]) + 0.5f) / denom : 0.5f;
        w_s[tid] *= ph;
    }
    __syncthreads();

    // Fold heads per cluster c in [0, n_clusters) into q_fold[row, c, 0..63]
    for (int idx = tid; idx < n_clusters * D2; idx += 256) {
        const int c  = idx / D2;
        const int d2 = idx % D2;
        const int h_beg = (c * nhead) / n_clusters;
        const int h_end = ((c + 1) * nhead) / n_clusters;
        float2 acc = make_float2(0.0f, 0.0f);
        for (int h = h_beg; h < h_end; ++h) {
            const float a = w_s[h];
            const float2 qv = __half22float2(q_s[h][d2]);
            acc.x += a * qv.x;
            acc.y += a * qv.y;
        }
        q_fold[(size_t)(row * n_clusters + c) * D2 + d2] = __float22half2_rn(acc);
    }
}

// Stage 2a: Fast coarse scan over all n_kv keys using packed 16x8 MMA over folded queries
// with Q_GROUP-query max-pooling (Q_GROUP = 4 for prefill, 1 for decode).
template <bool k_q8_0, typename mask_t, int Q_GROUP, int N_CLUSTERS>
static __global__ void __launch_bounds__(8 * WARP_SIZE, 2) k_dosa_pp_coarse_score(
        const half2  * __restrict__ q_fold,
        const char   * __restrict__ k,
        const mask_t * __restrict__ m,
        float        * __restrict__ coarse_dst,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nrows,
        const int rows_per_block) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps  = 8;
    constexpr int D2      = 64;
    constexpr int D2_pad  = D2 + 4;
    constexpr int nc_warp = WARP_SIZE;
    constexpr int nc_pad  = nc_warp + 8;
    constexpr int nt_step = 16 / N_CLUSTERS; // 16 for C=1, 8 for C=2, 4 for C=4

    __shared__ half2 q_s[16][D2_pad];
    __shared__ float kq_s[nwarps][16][nc_pad];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int col0 = blockIdx.x * nwarps * nc_warp + warp * nc_warp;
    const int col  = col0 + lane;

    // Load 32 keys per warp into tile_B registers ONCE, amortized across rows_per_block queries!
    tile_B B[nc_warp / tile_B::I][D2 / tile_B::J];
#pragma unroll
    for (int n = 0; n < nc_warp / tile_B::I; ++n) {
        const int c = col0 + n * tile_B::I + tile_B::get_i(0);
        if (c >= ncols) {
#pragma unroll
            for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    B[n][ks].x[l] = make_half2(0.0f, 0.0f);
                }
            }
            continue;
        }
        const char * k_row = k + (size_t)c * nbk1;
#pragma unroll
        for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
            for (int l = 0; l < tile_B::ne; ++l) {
                const int i2 = ks * tile_B::J + tile_B::get_j(l);
                if constexpr (k_q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *)k_row + i2 / (QK8_0 / 2);
                    const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0 / 2)];
                    B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                } else {
                    B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                }
            }
        }
    }

    const int row_beg = blockIdx.y * rows_per_block;
    const int row_end = min(nrows, row_beg + rows_per_block);

    for (int row = row_beg; row < row_end; row += nt_step) {
        const int nt = min(nt_step, row_end - row);

        if constexpr (std::is_same_v<mask_t, int>) {
            int max_vis = 0;
            for (int t = 0; t < nt; ++t) {
                const int v = *(const int *)((const char *)m + nbm * (row + t));
                if (v > max_vis) max_vis = v;
            }
            if (col0 >= max_vis) {
                if (col < ncols) {
                    const int ng = (nt + Q_GROUP - 1) / Q_GROUP;
                    const int g0 = row / Q_GROUP;
                    for (int g = 0; g < ng; ++g) {
                        coarse_dst[(size_t)(g0 + g) * ncols + col] = -INFINITY;
                    }
                }
                continue;
            }
        }

        __syncthreads();
        const int n_qrows = nt * N_CLUSTERS;
        const int4 * q_src = (const int4 *)(q_fold + (size_t)row * N_CLUSTERS * D2);
        for (int i = tid; i < n_qrows * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_src[i];
        }
        for (int i = n_qrows * (D2 / 4) + tid; i < 16 * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        tile_C C[nc_warp / tile_B::I];
#pragma unroll
        for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
            tile_A A;
            load_ldmatrix(A, &q_s[0][ks * tile_A::J], D2_pad);
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                mma(C[n], A, B[n][ks]);
            }
        }
#pragma unroll
        for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; l += 2) {
                *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                    make_float2(C[n].x[l], C[n].x[l + 1]);
            }
        }
        __syncwarp();

        if (col < ncols) {
            const int ng = (nt + Q_GROUP - 1) / Q_GROUP;
            const int g0 = row / Q_GROUP;
            for (int g = 0; g < ng; ++g) {
                float best = -INFINITY;
                const int u_end = min(Q_GROUP, nt - g * Q_GROUP);
                for (int u = 0; u < u_end; ++u) {
                    const int t = g * Q_GROUP + u;
                    auto t_m = (const mask_t *)((const char *)m + nbm * (row + t));
                    const float mv = indexer_mask_value(t_m, col);
                    float s = 0.0f;
                    if constexpr (N_CLUSTERS == 1) {
                        s = kq_s[warp][t][lane];
                    } else {
                        float lin = 0.0f;
#pragma unroll
                        for (int c = 0; c < N_CLUSTERS; ++c) {
                            const float v = kq_s[warp][t * N_CLUSTERS + c][lane];
                            s   += v > 0.0f ? v : 0.0f;
                            lin += v;
                        }
                        s += 1e-4f * lin;
                    }
                    const float tot = mv + s;
                    if (tot > best) best = tot;
                }
                coarse_dst[(size_t)(g0 + g) * ncols + col] = best;
            }
        }
        __syncwarp();
    }
#else
    GGML_UNUSED(q_fold); GGML_UNUSED(k); GGML_UNUSED(m); GGML_UNUSED(coarse_dst);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(rows_per_block);
    NO_DEVICE_CODE;
#endif
}

// Stage 2b: Pool-free unsorted radix top-M candidate selector for arbitrary M_cand
// (zero candidate shared memory, no bitonic sort overhead).
template <int block_size>
static __global__ void k_dosa_pp_coarse_select(
        const float * __restrict__ x,
        int         * __restrict__ cand_out,
        const int ncols,
        const int M_cand) {
    constexpr int nbins  = 256;
    constexpr int unroll = 4;

    const int tid = threadIdx.x;
    x        += (size_t)ncols * blockIdx.x;
    cand_out += (size_t)M_cand * blockIdx.x;

    __shared__ int      hist[nbins];
    __shared__ int      scratch[block_size / WARP_SIZE];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rank;
    __shared__ int      s_done;

    uint32_t prefix = 0, prefix_mask = 0;
    int rank = M_cand;
    for (int shift = 32 - 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < nbins; i += block_size) hist[i] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < ncols; i0 += unroll * block_size) {
            uint32_t key[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                const int i = i0 + u * block_size + tid;
                key[u] = i < ncols ? topk_float_to_key(x[i]) : 0;
            }
#pragma unroll
            for (int u = 0; u < unroll; ++u) {
                const int i = i0 + u * block_size + tid;
                if (i < ncols && (key[u] & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key[u] >> shift) & (nbins - 1)], 1);
                }
            }
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            int local[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local[j] = hist[nbins - 1 - 8 * tid - j];
                sum += local[j];
            }
            int incl = sum;
#pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
                const int t = __shfl_up_sync(0xffffffffu, incl, offset, WARP_SIZE);
                if (tid >= offset) incl += t;
            }
            int owner = incl >= rank ? tid : WARP_SIZE - 1;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                owner = min(owner, __shfl_xor_sync(0xffffffffu, owner, offset, WARP_SIZE));
            }
            if (tid == owner) {
                int above = incl - sum, j = 0;
                for (; j < 7 && above + local[j] < rank; ++j) above += local[j];
                s_prefix = prefix | ((uint32_t)(nbins - 1 - 8 * tid - j) << shift);
                s_rank   = rank - above;
                s_done   = (local[j] == s_rank) ? 1 : 0;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        rank   = s_rank;
        prefix_mask |= (uint32_t)(nbins - 1) << shift;
        if (s_done) break;
    }

    int n_eq = 0, n_out = 0;
    for (int i0 = 0; i0 < ncols; i0 += unroll * block_size) {
        uint32_t key[unroll];
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            const int i = i0 + u * block_size + tid;
            key[u] = i < ncols ? topk_float_to_key(x[i]) : 0;
        }
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            const int i = i0 + u * block_size + tid;
            const bool gt = i < ncols && key[u] > prefix;
            const bool eq = i < ncols && key[u] == prefix;
            int total;
            const int before = topk_block_exclusive_sum<block_size>((int(gt) << 16) | int(eq), scratch, total);
            const int eq_left = max(rank - n_eq, 0);
            if (gt || (eq && (before & 0xffff) < eq_left)) {
                const int pos = n_out + (before >> 16) + min(before & 0xffff, eq_left);
                if (pos < M_cand) {
                    cand_out[pos] = i;
                }
            }
            n_out += (total >> 16) + min(total & 0xffff, eq_left);
            n_eq  += total & 0xffff;
        }
    }
    for (int i = n_out + tid; i < M_cand; i += block_size) {
        cand_out[i] = -1;
    }
}

// Stage 3: 1 Shared Coalesced Candidate Gather per Q_GROUP queries + Exact Multi-Head ReLU Rerank!
template <bool k_q8_0, typename mask_t, int Q_GROUP>
static __global__ void __launch_bounds__(8 * WARP_SIZE, 2) k_dosa_pp_exact_rerank(
        const half2  * __restrict__ q,
        const char   * __restrict__ k,
        const float  * __restrict__ w,
        const mask_t * __restrict__ m,
        const int    * __restrict__ cand_ids,
        const int    * __restrict__ cand_counts,
        float        * __restrict__ rerank_dst,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nrows,
        const int nhead,
        const int M_cand) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps   = 8;
    constexpr int D2       = 64;
    constexpr int D2_pad   = D2 + 4;
    constexpr int nc_warp  = WARP_SIZE;
    constexpr int nc_pad   = nc_warp + 8;
    constexpr int max_head = 64;

    __shared__ half2 q_s[max_head][D2_pad];
    __shared__ float kq_s[nwarps][tile_A::I][nc_pad];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * WARP_SIZE + lane;
    const int g      = blockIdx.y;
    const int row0   = g * Q_GROUP;
    const int nt     = min(Q_GROUP, nrows - row0);
    const int c0     = blockIdx.x * nwarps * nc_warp + warp * nc_warp;
    const int c_lane = c0 + lane;
    const int * g_cands  = cand_ids + (size_t)g * M_cand;
    const int   g_cnt    = cand_counts != nullptr ? cand_counts[g] : M_cand;
    const int   block_c0 = blockIdx.x * nwarps * nc_warp;

    // Block-uniform early exit for unused slack blocks (all 256 threads exit together — zero __syncthreads deadlock!)
    if (block_c0 >= g_cnt) {
        if (c_lane < M_cand) {
            for (int u = 0; u < nt; ++u) {
                rerank_dst[(size_t)(row0 + u) * M_cand + c_lane] = -INFINITY;
            }
        }
        return;
    }

    // 1 Shared Gather of 32 candidate keys per warp into tile_B registers (reused across all nt queries!)
    tile_B B[nc_warp / tile_B::I][D2 / tile_B::J];
#pragma unroll
    for (int n = 0; n < nc_warp / tile_B::I; ++n) {
        const int c_pos = c0 + n * tile_B::I + tile_B::get_i(0);
        const int oc    = c_pos < g_cnt ? g_cands[c_pos] : -1;
        if (oc < 0 || oc >= ncols) {
#pragma unroll
            for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    B[n][ks].x[l] = make_half2(0.0f, 0.0f);
                }
            }
            continue;
        }
        const char * k_row = k + (size_t)oc * nbk1;
#pragma unroll
        for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
            for (int l = 0; l < tile_B::ne; ++l) {
                const int i2 = ks * tile_B::J + tile_B::get_j(l);
                if constexpr (k_q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *)k_row + i2 / (QK8_0 / 2);
                    const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0 / 2)];
                    B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                } else {
                    B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                }
            }
        }
    }

    const int my_oc = (c_lane < g_cnt) ? g_cands[c_lane] : -1;
    const bool valid_lane = (c_lane < g_cnt) && (my_oc >= 0) && (my_oc < ncols);

    // Fast packed path when all nt * nhead rows fit inside 1 single 16-row tile_A (e.g. Qwen4 H=4, Q_GROUP=4!)
    if (nt * nhead <= tile_A::I) {
        const int total_rows = nt * nhead;
        const int4 * q_row = (const int4 *)(q + (size_t)row0 * nhead * D2);
        for (int i = tid; i < total_rows * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_row[i];
        }
        for (int i = total_rows * (D2 / 4) + tid; i < tile_A::I * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        tile_C C[nc_warp / tile_B::I];
#pragma unroll
        for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
            tile_A A;
            load_ldmatrix(A, &q_s[0][ks * tile_A::J], D2_pad);
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                mma(C[n], A, B[n][ks]);
            }
        }
#pragma unroll
        for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; l += 2) {
                *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                    make_float2(C[n].x[l], C[n].x[l + 1]);
            }
        }
        __syncwarp();

        if (c_lane < M_cand) {
            const float * this_w = w + (size_t)row0 * nhead;
            for (int u = 0; u < nt; ++u) {
                float out_v = -INFINITY;
                if (valid_lane) {
                    auto t_m = (const mask_t *)((const char *)m + nbm * (row0 + u));
                    float sum = indexer_mask_value(t_m, my_oc);
                    for (int h = 0; h < nhead; ++h) {
                        const float v = kq_s[warp][u * nhead + h][lane];
                        sum += (v > 0.0f ? v : 0.0f) * this_w[u * nhead + h];
                    }
                    out_v = sum;
                }
                rerank_dst[(size_t)(row0 + u) * M_cand + c_lane] = out_v;
            }
        }
        return;
    }

    // General path (H=8..64): reuse B[n][ks] across all nt queries in group!
    for (int i = nhead * (D2 / 4) + tid; i < max_head * (D2 / 4); i += nwarps * WARP_SIZE) {
        *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
    }
    for (int u = 0; u < nt; ++u) {
        const int r = row0 + u;
        __syncthreads();
        const int4 * q_row = (const int4 *)(q + (size_t)r * nhead * D2);
        for (int i = tid; i < nhead * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_row[i];
        }
        __syncthreads();

        auto this_m = (const mask_t *)((const char *)m + nbm * r);
        const float * this_w = w + (size_t)r * nhead;
        float sum = valid_lane ? indexer_mask_value(this_m, my_oc) : -INFINITY;

        for (int h0 = 0; h0 < nhead; h0 += tile_A::I) {
            tile_C C[nc_warp / tile_B::I];
#pragma unroll
            for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
                tile_A A;
                load_ldmatrix(A, &q_s[h0][ks * tile_A::J], D2_pad);
#pragma unroll
                for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                    mma(C[n], A, B[n][ks]);
                }
            }
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; l += 2) {
                    *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                        make_float2(C[n].x[l], C[n].x[l + 1]);
                }
            }
            __syncwarp();
            const int nh = min(tile_A::I, nhead - h0);
            for (int h = 0; h < nh; ++h) {
                const float v = kq_s[warp][h][lane];
                sum += (v > 0.0f ? v : 0.0f) * this_w[h0 + h];
            }
            __syncwarp();
        }
        if (c_lane < M_cand) {
            rerank_dst[(size_t)r * M_cand + c_lane] = valid_lane ? sum : -INFINITY;
        }
    }
#else
    GGML_UNUSED(q); GGML_UNUSED(k); GGML_UNUSED(w); GGML_UNUSED(m); GGML_UNUSED(cand_ids); GGML_UNUSED(cand_counts); GGML_UNUSED(rerank_dst);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(nhead); GGML_UNUSED(M_cand);
    NO_DEVICE_CODE;
#endif
}

static __global__ void k_dosa_pp_remap(
        const int * __restrict__ local_topk,
        const int * __restrict__ cand_ids,
        int       * __restrict__ out_dst,
        const int n_top_k,
        const int M_cand,
        const int q_group,
        const size_t dst_nb1_ints) {
    const int row = blockIdx.x;
    const int g   = row / q_group;
    const int * loc = local_topk + (size_t)row * n_top_k;
    const int * cnd = cand_ids   + (size_t)g   * M_cand;
    int       * dst = out_dst    + (size_t)row * dst_nb1_ints;
    for (int i = threadIdx.x; i < n_top_k; i += blockDim.x) {
        const int lp = loc[i];
        dst[i] = (lp >= 0 && lp < M_cand) ? cnd[lp] : -1;
    }
}

template <bool k_q8_0, typename mask_t>
static void dosa_pp_dispatch_typed(
        ggml_backend_cuda_context & ctx,
        const half2 * q_f16,
        const ggml_tensor * k,
        const float * w_data,
        const mask_t * m_data,
        int * out_dst,
        const size_t dst_nb1_ints,
        const size_t nbm,
        const int n_kv,
        const int nrows,
        const int nhead,
        const int n_top_k,
        const int M_cand,
        const int q_group,
        const int n_clusters,
        half2 * q_fold,
        float * coarse_score,
        int   * cand_ids,
        float * rerank_score,
        int   * local_topk) {
    cudaStream_t stream = ctx.stream();
    const int n_groups = (nrows + q_group - 1) / q_group;

    // 1. Probe-based Query Folding
    {
        const dim3 grid(nrows, 1, 1);
        const dim3 block(WARP_SIZE, 8, 1);
        k_dosa_pp_query_fold<k_q8_0, mask_t><<<grid, block, 0, stream>>>(
                q_f16, (const char *)k->data, w_data, m_data, q_fold,
                k->nb[1], nbm, n_kv, nhead, n_clusters);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2a. Coarse folded MMA scan + Q_GROUP max-pooling
    {
        constexpr int nwarps = 8;
        constexpr int rows_per_block = 64;
        const dim3 grid((n_kv + nwarps * WARP_SIZE - 1) / (nwarps * WARP_SIZE),
                        (nrows + rows_per_block - 1) / rows_per_block, 1);
        const dim3 block(WARP_SIZE, nwarps, 1);
        if (q_group == 4) {
            if (n_clusters == 4) {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 4, 4><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            } else if (n_clusters == 2) {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 4, 2><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            } else {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 4, 1><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            }
        } else {
            if (n_clusters == 4) {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 1, 4><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            } else if (n_clusters == 2) {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 1, 2><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            } else {
                k_dosa_pp_coarse_score<k_q8_0, mask_t, 1, 1><<<grid, block, 0, stream>>>(
                        q_fold, (const char *)k->data, m_data, coarse_score, k->nb[1], nbm, n_kv, nrows, rows_per_block);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 2b. Pool-free unsorted radix top-M candidate selection per group
    k_dosa_pp_coarse_select<512><<<n_groups, 512, 0, stream>>>(coarse_score, cand_ids, n_kv, M_cand);
    CUDA_CHECK(cudaGetLastError());

    // 3. 1 Shared Gather + Exact Multi-Head ReLU Rerank
    {
        constexpr int nwarps = 8;
        const dim3 grid((M_cand + nwarps * WARP_SIZE - 1) / (nwarps * WARP_SIZE), n_groups, 1);
        const dim3 block(WARP_SIZE, nwarps, 1);
        if (q_group == 4) {
            k_dosa_pp_exact_rerank<k_q8_0, mask_t, 4><<<grid, block, 0, stream>>>(
                    q_f16, (const char *)k->data, w_data, m_data, cand_ids, nullptr, rerank_score,
                    k->nb[1], nbm, n_kv, nrows, nhead, M_cand);
        } else {
            k_dosa_pp_exact_rerank<k_q8_0, mask_t, 1><<<grid, block, 0, stream>>>(
                    q_f16, (const char *)k->data, w_data, m_data, cand_ids, nullptr, rerank_score,
                    k->nb[1], nbm, n_kv, nrows, nhead, M_cand);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. Exact pool-free Top-K over M_cand + remap local indices -> original KV indices
    GGML_ASSERT(ggml_cuda_select_top_k(rerank_score, local_topk, M_cand, nrows, n_top_k, n_top_k, stream));
    k_dosa_pp_remap<<<nrows, 256, 0, stream>>>(local_topk, cand_ids, out_dst, n_top_k, M_cand, q_group, dst_nb1_ints);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// DoSA++ Fast Mode ("One Query, One Scan" — llmsys.net/blog/dosa-plusplus):
//   1. Tensor Core MMA gate calibration over m_a=256 strided probes (top-8, ~3%),
//      folding all H heads into ONE single direction q_tilde = sum w_h p_hat_h q_h.
//   2. Shared-K Tensor Core MMA cutoff calibration over m_r=1024 strided probes
//      (reads 1024 keys ONCE across all queries!) + smem radix quantile -> theta_g.
//   3. Single-vector 16x8 MMA scan (16 queries/tile, 128 queries/block) with
//      on-chip thresholding + seed-pool retention emitting a 1-bit bitmap (32x
//      smaller HBM & VRAM vs dense float32 coarse scores — zero multi-pass K re-reads!).
//   4. Warp-ballot popcount bitmap stream compaction -> shared exact multi-head rerank.
// ============================================================================

template <bool k_q8_0, typename mask_t>
static __global__ void __launch_bounds__(8 * WARP_SIZE, 1) k_dosa_pp_query_fold_fast(
        const half2  * __restrict__ q,
        const char   * __restrict__ k,
        const float  * __restrict__ w,
        const mask_t * __restrict__ m,
        half2        * __restrict__ q_fold,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nhead) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps   = 8;
    constexpr int D2       = 64;
    constexpr int D2_pad   = D2 + 4;
    constexpr int nc_warp  = WARP_SIZE;
    constexpr int nc_pad   = nc_warp + 8;
    constexpr int P_HALF   = nwarps * nc_warp; // 256 probes per MMA tile_B pass
    constexpr int P        = 2 * P_HALF;       // 512 probes total (exact blog m_a=512!)
    constexpr int TOP_P    = 10;               // rho ~= 2.0% of 512

    __shared__ half2    q_s[64][D2_pad];
    __shared__ float    kq_s[nwarps][tile_A::I][nc_pad];
    __shared__ float    w_s[64];
    __shared__ float    p_score[P];
    __shared__ uint64_t p_mask[P];
    __shared__ int      p_top_cnt[64];
    __shared__ int      p_valid_top;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int row  = blockIdx.x;

    const int4 * q_row = (const int4 *)(q + (size_t)row * nhead * D2);
    for (int i = tid; i < nhead * (D2 / 4); i += 256) {
        *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_row[i];
    }
    for (int i = nhead * (D2 / 4) + tid; i < 64 * (D2 / 4); i += 256) {
        *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
    }
    if (tid < nhead) {
        w_s[tid] = w[(size_t)row * nhead + tid];
        p_top_cnt[tid] = 0;
    }
    if (tid == 0) {
        p_valid_top = 0;
    }
    __syncthreads();

    auto this_m = (const mask_t *)((const char *)m + nbm * row);
    int probe_lim = ncols;
    if constexpr (std::is_same_v<mask_t, int>) {
        const int vis = *this_m;
        probe_lim = vis > 0 ? (vis < ncols ? vis : ncols) : 1;
    }

    // Two Tensor Core MMA passes x 256 probes = 512 strided probes (exact m_a=512!)
    for (int pass = 0; pass < 2; ++pass) {
        const int p_base = pass * P_HALF;
        const int p0 = p_base + warp * nc_warp;
        tile_B B[nc_warp / tile_B::I][D2 / tile_B::J];
#pragma unroll
        for (int n = 0; n < nc_warp / tile_B::I; ++n) {
            const int p_idx = p0 + n * tile_B::I + tile_B::get_i(0);
            const int col   = (int)(((int64_t)p_idx * probe_lim) / P);
            const char * k_row = k + (size_t)col * nbk1;
#pragma unroll
            for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    const int i2 = ks * tile_B::J + tile_B::get_j(l);
                    if constexpr (k_q8_0) {
                        const block_q8_0 * b = (const block_q8_0 *)k_row + i2 / (QK8_0 / 2);
                        const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0 / 2)];
                        B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                    } else {
                        B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                    }
                }
            }
        }

        const int my_p   = p_base + tid;
        const int my_col = (int)(((int64_t)my_p * probe_lim) / P);
        const float mv   = indexer_mask_value(this_m, my_col);
        const bool ok_p  = !(isinf(mv) && mv < 0.0f);
        float score_p    = mv;
        uint64_t pos_mask = 0ULL;

        // Keep load_ldmatrix/mma 100% warp-uniform across all 32 lanes!
        for (int h0 = 0; h0 < nhead; h0 += tile_A::I) {
            tile_C C[nc_warp / tile_B::I];
#pragma unroll
            for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
                tile_A A;
                load_ldmatrix(A, &q_s[h0][ks * tile_A::J], D2_pad);
#pragma unroll
                for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                    mma(C[n], A, B[n][ks]);
                }
            }
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; l += 2) {
                    *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                        make_float2(C[n].x[l], C[n].x[l + 1]);
                }
            }
            __syncwarp();
            if (ok_p) {
                const int nh = min(tile_A::I, nhead - h0);
                for (int h = 0; h < nh; ++h) {
                    const float v = kq_s[warp][h][lane];
                    if (v > 0.0f) {
                        pos_mask |= (1ULL << (h0 + h));
                        score_p  += v * w_s[h0 + h];
                    }
                }
            }
            __syncwarp();
        }
        p_score[my_p] = ok_p ? score_p : -INFINITY;
        p_mask[my_p]  = ok_p ? pos_mask : 0ULL;
    }
    __syncthreads();

    // Rank all P=512 probes (2 probes/thread) and tally exact top-10 (rho=2%) head activation rates
    for (int p = tid; p < P; p += 256) {
        const float my_s = p_score[p];
        if (!(isinf(my_s) && my_s < 0.0f)) {
            int higher = 0;
            for (int j = 0; j < P; ++j) {
                const float sj = p_score[j];
                if (sj > my_s || (sj == my_s && j < p)) {
                    ++higher;
                }
            }
            if (higher < TOP_P) {
                atomicAdd(&p_valid_top, 1);
                const uint64_t pm = p_mask[p];
                for (int h = 0; h < nhead; ++h) {
                    if ((pm >> h) & 1ULL) {
                        atomicAdd(&p_top_cnt[h], 1);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int n_valid = p_valid_top;
    if (tid < nhead) {
        const float ph = n_valid > 0 ? (float(p_top_cnt[tid]) / float(n_valid)) : 0.5f;
        w_s[tid] *= ph;
    }
    __syncthreads();

    // Fold all H heads into ONE single vector q_fold[row, 0..63]
    if (tid < D2) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int h = 0; h < nhead; ++h) {
            const float a = w_s[h];
            const float2 qv = __half22float2(q_s[h][tid]);
            acc.x += a * qv.x;
            acc.y += a * qv.y;
        }
        q_fold[(size_t)row * D2 + tid] = __float22half2_rn(acc);
    }
#else
    GGML_UNUSED(q); GGML_UNUSED(k); GGML_UNUSED(w); GGML_UNUSED(m); GGML_UNUSED(q_fold);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nhead);
    NO_DEVICE_CODE;
#endif
}

// Stage 2a (Fast Mode): Shared-K Tensor Core MMA over m_r=1024 strided keys!
// Reads only 1024 keys ONCE across all queries (4 blocks in X -> ~0.03 ms total!).
template <bool k_q8_0, typename mask_t, int Q_GROUP>
static __global__ void __launch_bounds__(8 * WARP_SIZE, 2) k_dosa_pp_probe_scores_mma(
        const half2  * __restrict__ q_fold,
        const char   * __restrict__ k,
        const mask_t * __restrict__ m,
        float        * __restrict__ probe_dst,
        int          * __restrict__ max_vis_out,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nrows,
        const int rows_per_block,
        const int M_R) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps  = 8;
    constexpr int D2      = 64;
    constexpr int D2_pad  = D2 + 4;
    constexpr int nc_warp = WARP_SIZE;
    constexpr int nc_pad  = nc_warp + 8;
    constexpr int nt_step = 16;

    __shared__ half2 q_s[16][D2_pad];
    __shared__ float kq_s[nwarps][16][nc_pad];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int p0   = blockIdx.x * nwarps * nc_warp + warp * nc_warp;
    const int p    = p0 + lane;

    // Load 32 strided probe keys per warp into tile_B registers ONCE!
    tile_B B[nc_warp / tile_B::I][D2 / tile_B::J];
#pragma unroll
    for (int n = 0; n < nc_warp / tile_B::I; ++n) {
        const int p_idx = p0 + n * tile_B::I + tile_B::get_i(0);
        if (p_idx >= M_R) {
#pragma unroll
            for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    B[n][ks].x[l] = make_half2(0.0f, 0.0f);
                }
            }
            continue;
        }
        const int col = (int)(((int64_t)p_idx * ncols) / M_R);
        const char * k_row = k + (size_t)col * nbk1;
#pragma unroll
        for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
            for (int l = 0; l < tile_B::ne; ++l) {
                const int i2 = ks * tile_B::J + tile_B::get_j(l);
                if constexpr (k_q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *)k_row + i2 / (QK8_0 / 2);
                    const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0 / 2)];
                    B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                } else {
                    B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                }
            }
        }
    }

    const int my_col  = (p < M_R) ? (int)(((int64_t)p * ncols) / M_R) : 0;
    const int row_beg = blockIdx.y * rows_per_block;
    const int row_end = min(nrows, row_beg + rows_per_block);

    for (int row = row_beg; row < row_end; row += nt_step) {
        const int nt = min(nt_step, row_end - row);
        const int ng = (nt + Q_GROUP - 1) / Q_GROUP;
        const int g0 = row / Q_GROUP;

        if (blockIdx.x == 0 && tid < ng) {
            const int g = tid;
            int mv_max = ncols;
            if constexpr (std::is_same_v<mask_t, int>) {
                mv_max = 0;
                const int u_end = min(Q_GROUP, nt - g * Q_GROUP);
                for (int u = 0; u < u_end; ++u) {
                    const int v = *(const int *)((const char *)m + nbm * (row + g * Q_GROUP + u));
                    if (v > mv_max) mv_max = v;
                }
                mv_max = max(1, min(ncols, mv_max));
            }
            max_vis_out[g0 + g] = mv_max;
        }

        __syncthreads();
        const int4 * q_src = (const int4 *)(q_fold + (size_t)row * D2);
        for (int i = tid; i < nt * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_src[i];
        }
        for (int i = nt * (D2 / 4) + tid; i < 16 * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        tile_C C[nc_warp / tile_B::I];
#pragma unroll
        for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
            tile_A A;
            load_ldmatrix(A, &q_s[0][ks * tile_A::J], D2_pad);
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                mma(C[n], A, B[n][ks]);
            }
        }
#pragma unroll
        for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; l += 2) {
                *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                    make_float2(C[n].x[l], C[n].x[l + 1]);
            }
        }
        __syncwarp();

        if (p < M_R) {
            for (int g = 0; g < ng; ++g) {
                float best = -INFINITY;
                const int u_end = min(Q_GROUP, nt - g * Q_GROUP);
                for (int u = 0; u < u_end; ++u) {
                    const int t = g * Q_GROUP + u;
                    auto t_m = (const mask_t *)((const char *)m + nbm * (row + t));
                    const float tot = indexer_mask_value(t_m, my_col) + kq_s[warp][t][lane];
                    if (tot > best) best = tot;
                }
                probe_dst[(size_t)(g0 + g) * M_R + p] = best;
            }
        }
        __syncwarp();
    }
#else
    GGML_UNUSED(q_fold); GGML_UNUSED(k); GGML_UNUSED(m); GGML_UNUSED(probe_dst); GGML_UNUSED(max_vis_out);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(rows_per_block); GGML_UNUSED(M_R);
    NO_DEVICE_CODE;
#endif
}

// Stage 2b (Fast Mode): Per-group shared-memory radix quantile over M_R=1024 probe scores (~8 us)
static __global__ void k_dosa_pp_cutoff_select(
        const float * __restrict__ probe_scores,
        const int   * __restrict__ g_max_vis,
        float       * __restrict__ theta_out,
        const int ncols,
        const int M_R,
        const int M_cand,
        const int seed_tail) {
    constexpr int nbins    = 256;
    constexpr int seed_snk = 64;

    const int tid = threadIdx.x;
    const int g   = blockIdx.x;
    const int max_vis = g_max_vis[g];

    if (max_vis <= M_cand) {
        if (tid == 0) theta_out[g] = -INFINITY;
        return;
    }

    __shared__ uint32_t keys[4096];
    __shared__ int      hist[nbins];
    __shared__ int      n_valid_s;
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rank;
    __shared__ int      s_done;

    if (tid == 0) n_valid_s = 0;
    __syncthreads();

    const float * ps = probe_scores + (size_t)g * M_R;
    int my_valid = 0;
    for (int i = tid; i < M_R; i += 256) {
        const float v = ps[i];
        keys[i] = topk_float_to_key(v);
        if (!(isinf(v) && v < 0.0f)) ++my_valid;
    }
    atomicAdd(&n_valid_s, my_valid);
    __syncthreads();

    const int n_valid = n_valid_s;
    if (n_valid <= 1) {
        if (tid == 0) theta_out[g] = -INFINITY;
        return;
    }

    const int seed_budget = min(max_vis, seed_snk + seed_tail);
    const float non_seed_target = fmaxf(64.0f, float(max(M_cand - seed_budget, 64)));
    int target_rank = (int)llroundf(non_seed_target * float(n_valid) / float(max_vis));
    target_rank = max(1, min(n_valid - 1, target_rank));

    uint32_t prefix = 0, prefix_mask = 0;
    int rank = target_rank;
    for (int shift = 32 - 8; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < M_R; i += 256) {
            const uint32_t key = keys[i];
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & (nbins - 1)], 1);
            }
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            int local[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local[j] = hist[nbins - 1 - 8 * tid - j];
                sum += local[j];
            }
            int incl = sum;
#pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
                const int t = __shfl_up_sync(0xffffffffu, incl, offset, WARP_SIZE);
                if (tid >= offset) incl += t;
            }
            int owner = incl >= rank ? tid : WARP_SIZE - 1;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                owner = min(owner, __shfl_xor_sync(0xffffffffu, owner, offset, WARP_SIZE));
            }
            if (tid == owner) {
                int above = incl - sum, j = 0;
                for (; j < 7 && above + local[j] < rank; ++j) above += local[j];
                s_prefix = prefix | ((uint32_t)(nbins - 1 - 8 * tid - j) << shift);
                s_rank   = rank - above;
                s_done   = (local[j] == s_rank) ? 1 : 0;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        rank   = s_rank;
        prefix_mask |= (uint32_t)(nbins - 1) << shift;
        if (s_done) break;
    }

    if (tid == 0) {
        theta_out[g] = topk_key_to_float(prefix);
    }
    GGML_UNUSED(ncols);
}

// Stage 3 (Fast Mode): Single-vector 16x8 MMA scan emitting a 1-bit bitmap (NO dense float32 score matrix!)
template <bool k_q8_0, typename mask_t, int Q_GROUP>
static __global__ void __launch_bounds__(8 * WARP_SIZE, 2) k_dosa_pp_bitmap_scan(
        const half2  * __restrict__ q_fold,
        const char   * __restrict__ k,
        const mask_t * __restrict__ m,
        const float  * __restrict__ theta,
        const int    * __restrict__ g_max_vis,
        uint32_t     * __restrict__ bitmap,
        const size_t nbk1,
        const size_t nbm,
        const int ncols,
        const int nrows,
        const int rows_per_block,
        const int n_words,
        const int seed_tail) {
#ifdef INT8_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, half2> tile_A;
    typedef tile< 8, 8, half2> tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps   = 8;
    constexpr int D2       = 64;
    constexpr int D2_pad   = D2 + 4;
    constexpr int nc_warp  = WARP_SIZE;
    constexpr int nc_pad   = nc_warp + 8;
    constexpr int nt_step  = 16; // 1 folded vector per query -> 16 queries per MMA tile!
    constexpr int seed_snk = 64;

    __shared__ half2 q_s[16][D2_pad];
    __shared__ float kq_s[nwarps][16][nc_pad];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int col0 = blockIdx.x * nwarps * nc_warp + warp * nc_warp;
    const int col  = col0 + lane;
    const int word_idx = col0 >> 5;

    // Load 32 keys per warp into tile_B registers ONCE, amortized across rows_per_block=128 queries!
    tile_B B[nc_warp / tile_B::I][D2 / tile_B::J];
#pragma unroll
    for (int n = 0; n < nc_warp / tile_B::I; ++n) {
        const int c = col0 + n * tile_B::I + tile_B::get_i(0);
        if (c >= ncols) {
#pragma unroll
            for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    B[n][ks].x[l] = make_half2(0.0f, 0.0f);
                }
            }
            continue;
        }
        const char * k_row = k + (size_t)c * nbk1;
#pragma unroll
        for (int ks = 0; ks < D2 / tile_B::J; ++ks) {
#pragma unroll
            for (int l = 0; l < tile_B::ne; ++l) {
                const int i2 = ks * tile_B::J + tile_B::get_j(l);
                if constexpr (k_q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *)k_row + i2 / (QK8_0 / 2);
                    const char2 qs = ((const char2 *)b->qs)[i2 % (QK8_0 / 2)];
                    B[n][ks].x[l] = __hmul2(make_half2(qs.x, qs.y), __half2half2(b->d));
                } else {
                    B[n][ks].x[l] = ((const half2 *)k_row)[i2];
                }
            }
        }
    }

    const int row_beg = blockIdx.y * rows_per_block;
    const int row_end = min(nrows, row_beg + rows_per_block);

    for (int row = row_beg; row < row_end; row += nt_step) {
        const int nt = min(nt_step, row_end - row);
        const int ng = (nt + Q_GROUP - 1) / Q_GROUP;
        const int g0 = row / Q_GROUP;

        if constexpr (std::is_same_v<mask_t, int>) {
            int max_vis = 0;
            for (int g = 0; g < ng; ++g) {
                const int v = g_max_vis[g0 + g];
                if (v > max_vis) max_vis = v;
            }
            if (col0 >= max_vis) {
                if (lane == 0 && word_idx < n_words) {
                    for (int g = 0; g < ng; ++g) {
                        bitmap[(size_t)(g0 + g) * n_words + word_idx] = 0u;
                    }
                }
                continue;
            }
        }

        __syncthreads();
        const int4 * q_src = (const int4 *)(q_fold + (size_t)row * D2);
        for (int i = tid; i < nt * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = q_src[i];
        }
        for (int i = nt * (D2 / 4) + tid; i < 16 * (D2 / 4); i += nwarps * WARP_SIZE) {
            *(int4 *)&q_s[i / (D2 / 4)][4 * (i % (D2 / 4))] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        tile_C C[nc_warp / tile_B::I];
#pragma unroll
        for (int ks = 0; ks < D2 / tile_A::J; ++ks) {
            tile_A A;
            load_ldmatrix(A, &q_s[0][ks * tile_A::J], D2_pad);
#pragma unroll
            for (int n = 0; n < nc_warp / tile_B::I; ++n) {
                mma(C[n], A, B[n][ks]);
            }
        }
#pragma unroll
        for (int n = 0; n < nc_warp / tile_B::I; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; l += 2) {
                *(float2 *)&kq_s[warp][tile_C::get_i(l)][n * tile_B::I + tile_C::get_j(l)] =
                    make_float2(C[n].x[l], C[n].x[l + 1]);
            }
        }
        __syncwarp();

        for (int g = 0; g < ng; ++g) {
            const float th    = theta[g0 + g];
            const int   g_vis = g_max_vis[g0 + g];
            const int   u_end = min(Q_GROUP, nt - g * Q_GROUP);
            bool keep = false;
            if (col < ncols) {
                float best = -INFINITY;
                for (int u = 0; u < u_end; ++u) {
                    const int t = g * Q_GROUP + u;
                    auto t_m = (const mask_t *)((const char *)m + nbm * (row + t));
                    const float mv = indexer_mask_value(t_m, col);
                    const float tot = mv + kq_s[warp][t][lane];
                    if (tot > best) best = tot;
                }
                if (!(isinf(best) && best < 0.0f)) {
                    const bool is_seed = (col < seed_snk) || (col < g_vis && col >= g_vis - seed_tail);
                    keep = is_seed || (best >= th);
                }
            }
            const uint32_t word = __ballot_sync(0xffffffffu, keep);
            if (lane == 0 && word_idx < n_words) {
                bitmap[(size_t)(g0 + g) * n_words + word_idx] = word;
            }
        }
        __syncwarp();
    }
#else
    GGML_UNUSED(q_fold); GGML_UNUSED(k); GGML_UNUSED(m); GGML_UNUSED(theta); GGML_UNUSED(g_max_vis);
    GGML_UNUSED(bitmap); GGML_UNUSED(nbk1); GGML_UNUSED(nbm); GGML_UNUSED(ncols); GGML_UNUSED(nrows);
    GGML_UNUSED(rows_per_block); GGML_UNUSED(n_words); GGML_UNUSED(seed_tail);
    NO_DEVICE_CODE;
#endif
}

// Stage 4 (Fast Mode): 1-block-per-group bitmap stream compaction into cand_ids[g, 0..M_cand-1]
template <int block_size>
static __global__ void k_dosa_pp_bitmap_compact(
        const uint32_t * __restrict__ bitmap,
        int            * __restrict__ cand_out,
        int            * __restrict__ cand_counts,
        const int n_words,
        const int M_alloc,
        const int seed_tail) {
    const int tid = threadIdx.x;
    const uint32_t * bm = bitmap   + (size_t)n_words * blockIdx.x;
    int            * co = cand_out + (size_t)M_alloc * blockIdx.x;

    __shared__ int scratch[block_size / WARP_SIZE];

    int local_sum = 0;
    for (int w = tid; w < n_words; w += block_size) {
        local_sum += __popc(bm[w]);
    }
    int total_kept = 0;
    topk_block_exclusive_sum<block_size>(local_sum, scratch, total_kept);
    if (tid == 0) {
        cand_counts[blockIdx.x] = min(total_kept, M_alloc);
    }

    int n_out = 0;
    if (total_kept <= M_alloc) {
        for (int w0 = 0; w0 < n_words; w0 += block_size) {
            const int wi = w0 + tid;
            uint32_t w = wi < n_words ? bm[wi] : 0u;
            const int cnt = __popc(w);
            int iter_tot = 0;
            const int before = topk_block_exclusive_sum<block_size>(cnt, scratch, iter_tot);
            int pos = n_out + before;
            while (w) {
                const int b = __ffs(w) - 1;
                w &= w - 1;
                if (pos < M_alloc) {
                    co[pos++] = (wi << 5) + b;
                }
            }
            n_out += iter_tot;
        }
    } else {
        const int keep_head  = min(64, M_alloc / 4);
        const int keep_tail  = min(seed_tail, M_alloc / 4);
        const int mid_total  = max(1, total_kept - keep_head - keep_tail);
        const int mid_budget = max(0, M_alloc - keep_head - keep_tail);
        int n_seen = 0;
        for (int w0 = 0; w0 < n_words; w0 += block_size) {
            const int wi = w0 + tid;
            uint32_t w = wi < n_words ? bm[wi] : 0u;
            const int cnt = __popc(w);
            int iter_seen = 0;
            const int seen_before = topk_block_exclusive_sum<block_size>(cnt, scratch, iter_seen);

            uint32_t emit_mask = 0u;
            int emit_cnt = 0;
            int local_i = 0;
            uint32_t tmp = w;
            while (tmp) {
                const int b = __ffs(tmp) - 1;
                tmp &= tmp - 1;
                const int ord = n_seen + seen_before + local_i++;
                bool take = false;
                if (ord < keep_head || ord >= total_kept - keep_tail) {
                    take = true;
                } else if (mid_budget > 0) {
                    const uint64_t m_idx = (uint64_t)(ord - keep_head);
                    take = ((m_idx * (uint64_t)mid_budget) / (uint64_t)mid_total) !=
                           (((m_idx + 1) * (uint64_t)mid_budget) / (uint64_t)mid_total);
                }
                if (take) {
                    emit_mask |= (1u << b);
                    ++emit_cnt;
                }
            }
            int iter_emit = 0;
            const int emit_before = topk_block_exclusive_sum<block_size>(emit_cnt, scratch, iter_emit);
            int pos = n_out + emit_before;
            while (emit_mask) {
                const int b = __ffs(emit_mask) - 1;
                emit_mask &= emit_mask - 1;
                if (pos < M_alloc) {
                    co[pos++] = (wi << 5) + b;
                }
            }
            n_out  += iter_emit;
            n_seen += iter_seen;
        }
    }
    for (int i = n_out + tid; i < M_alloc; i += block_size) {
        co[i] = -1;
    }
}

template <bool k_q8_0, typename mask_t>
static void dosa_pp_dispatch_fast_typed(
        ggml_backend_cuda_context & ctx,
        const half2 * q_f16,
        const ggml_tensor * k,
        const float * w_data,
        const mask_t * m_data,
        int * out_dst,
        const size_t dst_nb1_ints,
        const size_t nbm,
        const int n_kv,
        const int nrows,
        const int nhead,
        const int n_top_k,
        const int M_target,
        const int M_alloc,
        const int q_group,
        half2    * q_fold,
        float    * probe_scores,
        float    * theta,
        int      * g_max_vis,
        uint32_t * bitmap,
        int      * cand_ids,
        int      * cand_counts,
        float    * rerank_score,
        int      * local_topk) {
    cudaStream_t stream = ctx.stream();
    const int n_groups  = (nrows + q_group - 1) / q_group;
    const int n_words   = (n_kv + 31) / 32;
    const int seed_tail = std::min(256, std::max(64, n_top_k / 4));
    constexpr int M_R   = 4096;

    // 1. Tensor Core MMA gate calibration (m_a=512, top-10 ~2%) -> 1 single folded vector per query
    {
        const dim3 grid(nrows, 1, 1);
        const dim3 block(WARP_SIZE, 8, 1);
        k_dosa_pp_query_fold_fast<k_q8_0, mask_t><<<grid, block, 0, stream>>>(
                q_f16, (const char *)k->data, w_data, m_data, q_fold,
                k->nb[1], nbm, n_kv, nhead);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2a. Shared-K Tensor Core MMA probe scan over M_R=4096 keys (reads 4096 keys ONCE across all queries!)
    {
        constexpr int nwarps = 8;
        constexpr int rows_per_block = 128;
        const dim3 grid((M_R + nwarps * WARP_SIZE - 1) / (nwarps * WARP_SIZE),
                        (nrows + rows_per_block - 1) / rows_per_block, 1);
        const dim3 block(WARP_SIZE, nwarps, 1);
        if (q_group == 4) {
            k_dosa_pp_probe_scores_mma<k_q8_0, mask_t, 4><<<grid, block, 0, stream>>>(
                    q_fold, (const char *)k->data, m_data, probe_scores, g_max_vis,
                    k->nb[1], nbm, n_kv, nrows, rows_per_block, M_R);
        } else {
            k_dosa_pp_probe_scores_mma<k_q8_0, mask_t, 1><<<grid, block, 0, stream>>>(
                    q_fold, (const char *)k->data, m_data, probe_scores, g_max_vis,
                    k->nb[1], nbm, n_kv, nrows, rows_per_block, M_R);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 2b. Per-group shared-memory radix quantile -> theta[g] targeting M_target survivors
    k_dosa_pp_cutoff_select<<<n_groups, 256, 0, stream>>>(
            probe_scores, g_max_vis, theta, n_kv, M_R, M_target, seed_tail);
    CUDA_CHECK(cudaGetLastError());

    // 3. Single-vector 16x8 MMA scan emitting 1-bit bitmap (rows_per_block=128)
    {
        constexpr int nwarps = 8;
        constexpr int rows_per_block = 128;
        const dim3 grid((n_kv + nwarps * WARP_SIZE - 1) / (nwarps * WARP_SIZE),
                        (nrows + rows_per_block - 1) / rows_per_block, 1);
        const dim3 block(WARP_SIZE, nwarps, 1);
        if (q_group == 4) {
            k_dosa_pp_bitmap_scan<k_q8_0, mask_t, 4><<<grid, block, 0, stream>>>(
                    q_fold, (const char *)k->data, m_data, theta, g_max_vis, bitmap,
                    k->nb[1], nbm, n_kv, nrows, rows_per_block, n_words, seed_tail);
        } else {
            k_dosa_pp_bitmap_scan<k_q8_0, mask_t, 1><<<grid, block, 0, stream>>>(
                    q_fold, (const char *)k->data, m_data, theta, g_max_vis, bitmap,
                    k->nb[1], nbm, n_kv, nrows, rows_per_block, n_words, seed_tail);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. Bitmap stream compaction -> cand_ids[n_groups, M_alloc] + actual cand_counts[g]
    k_dosa_pp_bitmap_compact<256><<<n_groups, 256, 0, stream>>>(bitmap, cand_ids, cand_counts, n_words, M_alloc, seed_tail);
    CUDA_CHECK(cudaGetLastError());

    // 5. 1 Shared Gather + Exact Multi-Head ReLU Rerank (early-exits empty slack blocks via cand_counts[g]!)
    {
        constexpr int nwarps = 8;
        const dim3 grid((M_alloc + nwarps * WARP_SIZE - 1) / (nwarps * WARP_SIZE), n_groups, 1);
        const dim3 block(WARP_SIZE, nwarps, 1);
        if (q_group == 4) {
            k_dosa_pp_exact_rerank<k_q8_0, mask_t, 4><<<grid, block, 0, stream>>>(
                    q_f16, (const char *)k->data, w_data, m_data, cand_ids, cand_counts, rerank_score,
                    k->nb[1], nbm, n_kv, nrows, nhead, M_alloc);
        } else {
            k_dosa_pp_exact_rerank<k_q8_0, mask_t, 1><<<grid, block, 0, stream>>>(
                    q_f16, (const char *)k->data, w_data, m_data, cand_ids, cand_counts, rerank_score,
                    k->nb[1], nbm, n_kv, nrows, nhead, M_alloc);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 6. Exact pool-free Top-K over M_alloc + remap local indices -> original KV indices
    GGML_ASSERT(ggml_cuda_select_top_k(rerank_score, local_topk, M_alloc, nrows, n_top_k, n_top_k, stream));
    k_dosa_pp_remap<<<nrows, 256, 0, stream>>>(local_topk, cand_ids, out_dst, n_top_k, M_alloc, q_group, dst_nb1_ints);
    CUDA_CHECK(cudaGetLastError());
}

static bool dosa_pp_try_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k, const ggml_tensor * q, const ggml_tensor * w, const ggml_tensor * m,
        int n_kv, int n_top_k) {
    if (!dosa_pp_enabled()) {
        return false;
    }
    const int nhead = (int) q->ne[1];
    const int total_rows = (int) q->ne[2];
    const int min_kv = dosa_pp_min_kv();
    // Single-token / micro-batch decode (rows < 8) is HBM-bandwidth bound on reading K once,
    // so exact k_indexer_score is already optimal there. DoSA++ targets long-context prefill!
    if ((total_rows < 8 && !dosa_pp_allow_decode()) ||
            n_kv < min_kv || n_top_k <= 0 || n_top_k > 4096 || nhead <= 0 || nhead > 64 || total_rows <= 0) {
        return false;
    }
    // For low-head QSA (H <= 8), require >= 32K keys so coarse+rerank strictly beats single-pass MMA.
    if (nhead <= 8 && n_kv < std::max(min_kv, 32768)) {
        return false;
    }
    const int mult = dosa_pp_cand_mult();
    int M_cand = std::max(2048, mult * n_top_k);
    M_cand = ((M_cand + 31) / 32) * 32;
    if (M_cand >= (n_kv * 3) / 4 || M_cand < n_top_k) {
        return false;
    }

    const bool fast_mode = dosa_pp_fast_enabled();
    const int q_group    = (total_rows >= 4) ? 4 : 1;
    const int n_clusters = fast_mode ? 1 : ((nhead >= 4) ? 2 : 1);
    const int n_words    = (n_kv + 31) / 32;
    const int M_alloc    = fast_mode ? std::min(n_kv, ((M_cand + M_cand / 2 + 31) / 32) * 32) : M_cand;

    // Cap scratch VRAM cleanly (~128 MiB max), keeping max_rows a multiple of 16.
    // Fast bitmap mode uses 1 bit/key (32x smaller than float32 coarse_score), eliminating multi-pass K re-reads!
    constexpr size_t k_max_dosa_buf = 1ULL << 27;
    const size_t scan_bytes_per_row = fast_mode
        ? ((size_t(n_words) * sizeof(uint32_t)) / size_t(q_group))
        : ((size_t(n_kv)    * sizeof(float))    / size_t(q_group));
    const size_t per_row_bytes =
        scan_bytes_per_row +
        (size_t(M_alloc) * sizeof(int)) / size_t(q_group) +
        size_t(M_alloc) * sizeof(float) +
        size_t(n_top_k) * sizeof(int) +
        size_t(q->ne[0]) * size_t(nhead + n_clusters) * sizeof(half);
    int max_rows = (int) std::max<size_t>(q_group, k_max_dosa_buf / std::max<size_t>(1, per_row_bytes));
    if (max_rows >= 16) {
        max_rows = (max_rows / 16) * 16;
    } else if (q_group == 4 && max_rows >= 4) {
        max_rows = (max_rows / 4) * 4;
    }
    max_rows = std::min(max_rows, total_rows);
    const int max_groups = (max_rows + q_group - 1) / q_group;

    ggml_cuda_pool_alloc<half>  q_f16(ctx.pool(), (size_t)q->ne[0] * nhead * max_rows);
    ggml_cuda_pool_alloc<half>  q_fold(ctx.pool(), (size_t)q->ne[0] * n_clusters * max_rows);
    ggml_cuda_pool_alloc<float> coarse_score(ctx.pool(), fast_mode ? 0 : (size_t)n_kv * max_groups);
    ggml_cuda_pool_alloc<float> probe_scores(ctx.pool(), fast_mode ? (size_t)4096 * max_groups : 0);
    ggml_cuda_pool_alloc<uint32_t> bitmap(ctx.pool(), fast_mode ? (size_t)n_words * max_groups : 0);
    ggml_cuda_pool_alloc<float> theta(ctx.pool(), fast_mode ? (size_t)max_groups : 0);
    ggml_cuda_pool_alloc<int>   g_max_vis(ctx.pool(), fast_mode ? (size_t)max_groups : 0);
    ggml_cuda_pool_alloc<int>   cand_counts(ctx.pool(), fast_mode ? (size_t)max_groups : 0);
    ggml_cuda_pool_alloc<int>   cand_ids(ctx.pool(), (size_t)M_alloc * max_groups);
    ggml_cuda_pool_alloc<float> rerank_score(ctx.pool(), (size_t)M_alloc * max_rows);
    ggml_cuda_pool_alloc<int>   local_topk(ctx.pool(), (size_t)n_top_k * max_rows);

    auto to_fp16_cuda = ggml_get_to_fp16_cuda(q->type);
    GGML_ASSERT(to_fp16_cuda);
    const size_t dst_nb1_ints = dst->nb[1] / sizeof(int);

    for (int first_row = 0; first_row < total_rows; first_row += max_rows) {
        const int nrows = std::min(max_rows, total_rows - first_row);
        to_fp16_cuda((const float *)q->data + (size_t)q->ne[0] * nhead * first_row,
                q_f16.get(), (int64_t)q->ne[0] * nhead * nrows, 1, ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        const auto * q_h2  = (const half2 *)q_f16.get();
        const auto * w_ptr = (const float *)w->data + (size_t)first_row * nhead;
        const char * m_ptr = (const char  *)m->data + (size_t)first_row * m->nb[1];
        int        * d_ptr = (int *)((char *)dst->data + (size_t)first_row * dst->nb[1]);

        auto launch = [&](auto k_tag) {
            constexpr bool k_q8 = decltype(k_tag)::value;
            if (fast_mode) {
                if (m->type == GGML_TYPE_F32) {
                    dosa_pp_dispatch_fast_typed<k_q8, float>(ctx, q_h2, k, w_ptr, (const float *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, M_alloc, q_group,
                            (half2 *)q_fold.get(), probe_scores.get(), theta.get(), g_max_vis.get(), bitmap.get(),
                            cand_ids.get(), cand_counts.get(), rerank_score.get(), local_topk.get());
                } else if (m->type == GGML_TYPE_I32) {
                    dosa_pp_dispatch_fast_typed<k_q8, int>(ctx, q_h2, k, w_ptr, (const int *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, M_alloc, q_group,
                            (half2 *)q_fold.get(), probe_scores.get(), theta.get(), g_max_vis.get(), bitmap.get(),
                            cand_ids.get(), cand_counts.get(), rerank_score.get(), local_topk.get());
                } else {
                    dosa_pp_dispatch_fast_typed<k_q8, half>(ctx, q_h2, k, w_ptr, (const half *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, M_alloc, q_group,
                            (half2 *)q_fold.get(), probe_scores.get(), theta.get(), g_max_vis.get(), bitmap.get(),
                            cand_ids.get(), cand_counts.get(), rerank_score.get(), local_topk.get());
                }
            } else {
                if (m->type == GGML_TYPE_F32) {
                    dosa_pp_dispatch_typed<k_q8, float>(ctx, q_h2, k, w_ptr, (const float *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, q_group, n_clusters,
                            (half2 *)q_fold.get(), coarse_score.get(), cand_ids.get(), rerank_score.get(), local_topk.get());
                } else if (m->type == GGML_TYPE_I32) {
                    dosa_pp_dispatch_typed<k_q8, int>(ctx, q_h2, k, w_ptr, (const int *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, q_group, n_clusters,
                            (half2 *)q_fold.get(), coarse_score.get(), cand_ids.get(), rerank_score.get(), local_topk.get());
                } else {
                    dosa_pp_dispatch_typed<k_q8, half>(ctx, q_h2, k, w_ptr, (const half *)m_ptr, d_ptr, dst_nb1_ints,
                            m->nb[1], n_kv, nrows, nhead, n_top_k, M_cand, q_group, n_clusters,
                            (half2 *)q_fold.get(), coarse_score.get(), cand_ids.get(), rerank_score.get(), local_topk.get());
                }
            }
        };
        if (k->type == GGML_TYPE_Q8_0) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    }
    return true;
}
#endif // !GGML_USE_HIPBLAS && !GGML_USE_MUSA

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11070
#    define GGML_CUDA_USE_CUB
#endif

#ifdef GGML_CUDA_USE_CUB
#include <cub/cub.cuh>
#if (CCCL_MAJOR_VERSION > 3 || \
    (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
    (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#define CUB_TOP_K_AVAILABLE
#include <cuda/iterator>
using namespace cub;
static void cub_topk_select(ggml_backend_cuda_context & ctx, int ncols, int k, const float * src, int * dst) {
    auto req   = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                          cuda::execution::output_ordering::unsorted);
    auto s_env = cuda::stream_ref{ctx.stream()};
    auto env   = cuda::std::execution::env{s_env, req};

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k, env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(ctx.pool(), storage_bytes);
    auto temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(temp_storage, storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k, env));
}
#endif
#endif

static void indexer_select_top_k(ggml_backend_cuda_context & ctx, const float * score, [[maybe_unused]] int * sorted, int * dst,
        int ncols, int nrows, int n_top_k) {
    // Use pool-free radix select for nrows >= 1 when n_top_k <= 4096.
    if (ggml_cuda_select_top_k(score, dst, ncols, nrows, n_top_k, n_top_k, ctx.stream())) {
        return;
    }
#ifdef CUB_TOP_K_AVAILABLE
    if (nrows == 1 && ncols >= 2*n_top_k) {
        cub_topk_select(ctx, ncols, n_top_k, score, dst);
        return;
    }
#endif
    argsort_f32_i32_cuda_cub(ctx.pool(), score, sorted, ncols, nrows, GGML_SORT_ORDER_DESC, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    k_copy_topk<<<nrows, 256, 0, ctx.stream()>>>(sorted, dst, ncols, n_top_k);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void k_indexer_apply_group_keep(float * __restrict__ score, const int * __restrict__ group_ids,
        int n_kv, int n_b, int group_size, int n_top_groups, int64_t ngi) {
    extern __shared__ unsigned int bits[];
    const int row   = blockIdx.x;
    const int nword = (n_b + 31)/32;

    for (int i = threadIdx.x; i < nword; i += blockDim.x) {
        bits[i] = 0u;
    }
    __syncthreads();

    const int * ids = (const int *)((const char *)group_ids + (size_t)row*ngi*sizeof(int));
    for (int j = threadIdx.x; j < n_top_groups; j += blockDim.x) {
        const int b = ids[j];
        if (b >= 0 && b < n_b) {
            atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    float * s = score + (size_t)row*n_kv;
    for (int col = threadIdx.x; col < n_kv; col += blockDim.x) {
        const int b = col/group_size;
        if ((bits[b >> 5] & (1u << (b & 31))) == 0u) {
            s[col] = -INFINITY;
        }
    }
}

static __global__ void k_indexer_group_max(const float * __restrict__ score, float * __restrict__ group_score,
        int n_kv, int n_b, int group_size) {
    const int row = blockIdx.x;
    const float * s = score + (size_t)row*n_kv;
    float * gs = group_score + (size_t)row*n_b;

    for (int b = threadIdx.x; b < n_b; b += blockDim.x) {
        const float * sb = s + (size_t)b*group_size;
        float mx = -INFINITY;
        for (int i = 0; i < group_size; ++i) {
            mx = fmaxf(mx, sb[i]);
        }
        gs[b] = mx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int b = n_b - 1; b >= 0; --b) {
            if (gs[b] > -INFINITY) {
                gs[b] = FLT_MAX;
                break;
            }
        }
    }
}

static void indexer_topk_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto op = ggml_unary_op(dst->op_params[0]);
    GGML_ASSERT(op == GGML_UNARY_OP_RELU);
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];
    const int  group_size    = (int) dst->op_params[1];
    const bool select_groups = dst->op_params[2] != 0;
    auto c = select_groups ? nullptr : dst->src[4];
    const int ratio = select_groups ? 1 : group_size;
    int n_top_k = dst->ne[0];
    int n_kv    = m->type != GGML_TYPE_I32 ? m->ne[0] : c ? c->ne[0] : k->ne[1];
    int n_head  = q->ne[1];
    //if (k->type != GGML_TYPE_F16 && !ggml_is_quantized(k->type)) printf("%s: K is %s?\n", __func__, ggml_type_name(k->type));
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_F32 || ggml_is_quantized(k->type));
    GGML_ASSERT(k->ne[2] == 1 || k->ne[3] == 1);
    GGML_ASSERT(k->ne[0] == q->ne[0]);
    if (c) {
        GGML_ASSERT(c->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nrows(c) == 1);
        GGML_ASSERT(c->ne[0] == n_kv);
        //printf("Using cell_idx: k = %ld x %ld, c = %ld, n_kv = %d\n", k->ne[0], k->ne[1], c->ne[0], n_kv);
    } else {
        GGML_ASSERT(k->ne[1] > n_top_k);
        GGML_ASSERT(k->ne[1] == n_kv);
    }
    GGML_ASSERT(q->ne[2] == m->ne[1]);
    GGML_ASSERT(q->ne[1] == w->ne[0]);
    GGML_ASSERT(q->ne[2] == w->ne[1]);
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F32 || m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(w));

    constexpr int k_block_size = 256;

    const int n_b = select_groups ? n_kv/group_size : 0;
    ggml_tensor * top_k_out = select_groups ? dst->src[5] : nullptr;
    if (select_groups) {
        GGML_ASSERT(group_size > 0 && n_kv % group_size == 0);
        GGML_ASSERT(dst->ne[0] <= n_b);
        if (top_k_out) {
            GGML_ASSERT(top_k_out->type == GGML_TYPE_I32);
            GGML_ASSERT(top_k_out->ne[1] == q->ne[2] && top_k_out->ne[0] <= n_kv);
        }
    }
    auto finish_rows = [&](const float * score, int * sorted, int nrows, int first_row) {
        int * out = (int *)((char *)dst->data + first_row*dst->nb[1]);
        if (!select_groups) {
            indexer_select_top_k(ctx, score, sorted, out, n_kv, nrows, dst->ne[0]);
            return;
        }
        ggml_cuda_pool_alloc<float> group_score(ctx.pool(), int64_t(n_b)*nrows);
        k_indexer_group_max<<<nrows, k_block_size, 0, ctx.stream()>>>(score, group_score.get(), n_kv, n_b, group_size);
        CUDA_CHECK(cudaGetLastError());
        indexer_select_top_k(ctx, group_score.get(), sorted, out, n_b, nrows, dst->ne[0]);
        if (top_k_out) {
            const int nword = (n_b + 31)/32;
            k_indexer_apply_group_keep<<<nrows, k_block_size, nword*sizeof(unsigned int), ctx.stream()>>>(
                    const_cast<float *>(score), out, n_kv, n_b, group_size, (int) dst->ne[0],
                    dst->nb[1]/sizeof(int));
            CUDA_CHECK(cudaGetLastError());
            int * out2 = (int *)((char *)top_k_out->data + (size_t)first_row*top_k_out->nb[1]);
            indexer_select_top_k(ctx, score, sorted, out2, n_kv, nrows, top_k_out->ne[0]);
        }
    };

    if ((k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0) && q->type == GGML_TYPE_F32) {
        const bool use_mma = new_mma_available(ggml_cuda_info().devices[ctx.device].cc) && q->ne[0] == 128 && q->ne[1] <= 64 &&
            (!c || (ratio > 1 && q->ne[2] >= indexer_score_rows_per_block));
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
        if (use_mma && !c && !select_groups && dosa_pp_try_run(ctx, dst, k, q, w, m, n_kv, n_top_k)) {
            return;
        }
#endif
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
        const bool radix_select = !select_groups && dst->ne[0] > 0 && dst->ne[0] <= 4096 && q->ne[2] >= 1;
#else
        const bool radix_select = false;
#endif
        const size_t k_max_buf_size = radix_select ? (1ULL << 27) : (1ULL << 28);
        size_t per_row = size_t(n_kv)*((use_mma ? 0 : q->ne[1]*sizeof(float)) + (radix_select ? 0 : sizeof(int)) + sizeof(float)) + q->ne[0]*q->ne[1]*sizeof(half);
        int max_rows = (int) std::max<size_t>(1, k_max_buf_size / std::max<size_t>(1, per_row));
        if (radix_select && max_rows >= 64) {
            max_rows = (max_rows / 64) * 64;
        }
        max_rows = std::min<int>(max_rows, q->ne[2]);
        int nstep = (q->ne[2] + max_rows - 1)/max_rows;

        ggml_cuda_pool_alloc<float> kq(ctx.pool());
        if (!use_mma) {
            kq.alloc(k->ne[1]*q->ne[1]*max_rows);
        }
        ggml_cuda_pool_alloc<float> score(ctx.pool(), int64_t(n_kv)*max_rows);
        ggml_cuda_pool_alloc<int>   sorted(ctx.pool());
        if (!radix_select) {
            sorted.alloc(int64_t(n_kv)*max_rows);
        }
        ggml_cuda_pool_alloc<half>  q_f16(ctx.pool(), q->ne[0]*q->ne[1]*max_rows);
        ggml_cuda_pool_alloc<half>  k_f16(ctx.pool());

        auto k_data = (const half *)k->data;
        if (k->type == GGML_TYPE_Q8_0 && !use_mma) {
            k_f16.alloc(k->ne[0]*k->ne[1]);
            auto to_fp16_cuda = ggml_get_to_fp16_cuda(k->type);
            GGML_ASSERT(to_fp16_cuda);
            to_fp16_cuda(k->data, k_f16.get(), k->ne[0]*k->ne[1], 1, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
            k_data = k_f16.get();
        }

        auto to_fp16_cuda = ggml_get_to_fp16_cuda(q->type);
        GGML_ASSERT(to_fp16_cuda);

        const float alpha = 1.0f;
        const float beta = 0.0f;

        if (!use_mma) {
            ctx.cublas_handle(ctx.device, ctx.stream());
        }

        for (int istep = 0; istep < nstep; ++istep) {
            int first_row = max_rows*istep;
            if (first_row >= int(q->ne[2])) break;
            int last_row  = std::min(first_row + max_rows, int(q->ne[2]));
            int nrows     = last_row - first_row;

            to_fp16_cuda((const float *)q->data + q->ne[0]*q->ne[1]*first_row, q_f16.get(), q->ne[0]*q->ne[1]*nrows, 1, ctx.stream());
            CUDA_CHECK(cudaGetLastError());

            if (use_mma) {
                auto q_data = (const half2 *)q_f16.get();
                auto w_data = (const float *)w->data + first_row*q->ne[1];
                auto m_data = (const char *)m->data + first_row*m->nb[1];
                const int r = c ? ratio : 1;
                if (m->type == GGML_TYPE_F32) {
                    indexer_score_cuda(q_data, k, w_data, (const float *)m_data, score.get(), m->nb[1], n_kv, nrows, q->ne[1], r, ctx.stream());
                } else if (m->type == GGML_TYPE_I32) {
                    indexer_score_cuda(q_data, k, w_data, (const int   *)m_data, score.get(), m->nb[1], n_kv, nrows, q->ne[1], r, ctx.stream());
                } else {
                    indexer_score_cuda(q_data, k, w_data, (const half  *)m_data, score.get(), m->nb[1], n_kv, nrows, q->ne[1], r, ctx.stream());
                }
                finish_rows(score.get(), sorted.get(), nrows, first_row);
                continue;
            }

            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(ctx.device), CUBLAS_OP_T, CUBLAS_OP_N,
                    k->ne[1], q->ne[1]*nrows, q->ne[0],
                    &alpha, k_data,       CUDA_R_16F, k->ne[0],
                            q_f16.get(),  CUDA_R_16F, q->ne[0],
                    &beta,  kq.get(),     CUDA_R_32F, k->ne[1],
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            if (c) {
                int nblocks = (n_kv + k_block_size - 1)/k_block_size;
                dim3 grid(nrows, nblocks, 1);
                if (m->type == GGML_TYPE_F32) {
                    k_fused_relu_mul_sum_rows_3<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const float *)((const char *)m->data + first_row*m->nb[1]),
                            (const int *)c->data,
                            score.get(), n_kv, k->ne[1], q->ne[1], m->nb[1]);
                } else if (m->type == GGML_TYPE_I32) {
                    k_fused_relu_mul_sum_rows_3<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const int   *)((const char *)m->data + first_row*m->nb[1]),
                            (const int *)c->data,
                            score.get(), n_kv, k->ne[1], q->ne[1], m->nb[1]);
                } else {
                    k_fused_relu_mul_sum_rows_3<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const half  *)((const char *)m->data + first_row*m->nb[1]),
                            (const int *)c->data,
                            score.get(), n_kv, k->ne[1], q->ne[1], m->nb[1]);
                }
                CUDA_CHECK(cudaGetLastError());
            } else {
                int nblocks = (k->ne[1] + k_block_size - 1)/k_block_size;
                dim3 grid(nrows, nblocks, 1);
                if (m->type == GGML_TYPE_F32) {
                    k_fused_relu_mul_sum_rows_2<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const float *)((const char *)m->data + first_row*m->nb[1]),
                            score.get(), k->ne[1], q->ne[1], m->nb[1]);
                } else if (m->type == GGML_TYPE_I32) {
                    k_fused_relu_mul_sum_rows_2<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const int   *)((const char *)m->data + first_row*m->nb[1]),
                            score.get(), k->ne[1], q->ne[1], m->nb[1]);
                } else {
                    k_fused_relu_mul_sum_rows_2<<<grid, k_block_size, 0, ctx.stream()>>>(kq.get(),
                            (const float *)w->data + first_row*q->ne[1],
                            (const half  *)((const char *)m->data + first_row*m->nb[1]),
                            score.get(), k->ne[1], q->ne[1], m->nb[1]);
                }
                CUDA_CHECK(cudaGetLastError());
            }

            finish_rows(score.get(), sorted.get(), nrows, first_row);
        }

        return;

    }

    constexpr int64_t k_max_work_buffer_elements = 1 << 26;

    int max_rows = k_max_work_buffer_elements / n_kv / n_head;
    if (max_rows < 1) max_rows = 1;
    if (max_rows > q->ne[2]) max_rows = q->ne[2];

    int nstep = (q->ne[2] + max_rows - 1)/max_rows;

    ggml_cuda_pool_alloc<float> kq(ctx.pool(), int64_t(n_kv)*max_rows*n_head);
    ggml_cuda_pool_alloc<float> score(ctx.pool(), int64_t(n_kv)*max_rows);
    ggml_cuda_pool_alloc<int>   sorted(ctx.pool(), int64_t(n_kv)*max_rows);
    ggml_cuda_pool_alloc<float> k_f32(ctx.pool());
    ggml_cuda_pool_alloc<char>  q_converted(ctx.pool());
    const float * k_data = nullptr;
    int k_ld = k->ne[0];
    auto q_padded = GGML_PAD(q->ne[0], MATRIX_ROW_PADDING);
    if (ggml_is_quantized(k->type)) {
        auto nbytes_q = (size_t)(q_padded/QK8_1) * ((size_t) q->ne[1] * max_rows) * sizeof(block_q8_1);
        nbytes_q += get_mmq_x_max_host(ggml_cuda_info().devices[ctx.device].cc)*sizeof(block_q8_1_mmq);
        q_converted.alloc(nbytes_q);
    } else if (k->type == GGML_TYPE_F32) {
        k_data = (const float *) k->data;
        k_ld   = k->nb[1]/sizeof(float);
    } else {
        k_f32.alloc(k->ne[0]*k->ne[1]);
        ggml_get_to_fp32_cuda(k->type)(k->data, k_f32.get(), k->ne[1]*k->ne[0], 1, ctx.stream());
        CUDA_CHECK(cudaGetLastError());
        k_data = k_f32.get();
    }

    for (int istep = 0; istep < nstep; ++istep) {
        int first = istep*max_rows;
        int last  = std::min(first + max_rows, int(q->ne[2]));
        int nrows = last - first;
        auto q_data = (const char *)q->data + istep*max_rows*q->nb[2];
        auto m_data = (const char *)m->data + istep*max_rows*m->nb[1];
        auto w_data = (const float *)w->data + first*q->ne[1];
        if (ggml_is_quantized(k->type)) {
            quantize_mmq_q8_1_cuda((const float *)q_data, q_converted.get(), q->ne[0], q->ne[1]*nrows, 1, q_padded, k->type, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
            mmq_args args{(const char *)k->data, q_converted.get(), kq.get(),
                k->ne[0], k->ne[1], int64_t(k->nb[1]),
                q_padded, q->ne[1]*nrows, q->ne[1]*nrows, k->ne[1]};
            ggml_cuda_op_mul_mat_q(ctx, k->type, args);
            CUDA_CHECK(cudaGetLastError());
        } else {
            // I wonder if it makes sense to use CUBLAS. If we did simple dot products we could fuse the
            // relu, mul, sum_rows all in one kernel, avoiding the k*q intermediate result.
            const float alpha = 1.0f;
            const float beta = 0.0f;
            ctx.cublas_handle(ctx.device, ctx.stream());
            CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(ctx.device), CUBLAS_OP_T, CUBLAS_OP_N,
                    k->ne[1], q->ne[1]*nrows, q->ne[0],
                    &alpha,     k_data,                k_ld,
                       (const float *)q_data, q->ne[0],
                    &beta,      kq.get(),     k->ne[1]));
        }
        if (m->type == GGML_TYPE_F32) {
            k_fused_relu_mul_sum_rows<<<nrows, k_block_size, 0, ctx.stream()>>>(kq.get(), w_data, (const float *)m_data,
                    score.get(), k->ne[1], q->ne[1], m->nb[1]);
        } else if (m->type == GGML_TYPE_I32) {
            k_fused_relu_mul_sum_rows<<<nrows, k_block_size, 0, ctx.stream()>>>(kq.get(), w_data, (const int   *)m_data,
                    score.get(), k->ne[1], q->ne[1], m->nb[1]);
        } else {
            k_fused_relu_mul_sum_rows<<<nrows, k_block_size, 0, ctx.stream()>>>(kq.get(), w_data, (const half  *)m_data,
                    score.get(), k->ne[1], q->ne[1], m->nb[1]);
        }
        CUDA_CHECK(cudaGetLastError());

        finish_rows(score.get(), sorted.get(), nrows, first);
    }

}

void ggml_cuda_op_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    indexer_topk_impl(ctx, dst);
}

template <typename mask_t>
static __global__ void k_indexer_mask(int ne0, int ne1, int ne2, int ntopk, int ne11,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb11, size_t nb12, size_t nb13,
        size_t nb1,  size_t nb2,  size_t nb3,
        const mask_t * mask, const int * idx, mask_t * dst) {
    int i1 = blockIdx.x;
    int i3 = i1 / (ne1*ne2); i1 -= i3*ne1*ne2;
    int i2 = i1 / (ne1);     i1 -= i2*ne1;

    auto m = (const mask_t *)((const char *)mask + i1*nb01 + i2*nb02 + i3*nb03);
    auto i = (const int *)((const char *)idx + i1*nb11 + i2*nb12 + i3*nb13);
    auto d = (mask_t *)((char *)dst + i1*nb1 + i2*nb2 + i3*nb3);

    mask_t inf, zero;
    if constexpr (std::is_same_v<mask_t, half>) {
        inf  = __float2half(-INFINITY);
        zero = __float2half(0.0f);
    } else {
        inf  = -INFINITY;
        zero = 0.0f;
    }

    if (i1 < ne11) {
        for (int j = threadIdx.x; j < ne0;   j += blockDim.x) d[j] = inf;
        __syncthreads();
        for (int j = threadIdx.x; j < ntopk; j += blockDim.x) {
            const int k = i[j];
            if (k >= 0 && k < ne0) d[k] = zero;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < ne0;   j += blockDim.x) d[j] += m[j];
    } else {
        for (int j = threadIdx.x; j < ne0;   j += blockDim.x) d[j] = m[j];
    }

}

template <typename mask_t>
static __global__ void k_visible_mask(int ne0, const int * n_visible, mask_t * dst) {
    const int n = n_visible[blockIdx.x];
    dst += int64_t(ne0)*blockIdx.x;
    for (int j = threadIdx.x; j < ne0; j += blockDim.x) dst[j] = j < n ? 0.0f : -INFINITY;
}

static __global__ void k_qsa_score_reduce_mask(
        const int64_t n_blocks, const int n_heads,
        const size_t nb01, const size_t nb02, const size_t nb11, const size_t nb1,
        const float scale,
        const char * __restrict__ src, const char * __restrict__ n_visible, char * __restrict__ dst) {
    const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) {
        return;
    }
    const int q = blockIdx.y;
    const int n_vis = *(const int *)(n_visible + int64_t(q) * nb11);
    float * out = (float *)(dst + int64_t(q) * nb1);
    if (b >= n_vis) {
        out[b] = -INFINITY;
        return;
    }
    const char * q_base = src + int64_t(q) * nb02;
    float sum = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float v = ((const float *)(q_base + int64_t(h) * nb01))[b];
        sum += fmaxf(0.0f, v);
    }
    out[b] = sum * scale;
}

void ggml_cuda_op_indexer_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto mask = dst->src[0];
    auto topk = dst->src[1];
    if (dst->op_params[1] == 1) {
        GGML_ASSERT(mask->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(topk != nullptr && topk->type == GGML_TYPE_I32 && topk->ne[0] == 1);
        float scale = 1.0f;
        std::memcpy(&scale, dst->op_params, sizeof(float));
        const int64_t n_blocks  = dst->ne[0];
        const int     n_queries = (int) dst->ne[1];
        const int     n_heads   = (int) mask->ne[1];
        const dim3 grid((unsigned int)((n_blocks + 255) / 256), (unsigned int) n_queries, 1);
        k_qsa_score_reduce_mask<<<grid, 256, 0, ctx.stream()>>>(
                n_blocks, n_heads,
                mask->nb[1], mask->nb[2], topk->nb[1], dst->nb[1],
                scale,
                (const char *)mask->data, (const char *)topk->data, (char *)dst->data);
        return;
    }
    if (mask->type == GGML_TYPE_I32) {
        if (dst->type == GGML_TYPE_F16) {
            k_visible_mask<<<ggml_nrows(dst), 256, 0, ctx.stream()>>>(dst->ne[0], (const int *)mask->data, (half *)dst->data);
        } else {
            k_visible_mask<<<ggml_nrows(dst), 256, 0, ctx.stream()>>>(dst->ne[0], (const int *)mask->data, (float *)dst->data);
        }
        return;
    }
    GGML_ASSERT(mask->ne[0] >= topk->ne[0]);
    GGML_ASSERT(mask->ne[1] >= topk->ne[1] && mask->ne[2] == topk->ne[2] && mask->ne[3] == topk->ne[3]);
    GGML_ASSERT(ggml_are_same_shape(mask, dst));
    GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    GGML_ASSERT(topk->type == GGML_TYPE_I32);
    GGML_ASSERT(mask->type == dst->type);

    int nrows = ggml_nrows(dst);

    if (dst->type == GGML_TYPE_F16) {
        k_indexer_mask<<<nrows, 256, 0, ctx.stream()>>>(dst->ne[0], dst->ne[1], dst->ne[2], topk->ne[0], topk->ne[1],
                mask->nb[1], mask->nb[2], mask->nb[3],
                topk->nb[1], topk->nb[2], topk->nb[3],
                dst->nb[1],  dst->nb[2],  dst->nb[3],
                (const half *)mask->data, (const int *)topk->data, (half *)dst->data);
    } else {
        k_indexer_mask<<<nrows, 256, 0, ctx.stream()>>>(dst->ne[0], dst->ne[1], dst->ne[2], topk->ne[0], topk->ne[1],
                mask->nb[1], mask->nb[2], mask->nb[3],
                topk->nb[1], topk->nb[2], topk->nb[3],
                dst->nb[1],  dst->nb[2],  dst->nb[3],
                (const float *)mask->data, (const int *)topk->data, (float *)dst->data);
    }

}

template <typename mask_t>
static __global__ void k_mask_to_index(int ne00, [[maybe_unused]] int ne0,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb1,  size_t nb2,  size_t nb3,
        const mask_t * __restrict__ mask, int * __restrict__ idx) {
    int i1 = blockIdx.x;
    int i2 = blockIdx.y;
    int i3 = blockIdx.z;

    mask_t zero;
    if constexpr (std::is_same_v<mask_t, half>) {
        zero = __float2half(0.0f);
    } else {
        zero = 0.0f;
    }
    __shared__ int counts[WARP_SIZE];
    const mask_t * mask_r = (const mask_t *)((const char *)mask + i1*nb01 + i2*nb02 + i3*nb03);
    int * idx_r = (int *)((char *)idx + i1*nb1 + i2*nb2 + i3*nb3);

    for (int j = threadIdx.x; j < ne0; j += WARP_SIZE) {
        idx_r[j] = -1;
    }

    int nOn = 0;
    for (int j = threadIdx.x; j < ne00; j += WARP_SIZE) {
        nOn += (mask_r[j] == zero ? 1 : 0);
    }
    counts[threadIdx.x] = nOn;
    __syncthreads();
    int cum[WARP_SIZE];
    int start = 0;
    for (int i = 0; i < WARP_SIZE; ++i) {
        cum[i] = start;
        start += counts[i];
    }
    start = cum[threadIdx.x];
    for (int j = threadIdx.x; j < ne00; j += WARP_SIZE) {
        if (mask_r[j] == zero) idx_r[start++] = j;
    }
}

// the list of k_mask_to_index for the mask concat(mask, visible top-k columns), in its order: column % WARP_SIZE, then column
template <typename mask_t>
static __global__ void k_mask_topk_to_index(int ne00, int ne0, int ntopk, int ntok, int P,
        size_t nb01, size_t nb11, size_t nb21, size_t nb1,
        const mask_t * __restrict__ mask, const int * __restrict__ topk, const char * __restrict__ n_visible, int * __restrict__ idx) {
    extern __shared__ uint32_t keys[];
    __shared__ int n_on;

    const int row = blockIdx.x;
    const mask_t * mask_r = (const mask_t *)((const char *)mask + row*nb01);
    int * idx_r = (int *)((char *)idx + row*nb1);

    mask_t zero;
    if constexpr (std::is_same_v<mask_t, half>) {
        zero = __float2half(0.0f);
    } else {
        zero = 0.0f;
    }

    if (threadIdx.x == 0) n_on = 0;
    for (int i = threadIdx.x; i < P; i += blockDim.x) keys[i] = 0xffffffff;
    __syncthreads();

    if (n_visible) {
        for (int j = threadIdx.x; j < ne00; j += blockDim.x) {
            if (mask_r[j] == zero) {
                const int s = atomicAdd(&n_on, 1);
                if (s < P) keys[s] = (uint32_t(j % WARP_SIZE) << 26) | uint32_t(j / WARP_SIZE);
            }
        }
    }
    if (row < ntok) {
        const int * t = (const int *)((const char *)topk + row*nb11);
        const int n = n_visible ? *(const int *)(n_visible + row*nb21) : 0;
        for (int j = threadIdx.x; j < ntopk; j += blockDim.x) {
            if (n_visible ? t[j] < n : mask_r[t[j]] == zero) {
                const int c = (n_visible ? ne00 : 0) + t[j];
                const int s = atomicAdd(&n_on, 1);
                if (s < P) keys[s] = (uint32_t(c % WARP_SIZE) << 26) | uint32_t(c / WARP_SIZE);
            }
        }
    }

    for (int size = 2; size <= P; size *= 2) {
        for (int stride = size/2; stride > 0; stride /= 2) {
            __syncthreads();
            for (int i = threadIdx.x; i < P/2; i += blockDim.x) {
                const int lo = 2*i - (i & (stride - 1));
                const int hi = lo + stride;
                const uint32_t a = keys[lo], b = keys[hi];
                if ((a > b) == ((lo & size) == 0)) { keys[lo] = b; keys[hi] = a; }
            }
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < ne0; j += blockDim.x) idx_r[j] = keys[j] == 0xffffffff ? -1 : int((keys[j] & 0x3ffffff)*WARP_SIZE + (keys[j] >> 26));
}

template <typename mask_t>
static void mask_topk_to_index_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * topk, ggml_tensor * dst) {
    ggml_cuda_pool_alloc<mask_t> mask(ctx.pool(), src->ne[0]*dst->ne[1]);
    const size_t nb1 = src->ne[0]*sizeof(mask_t);
    k_indexer_mask<<<dst->ne[1], 256, 0, ctx.stream()>>>(src->ne[0], dst->ne[1], 1, topk->ne[0], topk->ne[1],
            src->nb[1], 0, 0, topk->nb[1], 0, 0, nb1, 0, 0,
            (const mask_t *)src->data, (const int *)topk->data, mask.get());
    k_mask_to_index<<<dst->ne[1], WARP_SIZE, 0, ctx.stream()>>>(src->ne[0], dst->ne[0], nb1, 0, 0, dst->nb[1], 0, 0,
            mask.get(), (int *)dst->data);
}

static __global__ void k_visible_topk_to_index(int ne0, int ntopk, int ntok, int P,
        size_t nb01, size_t nb11, size_t nb1,
        const char * __restrict__ n_visible, const char * __restrict__ topk,
        const int * __restrict__ phys_map, int phys_map_len,
        int * __restrict__ idx) {
    extern __shared__ uint32_t keys[];
    __shared__ int n_on;

    const int row = blockIdx.x;
    int * idx_r = (int *)((char *)idx + row*nb1);

    if (row >= ntok) {
        for (int j = threadIdx.x; j < ne0; j += blockDim.x) idx_r[j] = -1;
        return;
    }

    if (threadIdx.x == 0) n_on = 0;
    for (int i = threadIdx.x; i < P; i += blockDim.x) keys[i] = 0xffffffffu;
    __syncthreads();

    const int n = *(const int *)(n_visible + row*nb01);
    const int * t = (const int *)(topk + row*nb11);
    for (int j = threadIdx.x; j < ntopk; j += blockDim.x) {
        const int c = t[j];
        if (c >= 0 && c < n) {
            const int s = atomicAdd(&n_on, 1);
            if (s < P) keys[s] = uint32_t(c);
        }
    }

    for (int size = 2; size <= P; size *= 2) {
        for (int stride = size/2; stride > 0; stride /= 2) {
            __syncthreads();
            for (int i = threadIdx.x; i < P/2; i += blockDim.x) {
                const int lo = 2*i - (i & (stride - 1));
                const int hi = lo + stride;
                const uint32_t a = keys[lo], b = keys[hi];
                if ((a > b) == ((lo & size) == 0)) { keys[lo] = b; keys[hi] = a; }
            }
        }
    }
    __syncthreads();

    int local_dup = 0;
    for (int i = threadIdx.x + 1; i < P; i += blockDim.x) {
        const uint32_t v = keys[i];
        if (v != 0xffffffffu && v == keys[i - 1]) {
            local_dup = 1;
            break;
        }
    }
    if (__syncthreads_or(local_dup)) {
        if (threadIdx.x == 0) {
            int out = 0;
            uint32_t prev = 0xffffffffu;
            for (int i = 0; i < P; ++i) {
                const uint32_t v = keys[i];
                if (v == 0xffffffffu) break;
                if (v != prev) {
                    keys[out++] = v;
                    prev = v;
                }
            }
            for (int i = out; i < ne0; ++i) keys[i] = 0xffffffffu;
        }
        __syncthreads();
    }

    for (int j = threadIdx.x; j < ne0; j += blockDim.x) {
        const uint32_t v = j < P ? keys[j] : 0xffffffffu;
        if (v == 0xffffffffu) {
            idx_r[j] = -1;
        } else if (phys_map != nullptr) {
            idx_r[j] = (int(v) < phys_map_len) ? phys_map[v] : -1;
        } else {
            idx_r[j] = int(v);
        }
    }
}

static __global__ void k_visible_topk_to_index_unsorted(int ne0, int ntopk, int ntok,
        size_t nb01, size_t nb11, size_t nb1,
        const char * __restrict__ n_visible, const char * __restrict__ topk,
        const int * __restrict__ phys_map, int phys_map_len,
        int * __restrict__ idx) {
    const int row = blockIdx.x;
    int * idx_r = (int *)((char *)idx + row*nb1);

    if (row >= ntok) {
        for (int j = threadIdx.x; j < ne0; j += blockDim.x) idx_r[j] = -1;
        return;
    }

    const int n = *(const int *)(n_visible + row*nb01);
    const int * t = (const int *)(topk + row*nb11);

#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA)
    constexpr int max_warps = 1024 / WARP_SIZE;
    __shared__ int warp_counts[max_warps];

    const int lane   = threadIdx.x & (WARP_SIZE - 1);
    const int warp   = threadIdx.x / WARP_SIZE;
    const int nwarps = blockDim.x / WARP_SIZE;

    int total_on = 0;
    for (int j0 = 0; j0 < ntopk; j0 += blockDim.x) {
        const int j = j0 + threadIdx.x;
        const int c = (j < ntopk) ? t[j] : -1;
        const bool valid = (c >= 0 && c < n);
        const unsigned int mask = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) {
            warp_counts[warp] = __popc(mask);
        }
        __syncthreads();

        int before = 0;
        int iter_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w >= nwarps) break;
            const int wc = warp_counts[w];
            if (w < warp) before += wc;
            iter_total += wc;
        }
        if (nwarps > 8) {
            for (int w = 8; w < nwarps; ++w) {
                const int wc = warp_counts[w];
                if (w < warp) before += wc;
                iter_total += wc;
            }
        }
        if (valid) {
            const int local_off = __popc(mask & ((1u << lane) - 1u));
            const int s = total_on + before + local_off;
            if (s < ne0) {
                idx_r[s] = phys_map != nullptr ? (c < phys_map_len ? phys_map[c] : -1) : c;
            }
        }
        total_on += iter_total;
        __syncthreads();
    }

    const int cnt = total_on < ne0 ? total_on : ne0;
    for (int j = cnt + threadIdx.x; j < ne0; j += blockDim.x) {
        idx_r[j] = -1;
    }
#else
    __shared__ int n_on;
    if (threadIdx.x == 0) n_on = 0;
    __syncthreads();

    for (int j = threadIdx.x; j < ntopk; j += blockDim.x) {
        const int c = t[j];
        if (c >= 0 && c < n) {
            const int s = atomicAdd(&n_on, 1);
            if (s < ne0) {
                idx_r[s] = phys_map != nullptr ? (c < phys_map_len ? phys_map[c] : -1) : c;
            }
        }
    }
    __syncthreads();

    const int cnt = n_on < ne0 ? n_on : ne0;
    for (int j = cnt + threadIdx.x; j < ne0; j += blockDim.x) {
        idx_r[j] = -1;
    }
#endif
}

void ggml_cuda_op_mask_to_index(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto src = dst->src[0];
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    if (src->type == GGML_TYPE_I32 && src->ne[0] == 1) {
        auto topk = dst->src[1];
        auto pmap = dst->src[2];
        GGML_ASSERT(topk != nullptr && topk->type == GGML_TYPE_I32);
        const int * phys_map = (pmap != nullptr && pmap->type == GGML_TYPE_I32) ? (const int *) pmap->data : nullptr;
        const int phys_map_len = (phys_map != nullptr) ? (int) pmap->ne[0] : 0;
        static const bool force_sort = []() {
            const char * e = std::getenv("ESE_CUDA_SORT_QSA_INDEX");
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        if (!force_sort) {
            k_visible_topk_to_index_unsorted<<<dst->ne[1], 256, 0, ctx.stream()>>>(
                dst->ne[0], topk->ne[0], src->ne[1], src->nb[1], topk->nb[1], dst->nb[1],
                (const char *)src->data, (const char *)topk->data, phys_map, phys_map_len, (int *)dst->data);
            return;
        }
        int P = 1;
        const int need = (int) std::max(dst->ne[0], topk->ne[0]);
        while (P < need) P *= 2;
        GGML_ASSERT(P <= 8192);
        k_visible_topk_to_index<<<dst->ne[1], 256, P*sizeof(uint32_t), ctx.stream()>>>(
                dst->ne[0], topk->ne[0], topk->ne[1], P,
                src->nb[1], topk->nb[1], dst->nb[1],
                (const char *)src->data, (const char *)topk->data, phys_map, phys_map_len, (int *)dst->data);
        return;
    }
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    if (auto topk = dst->src[1]) {
        auto vis = dst->src[2];
        const size_t nb21 = vis ? vis->nb[1] : 0;
        const char * vis_data = vis ? (const char *)vis->data : nullptr;
        int P = 1;
        while (P < dst->ne[0]) P *= 2;
        constexpr int max_keys = 8192; // P*4 bytes of shared memory
        if (!vis && P > max_keys) {
            if (src->type == GGML_TYPE_F16) {
                mask_topk_to_index_dense<half>(ctx, src, topk, dst);
            } else {
                mask_topk_to_index_dense<float>(ctx, src, topk, dst);
            }
            return;
        }
        if (src->type == GGML_TYPE_F16) {
            k_mask_topk_to_index<<<dst->ne[1], 256, P*sizeof(uint32_t), ctx.stream()>>>(src->ne[0], dst->ne[0], topk->ne[0], topk->ne[1], P,
                    src->nb[1], topk->nb[1], nb21, dst->nb[1],
                    (const half *)src->data, (const int *)topk->data, vis_data, (int *)dst->data);
        } else {
            k_mask_topk_to_index<<<dst->ne[1], 256, P*sizeof(uint32_t), ctx.stream()>>>(src->ne[0], dst->ne[0], topk->ne[0], topk->ne[1], P,
                    src->nb[1], topk->nb[1], nb21, dst->nb[1],
                    (const float *)src->data, (const int *)topk->data, vis_data, (int *)dst->data);
        }
        return;
    }
    GGML_ASSERT(src->ne[1] == dst->ne[1] && src->ne[2] == dst->ne[2] && src->ne[3] == dst->ne[3]);
    GGML_ASSERT(src->ne[0] >= dst->ne[0]);

    dim3 grid(dst->ne[1], dst->ne[2], dst->ne[3]);
    if (src->type == GGML_TYPE_F16) {
        k_mask_to_index<<<grid, WARP_SIZE, 0, ctx.stream()>>>(src->ne[0], dst->ne[0],
                src->nb[1], src->nb[2], src->nb[3],
                dst->nb[1], dst->nb[2], dst->nb[3],
                (const half *)src->data, (int *)dst->data);
    } else {
        k_mask_to_index<<<grid, WARP_SIZE, 0, ctx.stream()>>>(src->ne[0], dst->ne[0],
                src->nb[1], src->nb[2], src->nb[3],
                dst->nb[1], dst->nb[2], dst->nb[3],
                (const float *)src->data, (int *)dst->data);
    }

}
