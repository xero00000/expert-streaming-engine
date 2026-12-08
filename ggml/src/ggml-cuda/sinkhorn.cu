#include "common.cuh"
#include "sinkhorn.cuh"
#include "../ggml-hc-precise.h"

// Sinkhorn normalization of T independent S x S matrices (S <= 8, so a matrix is
// at most 64 floats). One thread per token: the whole matrix lives in a thread-local
// array and the 6-node-per-iteration graph chain collapses into this single kernel.
// Semantics match the reference: softmax over columns, column normalization,
// then (iters - 1) rounds of row + column normalization (ends on columns).
// Input is the flat [S*S, T] row-major tensor (column index fastest); output is
// [S, S, T] with ne0 = row, i.e. transposed on write.

template <int S>
static __global__ void k_sinkhorn(const float * __restrict__ x, float * __restrict__ dst,
                                  const int64_t T, const int iters, const float eps,
                                  const int transposed, const int64_t nb1) {
    const int64_t t = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= T) {
        return;
    }

    const float * xt = (const float *)((const char *) x + t*nb1);
    float m[S*S];

    #pragma unroll
    for (int r = 0; r < S; ++r) {
        float mx = xt[r*S];
        for (int c = 1; c < S; ++c) mx = fmaxf(mx, xt[r*S + c]);
        float sum = 0.0f;
        for (int c = 0; c < S; ++c) { m[r*S + c] = expf(xt[r*S + c] - mx); sum += m[r*S + c]; }
        for (int c = 0; c < S; ++c) m[r*S + c] = m[r*S + c]/sum + eps;
    }
    #pragma unroll
    for (int c = 0; c < S; ++c) {
        float sum = eps;
        for (int r = 0; r < S; ++r) sum += m[r*S + c];
        for (int r = 0; r < S; ++r) m[r*S + c] /= sum;
    }
    for (int i = 0; i < iters - 1; ++i) {
        #pragma unroll
        for (int r = 0; r < S; ++r) {
            float sum = eps;
            for (int c = 0; c < S; ++c) sum += m[r*S + c];
            for (int c = 0; c < S; ++c) m[r*S + c] /= sum;
        }
        #pragma unroll
        for (int c = 0; c < S; ++c) {
            float sum = eps;
            for (int r = 0; r < S; ++r) sum += m[r*S + c];
            for (int r = 0; r < S; ++r) m[r*S + c] /= sum;
        }
    }

    float * yt = dst + t*S*S;
    if (transposed) {
        #pragma unroll
        for (int c = 0; c < S; ++c) {
            for (int r = 0; r < S; ++r) yt[c*S + r] = m[r*S + c];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < S*S; ++k) yt[k] = m[k];
    }
}

template <int S>
static __global__ void k_hc_pre(const float * __restrict__ x, const float * __restrict__ scale,
        const float * __restrict__ bias, float * __restrict__ dst,
        const int64_t T, const int iters, const float eps, bool transposed, const float clamp, const int64_t nb1) {
    const int64_t t = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= T) {
        return;
    }

    float m[S*S];

    const float * x_pre  = (const float *)((const char *) x + t*nb1);
    const float * x_post = x_pre + S;
    const float * x_comb = x_pre + 2*S;

    float * y_pre  = dst + S*t;
    float * y_post = dst + S*(T + t);
    float * y_comb = dst + 2*S*T + S*S*t;

    #pragma unroll
    for (int i = 0; i < S; ++i) {
        float val = x_pre[i] * scale[0] + bias[i];
        y_pre[i]  = 1.f / (1.f + expf(-val)) + eps;
    }

    #pragma unroll
    for (int i = 0; i < S; ++i) {
        float val = x_post[i] * scale[1] + bias[S + i];
        y_post[i]  = 2.f / (1.f + expf(-val));
    }

    #pragma unroll
    for (int i = 0; i < S*S; ++i) {
        m[i] = x_comb[i] * scale[2] + bias[2*S + i];
        if (clamp > 0.0f) {
            m[i] = fminf(fmaxf(m[i], -clamp), clamp);
        }
    }

    #pragma unroll
    for (int r = 0; r < S; ++r) {
        float mx = m[r*S];
        for (int c = 1; c < S; ++c) mx = fmaxf(mx, m[r*S + c]);
        float sum = 0.0f;
        for (int c = 0; c < S; ++c) { m[r*S + c] = expf(m[r*S + c] - mx); sum += m[r*S + c]; }
        for (int c = 0; c < S; ++c) m[r*S + c] = m[r*S + c]/sum + eps;
    }
    // Add epsilon after the completed reduction, matching hc_split_sinkhorn.
    #pragma unroll
    for (int c = 0; c < S; ++c) {
        float sum = 0.0f;
        for (int r = 0; r < S; ++r) sum += m[r*S + c];
        sum += eps;
        for (int r = 0; r < S; ++r) m[r*S + c] /= sum;
    }
    for (int i = 0; i < iters - 1; ++i) {
        #pragma unroll
        for (int r = 0; r < S; ++r) {
            float sum = 0.0f;
            for (int c = 0; c < S; ++c) sum += m[r*S + c];
            sum += eps;
            for (int c = 0; c < S; ++c) m[r*S + c] /= sum;
        }
        #pragma unroll
        for (int c = 0; c < S; ++c) {
            float sum = 0.0f;
            for (int r = 0; r < S; ++r) sum += m[r*S + c];
            sum += eps;
            for (int r = 0; r < S; ++r) m[r*S + c] /= sum;
        }
    }

    if (transposed) {
        #pragma unroll
        for (int c = 0; c < S; ++c) {
            #pragma unroll
            for (int r = 0; r < S; ++r) y_comb[c*S + r] = m[r*S + c];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < S*S; ++i) y_comb[i] = m[i];
    }
}

template <int S>

static __global__ void k_hc_post(int ne0, const float * __restrict__ x, const float * __restrict__ post,
        const float * __restrict__ res, const float * __restrict__ comb, float * __restrict__ dst,
        const int nelem, size_t nbx1, size_t nbp1, size_t nbc2, size_t nbr1, size_t nbr2,
        size_t nb1, size_t nb2) {

    int ii = blockIdx.x*blockDim.x + threadIdx.x;
    if (ii >= nelem) {
        return;
    }
    int i0 = ii % ne0;
    int i1 = ii / ne0;

    float r[S];

    const float * x_r    = (const float *)((const char *)x + i1*nbx1);
    const float * post_r = (const float *)((const char *)post + i1*nbp1);
    const float * comb_r = (const float *)((const char *)comb + i1*nbc2);

    #pragma unroll
    for (int j = 0; j < S; ++j) {
        const float * res_r  = (const float *)((const char *)res + i1*nbr2 + j*nbr1);
        r[j] = res_r[i0];
    }

    #pragma unroll
    for (int i = 0; i < S; ++i) {
        float sum = x_r[i0] * post_r[i];
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            sum += comb_r[j*S + i] * r[j];
        }
        float * dst_r = (float *)((char *)dst + i1*nb2 + i*nb1);
        dst_r[i0] = sum;
    }

}

void ggml_cuda_op_sinkhorn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const int S     = dst->op_params[0];
    const int iters = dst->op_params[1];
    float eps;
    memcpy(&eps, &dst->op_params[2], sizeof(float));
    const int transposed = dst->op_params[3];
    const int64_t T = src0->ne[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(S >= 1 && S <= 8);
    GGML_ASSERT(src0->ne[0] == (int64_t) S * S);
    GGML_ASSERT(ggml_is_contiguous(dst));

    if (T == 0) {
        return;
    }

    const int block = 256;
    const int64_t grid = (T + block - 1)/block;
    cudaStream_t stream = ctx.stream();

    const float * x = (const float *) src0->data;
    float * y = (float *) dst->data;

    switch (S) {
        case 1: k_sinkhorn<1><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 2: k_sinkhorn<2><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 3: k_sinkhorn<3><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 4: k_sinkhorn<4><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 5: k_sinkhorn<5><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 6: k_sinkhorn<6><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 7: k_sinkhorn<7><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        case 8: k_sinkhorn<8><<<grid, block, 0, stream>>>(x, y, T, iters, eps, transposed, src0->nb[1]); break;
        default: GGML_ABORT("sinkhorn: unsupported S");
    }
}

void ggml_cuda_op_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const int S     = dst->op_params[0];
    const int iters = dst->op_params[1];
    const int trans = dst->op_params[3];
    float eps;
    memcpy(&eps, &dst->op_params[2], sizeof(float));
    float clamp;
    memcpy(&clamp, &dst->op_params[4], sizeof(float));
    const int64_t T = src0->ne[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(S >= 1 && S <= 8);
    GGML_ASSERT(src0->ne[0] == (int64_t) S * S + 2 * S);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(src1->ne[0] >= 3 && ggml_nrows(src1) == 1);
    GGML_ASSERT(src2->ne[0] >= S*(S+2) && ggml_nrows(src2) == 1);

    if (T == 0) {
        return;
    }

    const int block = 256;
    const int64_t grid = (T + block - 1)/block;
    cudaStream_t stream = ctx.stream();

    const float * x = (const float *) src0->data;
    const float * s = (const float *) src1->data;
    const float * b = (const float *) src2->data;
    float * y = (float *) dst->data;

    switch (S) {
        case 1: k_hc_pre<1><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 2: k_hc_pre<2><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 3: k_hc_pre<3><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 4: k_hc_pre<4><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 5: k_hc_pre<5><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 6: k_hc_pre<6><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 7: k_hc_pre<7><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        case 8: k_hc_pre<8><<<grid, block, 0, stream>>>(x, s, b, y, T, iters, eps, trans, clamp, src0->nb[1]); break;
        default: GGML_ABORT("hc_pre: unsupported S");
    }
}

// One block per token: compute the small FP64 matrix once, then share it
// across hidden elements. No temporary device allocation or host fallback.
static __global__ void k_hc_post_precise(
        const float * x, const float * projected, const float * res,
        const float * scale, const float * bias, float * dst,
        int64_t H, int S, int iterations, float eps,
        size_t nx1, size_t np1, size_t nr1, size_t nr2, size_t nd1, size_t nd2) {
    const int64_t t = blockIdx.x;
    __shared__ double post[8];
    __shared__ double comb[64];
    if (threadIdx.x == 0) {
        ggml_hc_precise_coefficients((const float *) ((const char *) projected + t*np1),
                scale, bias, S, iterations, eps, post, comb);
    }
    __syncthreads();
    const float * value = (const float *) ((const char *) x + t*nx1);
    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        for (int d = 0; d < S; ++d) {
            double sum = 0.0;
            for (int r = 0; r < S; ++r) {
                const float v = ((const float *) ((const char *) res + t*nr2 + r*nr1))[h];
                sum = ggml_hc_add(sum, ggml_hc_mul(comb[r*S+d], v));
            }
            ((float *) ((char *) dst + t*nd2 + d*nd1))[h] =
                float(ggml_hc_add(sum, ggml_hc_mul(post[d], value[h])));
        }
    }
}

template <bool gated>
static __global__ void k_hc_post_identity(
        const int64_t H,
        const float * __restrict__ x,
        const float * __restrict__ post,
        const float * __restrict__ res,
        float * __restrict__ dst,
        const size_t nx1, const size_t np1,
        const size_t nr1, const size_t nr2,
        const size_t nd1, const size_t nd2,
        const float gate_scale_in, const float gate_scale_out) {
    const int64_t h = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) {
        return;
    }
    const int     s = blockIdx.y;
    const int64_t t = blockIdx.z;

    float w = ((const float *)((const char *)post + t * np1))[s];
    if constexpr (gated) {
        w = gate_scale_out / (1.0f + expf(-(gate_scale_in * w)));
    }
    const float xv = ((const float *)((const char *)x + t * nx1))[h];
    const float rv = ((const float *)((const char *)res + t * nr2 + s * nr1))[h];
    ((float *)((char *)dst + t * nd2 + s * nd1))[h] = rv + xv * w;
}

template <bool gated>
static __global__ void k_hc_post_identity_vec4(
        const int64_t H4,
        const int     S,
        const float * __restrict__ x,
        const float * __restrict__ post,
        const float * __restrict__ res,
        float * __restrict__ dst,
        const size_t nx1, const size_t np1,
        const size_t nr1, const size_t nr2,
        const size_t nd1, const size_t nd2,
        const float gate_scale_in, const float gate_scale_out) {
    const int64_t h4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h4 >= H4) {
        return;
    }
    const int64_t t = blockIdx.y;
    const float * post_t = (const float *)((const char *)post + t * np1);
    const float4 xv = reinterpret_cast<const float4 *>((const char *)x + t * nx1)[h4];
    const char * res_t = (const char *)res + t * nr2;
    char * dst_t = (char *)dst + t * nd2;
    for (int s = 0; s < S; ++s) {
        float w = post_t[s];
        if constexpr (gated) {
            w = gate_scale_out / (1.0f + expf(-(gate_scale_in * w)));
        }
        const float4 rv = reinterpret_cast<const float4 *>(res_t + s * nr1)[h4];
        float4 out;
        out.x = fmaf(xv.x, w, rv.x);
        out.y = fmaf(xv.y, w, rv.y);
        out.z = fmaf(xv.z, w, rv.z);
        out.w = fmaf(xv.w, w, rv.w);
        reinterpret_cast<float4 *>(dst_t + s * nd1)[h4] = out;
    }
}

static __global__ void k_hc_post_identity_ffn_vec4(
        const int64_t H4,
        const int     S,
        const float * __restrict__ routed,
        const float * __restrict__ shared,
        const float * __restrict__ shared_gate,
        const float * __restrict__ post,
        const float * __restrict__ res,
        float * __restrict__ dst,
        const size_t nro1, const size_t nsh1, const size_t np1,
        const size_t nr1, const size_t nr2,
        const size_t nd1, const size_t nd2,
        const float gate_scale_in, const float gate_scale_out) {
    const int64_t h4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h4 >= H4) {
        return;
    }
    const int64_t t = blockIdx.y;
    const float sg = 1.0f / (1.0f + expf(-shared_gate[t]));
    const float4 ro = reinterpret_cast<const float4 *>((const char *)routed + t * nro1)[h4];
    const float4 sh = reinterpret_cast<const float4 *>((const char *)shared + t * nsh1)[h4];
    float4 xv;
    xv.x = fmaf(sh.x, sg, ro.x);
    xv.y = fmaf(sh.y, sg, ro.y);
    xv.z = fmaf(sh.z, sg, ro.z);
    xv.w = fmaf(sh.w, sg, ro.w);

    const float * post_t = (const float *)((const char *)post + t * np1);
    const char * res_t = (const char *)res + t * nr2;
    char * dst_t = (char *)dst + t * nd2;
    for (int s = 0; s < S; ++s) {
        const float w = gate_scale_out / (1.0f + expf(-(gate_scale_in * post_t[s])));
        const float4 rv = reinterpret_cast<const float4 *>(res_t + s * nr1)[h4];
        float4 out;
        out.x = fmaf(xv.x, w, rv.x);
        out.y = fmaf(xv.y, w, rv.y);
        out.z = fmaf(xv.z, w, rv.z);
        out.w = fmaf(xv.w, w, rv.w);
        reinterpret_cast<float4 *>(dst_t + s * nd1)[h4] = out;
    }
}

void ggml_cuda_op_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op_params[0] == 1) {
        const auto * x = dst->src[0], * projected = dst->src[1], * res = dst->src[2];
        float eps;
        memcpy(&eps, &dst->op_params[2], sizeof(eps));
        if (res->ne[2] == 0) return;
        k_hc_post_precise<<<res->ne[2], 256, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) projected->data, (const float *) res->data,
                (const float *) dst->src[3]->data, (const float *) dst->src[4]->data, (float *) dst->data,
                res->ne[0], int(res->ne[1]), dst->op_params[1], eps,
                x->nb[1], projected->nb[1], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]);
        return;
    }
    if (dst->op_params[0] == 2 || dst->src[3] == nullptr) {
        const ggml_tensor * x    = dst->src[0];
        const ggml_tensor * post = dst->src[1];
        const ggml_tensor * res  = dst->src[2];
        const int64_t H = x->ne[0];
        const int     S = (int)post->ne[0];
        const int64_t T = x->ne[1];
        if (H == 0 || S == 0 || T == 0) return;
        const bool res_is_2d = res->ne[2] == 1 && res->ne[0] == H * S && res->ne[1] == T;
        const size_t nr1 = res_is_2d ? (size_t) H * sizeof(float) : res->nb[1];
        const size_t nr2 = res_is_2d ? res->nb[1]                 : res->nb[2];
        const size_t nd1 = res_is_2d ? (size_t) H * sizeof(float) : dst->nb[1];
        const size_t nd2 = res_is_2d ? dst->nb[1]                 : dst->nb[2];
        const bool gated = dst->op_params[0] == 2;
        float gate_scale_in = 1.0f, gate_scale_out = 1.0f;
        if (gated) {
            memcpy(&gate_scale_in,  &dst->op_params[1], sizeof(gate_scale_in));
            memcpy(&gate_scale_out, &dst->op_params[2], sizeof(gate_scale_out));
        }
        const bool aligned16 = (H % 4 == 0) && (S <= 8) &&
            ((((uintptr_t)x->data | (uintptr_t)res->data | (uintptr_t)dst->data |
               x->nb[1] | nr1 | nr2 | nd1 | nd2) & 15) == 0);
        if (aligned16) {
            const int64_t H4 = H / 4;
            const int kBlockSize = T <= 8 ? 32 : 256;
            const dim3 grid((unsigned int)((H4 + kBlockSize - 1) / kBlockSize), (unsigned int)T, 1);
            if (gated) {
                k_hc_post_identity_vec4<true><<<grid, kBlockSize, 0, ctx.stream()>>>(
                        H4, S, (const float *)x->data, (const float *)post->data, (const float *)res->data,
                        (float *)dst->data, x->nb[1], post->nb[1], nr1, nr2, nd1, nd2,
                        gate_scale_in, gate_scale_out);
            } else {
                k_hc_post_identity_vec4<false><<<grid, kBlockSize, 0, ctx.stream()>>>(
                        H4, S, (const float *)x->data, (const float *)post->data, (const float *)res->data,
                        (float *)dst->data, x->nb[1], post->nb[1], nr1, nr2, nd1, nd2,
                        1.0f, 1.0f);
            }
            return;
        }
        constexpr int kBlockSize = 256;
        const dim3 grid((H + kBlockSize - 1) / kBlockSize, S, T);
        if (gated) {
            k_hc_post_identity<true><<<grid, kBlockSize, 0, ctx.stream()>>>(
                    H, (const float *)x->data, (const float *)post->data, (const float *)res->data,
                    (float *)dst->data, x->nb[1], post->nb[1], nr1, nr2, nd1, nd2,
                    gate_scale_in, gate_scale_out);
        } else {
            k_hc_post_identity<false><<<grid, kBlockSize, 0, ctx.stream()>>>(
                    H, (const float *)x->data, (const float *)post->data, (const float *)res->data,
                    (float *)dst->data, x->nb[1], post->nb[1], nr1, nr2, nd1, nd2,
                    1.0f, 1.0f);
        }
        return;
    }
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * post = dst->src[1];
    const ggml_tensor * res  = dst->src[2];
    const ggml_tensor * comb = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && post->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && comb->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[0] == res->ne[0]);
    GGML_ASSERT(x->ne[1] == res->ne[2] && x->ne[1] == post->ne[1] && x->ne[1] == comb->ne[2]);
    GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1 && post->ne[2] == 1 && post->ne[3] == 1 && res->ne[3] == 1 && comb->ne[3] == 1);
    GGML_ASSERT(post->ne[0] == res->ne[1] && post->ne[0] == comb->ne[0] && post->ne[0] == comb->ne[1]);

    int S = post->ne[0];

    constexpr int kBlockSize = 256;
    int nelem = x->ne[0]*x->ne[1];
    int nblock = (nelem + kBlockSize - 1)/kBlockSize;
    auto x_d = (const float *)x->data;
    auto post_d = (const float *)post->data;
    auto res_d = (const float *)res->data;
    auto comb_d = (const float *)comb->data;
    auto dst_d = (float *)dst->data;

    switch (S) {
        case 1: k_hc_post<1><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 2: k_hc_post<2><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 3: k_hc_post<3><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 4: k_hc_post<4><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 5: k_hc_post<5><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 6: k_hc_post<6><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 7: k_hc_post<7><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        case 8: k_hc_post<8><<<nblock, kBlockSize, 0, ctx.stream()>>>(x->ne[0], x_d, post_d, res_d, comb_d, dst_d,
                        nelem, x->nb[1], post->nb[1], comb->nb[2], res->nb[1], res->nb[2], dst->nb[1], dst->nb[2]); break;
        default: GGML_ABORT("hc_post: unsupported S");
    }
}

bool ggml_cuda_op_hc_post_ffn_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mul_unary, const ggml_tensor * add_node, ggml_tensor * hc_post) {
    if (!mul_unary || !add_node || !hc_post) return false;
    if (mul_unary->op != GGML_OP_FUSED_MUL_UNARY ||
        (ggml_unary_op) mul_unary->op_params[0] != GGML_UNARY_OP_SIGMOID) return false;
    if (add_node->op != GGML_OP_ADD || hc_post->op != GGML_OP_HC_POST || hc_post->op_params[0] != 2) return false;
    if (hc_post->src[0] != add_node) return false;

    const ggml_tensor * sh_gate = mul_unary->src[0];
    const ggml_tensor * shared  = mul_unary->src[1];
    const ggml_tensor * routed  = (add_node->src[0] == mul_unary) ? add_node->src[1]
                                : (add_node->src[1] == mul_unary) ? add_node->src[0] : nullptr;
    const ggml_tensor * post = hc_post->src[1];
    const ggml_tensor * res  = hc_post->src[2];
    if (!sh_gate || !shared || !routed || !post || !res) return false;
    if (sh_gate->type != GGML_TYPE_F32 || shared->type != GGML_TYPE_F32 ||
        routed->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        res->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(sh_gate) || !ggml_is_contiguous(shared) ||
        !ggml_is_contiguous(routed) || !ggml_is_contiguous(res) || !ggml_is_contiguous(hc_post)) return false;
    if (!ggml_are_same_shape(routed, shared) || routed->ne[2] != 1 || routed->ne[3] != 1) return false;
    const int64_t H = routed->ne[0];
    const int64_t T = routed->ne[1];
    const int     S = (int) post->ne[0];
    if (H == 0 || T == 0 || S == 0 || S > 8 || (H % 4) != 0) return false;
    if (sh_gate->ne[0] != 1 || sh_gate->ne[1] != T || sh_gate->ne[2] != 1 || sh_gate->ne[3] != 1) return false;
    if (post->ne[1] != T || post->nb[0] != sizeof(float)) return false;

    const bool res_is_2d = res->ne[2] == 1 && res->ne[0] == H * S && res->ne[1] == T;
    if (!res_is_2d) return false;
    const size_t nr1 = (size_t) H * sizeof(float);
    const size_t nr2 = res->nb[1];
    const size_t nd1 = (size_t) H * sizeof(float);
    const size_t nd2 = hc_post->nb[1];
    if ((((uintptr_t)routed->data | (uintptr_t)shared->data | (uintptr_t)res->data | (uintptr_t)hc_post->data |
          routed->nb[1] | shared->nb[1] | nr1 | nr2 | nd1 | nd2) & 15) != 0) {
        return false;
    }

    float gate_scale_in = 1.0f, gate_scale_out = 1.0f;
    memcpy(&gate_scale_in,  &hc_post->op_params[1], sizeof(gate_scale_in));
    memcpy(&gate_scale_out, &hc_post->op_params[2], sizeof(gate_scale_out));

    const int64_t H4 = H / 4;
    const int kBlockSize = T <= 8 ? 32 : 256;
    const dim3 grid((unsigned int)((H4 + kBlockSize - 1) / kBlockSize), (unsigned int)T, 1);
    k_hc_post_identity_ffn_vec4<<<grid, kBlockSize, 0, ctx.stream()>>>(
            H4, S, (const float *)routed->data, (const float *)shared->data,
            (const float *)sh_gate->data, (const float *)post->data,
            (const float *)res->data, (float *)hc_post->data,
            routed->nb[1], shared->nb[1], post->nb[1],
            nr1, nr2, nd1, nd2, gate_scale_in, gate_scale_out);
    return true;
}

template <int vecs_per_thread, bool is_ffn, bool gated, bool emit_q8_1>
static __global__ void k_hc_post_identity_rms_vec4(
        const int     S,
        const float * __restrict__ x_or_routed,
        const float * __restrict__ shared,
        const float * __restrict__ shared_gate,
        const float * __restrict__ post,
        const float * __restrict__ res,
        float       * __restrict__ hc_dst,
        const float * __restrict__ rms_y,
        float       * __restrict__ rms_dst,
        block_q8_1  * __restrict__ q8_1_dst,
        const size_t nx1, const size_t nsh1, const size_t np1,
        const size_t nr1, const size_t nr2,
        const size_t nd1, const size_t nd2,
        const float gate_scale_in, const float gate_scale_out,
        const float eps) {
    constexpr int block_size = 256;
    constexpr int ncols = block_size * vecs_per_thread * 4;

    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * post_t = (const float *)((const char *)post + (size_t)t * np1);
    float w = post_t[s];
    if constexpr (gated) {
        w = gate_scale_out / (1.0f + expf(-(gate_scale_in * w)));
    }
    float sg = 0.0f;
    if constexpr (is_ffn) {
        sg = 1.0f / (1.0f + expf(-shared_gate[t]));
    }

    const float4 * x4   = reinterpret_cast<const float4 *>((const char *)x_or_routed + (size_t)t * nx1);
    const float4 * sh4  = is_ffn ? reinterpret_cast<const float4 *>((const char *)shared + (size_t)t * nsh1) : nullptr;
    const float4 * res4 = reinterpret_cast<const float4 *>((const char *)res + (size_t)t * nr2 + (size_t)s * nr1);
    float4       * hc4  = reinterpret_cast<float4 *>((char *)hc_dst + (size_t)t * nd2 + (size_t)s * nd1);

    float4 v_out[vecs_per_thread];
    float tmp = 0.0f;
#pragma unroll
    for (int v = 0; v < vecs_per_thread; ++v) {
        const int h4 = tid + v * block_size;
        float4 xv;
        if constexpr (is_ffn) {
            const float4 ro = x4[h4];
            const float4 sh = sh4[h4];
            xv.x = fmaf(sh.x, sg, ro.x);
            xv.y = fmaf(sh.y, sg, ro.y);
            xv.z = fmaf(sh.z, sg, ro.z);
            xv.w = fmaf(sh.w, sg, ro.w);
        } else {
            xv = x4[h4];
        }
        const float4 rv = res4[h4];
        float4 out;
        out.x = fmaf(xv.x, w, rv.x);
        out.y = fmaf(xv.y, w, rv.y);
        out.z = fmaf(xv.z, w, rv.z);
        out.w = fmaf(xv.w, w, rv.w);
        hc4[h4] = out;
        v_out[v] = out;
        tmp = fmaf(out.x, out.x, tmp);
        tmp = fmaf(out.y, out.y, tmp);
        tmp = fmaf(out.z, out.z, tmp);
        tmp = fmaf(out.w, out.w, tmp);
    }

    tmp = warp_reduce_sum(tmp);
    __shared__ float s_sum[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        s_sum[warp_id] = tmp;
    }
    __syncthreads();
    tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.0f;
    tmp = warp_reduce_sum(tmp);

    const float scale = rsqrtf(tmp / ncols + eps);
    const int64_t row = (int64_t)t * S + s;
    const float4 * y4 = reinterpret_cast<const float4 *>(rms_y + (size_t)s * ncols);
    float4 * dst4     = reinterpret_cast<float4 *>(rms_dst + (size_t)row * ncols);
    const int lane8 = tid & 7;
    const int64_t row_ib_base = row * (ncols / QK8_1);

#pragma unroll
    for (int v = 0; v < vecs_per_thread; ++v) {
        const int col4 = tid + v * block_size;
        const float4 yi = y4[col4];
        float4 out;
        out.x = scale * yi.x * v_out[v].x;
        out.y = scale * yi.y * v_out[v].y;
        out.z = scale * yi.z * v_out[v].z;
        out.w = scale * yi.w * v_out[v].w;
        dst4[col4] = out;
        if constexpr (emit_q8_1) {
            float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
            float qsum = (out.x + out.y) + (out.z + out.w);
#pragma unroll
            for (int mask = 4; mask >= 1; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 8));
                qsum += __shfl_xor_sync(0xffffffff, qsum, mask, 8);
            }
            const float d = amax / 127.0f;
            const int64_t ib = row_ib_base + (col4 >> 3);
            const int base_q = lane8 << 2;
            q8_1_dst[ib].qs[base_q + 0] = amax == 0.0f ? 0 : (int8_t)roundf(out.x / d);
            q8_1_dst[ib].qs[base_q + 1] = amax == 0.0f ? 0 : (int8_t)roundf(out.y / d);
            q8_1_dst[ib].qs[base_q + 2] = amax == 0.0f ? 0 : (int8_t)roundf(out.z / d);
            q8_1_dst[ib].qs[base_q + 3] = amax == 0.0f ? 0 : (int8_t)roundf(out.w / d);
            if (lane8 == 0) {
                reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
                reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
            }
        }
    }
}

static bool hc_post_rms_check_rms(const ggml_tensor * hc_post, const ggml_tensor * rms_node,
        int64_t H, int S, int64_t T, float & eps_out) {
    if (!rms_node || rms_node->op != GGML_OP_FUSED_RMS_NORM) return false;
    if (rms_node->op_params[1] != S || S <= 1) return false;
    const ggml_tensor * r_src = rms_node->src[0];
    const ggml_tensor * r_y   = rms_node->src[1];
    if (!r_src || !r_y) return false;
    if (r_src->data != hc_post->data) return false;
    if (r_src->type != GGML_TYPE_F32 || r_y->type != GGML_TYPE_F32 || rms_node->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(r_src) || !ggml_is_contiguous(rms_node)) return false;
    if (r_src->ne[0] != H * S || ggml_nrows(r_src) != T) return false;
    if (r_y->ne[0] != H * S || ggml_nrows(r_y) != 1 || !ggml_are_same_shape(r_src, rms_node)) return false;
    if (H != 1024 && H != 2048 && H != 4096) return false;
    if ((((uintptr_t)r_y->data | (uintptr_t)rms_node->data) & 15) != 0) return false;
    memcpy(&eps_out, rms_node->op_params, sizeof(float));
    return true;
}

template <bool is_ffn, bool gated>
static void launch_hc_post_rms(cudaStream_t stream, int64_t H, int S, int64_t T,
        const float * x_or_routed, const float * shared, const float * shared_gate,
        const float * post, const float * res, float * hc_dst,
        const float * rms_y, float * rms_dst, void * q8_1_dst,
        size_t nx1, size_t nsh1, size_t np1, size_t nr1, size_t nr2, size_t nd1, size_t nd2,
        float gate_scale_in, float gate_scale_out, float eps) {
    const dim3 grid((unsigned int)S, (unsigned int)T, 1);
    auto dispatch = [&](auto emit_tag) {
        constexpr bool E = decltype(emit_tag)::value;
        block_q8_1 * q8 = (block_q8_1 *)q8_1_dst;
        if (H == 1024) {
            k_hc_post_identity_rms_vec4<1, is_ffn, gated, E><<<grid, 256, 0, stream>>>(
                    S, x_or_routed, shared, shared_gate, post, res, hc_dst, rms_y, rms_dst, q8,
                    nx1, nsh1, np1, nr1, nr2, nd1, nd2, gate_scale_in, gate_scale_out, eps);
        } else if (H == 2048) {
            k_hc_post_identity_rms_vec4<2, is_ffn, gated, E><<<grid, 256, 0, stream>>>(
                    S, x_or_routed, shared, shared_gate, post, res, hc_dst, rms_y, rms_dst, q8,
                    nx1, nsh1, np1, nr1, nr2, nd1, nd2, gate_scale_in, gate_scale_out, eps);
        } else {
            k_hc_post_identity_rms_vec4<4, is_ffn, gated, E><<<grid, 256, 0, stream>>>(
                    S, x_or_routed, shared, shared_gate, post, res, hc_dst, rms_y, rms_dst, q8,
                    nx1, nsh1, np1, nr1, nr2, nd1, nd2, gate_scale_in, gate_scale_out, eps);
        }
    };
    if (q8_1_dst != nullptr) {
        dispatch(std::true_type{});
    } else {
        dispatch(std::false_type{});
    }
}

bool ggml_cuda_op_hc_post_rms_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post, ggml_tensor * rms_node, void * q8_1_dst) {
    if (!hc_post || !rms_node) return false;
    if (hc_post->op != GGML_OP_HC_POST) return false;
    if (!(hc_post->op_params[0] == 2 || hc_post->src[3] == nullptr)) return false;
    if (hc_post->op_params[0] == 1) return false;
    const ggml_tensor * x    = hc_post->src[0];
    const ggml_tensor * post = hc_post->src[1];
    const ggml_tensor * res  = hc_post->src[2];
    if (!x || !post || !res) return false;
    if (x->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        res->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(res) || !ggml_is_contiguous(hc_post) ||
        x->nb[0] != sizeof(float) || post->nb[0] != sizeof(float)) return false;
    const int64_t H = x->ne[0];
    const int     S = (int)post->ne[0];
    const int64_t T = x->ne[1];
    if (H == 0 || S <= 1 || S > 8 || T == 0) return false;
    const bool res_is_2d = res->ne[2] == 1 && res->ne[0] == H * S && res->ne[1] == T;
    if (!res_is_2d) return false;

    float eps = 0.0f;
    if (!hc_post_rms_check_rms(hc_post, rms_node, H, S, T, eps)) return false;

    const size_t nr1 = (size_t)H * sizeof(float);
    const size_t nr2 = res->nb[1];
    const size_t nd1 = (size_t)H * sizeof(float);
    const size_t nd2 = hc_post->nb[1];
    if ((((uintptr_t)x->data | (uintptr_t)res->data | (uintptr_t)hc_post->data |
          x->nb[1] | nr1 | nr2 | nd1 | nd2) & 15) != 0) return false;

    const bool gated = hc_post->op_params[0] == 2;
    float gate_scale_in = 1.0f, gate_scale_out = 1.0f;
    if (gated) {
        memcpy(&gate_scale_in,  &hc_post->op_params[1], sizeof(gate_scale_in));
        memcpy(&gate_scale_out, &hc_post->op_params[2], sizeof(gate_scale_out));
        launch_hc_post_rms<false, true>(ctx.stream(), H, S, T,
                (const float *)x->data, nullptr, nullptr,
                (const float *)post->data, (const float *)res->data, (float *)hc_post->data,
                (const float *)rms_node->src[1]->data, (float *)rms_node->data, q8_1_dst,
                x->nb[1], 0, post->nb[1], nr1, nr2, nd1, nd2, gate_scale_in, gate_scale_out, eps);
    } else {
        launch_hc_post_rms<false, false>(ctx.stream(), H, S, T,
                (const float *)x->data, nullptr, nullptr,
                (const float *)post->data, (const float *)res->data, (float *)hc_post->data,
                (const float *)rms_node->src[1]->data, (float *)rms_node->data, q8_1_dst,
                x->nb[1], 0, post->nb[1], nr1, nr2, nd1, nd2, 1.0f, 1.0f, eps);
    }
    return true;
}

bool ggml_cuda_op_hc_post_ffn_rms_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mul_unary, const ggml_tensor * add_node,
        ggml_tensor * hc_post, ggml_tensor * rms_node, void * q8_1_dst) {
    if (!mul_unary || !add_node || !hc_post || !rms_node) return false;
    if (mul_unary->op != GGML_OP_FUSED_MUL_UNARY ||
        (ggml_unary_op)mul_unary->op_params[0] != GGML_UNARY_OP_SIGMOID) return false;
    if (add_node->op != GGML_OP_ADD || hc_post->op != GGML_OP_HC_POST || hc_post->op_params[0] != 2) return false;
    if (hc_post->src[0] != add_node) return false;

    const ggml_tensor * sh_gate = mul_unary->src[0];
    const ggml_tensor * shared  = mul_unary->src[1];
    const ggml_tensor * routed  = (add_node->src[0] == mul_unary) ? add_node->src[1]
                                : (add_node->src[1] == mul_unary) ? add_node->src[0] : nullptr;
    const ggml_tensor * post = hc_post->src[1];
    const ggml_tensor * res  = hc_post->src[2];
    if (!sh_gate || !shared || !routed || !post || !res) return false;
    if (sh_gate->type != GGML_TYPE_F32 || shared->type != GGML_TYPE_F32 ||
        routed->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        res->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(sh_gate) || !ggml_is_contiguous(shared) ||
        !ggml_is_contiguous(routed) || !ggml_is_contiguous(res) || !ggml_is_contiguous(hc_post)) return false;
    if (!ggml_are_same_shape(routed, shared) || routed->ne[2] != 1 || routed->ne[3] != 1) return false;
    const int64_t H = routed->ne[0];
    const int64_t T = routed->ne[1];
    const int     S = (int)post->ne[0];
    if (H == 0 || T == 0 || S <= 1 || S > 8) return false;
    if (sh_gate->ne[0] != 1 || sh_gate->ne[1] != T || sh_gate->ne[2] != 1 || sh_gate->ne[3] != 1) return false;
    if (post->ne[1] != T || post->nb[0] != sizeof(float)) return false;
    const bool res_is_2d = res->ne[2] == 1 && res->ne[0] == H * S && res->ne[1] == T;
    if (!res_is_2d) return false;

    float eps = 0.0f;
    if (!hc_post_rms_check_rms(hc_post, rms_node, H, S, T, eps)) return false;

    const size_t nr1 = (size_t)H * sizeof(float);
    const size_t nr2 = res->nb[1];
    const size_t nd1 = (size_t)H * sizeof(float);
    const size_t nd2 = hc_post->nb[1];
    if ((((uintptr_t)routed->data | (uintptr_t)shared->data | (uintptr_t)res->data | (uintptr_t)hc_post->data |
          routed->nb[1] | shared->nb[1] | nr1 | nr2 | nd1 | nd2) & 15) != 0) return false;

    float gate_scale_in = 1.0f, gate_scale_out = 1.0f;
    memcpy(&gate_scale_in,  &hc_post->op_params[1], sizeof(gate_scale_in));
    memcpy(&gate_scale_out, &hc_post->op_params[2], sizeof(gate_scale_out));

    launch_hc_post_rms<true, true>(ctx.stream(), H, S, T,
            (const float *)routed->data, (const float *)shared->data, (const float *)sh_gate->data,
            (const float *)post->data, (const float *)res->data, (float *)hc_post->data,
            (const float *)rms_node->src[1]->data, (float *)rms_node->data, q8_1_dst,
            routed->nb[1], shared->nb[1], post->nb[1], nr1, nr2, nd1, nd2,
            gate_scale_in, gate_scale_out, eps);
    return true;
}
