#include "multiadd.cuh"

static __global__ void multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, const char * src0, char * dst, [[maybe_unused]] float scale) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);
    const float * s = (const float *)(src0 + i1*nb01) + i0;
    if (nused == 1) {
        result[i0] = s[0]*scale;
    } else {
        float sum = s[0] + s[ne0];
        for (int j = 2; j < nused; ++j) sum += s[j*ne0];
        result[i0] = sum*scale;
    }
}

static __global__ void multi_add_f32_vec4(
        int nused, int64_t ne0_4, int64_t nb1, int64_t nb01,
        const char * __restrict__ src0, char * __restrict__ dst, float scale) {
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= ne0_4) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    float4 * result = reinterpret_cast<float4 *>(dst + i1 * nb1);
    const float4 * s = reinterpret_cast<const float4 *>(src0 + i1 * nb01) + i0;
    float4 sum = s[0];
    for (int j = 1; j < nused; ++j) {
        const float4 v = s[j * ne0_4];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    sum.x *= scale;
    sum.y *= scale;
    sum.z *= scale;
    sum.w *= scale;
    result[i0] = sum;
}

static void multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, const char * src0, char * dst, cudaStream_t stream, float scale = 1.0f) {
    if (ne1 >= 8 && (ne0 % 4) == 0 && (((uintptr_t) src0 | (uintptr_t) dst | (uintptr_t) nb1 | (uintptr_t) nb01) & 15) == 0) {
        const int64_t ne0_4 = ne0 / 4;
        const int bs = (int) std::min<int64_t>(ne0_4, CUDA_MULTI_ADD_BLOCK_SIZE);
        const dim3 grid((unsigned int) ((ne0_4 + bs - 1) / bs), (unsigned int) ne1, 1);
        multi_add_f32_vec4<<<grid, bs, 0, stream>>>(nused, ne0_4, nb1, nb01, src0, dst, scale);
        return;
    }
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, src0, dst, scale);
}

static __global__ void multi_add_unary_f32(int nused, int64_t ne0, int64_t nelem, const float * src0, const float * src1, float * dst, [[maybe_unused]] float scale) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    auto result = dst + i1*ne0;
    auto gate   = src0 + i1*ne0*nused + i0;
    auto up     = src1 + i1*ne0*nused + i0;
    float sum   = 0.0f;
    for (int j = 0; j < nused; ++j) {
        sum += up[0] / (1.0f + expf(-gate[0]));
        gate += ne0; up += ne0;
    }
    result[i0] = sum*scale;
}

// 16-byte float4 vector path for Qwen4 mHC gated pre-mix during prompt/batched eval (inspired by llama.cpp#36036).
static __global__ void multi_add_unary_f32_vec4(
        int nused, int64_t ne0_4,
        const float4 * __restrict__ src0, const float4 * __restrict__ src1,
        float4 * __restrict__ dst, float scale) {
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= ne0_4) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const float4 * gate = src0 + i1 * ne0_4 * nused + i0;
    const float4 * up   = src1 + i1 * ne0_4 * nused + i0;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < nused; ++j) {
        const float4 g = gate[0];
        const float4 u = up[0];
        sum.x += u.x / (1.0f + expf(-g.x));
        sum.y += u.y / (1.0f + expf(-g.y));
        sum.z += u.z / (1.0f + expf(-g.z));
        sum.w += u.w / (1.0f + expf(-g.w));
        gate += ne0_4;
        up   += ne0_4;
    }
    sum.x *= scale;
    sum.y *= scale;
    sum.z *= scale;
    sum.w *= scale;
    dst[i1 * ne0_4 + i0] = sum;
}

static __global__ void multi_add_unary_f32_q8_1(
        int nused, int64_t ne0, int64_t nelem,
        const float * __restrict__ src0, const float * __restrict__ src1,
        float * __restrict__ dst, block_q8_1 * __restrict__ q8_1_dst, float scale) {
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    const int64_t i1 = i / ne0;
    const int64_t i0 = i - i1 * ne0;
    const float * gate = src0 + i1 * ne0 * nused + i0;
    const float * up   = src1 + i1 * ne0 * nused + i0;
    float sum = 0.0f;
    for (int j = 0; j < nused; ++j) {
        sum += up[0] / (1.0f + expf(-gate[0]));
        gate += ne0; up += ne0;
    }
    const float xi = sum * scale;
    dst[i] = xi;

    // ne0 is a multiple of MATRIX_ROW_PADDING (512) and blockDim.x is a multiple of 32,
    // so every 32-lane warp maps 1:1 to a single block_q8_1 — bit-exact to quantize_q8_1.
    float amax = warp_reduce_max(fabsf(xi));
    float qsum = warp_reduce_sum(xi);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
    const int64_t ib  = i / QK8_1;
    const int64_t iqs = i % QK8_1;
    q8_1_dst[ib].qs[iqs] = q;
    if (iqs == 0) {
        reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
        reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
    }
}

// 16-byte float4 vector path for fused Qwen4 mHC pre-mix + Q8_1 quantization (8 threads = 32 elems = 1 block_q8_1).
static __global__ void multi_add_unary_f32_q8_1_vec4(
        int nused, int64_t ne0_4,
        const float4 * __restrict__ src0, const float4 * __restrict__ src1,
        float4 * __restrict__ dst, block_q8_1 * __restrict__ q8_1_dst, float scale) {
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= ne0_4) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const float4 * gate = src0 + i1 * ne0_4 * nused + i0;
    const float4 * up   = src1 + i1 * ne0_4 * nused + i0;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < nused; ++j) {
        const float4 g = gate[0];
        const float4 u = up[0];
        sum.x += u.x / (1.0f + expf(-g.x));
        sum.y += u.y / (1.0f + expf(-g.y));
        sum.z += u.z / (1.0f + expf(-g.z));
        sum.w += u.w / (1.0f + expf(-g.w));
        gate += ne0_4;
        up   += ne0_4;
    }
    sum.x *= scale;
    sum.y *= scale;
    sum.z *= scale;
    sum.w *= scale;
    const int64_t idx4 = i1 * ne0_4 + i0;
    dst[idx4] = sum;

    // 8 consecutive lanes x 4 floats = 32 floats = 1 block_q8_1 (ne0_4 is a multiple of 128).
    float amax = fmaxf(fmaxf(fabsf(sum.x), fabsf(sum.y)), fmaxf(fabsf(sum.z), fabsf(sum.w)));
    float qsum = (sum.x + sum.y) + (sum.z + sum.w);
#pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 8));
        qsum += __shfl_xor_sync(0xffffffff, qsum, mask, 8);
    }
    const float d = amax / 127.0f;
    const int64_t ib = idx4 >> 3;
    const int lane8  = (int) (threadIdx.x & 7);
    const int base_q = lane8 << 2;
    q8_1_dst[ib].qs[base_q + 0] = amax == 0.0f ? 0 : (int8_t) roundf(sum.x / d);
    q8_1_dst[ib].qs[base_q + 1] = amax == 0.0f ? 0 : (int8_t) roundf(sum.y / d);
    q8_1_dst[ib].qs[base_q + 2] = amax == 0.0f ? 0 : (int8_t) roundf(sum.z / d);
    q8_1_dst[ib].qs[base_q + 3] = amax == 0.0f ? 0 : (int8_t) roundf(sum.w / d);
    if (lane8 == 0) {
        reinterpret_cast<half &>(q8_1_dst[ib].ds.x) = d;
        reinterpret_cast<half &>(q8_1_dst[ib].ds.y) = qsum;
    }
}

bool ggml_cuda_op_multi_add_unary_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_dst) {
    if (!q8_1_dst || dst->type != GGML_TYPE_F32 || dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((dst->ne[0] % MATRIX_ROW_PADDING) != 0 || (dst->ne[0] % QK8_1) != 0) {
        return false;
    }
    auto src0 = dst->src[0];
    auto src1 = dst->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_are_same_shape(src0, src1) ||
        src0->ne[1] != dst->ne[1] || (src0->ne[0] % dst->ne[0]) != 0) {
        return false;
    }
    if (ggml_unary_op(dst->op_params[0]) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const int nused = (int)(src0->ne[0] / dst->ne[0]);
    float scale;
    memcpy(&scale, dst->op_params + 1, sizeof(scale));
    const int64_t nelem = ggml_nelements(dst);
    if (nelem == 0) return true;
    const bool align_ok = (((uintptr_t) src0->data | (uintptr_t) src1->data | (uintptr_t) dst->data) & 15) == 0;
    if (align_ok && dst->ne[1] >= 8) {
        const int64_t ne0_4 = dst->ne[0] / 4;
        const int bs = (int) std::min<int64_t>(ne0_4, 256);
        const dim3 grid((unsigned int) ((ne0_4 + bs - 1) / bs), (unsigned int) dst->ne[1], 1);
        multi_add_unary_f32_q8_1_vec4<<<grid, bs, 0, ctx.stream()>>>(
                nused, ne0_4,
                (const float4 *) src0->data, (const float4 *) src1->data,
                (float4 *) dst->data, (block_q8_1 *) q8_1_dst, scale);
        return true;
    }
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int block_size = (nsm * 256 <= nelem) ? 256 : 128;
    const int num_blocks = (int)((nelem + block_size - 1) / block_size);
    multi_add_unary_f32_q8_1<<<num_blocks, block_size, 0, ctx.stream()>>>(
            nused, dst->ne[0], nelem,
            (const float *)src0->data, (const float *)src1->data,
            (float *)dst->data, (block_q8_1 *)q8_1_dst, scale);
    return true;
}

void ggml_cuda_op_multi_add_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst));
    auto src0 = dst->src[0];
    auto src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(src0->ne[1] == dst->ne[1]);
    GGML_ASSERT(src0->ne[0] % dst->ne[0] == 0);
    int nused = src0->ne[0] / dst->ne[0];
    auto unary_op = ggml_unary_op(dst->op_params[0]);
    GGML_ASSERT(unary_op == GGML_UNARY_OP_SIGMOID);
    float scale;
    memcpy(&scale, dst->op_params + 1, sizeof(scale));

    auto nelem = ggml_nelements(dst);
    const bool align_ok = (((uintptr_t) src0->data | (uintptr_t) src1->data | (uintptr_t) dst->data) & 15) == 0;
    if (align_ok && dst->ne[1] >= 8 && (dst->ne[0] % 4) == 0) {
        const int64_t ne0_4 = dst->ne[0] / 4;
        const int bs = (int) std::min<int64_t>(ne0_4, 256);
        const dim3 grid((unsigned int) ((ne0_4 + bs - 1) / bs), (unsigned int) dst->ne[1], 1);
        multi_add_unary_f32_vec4<<<grid, bs, 0, ctx.stream()>>>(
                nused, ne0_4,
                (const float4 *) src0->data, (const float4 *) src1->data,
                (float4 *) dst->data, scale);
        return;
    }
    int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (nsm*256 <= nelem) {
        int num_blocks = (nelem + 255)/256;
        multi_add_unary_f32<<<num_blocks, 256, 0, ctx.stream()>>>(nused, dst->ne[0], nelem,
                (const float *)src0->data, (const float *)src1->data, (float *)dst->data, scale);
    } else {
        int num_blocks = (nelem + 127)/128;
        multi_add_unary_f32<<<num_blocks, 128, 0, ctx.stream()>>>(nused, dst->ne[0], nelem,
                (const float *)src0->data, (const float *)src1->data, (float *)dst->data, scale);
    }
}

void ggml_cuda_op_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(dst->nb[0] == sizeof(float));
    if (dst->op == GGML_OP_SCALE) {
        auto madd = dst->src[0];
        GGML_ASSERT(madd->op == GGML_OP_MULTI_ADD);
        float scale;
        memcpy(&scale, dst->op_params, sizeof(scale));
        int nused = madd->op_params[0];
        GGML_ASSERT(nused >= 1);
        const char * src0 = (const char *)madd->src[0]->data;
        cudaStream_t stream = ctx.stream();
        multi_add_f32_cuda(nused, madd->ne[0], madd->ne[1], madd->nb[1], madd->src[0]->nb[1], src0, (char *)dst->data, stream, scale);
        return;
    }
    int nused = dst->op_params[0];
    GGML_ASSERT(nused >= 1);
    const char * src0 = (const char *)dst->src[0]->data;
    cudaStream_t stream = ctx.stream();
    multi_add_f32_cuda(nused, dst->ne[0], dst->ne[1], dst->nb[1], dst->src[0]->nb[1], src0, (char *)dst->data, stream);
}


static __global__ void mul_multi_add_f32_vec4(
        int nused, int64_t ne0_vec, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12,
        const char * __restrict__ src0, const char * __restrict__ src1, char * __restrict__ dst) {
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0_vec) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    float4 * __restrict__ result = (float4 *)(dst + i1 * nb1);
    const char * c0 = src0 + i1 * nb02;
    const char * c1 = src1 + i1 * nb12;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < nused; ++j) {
        const float4 v = ((const float4 *)c0)[i0];
        const float  w = *(const float *)c1;
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
        acc.z = fmaf(v.z, w, acc.z);
        acc.w = fmaf(v.w, w, acc.w);
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = acc;
}

static __global__ void mul_multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, const char * src0, const char * src1, char * dst) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);

    auto c0 = src0 + i1*nb02;
    auto c1 = src1 + i1*nb12;

    float sum = 0;
    for (int j = 0; j < nused; ++j) {
        auto x0 = (const float *)c0;
        auto x1 = (const float *)c1;
        sum += x0[i0] * x1[0];
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = sum;
}

static void mul_multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12,
        const char * src0, const char * src1, char * dst, cudaStream_t stream) {
    const bool can_vec4 = (ne0 % 4 == 0) && (ne1 > 0 && ne1 <= 65535) &&
                          (((uintptr_t)src0 & 15) == 0) && (((uintptr_t)dst & 15) == 0) &&
                          ((nb1 & 15) == 0) && ((nb01 & 15) == 0) && ((nb02 & 15) == 0);
    if (can_vec4) {
        const int64_t ne0_vec = ne0 / 4;
        const dim3 grid((unsigned int)((ne0_vec + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE), (unsigned int)ne1, 1);
        mul_multi_add_f32_vec4<<<grid, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0_vec, nb1, nb01, nb02, nb11, nb12, src0, src1, dst);
        return;
    }
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    mul_multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, nb02, nb11, nb12, src0, src1, dst);
}

static __global__ void mul_multi_add_f32_scaled_vec4(
        int nused, int64_t ne0_vec, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, int64_t nb31,
        const char * __restrict__ src0, const char * __restrict__ src1, char * __restrict__ dst,
        const float * __restrict__ scales, const char * __restrict__ cids) {
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0_vec) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    float4 * __restrict__ result = (float4 *)(dst + i1 * nb1);
    const int * __restrict__ ids = (const int *)(cids + i1 * nb31);
    const char * c0 = src0 + i1 * nb02;
    const char * c1 = src1 + i1 * nb12;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < nused; ++j) {
        const float4 v = ((const float4 *)c0)[i0];
        const float  w = (*(const float *)c1) * scales[ids[j]];
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
        acc.z = fmaf(v.z, w, acc.z);
        acc.w = fmaf(v.w, w, acc.w);
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = acc;
}

static __global__ void mul_multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, int64_t nb31,
        const char * src0, const char * src1, char * dst, const float * scales, const char * cids) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);

    const int * ids = (const int *)(cids + i1 * nb31);

    auto c0 = src0 + i1*nb02;
    auto c1 = src1 + i1*nb12;

    float sum = 0;
    for (int j = 0; j < nused; ++j) {
        auto x0 = (const float *)c0;
        auto x1 = (const float *)c1;
        sum += x0[i0] * x1[0] * scales[ids[j]];
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = sum;
}

static void mul_multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, int64_t nb31,
        const char * src0, const char * src1, char * dst, const float * scales, const char * ids, cudaStream_t stream) {
    const bool can_vec4 = (ne0 % 4 == 0) && (ne1 > 0 && ne1 <= 65535) &&
                          (((uintptr_t)src0 & 15) == 0) && (((uintptr_t)dst & 15) == 0) &&
                          ((nb1 & 15) == 0) && ((nb01 & 15) == 0) && ((nb02 & 15) == 0);
    if (can_vec4) {
        const int64_t ne0_vec = ne0 / 4;
        const dim3 grid((unsigned int)((ne0_vec + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE), (unsigned int)ne1, 1);
        mul_multi_add_f32_scaled_vec4<<<grid, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(
                nused, ne0_vec, nb1, nb01, nb02, nb11, nb12, nb31, src0, src1, dst, scales, ids);
        return;
    }
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    mul_multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, nb02, nb11, nb12, nb31, src0, src1, dst, scales, ids);
}

void ggml_cuda_op_mul_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto src0 = dst->src[0];
    auto src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] ==  dst->ne[0]);
    GGML_ASSERT(src0->ne[2] ==  dst->ne[1]);
    GGML_ASSERT(src0->ne[1] == src1->ne[1]);
    GGML_ASSERT(src0->ne[2] == src1->ne[2]);
    GGML_ASSERT(src0->ne[3] == src1->ne[3]);
    GGML_ASSERT(src0->ne[3] == 1);
    GGML_ASSERT(src1->ne[0] == 1);

    auto src2 = dst->src[2];
    auto src3 = dst->src[3];
    if (src2 && src3) {
        GGML_ASSERT(src3->ne[0] == src0->ne[1]);
        GGML_ASSERT(src3->type == GGML_TYPE_I32);
        GGML_ASSERT(src2->type == GGML_TYPE_F32);

        mul_multi_add_f32_cuda(src0->ne[1], dst->ne[0], dst->ne[1], dst->nb[1], src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], src3->nb[1],
                (const char *)src0->data, (const char *)src1->data, (char *)dst->data, (const float *)src2->data, (const char *)src3->data, ctx.stream());

        return;
    }

    mul_multi_add_f32_cuda(src0->ne[1], dst->ne[0], dst->ne[1], dst->nb[1], src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2],
            (const char *)src0->data, (const char *)src1->data, (char *)dst->data, ctx.stream());
}
