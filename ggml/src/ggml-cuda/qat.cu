#include "qat.cuh"
#include "../ggml-qat.h"
#include "../ggml-qat-impl.h"

// One warp owns each scaling group. The 16-element format leaves the upper
// lanes empty but participates in the same reductions on every lane.
static __global__ void qat_f32(const float * input, float * output, int64_t groups, int mode) {
    const int64_t group = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    const int width = mode == 2 ? 16 : 32;
    const float value = lane < width ? input[group * width + lane] : 0.0f;
    float maximum = fabsf(value);
    const unsigned invalid = __ballot_sync(0xffffffff, !isfinite(value));
    for (int offset = 16; offset; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    }
    const float scale = ggml_qat_group_scale(maximum, mode);
    if (lane < width) output[group * width + lane] = invalid ? NAN : ggml_qat_value(value, scale, mode);
}

void ggml_cuda_op_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int mode = ggml_qat_mode(dst);
    GGML_ASSERT(mode >= 0 && dst->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[0]));
    const int64_t groups = ggml_nelements(dst) / (mode == 2 ? 16 : 32);
    qat_f32<<<(groups + 7) / 8, 256, 0, ctx.stream()>>>((const float *) dst->src[0]->data, (float *) dst->data, groups, mode);
}

static __global__ void dsv41_swiglu_qat_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        const float * __restrict__ weights,
        float * __restrict__ output,
        int64_t groups,
        int64_t groups_per_row,
        float   limit) {
    const int64_t group = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = group / groups_per_row;
    const int64_t idx = group * 32 + lane;

    float u = ggml_qat_round_bf16(up[idx]);
    u = fmaxf(-limit, fminf(limit, u));
    float g = ggml_qat_round_bf16(gate[idx]);
    g = fminf(limit, g);
    const float w = weights[row];
    const float h = ggml_qat_round_bf16((g / (1.0f + expf(-g))) * u * w);

    float maximum = fabsf(h);
    const unsigned invalid = __ballot_sync(0xffffffff, !isfinite(h));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    }
    const float scale = ggml_qat_group_scale(maximum, GGML_QAT_FP8_E8M0);
    output[idx] = invalid ? NAN : ggml_qat_value(h, scale, GGML_QAT_FP8_E8M0);
}

void ggml_cuda_op_dsv41_swiglu_qat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float limit = 10.0f;
    const bool ok = ggml_dsv41_swiglu_qat_limit(dst, &limit);
    GGML_ASSERT(ok);
    const ggml_tensor * gate    = dst->src[0];
    const ggml_tensor * up      = dst->src[1];
    const ggml_tensor * weights = dst->src[2];
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(weights));
    const int64_t groups_per_row = gate->ne[0] / 32;
    const int64_t groups = ggml_nelements(dst) / 32;
    dsv41_swiglu_qat_f32<<<(groups + 7) / 8, 256, 0, ctx.stream()>>>(
            (const float *) gate->data,
            (const float *) up->data,
            (const float *) weights->data,
            (float *) dst->data,
            groups,
            groups_per_row,
            limit);
}
