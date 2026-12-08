#include "common.cuh"

struct ggml_cuda_delta_net_qk_norm {
    const float * q_raw = nullptr;
    const float * k_raw = nullptr;
    size_t qnb1 = 0, qnb2 = 0, qnb3 = 0; // strides in floats: token, head, seq
    size_t knb1 = 0, knb2 = 0, knb3 = 0;
    float  q_eps = 0.0f;
    float  q_out_scale = 1.0f;
    float  k_eps = 0.0f;
    float  k_out_scale = 1.0f;
    int    norm_mode = 0; // 0 = none, 1 = rms_norm + scale, 2 = l2_norm

    // Optional fused gate (softplus) and strided beta (for n_seqs == 1, !kda).
    const float * a_raw   = nullptr;
    const float * dt_bias = nullptr;
    const float * ssm_a   = nullptr;
    size_t        anb1    = 0;
    const float * b_raw   = nullptr;
    size_t        bnb1    = 0;
    bool          fuse_ba = false;
};

void ggml_cuda_op_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_delta_net_fused_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_delta_net_qk_norm & qk_norm);

// 2026-05-26: chunked prefill path ported from mainline am17an branch
// (commit 8ea2990). Implemented in delta-net-chunk.cu. Called from
// ggml_cuda_op_delta_net() when the shape matches the chunked kernel's
// requirements (S_v == 128, n_tokens > 1, not KDA) AND saved_steps
// (src[6]) is null. Otherwise the existing sequential kernel runs.
void delta_net_chunk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
