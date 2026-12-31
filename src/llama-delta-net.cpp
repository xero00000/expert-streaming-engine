#include "llama-delta-net.h"
#include "llama-hparams.h"
#include "llama-qwen4exp-ops.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"

#include "ggml.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

static bool qwen4exp_delta_net_explicit_f32() {
    const char * value = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
    return value && std::strcmp(value, "1") == 0;
}

bool llama_qwen4exp_can_defer_ssm(const llama_kv_cache & kv, const llama_hparams & hparams,
        llama_seq_id seq_id, int prefix_offset, int64_t n_tok) {
#ifndef GGML_USE_CUDA
    GGML_UNUSED(kv); GGML_UNUSED(hparams); GGML_UNUSED(seq_id); GGML_UNUSED(prefix_offset); GGML_UNUSED(n_tok);
    return false;
#else
    static const bool disable_deferred = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_DELTANET_DEFERRED_REPLAY");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    if (disable_deferred) {
        return false;
    }
    if (prefix_offset != 0 || n_tok < 2 || n_tok > 8) {
        return false;
    }
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank == 0 ||
            hparams.ssm_d_inner / hparams.ssm_dt_rank != 128) {
        return false;
    }
    if (kv.ckpt.qwen4exp_prefix_ssm.empty() || kv.ckpt.qwen4exp_prefix_ssm.size() != kv.s_l.size()) {
        return false;
    }
    auto is_cuda_dev_buf = [](ggml_backend_buffer_t buf) -> bool {
        if (!buf || ggml_backend_buffer_is_host(buf)) return false;
        const char * name = ggml_backend_buft_name(ggml_backend_buffer_get_type(buf));
        return name && std::strncmp(name, "CUDA", 4) == 0;
    };
    bool has_any = false;
    for (size_t il = 0; il < kv.s_l.size(); ++il) {
        const auto * sl = kv.s_l[il];
        if (!sl) continue;
        const auto * p_ssm = kv.ckpt.qwen4exp_prefix_ssm[il];
        if (sl->extra || !is_cuda_dev_buf(sl->buffer) ||
                !p_ssm || !is_cuda_dev_buf(p_ssm->buffer) ||
                p_ssm->ne[1] < 2 || seq_id < 0 || seq_id >= p_ssm->ne[2]) {
            return false;
        }
        has_any = true;
    }
    return has_any;
#endif
}

#define QWEN3NEXT_CHUNK_SIZE 64

delta_net::delta_net(llama_context & _lctx, const llama_batch & _batch) : lctx(_lctx), batch(_batch) {
    auto & model = lctx.model;
    auto & hparams = model.hparams;

    GGML_ASSERT(batch.n_tokens > 0);
    GGML_ASSERT(hparams.ssm_d_conv > 0);

    const bool kda = hparams.n_embd_head_kda > 0;
    GGML_ASSERT(kda || hparams.ssm_n_group > 0);
    GGML_ASSERT(kda || hparams.ssm_dt_rank > 0);
    GGML_ASSERT(kda || hparams.ssm_d_inner % hparams.ssm_dt_rank == 0);

    const int64_t head_k_dim     = kda ? hparams.n_embd_head_kda : hparams.ssm_d_state;
    const int64_t num_k_heads    = kda ? hparams.n_head() : hparams.ssm_n_group;
    const int64_t num_v_heads    = kda ? hparams.n_head() : hparams.ssm_dt_rank;
    const int64_t head_v_dim     = kda ? hparams.n_embd_head_kda : hparams.ssm_d_inner / num_v_heads;
    const int64_t key_dim        = head_k_dim * num_k_heads;
    const int64_t value_dim      = head_v_dim * num_v_heads;
    const int64_t r              = hparams.ssm_householder_count;
    const int64_t ssm_state_dim  = r > 0 ? (head_k_dim * head_v_dim * num_v_heads)
                                         : (head_v_dim * head_v_dim * num_v_heads);
    const int64_t conv_dim       = r > 0 ? (key_dim + r * (key_dim + value_dim))
                                         : (key_dim * 2 + value_dim);
    const int64_t conv_state_dim = (hparams.ssm_d_conv - 1) * conv_dim;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;
    GGML_ASSERT(hparams.n_embd_v_s() == (uint32_t) state_dim);

    const bool has_explicit_seq_info = batch.n_seq_id != nullptr && batch.seq_id != nullptr;
    token_seq_ids.resize(batch.n_tokens, 0);
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (has_explicit_seq_info) {
            GGML_ASSERT(batch.n_seq_id[i] > 0 && "qwen3next expects each token to belong to at least one sequence");
            GGML_ASSERT(batch.n_seq_id[i] == 1 && "qwen3next does not support multi-sequence tokens yet");
            token_seq_ids[i] = batch.seq_id[i][0];
        } else {
            token_seq_ids[i] = 0;
        }
    }

    auto seq_id = token_seq_ids[0];
    all_same_seq = std::all_of(token_seq_ids.begin(), token_seq_ids.end(), [seq_id](llama_seq_id s) { return s == seq_id; });

    has_unique_seq_ids = true;
    has_disjoint_seq_runs = true;
    if (!all_same_seq) {
        std::unordered_set<llama_seq_id> seen;
        seen.reserve(token_seq_ids.size());
        llama_seq_id prev = token_seq_ids[0];
        seen.insert(prev);
        for (size_t i = 1; i < token_seq_ids.size(); ++i) {
            const llama_seq_id s = token_seq_ids[i];
            if (s == prev) {
                has_unique_seq_ids = false;
            } else {
                if (!seen.insert(s).second) {
                    has_unique_seq_ids = false;
                    has_disjoint_seq_runs = false;
                    break;
                }
                prev = s;
            }
        }
    }

    const uint32_t qnext_state_slots = llm_build_context::llama_kv_qnext_state_slots(lctx.kv_self);
    GGML_ASSERT(qnext_state_slots > 0);

    // Reserve-graph builds may not carry explicit sequence IDs, in which case
    // the fallback sequence slot is 0.
    for (llama_seq_id s : token_seq_ids) {
        GGML_ASSERT(s >= 0);
        GGML_ASSERT((uint32_t) s < qnext_state_slots);
    }

    int max_per_step = lctx.kv_self.save_per_step_ssm
        ? lctx.kv_self.ckpt.per_step_max_allocated
        : 0;
    save_per_step_states = lctx.kv_self.save_per_step_ssm && batch.n_tokens > 1 && batch.n_tokens <= max_per_step;
}

delta_net::~delta_net() = default;

std::pair<ggml_tensor *, ggml_tensor *> delta_net::build_fused_delta_net(ggml_context * ctx0,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state,
        int il, const llm_build_cb & cb, int repeat_type,
        ggml_tensor * per_step_ckpt) {

    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[2];
    const int64_t n_tokens = q->ne[1];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(q->ne[0] == S_k && q->ne[2] == H_k && q->ne[1] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[2] == H_k && k->ne[1] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[2] == n_tokens);
    // Scalar GDN starts with [value heads, tokens, sequences]. When the
    // value-head count equals the key width, only the complete KDA geometry
    // distinguishes its per-key decay before the scalar-gate permutation.
    const bool kda = g->ne[0] == S_k && g->ne[1] == n_tokens &&
                     g->ne[2] == H_v && g->ne[3] == n_seqs;
    const bool scalar_gate = !kda && g->ne[0] == H_v && g->ne[1] == n_tokens && g->ne[2] == n_seqs;
    const bool channel_gate = !kda && g->ne[0] == S_v && g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs;
    GGML_ASSERT(kda || scalar_gate || channel_gate);
    GGML_ASSERT(beta->ne[0] == H_v && beta->ne[2] == n_tokens && beta->ne[3] == n_seqs);
    GGML_ASSERT(state->ne[0] == S_v && state->ne[1] == S_v && state->ne[2] == H_v && state->ne[3] == n_seqs);
    //GGML_ASSERT(H_k == H_v);
    GGML_ASSERT(H_v % H_k == 0);

    cb(q,    "q_in", il);
    cb(k,    "k_in", il);
    cb(v,    "v_in", il);
    cb(beta, "beta_in", il);
    cb(g,    "g_in", il);
    cb(state,"state_in", il);

    v = ggml_permute(ctx0, v, 0, 2, 1, 3);
    if (kda && !ggml_is_contiguous(v)) {
        // The legacy CPU fused operator reads V as contiguous
        // [value, token, head, sequence].  KDA starts with
        // [value, head, token, sequence], so materialize the permutation.
        v = ggml_cont(ctx0, v);
    }
    // 2026-05-26 PATH C: kept legacy g permute (2,0,3,1). The sequential
    // kernel works as before. The chunked path is enabled by metadata
    // override at the CUDA dispatch (in delta-net.cu) — same data, beta's
    // strides applied to g just before delta_net_chunk(), restored after.
    if (!kda) {
        g = channel_gate ? ggml_permute(ctx0, g, 1, 2, 0, 3) : ggml_permute(ctx0, g, 2, 0, 3, 1);
    }
    beta = ggml_permute(ctx0, beta, 2, 0, 1, 3);
    if (kda) {
        // KDA beta originates as [head, 1, token, sequence].  The permuted
        // [1, token, head, sequence] view is not physically contiguous, while
        // both fused backends consume one contiguous beta row per head.
        beta = ggml_cont(ctx0, beta);
    }

    ggml_tensor * state_flat = ggml_reshape_4d(ctx0, state, S_v, S_v * H_v, 1, n_seqs);
    if (!ggml_is_contiguous(state_flat)) {
        state_flat = ggml_cont_4d(ctx0, state_flat, S_v, S_v * H_v, 1, n_seqs);
    }

    cb(q,         "q_fused", il);
    cb(k,         "k_fused", il);
    cb(v,         "v_fused", il);
    cb(g,         "g_fused", il);
    cb(beta,      "beta_fused", il);
    cb(state_flat,"state_fused", il);

    ggml_tensor * fused_result = ggml_delta_net(ctx0, q, k, v, g, beta, state_flat, per_step_ckpt);
    cb(fused_result, "delta_net_fused_raw", il);
    fused_result->op_params[0] = repeat_type;

    const int64_t output_size = S_v * H_v * n_tokens * n_seqs;
    const int64_t state_size  = S_v * S_v * H_v * n_seqs;

    auto output_tokens = ggml_view_4d(ctx0, fused_result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(fused_result->type, S_v),
            ggml_row_size(fused_result->type, S_v * H_v),
            ggml_row_size(fused_result->type, S_v * H_v * n_tokens), 0);
    //output_tokens = ggml_cont_4d(ctx0, output_tokens, S_v, H_v, n_tokens, n_seqs);

    ggml_tensor * new_state_flat = ggml_view_1d(ctx0, fused_result, state_size,
            output_size * ggml_element_size(fused_result));
    ggml_tensor * new_state = ggml_reshape_4d(ctx0, new_state_flat, S_v, S_v, H_v, n_seqs);

    cb(output_tokens, "output_tokens", il);
    cb(new_state,     "new_state", il);

    return {output_tokens, new_state};
}

std::pair<ggml_tensor *, ggml_tensor *> delta_net::build_qkvz(llama_context & lctx, ggml_context * ctx0,
        ggml_tensor * wqkv, ggml_tensor * wqkv_gate,
        ggml_tensor * input, int il, const llm_build_cb & cb, ggml_cgraph * gf) {

    const int64_t n_tok = input->ne[1];
    const bool explicit_f32 = lctx.model.arch == LLM_ARCH_QWEN4EXP && qwen4exp_delta_net_explicit_f32();
    ggml_tensor * merged_qkvz = nullptr;
    if (wqkv != nullptr && wqkv_gate != nullptr &&
        wqkv->view_src != nullptr &&
        wqkv->view_src == wqkv_gate->view_src &&
        wqkv->view_offs == 0 &&
        wqkv_gate->view_offs == size_t(wqkv->ne[1]) * wqkv->nb[1] &&
        wqkv->view_src->ne[0] == wqkv->ne[0] &&
        wqkv->view_src->ne[1] == wqkv->ne[1] + wqkv_gate->ne[1]) {
        merged_qkvz = wqkv->view_src;
    }
    ggml_tensor * qkv_mixed = nullptr;
    ggml_tensor * z = nullptr;
    if (merged_qkvz != nullptr) {
        ggml_tensor * qkvz = llm_build_context::llm_build_lora_mm(lctx, ctx0, merged_qkvz, input);
        if (explicit_f32 && qkvz->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_prec(qkvz, GGML_PREC_F32);
        }
        cb(qkvz, "linear_attn_qkvz", il);
        qkv_mixed = ggml_view_3d(ctx0, qkvz, wqkv->ne[1], n_tok, 1,
                qkvz->nb[1], qkvz->nb[1] * n_tok, 0);
        z = ggml_view_2d(ctx0, qkvz, wqkv_gate->ne[1], n_tok,
                qkvz->nb[1], size_t(wqkv->ne[1]) * qkvz->nb[0]);
        if (!ggml_is_contiguous(z)) {
            z = ggml_cont(ctx0, z);
        }
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        cb(z, "z", il);
        ggml_build_forward_expand(gf, qkvz);
        return { qkv_mixed, z };
    }
    qkv_mixed = llm_build_context::llm_build_lora_mm(lctx, ctx0, wqkv, input);
    if (explicit_f32 && qkv_mixed->op == GGML_OP_MUL_MAT) {
        ggml_mul_mat_set_prec(qkv_mixed, GGML_PREC_F32);
    }
    cb(qkv_mixed, "qkv_mixed", il);
    z = llm_build_context::llm_build_lora_mm(lctx, ctx0, wqkv_gate, input);
    if (explicit_f32 && z->op == GGML_OP_MUL_MAT) {
        ggml_mul_mat_set_prec(z, GGML_PREC_F32);
    }
    cb(z, "z", il);
    ggml_build_forward_expand(gf, qkv_mixed);
    ggml_build_forward_expand(gf, z);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_tok, 1);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);
    return { qkv_mixed, z };
}

std::pair<ggml_tensor *, ggml_tensor *> delta_net::build_qkvz(llama_context & lctx, ggml_context * ctx0, ggml_tensor * ssm_in,
        int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads,
        ggml_tensor * input, int il, const llm_build_cb & cb) {

    const int64_t n_tok = input->ne[1];

    ggml_tensor * mixed_qkvz = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_in, input);
    cb(mixed_qkvz, "linear_attn_mixed_qkvz", il);

    const int64_t qkvz_new_dim = 2 * head_k_dim + 2 * head_v_dim * (num_v_heads / num_k_heads);
    ggml_tensor * mixed_qkvz_reshaped = ggml_reshape_4d(ctx0, mixed_qkvz, qkvz_new_dim, num_k_heads, n_tok, 1);

    int64_t split_sizes_qkvz[4] = {
        head_k_dim,
        head_k_dim,
        head_v_dim * num_v_heads / num_k_heads,
        head_v_dim * num_v_heads / num_k_heads
    };

    ggml_tensor * query = ggml_view_4d(ctx0, mixed_qkvz_reshaped, split_sizes_qkvz[0], num_k_heads, n_tok, 1,
            mixed_qkvz_reshaped->nb[1], mixed_qkvz_reshaped->nb[2], mixed_qkvz_reshaped->nb[3], 0);
    cb(query, "q", il);

    ggml_tensor * key = ggml_view_4d(ctx0, mixed_qkvz_reshaped, split_sizes_qkvz[1], num_k_heads, n_tok, 1,
            mixed_qkvz_reshaped->nb[1], mixed_qkvz_reshaped->nb[2], mixed_qkvz_reshaped->nb[3],
            split_sizes_qkvz[0] * ggml_element_size(mixed_qkvz_reshaped));
    cb(key, "k", il);

    ggml_tensor * value = ggml_view_4d(ctx0, mixed_qkvz_reshaped, split_sizes_qkvz[2], num_k_heads, n_tok, 1,
            mixed_qkvz_reshaped->nb[1], mixed_qkvz_reshaped->nb[2], mixed_qkvz_reshaped->nb[3],
            (split_sizes_qkvz[0] + split_sizes_qkvz[1]) * ggml_element_size(mixed_qkvz_reshaped));
    cb(value, "v", il);

    ggml_tensor * z = ggml_view_4d(ctx0, mixed_qkvz_reshaped, split_sizes_qkvz[3], num_k_heads, n_tok, 1,
            mixed_qkvz_reshaped->nb[1], mixed_qkvz_reshaped->nb[2], mixed_qkvz_reshaped->nb[3],
            (split_sizes_qkvz[0] + split_sizes_qkvz[1] + split_sizes_qkvz[2]) * ggml_element_size(mixed_qkvz_reshaped));
    z = ggml_cont(ctx0, z);
    cb(z, "z", il);

    ggml_tensor * query_flat = ggml_cont_3d(ctx0, query, head_k_dim * num_k_heads, n_tok, 1);
    cb(query_flat, "query_flat", il);

    ggml_tensor * key_flat = ggml_cont_3d(ctx0, key, head_k_dim * num_k_heads, n_tok, 1);
    cb(key_flat, "key_flat", il);

    ggml_tensor * value_flat = ggml_cont_3d(ctx0, value, head_v_dim * num_v_heads, n_tok, 1);
    cb(value_flat, "value_flat", il);

    ggml_tensor * qkv_mixed = ggml_concat(ctx0, query_flat, key_flat, 0);
    qkv_mixed = ggml_concat(ctx0, qkv_mixed, value_flat, 0);
    cb(qkv_mixed, "qkv_mixed", il);

    return { qkv_mixed, z };
}

std::pair<ggml_tensor *, ggml_tensor *> delta_net::build_qkvz(llama_context & lctx, ggml_context * ctx0, ggml_tensor * wqkv, ggml_tensor * wqkv_gate, ggml_tensor * ssm_in,
            int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads, ggml_tensor * input, int il, const llm_build_cb & cb, ggml_cgraph * gf) {
    GGML_ASSERT((wqkv && wqkv_gate) || ssm_in);
    return wqkv && wqkv_gate ? build_qkvz(lctx, ctx0, wqkv, wqkv_gate, input, il, cb, gf)
                             : build_qkvz(lctx, ctx0, ssm_in, head_k_dim, num_k_heads, head_v_dim, num_v_heads, input, il, cb);
}

std::pair<ggml_tensor *, ggml_tensor *> delta_net::build_beta_gate(llama_context & lctx, ggml_context * ctx0,
        ggml_tensor * ssm_beta_alpha, ggml_tensor * ssm_beta, ggml_tensor * ssm_alpha,
        ggml_tensor * ssm_dt, ggml_tensor * ssm_a, int64_t num_k_heads, int64_t num_v_heads, int64_t n_seqs,
        ggml_tensor * cur, int il, const llm_build_cb & cb, ggml_cgraph * gf) {

    auto n_tok = cur->ne[1];
    auto n_seq_tokens = n_tok / n_seqs;

    ggml_tensor *alpha, *beta;
    if (ssm_beta_alpha) {
        ggml_tensor * mixed_ba = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_beta_alpha, cur);
        cb(mixed_ba, "linear_attn_mixed_ba", il);

        int64_t ba_new_dim = 2 * num_v_heads / num_k_heads;
        ggml_tensor * mixed_ba_reshaped = ggml_reshape_4d(ctx0, mixed_ba, ba_new_dim, num_k_heads, n_tok, 1);

        int64_t split_sizes_ba[2] = {
            num_v_heads / num_k_heads,
            num_v_heads / num_k_heads
        };

        ggml_tensor * b = ggml_view_4d(ctx0, mixed_ba_reshaped, split_sizes_ba[0], num_k_heads, n_tok, 1,
                mixed_ba_reshaped->nb[1], mixed_ba_reshaped->nb[2], mixed_ba_reshaped->nb[3], 0);
        cb(b, "b", il);

        ggml_tensor * a = ggml_view_4d(ctx0, mixed_ba_reshaped, split_sizes_ba[1], num_k_heads, n_tok, 1,
                mixed_ba_reshaped->nb[1], mixed_ba_reshaped->nb[2], mixed_ba_reshaped->nb[3],
                split_sizes_ba[0] * ggml_element_size(mixed_ba_reshaped));
        cb(a, "a", il);

        beta  = ggml_cont_4d(ctx0, b, num_v_heads, 1, n_tok, 1);
        alpha = ggml_cont_3d(ctx0, a, num_v_heads, n_tok, 1);
    } else {
        const bool explicit_f32 = lctx.model.arch == LLM_ARCH_QWEN4EXP && qwen4exp_delta_net_explicit_f32();
        ggml_tensor * merged_ba = nullptr;
        if (ssm_beta != nullptr && ssm_alpha != nullptr &&
            ssm_beta->view_src != nullptr &&
            ssm_beta->view_src == ssm_alpha->view_src &&
            ssm_beta->view_offs == 0 &&
            ssm_alpha->view_offs == size_t(ssm_beta->ne[1]) * ssm_beta->nb[1] &&
            ssm_beta->view_src->ne[0] == ssm_beta->ne[0] &&
            ssm_beta->view_src->ne[1] == ssm_beta->ne[1] + ssm_alpha->ne[1]) {
            merged_ba = ssm_beta->view_src;
        }
        if (merged_ba != nullptr) {
            ggml_tensor * ba = llm_build_context::llm_build_lora_mm(lctx, ctx0, merged_ba, cur);
            if (explicit_f32 && ba->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_prec(ba, GGML_PREC_F32);
            }
            cb(ba, "linear_attn_ba_cat", il);
            if (lctx.cparams.cb_eval == nullptr) {
                ggml_build_forward_expand(gf, ba);
            }
            beta = ggml_view_2d(ctx0, ba, num_v_heads, n_tok, ba->nb[1], 0);
            if (!ggml_is_contiguous(beta)) {
                beta = ggml_cont(ctx0, beta);
            }
            beta = ggml_reshape_4d(ctx0, beta, num_v_heads, 1, n_tok, 1);
            cb(beta, "beta_reshaped", il);
            alpha = ggml_view_2d(ctx0, ba, num_v_heads, n_tok, ba->nb[1],
                    size_t(num_v_heads) * ba->nb[0]);
            if (!ggml_is_contiguous(alpha)) {
                alpha = ggml_cont(ctx0, alpha);
            }
            alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
            cb(alpha, "alpha_reshaped", il);
        } else {
            beta = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_beta, cur);
            if (explicit_f32 && beta->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_prec(beta, GGML_PREC_F32);
            }
            cb(beta, "beta", il);
            beta = ggml_reshape_4d(ctx0, beta, num_v_heads, 1, n_tok, 1);
            cb(beta, "beta_reshaped", il);
            alpha = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_alpha, cur);
            if (explicit_f32 && alpha->op == GGML_OP_MUL_MAT) {
                // Decay coefficients magnify small alpha-projection rounding errors.
                ggml_mul_mat_set_prec(alpha, GGML_PREC_F32);
            }
            cb(alpha, "alpha", il);
            alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
            cb(alpha, "alpha_reshaped", il);
        }
    }
    static const bool disable_dn_ba = []() {
        const char * e = std::getenv("ESE_CUDA_DISABLE_DN_BA_FUSE");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    const bool defer_ba_expand = (!disable_dn_ba && ssm_beta_alpha == nullptr && ssm_beta != nullptr && ssm_alpha != nullptr &&
        ssm_beta->view_src != nullptr && ssm_beta->view_src == ssm_alpha->view_src &&
        ssm_beta->view_offs == 0 &&
        ssm_alpha->view_offs == size_t(ssm_beta->ne[1]) * ssm_beta->nb[1] &&
        ssm_beta->view_src->ne[0] == ssm_beta->ne[0] &&
        ssm_beta->view_src->ne[1] == ssm_beta->ne[1] + ssm_alpha->ne[1] &&
        lctx.cparams.cb_eval == nullptr);
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);
    if (!defer_ba_expand) {
        ggml_build_forward_expand(gf, beta);
    }

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, ssm_dt);
    cb(alpha_biased, "alpha_biased", il);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);
    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, ssm_a);
    cb(gate, "gate", il);
    if (!defer_ba_expand) {
        ggml_build_forward_expand(gf, gate);
    }

    return {beta, gate};
}

ggml_tensor * delta_net::build_qkv(ggml_context * ctx0, ggml_tensor * state_storage, ggml_tensor * ssm_conv1d,
        ggml_tensor * qkv_mixed, ggml_tensor * inp_s_seq_qnext, ggml_tensor * beta, ggml_tensor * gate,
        int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads, int64_t ssm_d_conv,
        int64_t state_seq_id_local, uint32_t qnext_state_slots, bool reset_state_local,
        float eps_norm, int repeat_type, int il, const llm_build_cb & cb, ggml_cgraph * gf,
        ggml_tensor * per_step_ckpt, ggml_tensor * per_step_conv, bool qwen4exp_l2,
        ggml_tensor * prefix_destination, ggml_tensor * ple_prefix_states, ggml_tensor * rda_delta,
        ggml_tensor * deferred_ssm_dst, const llama_fusespec_pass * fs_pass, bool read_only,
        ggml_tensor * ssm_state_storage) {
    const int64_t key_dim        = head_k_dim * num_k_heads;
    const int64_t value_dim      = head_v_dim * num_v_heads;
    const int64_t conv_dim       = key_dim * 2 + value_dim;
    const int64_t conv_state_dim = (ssm_d_conv - 1) * conv_dim;
    const int64_t ssm_state_dim  = head_v_dim * head_v_dim * num_v_heads;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;
    GGML_ASSERT(qnext_state_slots > 0);

    const int64_t n_seq_tokens = qkv_mixed->ne[1];
    const int64_t n_seqs       = qkv_mixed->ne[2];
    const int64_t n_tok        = n_seq_tokens * n_seqs;

    const bool separate_ssm = (ssm_state_storage != nullptr);
    const bool ssm_is_bf16  = separate_ssm && (ssm_state_storage->type == GGML_TYPE_BF16 || ssm_state_storage->type == GGML_TYPE_Q8_0);

    size_t state_row_size = 0;
    GGML_ASSERT(state_storage->type == GGML_TYPE_F32);
    GGML_ASSERT(state_storage->ne[0] >= (separate_ssm ? conv_state_dim : state_dim));
    GGML_ASSERT((uint32_t) state_storage->ne[1] == qnext_state_slots);
    state_row_size = state_storage->nb[1];
    GGML_ASSERT(ggml_nbytes(state_storage) >= state_row_size * qnext_state_slots);

    ggml_tensor * state_dst       = nullptr;
    ggml_tensor * ssm_state_dst   = nullptr;
    ggml_tensor * conv_state_flat = nullptr;
    ggml_tensor * ssm_state_flat  = nullptr;

    if (separate_ssm) {
        GGML_ASSERT(ssm_state_storage->type == GGML_TYPE_BF16 || ssm_state_storage->type == GGML_TYPE_Q8_0 || ssm_state_storage->type == GGML_TYPE_F32);
        GGML_ASSERT(ssm_state_storage->ne[0] == ssm_state_dim);
        GGML_ASSERT((uint32_t) ssm_state_storage->ne[1] == qnext_state_slots);

        ggml_tensor * conv_all = ggml_view_2d(ctx0, state_storage, conv_state_dim, qnext_state_slots, state_row_size, 0);
        state_dst = ggml_view_2d(ctx0, conv_all, conv_state_dim, 1, state_row_size, state_seq_id_local * state_row_size);
        conv_state_flat = state_dst;
        if (reset_state_local) {
            conv_state_flat = ggml_scale(ctx0, conv_state_flat, 0.0f);
            cb(conv_state_flat, "state_reset", il);
        }

        const size_t ssm_row_size = ssm_state_storage->nb[1];
        ssm_state_dst = ggml_view_2d(ctx0, ssm_state_storage, ssm_state_dim, 1, ssm_row_size,
                state_seq_id_local * ssm_row_size);
        ssm_state_flat = ssm_state_dst;
        if (reset_state_local && !ssm_is_bf16) {
            ssm_state_flat = ggml_scale(ctx0, ssm_state_flat, 0.0f);
        }
    } else {
        ggml_tensor * state_all = ggml_view_2d(ctx0, state_storage, state_dim, qnext_state_slots, state_row_size, 0);
        state_dst = ggml_view_2d(ctx0, state_all, state_dim, 1, state_row_size, state_seq_id_local * state_row_size);
        ggml_tensor * state_f32 = state_dst;
        if (state_f32->type != GGML_TYPE_F32) {
            state_f32 = ggml_cast(ctx0, state_f32, GGML_TYPE_F32);
        }
        if (reset_state_local) {
            state_f32 = ggml_scale(ctx0, state_f32, 0.0f);
            cb(state_f32, "state_reset", il);
        }
        conv_state_flat = ggml_view_2d(ctx0, state_f32, conv_state_dim, 1, state_f32->nb[1], 0);
        ssm_state_flat  = ggml_view_2d(ctx0, state_f32, ssm_state_dim, 1, state_f32->nb[1],
                conv_state_dim * ggml_element_size(state_f32));
        ssm_state_dst   = ggml_view_2d(ctx0, state_dst, ssm_state_dim, 1, state_row_size,
                conv_state_dim * ggml_element_size(state_dst));
    }

    ggml_tensor * conv_states = ggml_reshape_3d(ctx0, conv_state_flat, ssm_d_conv - 1, conv_dim, 1);
    ggml_tensor * state       = ggml_reshape_4d(ctx0, ssm_state_flat, head_v_dim, head_v_dim, num_v_heads, 1);
    cb(conv_states, "conv_states", il);
    cb(state, "state_predelta", il);
    ggml_build_forward_expand(gf, state);

    // FuseSpec hybrid GDN branching: when a FuseSpec pass packs causal verification
    // rows [0..n_verify-1] followed by M provisional drafting branches of length B,
    // verify rows update state_dst and emit per-step checkpoints while each branch b
    // runs ephemerally from (conv_state[branch_k[b]], ssm_state[branch_k[b]]).
    const bool fs_branched =
        fs_pass != nullptr &&
        fs_pass->active &&
        fs_pass->n_branches > 0 &&
        fs_pass->block_size > 0 &&
        n_seqs == 1 &&
        (int64_t) fs_pass->n_verify + (int64_t) fs_pass->n_branches * fs_pass->block_size == n_tok;

    if (fs_branched) {
        const int32_t fs_n_verify   = fs_pass->n_verify;
        const int32_t fs_block_size = fs_pass->block_size;
        const int32_t fs_n_branches = fs_pass->n_branches;
        const auto normalize = [&](ggml_tensor * x) {
            return qwen4exp_l2 ? qwen4exp_build_l2_norm(ctx0, x, 1.0e-6f)
                              : ggml_l2_norm(ctx0, x, eps_norm);
        };
        const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

        auto run_segment = [&](ggml_tensor * seg_conv_in, ggml_tensor * seg_ssm_in,
                               ggml_tensor * seg_qkv, ggml_tensor * seg_s_seq,
                               ggml_tensor * seg_beta, ggml_tensor * seg_gate,
                               int64_t seg_tok, bool commit_state,
                               ggml_tensor * seg_per_step_ckpt, ggml_tensor * seg_per_step_conv,
                               ggml_tensor ** out_conv_raw, ggml_tensor ** out_new_state) -> ggml_tensor * {
            ggml_tensor * seg_conv_raw = ggml_ssm_conv(ctx0, seg_conv_in, seg_qkv, ssm_conv1d, seg_s_seq, seg_per_step_conv);
            if (out_conv_raw) *out_conv_raw = seg_conv_raw;
            ggml_tensor * seg_conv_out = ggml_view_2d(ctx0, seg_conv_raw, conv_dim, seg_tok,
                    conv_dim * ggml_element_size(seg_conv_raw), 0);
            ggml_tensor * seg_silu = ggml_silu(ctx0, seg_conv_out);
            ggml_build_forward_expand(gf, seg_silu);

            if (commit_state) {
                ggml_tensor * seg_new_conv = ggml_view_2d(ctx0, seg_conv_raw, ssm_d_conv - 1, conv_dim,
                        ssm_d_conv * ggml_element_size(seg_conv_raw),
                        (1 + conv_dim * seg_tok) * ggml_element_size(seg_conv_raw));
                ggml_tensor * conv_state_dst_2d = ggml_view_2d(ctx0, state_dst, ssm_d_conv - 1, conv_dim,
                        (ssm_d_conv - 1) * ggml_element_size(state_dst), 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, seg_new_conv, conv_state_dst_2d));
            }

            const int64_t nb1_qkv = ggml_row_size(seg_silu->type, qkv_dim);
            ggml_tensor * q_c = ggml_view_4d(ctx0, seg_silu, head_k_dim, num_k_heads, seg_tok, 1,
                    ggml_row_size(seg_silu->type, head_k_dim), nb1_qkv, nb1_qkv * seg_tok, 0);
            ggml_tensor * k_c = ggml_view_4d(ctx0, seg_silu, head_k_dim, num_k_heads, seg_tok, 1,
                    ggml_row_size(seg_silu->type, head_k_dim), nb1_qkv, nb1_qkv * seg_tok,
                    head_k_dim * num_k_heads * ggml_element_size(seg_silu));
            ggml_tensor * v_c = ggml_view_4d(ctx0, seg_silu, head_v_dim, num_v_heads, seg_tok, 1,
                    ggml_row_size(seg_silu->type, head_v_dim), nb1_qkv, nb1_qkv * seg_tok,
                    ggml_row_size(seg_silu->type, 2 * head_k_dim * num_k_heads));

            if (seg_tok > 1) {
                q_c = ggml_permute(ctx0, q_c, 0, 2, 1, 3);
                k_c = ggml_permute(ctx0, k_c, 0, 2, 1, 3);
                q_c = normalize(q_c);
                k_c = normalize(k_c);
            } else {
                q_c = normalize(q_c);
                k_c = normalize(k_c);
                q_c = ggml_permute(ctx0, q_c, 0, 2, 1, 3);
                k_c = ggml_permute(ctx0, k_c, 0, 2, 1, 3);
            }

            auto [seg_out, seg_new_st] = build_fused_delta_net(
                    ctx0, q_c, k_c, v_c, seg_gate, seg_beta, seg_ssm_in, il, cb, repeat_type, seg_per_step_ckpt);
            if (reset_state_local && ssm_is_bf16 && seg_ssm_in == state && seg_new_st->view_src) {
                seg_new_st->view_src->op_params[3] |= 1;
            }
            if (out_new_state) *out_new_state = seg_new_st;

            if (commit_state) {
                // Retain final state tail in delta_result so branches with k == n_verify can read it directly.
                ggml_set_output(seg_new_st->view_src);
                ggml_tensor * new_ssm_flat = ggml_reshape_2d(ctx0, seg_new_st, ssm_state_dim, 1);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_ssm_flat, ssm_state_dst));
            }
            ggml_build_forward_expand(gf, seg_out);
            return seg_out;
        };

        auto slice_inputs = [&](int64_t off, int64_t len) {
            ggml_tensor * sq = ggml_view_3d(ctx0, qkv_mixed, conv_dim, len, 1,
                    qkv_mixed->nb[1], qkv_mixed->nb[2], (size_t) off * qkv_mixed->nb[1]);
            ggml_tensor * ss = ggml_view_2d(ctx0, inp_s_seq_qnext, 1, len,
                    inp_s_seq_qnext->nb[1], (size_t) off * inp_s_seq_qnext->nb[1]);
            ggml_tensor * sb = ggml_view_4d(ctx0, beta, num_v_heads, 1, len, 1,
                    beta->nb[1], beta->nb[2], beta->nb[3], (size_t) off * beta->nb[2]);
            ggml_tensor * sg = ggml_view_3d(ctx0, gate, num_v_heads, len, 1,
                    gate->nb[1], gate->nb[2], (size_t) off * gate->nb[1]);
            return std::make_tuple(sq, ss, sb, sg);
        };

        ggml_tensor * combined_out = nullptr;
        ggml_tensor * v_new_state  = state;
        ggml_tensor * v_conv_steps = per_step_conv;
        ggml_tensor * v_ssm_steps  = per_step_ckpt;

        if (fs_n_verify > 0) {
            if (!v_conv_steps) {
                v_conv_steps = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (int64_t) fs_n_verify * conv_state_dim);
            }
            if (fs_n_verify > 1 && !v_ssm_steps) {
                v_ssm_steps = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (int64_t) (fs_n_verify - 1) * ssm_state_dim);
            }
            auto [vq, vs, vb, vg] = slice_inputs(0, fs_n_verify);
            ggml_tensor * v_conv_raw = nullptr;
            combined_out = run_segment(
                    conv_states, state, vq, vs, vb, vg, fs_n_verify, /*commit_state=*/ true,
                    fs_n_verify > 1 ? v_ssm_steps : nullptr, v_conv_steps,
                    &v_conv_raw, &v_new_state);
            if (prefix_destination && v_conv_raw && v_new_state) {
                auto * delta_result = v_new_state->view_src;
                auto * prefixes = qwen4exp_build_recurrent_prefix_states(ctx0, v_conv_raw, delta_result, ple_prefix_states);
                auto * destination = ggml_view_2d(ctx0, prefix_destination,
                        prefixes->ne[0], fs_n_verify, prefix_destination->nb[1], 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, prefixes, destination));
            }
        }

        for (int32_t b = 0; b < fs_n_branches; ++b) {
            const int32_t k = std::clamp(fs_pass->branch_k[b], 0, fs_n_verify);
            ggml_tensor * b_conv_in = conv_states;
            ggml_tensor * b_ssm_in  = state;
            if (k > 0) {
                b_conv_in = ggml_view_3d(ctx0, v_conv_steps, ssm_d_conv - 1, conv_dim, 1,
                        (size_t) (ssm_d_conv - 1) * sizeof(float),
                        (size_t) conv_state_dim * sizeof(float),
                        (size_t) (k - 1) * (size_t) conv_state_dim * sizeof(float));
                if (k == fs_n_verify) {
                    b_ssm_in = v_new_state;
                } else {
                    b_ssm_in = ggml_view_4d(ctx0, v_ssm_steps, head_v_dim, head_v_dim, num_v_heads, 1,
                            (size_t) head_v_dim * sizeof(float),
                            (size_t) (head_v_dim * head_v_dim) * sizeof(float),
                            (size_t) ssm_state_dim * sizeof(float),
                            (size_t) (k - 1) * (size_t) ssm_state_dim * sizeof(float));
                }
            }
            const int64_t off = (int64_t) fs_n_verify + (int64_t) b * fs_block_size;
            auto [bq, bs, bb, bg] = slice_inputs(off, fs_block_size);
            ggml_tensor * b_out = run_segment(
                    b_conv_in, b_ssm_in, bq, bs, bb, bg, fs_block_size, /*commit_state=*/ false,
                    nullptr, nullptr, nullptr, nullptr);
            combined_out = combined_out ? ggml_concat(ctx0, combined_out, b_out, 2) : b_out;
        }
        return combined_out;
    }

    if (prefix_destination && n_tok > 1) {
        GGML_ASSERT(n_seqs == 1);
        GGML_ASSERT(!per_step_ckpt && !per_step_conv);
        per_step_ckpt = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (n_tok - 1) * ssm_state_dim);
        per_step_conv = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_tok * conv_state_dim);
    }

    ggml_tensor * conv_output_raw = ggml_ssm_conv(ctx0, conv_states, qkv_mixed, ssm_conv1d, inp_s_seq_qnext, per_step_conv);
    cb(conv_output_raw, "conv_output_raw", il);

    ggml_tensor * conv_output = ggml_view_2d(ctx0, conv_output_raw, conv_dim, n_tok, conv_dim * ggml_element_size(conv_output_raw), 0);
    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output);
    cb(conv_output_silu, "conv_output_silu", il);
    ggml_build_forward_expand(gf, conv_output_silu);

    // Expand conv_state_cpy immediately after conv_output_silu so CUDA can fuse
    // [SSM_CONV, VIEW, SILU, VIEW, VIEW, CPY] into a single kernel launch.
    // Nothing downstream reads conv_states (state_dst[0..conv_state_dim-1]).
    if (!read_only) {
        ggml_tensor * new_conv_states = ggml_view_2d(ctx0, conv_output_raw, ssm_d_conv - 1, conv_dim,
                ssm_d_conv * ggml_element_size(conv_output_raw),
                (1 + conv_dim * n_tok) * ggml_element_size(conv_output_raw));
        ggml_tensor * conv_state_dst_2d = ggml_view_2d(ctx0, state_dst, ssm_d_conv - 1, conv_dim,
                (ssm_d_conv - 1) * ggml_element_size(state_dst), 0);
        auto conv_cpy = ggml_cpy(ctx0, new_conv_states, conv_state_dst_2d);
        cb(conv_cpy, "conv_state_cpy", il);
        ggml_build_forward_expand(gf, conv_cpy);
    }

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_output_silu->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output_silu->type, head_k_dim), nb1_qkv, nb1_qkv * n_tok, 0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_output_silu, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output_silu->type, head_k_dim), nb1_qkv, nb1_qkv * n_tok,
            head_k_dim * num_k_heads * ggml_element_size(conv_output_silu));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_output_silu, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output_silu->type, head_v_dim), nb1_qkv, nb1_qkv * n_tok,
            ggml_row_size(conv_output_silu->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const auto normalize = [&](ggml_tensor * x) {
        return qwen4exp_l2 ? qwen4exp_build_l2_norm(ctx0, x, 1.0e-6f)
                          : ggml_l2_norm(ctx0, x, eps_norm);
    };
    if (n_seq_tokens > 1) {
        q_conv = ggml_permute(ctx0, q_conv, 0, 2, 1, 3);
        k_conv = ggml_permute(ctx0, k_conv, 0, 2, 1, 3);
        q_conv = normalize(q_conv);
        k_conv = normalize(k_conv);
    } else {
        q_conv = normalize(q_conv);
        k_conv = normalize(k_conv);
        q_conv = ggml_permute(ctx0, q_conv, 0, 2, 1, 3);
        k_conv = ggml_permute(ctx0, k_conv, 0, 2, 1, 3);
    }
    cb(q_conv, "q_conv_normed", il);
    cb(k_conv, "k_conv_normed", il);

    if (rda_delta) {
        // RDA: beta is raw; the kernel sigmoids it. V *= write/erase gives
        // S' = S(I - erase k k^T) + write v k^T exactly.
        auto beta_v  = ggml_reshape_4d(ctx0, beta,      1, num_v_heads, n_seq_tokens, n_seqs);
        auto delta_v = ggml_reshape_4d(ctx0, rda_delta, 1, num_v_heads, n_seq_tokens, n_seqs);
        auto erase = ggml_softplus(ctx0, ggml_neg(ctx0, beta_v));
        auto write = ggml_softplus(ctx0, ggml_neg(ctx0, ggml_add(ctx0, beta_v, delta_v)));
        v_conv = ggml_mul(ctx0, v_conv, ggml_exp(ctx0, ggml_sub(ctx0, erase, write)));
        cb(v_conv, "rda_v_scaled", il);
    }

    auto [output, new_state] = build_fused_delta_net(ctx0, q_conv, k_conv, v_conv, gate, beta, state, il, cb, repeat_type,
            per_step_ckpt);
    if (reset_state_local && ssm_is_bf16 && new_state->view_src) {
        new_state->view_src->op_params[3] |= 1;
    }
    if (deferred_ssm_dst != nullptr) {
        GGML_ASSERT(new_state->view_src && new_state->view_src->op == GGML_OP_DELTA_NET);
        new_state->view_src->op_params[1] = 1;
    }

    cb(output, "attn_output", il);
    cb(new_state, "new_state", il);

    if (!read_only) {
        ggml_tensor * new_ssm_flat  = ggml_reshape_2d(ctx0, new_state, ssm_state_dim, 1);
        ggml_tensor * ssm_dst       = deferred_ssm_dst != nullptr ? deferred_ssm_dst : ssm_state_dst;

        // expand this one first: ggml_delta_net_find_state_cpy() matches this copy only while nothing
        // but view no-ops stands between it and the op, and the backends then write the slot directly
        auto ssm_cpy = ggml_cpy(ctx0, new_ssm_flat, ssm_dst);
        cb(ssm_cpy, "ssm_state_cpy", il);
        ggml_build_forward_expand(gf, ssm_cpy);

        if (prefix_destination) {
            auto * delta_result = new_state->view_src;
            GGML_ASSERT(delta_result && delta_result->op == GGML_OP_DELTA_NET);
            auto * prefixes = qwen4exp_build_recurrent_prefix_states(ctx0, conv_output_raw,
                    delta_result, ple_prefix_states);
            auto * destination = ggml_view_2d(ctx0, prefix_destination,
                    prefixes->ne[0], n_tok, prefix_destination->nb[1], 0);
            cb(prefixes, "qwen4exp_prefix_state", il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, prefixes, destination));
        }
    }

    return output;
}

ggml_tensor * delta_net::build_gated_output(llama_context & lctx, ggml_context * ctx0, ggml_tensor * ssm_norm, ggml_tensor * ssm_out, ggml_tensor * output, ggml_tensor * z,
        int64_t head_v_dim, int64_t num_v_heads, int64_t n_tok, int il, const llm_build_cb & cb, ggml_unary_op gate_op) {

    ggml_tensor * attn_out_2d = ggml_reshape_2d(ctx0, output, head_v_dim, num_v_heads * n_tok);
    ggml_tensor * z_2d        = ggml_reshape_2d(ctx0, z,      head_v_dim, num_v_heads * n_tok);

    ggml_tensor * attn_out_norm = llm_build_context::llm_build_norm(ctx0, attn_out_2d, lctx.model.hparams, ssm_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(attn_out_norm, "attn_rms_norm", il);
    attn_out_norm = lctx.model.arch == LLM_ARCH_QWEN4EXP
        ? qwen4exp_build_recurrent_output_gate(ctx0, attn_out_norm, z_2d)
        : ggml_fused_mul_unary(ctx0, z_2d, attn_out_norm, gate_op);
    cb(attn_out_norm, "attn_out_norm", il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim*num_v_heads, n_tok);
    cb(final_output, "final_output", il);

    ggml_tensor * out = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_out, final_output);
    if (lctx.model.arch == LLM_ARCH_QWEN4EXP && qwen4exp_delta_net_explicit_f32() && out->op == GGML_OP_MUL_MAT) {
        ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    }
    cb(out, "linear_attn_out", il);

    return ggml_reshape_2d(ctx0, out, lctx.model.hparams.n_embd, n_tok);
}

static ggml_tensor * get_input_tensor_sm_graph(ggml_context * ctx, ggml_tensor * input, int id) {
    auto cur = input;
    if (input->op == GGML_OP_REDUCE) {
        auto view_src = input->view_src;
        GGML_ASSERT(view_src);
        cur = input->src[id];
        if (!cur) {
            GGML_ASSERT((input->op_params[4] & (1u << id)) == 0);
            cur = ggml_dup_tensor(ctx, input);
            input->src[id] = cur;
            input->op_params[4] |= (1u << id);
        }
        else if (cur == view_src) {
            cur = input;
        }
    }
    return cur;
}

ggml_tensor * delta_net::build_layer_attn_linear_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * delta_input, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
            bool external_residual, ggml_unary_op gate_op) const {

    const int64_t n_tok = delta_input->ne[1];
    const int64_t n_seqs = 1;
    //const int64_t n_seq_tokens = n_tok;

    auto & model   = lctx.model;
    auto & hparams = model.hparams;
    auto & kv_self = lctx.kv_self;

    int64_t head_k_dim  = hparams.ssm_d_state;
    int64_t num_k_heads = hparams.ssm_n_group;
    int64_t num_v_heads = hparams.ssm_dt_rank;
    int64_t head_v_dim  = hparams.ssm_d_inner / num_v_heads;
    GGML_ASSERT(num_v_heads % num_k_heads == 0);
    int64_t gqa_ratio   = num_v_heads / num_k_heads;

    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && kv_self.s_l[il]->extra) {
        GGML_ASSERT(head_k_dim == head_v_dim);
        auto split_s_l = (ggml_split_tensor_t *)kv_self.s_l[il]->extra;
        GGML_ASSERT(split_s_l);
        int n_device = split_s_l->n_device;
        ggml_split_tensor_t *split_wqkv = nullptr, *split_wqkv_gate = nullptr, *split_smm_in = nullptr;
        auto & l = model.layers[il];
        if (l.wqkv && l.wqkv_gate) {
            split_wqkv = (ggml_split_tensor_t *)l.wqkv->extra;
            split_wqkv_gate = (ggml_split_tensor_t *)l.wqkv_gate->extra;
            GGML_ASSERT(split_wqkv && split_wqkv_gate);
            GGML_ASSERT(split_wqkv->n_device == n_device);
            GGML_ASSERT(split_wqkv_gate->n_device == n_device);
        } else {
            split_smm_in = (ggml_split_tensor_t *)l.ssm_in->extra;
            GGML_ASSERT(split_smm_in);
            GGML_ASSERT(split_smm_in->n_device == n_device);
        }
        GGML_ASSERT(n_device > 1);
        std::vector<ggml_tensor *> results(n_device, nullptr);
        bool input_added = false;
        for (int id = 0; id < n_device; ++id) {
            if (!split_s_l->splits[id]) continue;
            auto input = get_input_tensor_sm_graph(ctx0, delta_input, id);
            auto split_norm = (ggml_split_tensor_t *)l.attn_norm->extra;
            GGML_ASSERT(split_norm && split_norm->splits[id]);
            auto cur = llm_build_context::llm_build_norm(ctx0, input, hparams, split_norm->splits[id], nullptr, LLM_NORM_RMS, cb, il);
            int qnext_state_slots = split_s_l->splits[id]->ne[1];
            int il_cb = 1000*il + id;
            int64_t num_k_heads_id, num_v_heads_id;
            ggml_tensor *qkv_mixed, *z;
            if (split_wqkv && split_wqkv_gate) {
                num_k_heads_id = split_wqkv->splits[id]->ne[1]/(head_k_dim*(2 + gqa_ratio));
                num_v_heads_id = num_k_heads_id * gqa_ratio;
                auto p = build_qkvz(lctx, ctx0, split_wqkv->splits[id], split_wqkv_gate->splits[id], cur, il_cb, cb, gf);
                qkv_mixed = p.first;
                z = p.second;
            } else {
                num_k_heads_id = split_smm_in->splits[id]->ne[1]/(2*head_k_dim*(1 + gqa_ratio));
                num_v_heads_id = num_k_heads_id * gqa_ratio;
                auto p = build_qkvz(lctx, ctx0, nullptr, nullptr, split_smm_in->splits[id],
                        head_k_dim, num_k_heads_id, head_v_dim, num_v_heads_id, cur, il, cb, gf);
                qkv_mixed = p.first;
                z = p.second;
            }
            auto split_ssm_dt = (ggml_split_tensor_t *)l.ssm_dt->extra;
            GGML_ASSERT(split_ssm_dt && split_ssm_dt->splits[id] && split_ssm_dt->splits[id]->ne[0] == num_v_heads_id);
            auto split_ssm_a  = (ggml_split_tensor_t *)l.ssm_a->extra;
            GGML_ASSERT(split_ssm_a && split_ssm_a->splits[id] && split_ssm_a->splits[id]->ne[0] == num_v_heads_id);
            ggml_tensor *beta, *gate;
            if (l.ssm_beta_alpha) {
                auto split_ssm_beta_alpha = (ggml_split_tensor_t *)l.ssm_beta_alpha->extra;
                GGML_ASSERT(split_ssm_beta_alpha && split_ssm_beta_alpha->splits[id]);
                auto p = build_beta_gate(lctx, ctx0, split_ssm_beta_alpha->splits[id], nullptr, nullptr, split_ssm_dt->splits[id], split_ssm_a->splits[id],
                        num_k_heads_id, num_v_heads_id, n_seqs, cur, il, cb, gf);
                beta = p.first; gate = p.second;
            } else {
                auto split_ssm_beta = (ggml_split_tensor_t *)l.ssm_beta->extra;
                GGML_ASSERT(split_ssm_beta && split_ssm_beta->splits[id]);
                auto split_ssm_alpha = (ggml_split_tensor_t *)l.ssm_alpha->extra;
                GGML_ASSERT(split_ssm_alpha && split_ssm_alpha->splits[id]);
                auto p = build_beta_gate(lctx, ctx0, nullptr, split_ssm_beta->splits[id], split_ssm_alpha->splits[id], split_ssm_dt->splits[id], split_ssm_a->splits[id],
                        num_k_heads_id, num_v_heads_id, n_seqs, cur, il, cb, gf);
                beta = p.first; gate = p.second;
            }
            auto split_ssm_conv1d = (ggml_split_tensor_t *)l.ssm_conv1d->extra;
            GGML_ASSERT(split_ssm_conv1d && split_ssm_conv1d->splits[id]);
            ggml_tensor * per_step_ckpt = nullptr;
            if (save_per_step_states && il < (int)kv_self.ckpt.per_step_ssm.size()) {
                per_step_ckpt = kv_self.ckpt.per_step_ssm[il][id];
            }
            auto per_step_conv = save_per_step_states && il < (int)kv_self.ckpt.per_step_conv.size() &&
                                 id < (int)kv_self.ckpt.per_step_conv[il].size()
                               ? kv_self.ckpt.per_step_conv[il][id] : nullptr;

            auto output = build_qkv(ctx0, split_s_l->splits[id], split_ssm_conv1d->splits[id], qkv_mixed, inp_s_seq_qnext, beta, gate,
                               head_k_dim, num_k_heads_id, head_v_dim, num_v_heads_id, hparams.ssm_d_conv,
                               state_seq_id_local, qnext_state_slots, reset_state_local, hparams.f_norm_rms_eps,
                               l.ssm_beta_alpha ? 0 : 1, il, cb, gf, per_step_ckpt, per_step_conv,
                               false, nullptr, nullptr, nullptr, nullptr, &lctx.fusespec.pass);
            split_norm = (ggml_split_tensor_t *)l.ssm_norm->extra;
            GGML_ASSERT(split_norm && split_norm->splits[id]);
            auto split_ssm_out = (ggml_split_tensor_t *)l.ssm_out->extra;
            GGML_ASSERT(split_ssm_out && split_ssm_out->splits[id] && split_ssm_out->splits[id]->ne[0] == head_k_dim*num_v_heads_id);
            auto gated_output = build_gated_output(lctx, ctx0, split_norm->splits[id], split_ssm_out->splits[id], output, z, head_v_dim, num_v_heads_id, n_tok, il_cb, cb);
            if (inp_out_ids) {
                gated_output = ggml_get_rows(ctx0, gated_output, inp_out_ids);
            }
            if (!input_added) {
                if (inp_out_ids) {
                    input = ggml_get_rows(ctx0, input, inp_out_ids);
                }
                gated_output = ggml_add(ctx0, gated_output, input);
                input_added = true;
            }
            if (gated_output->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                gated_output = ggml_cast(ctx0, gated_output, lctx.cparams.reduce_type);
            }
            ggml_build_forward_expand(gf, gated_output);
            results[id] = gated_output;
        }
        auto cur = ggml_reduce(ctx0, results.data(), n_device, GGML_OP_ADD);
        ggml_build_forward_expand(gf, cur);
        return cur;
    }

    const uint32_t qnext_state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    GGML_ASSERT(qnext_state_slots > 0);

    int idx = model.default_layer_device[il];
    auto input = delta_input;
    if (input->op == GGML_OP_REDUCE) {
        if (kv_self.s_l[il]) {
            int idx_s_l = ggml_backend_sched_get_backend_idx(lctx.sched, kv_self.s_l[il]->buffer);
            if (idx_s_l >= 0) idx = idx_s_l;
        }
        if (input->src[idx]) {
            input->view_src = input->src[idx];
        }
    }
    ggml_tensor * cur = input;
    if (model.layers[il].attn_norm) {
        auto norm = model.layers[il].attn_norm->extra ? ((ggml_split_tensor_t *)model.layers[il].attn_norm->extra)->splits[idx] : model.layers[il].attn_norm;
        cur = llm_build_context::llm_build_norm(ctx0, input, hparams, norm, nullptr, LLM_NORM_RMS, cb, il);
    }

    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, model.layers[il].ssm_in,
            head_k_dim, num_k_heads, head_v_dim, num_v_heads, cur, il, cb, gf);

    auto [beta, gate] = build_beta_gate(lctx, ctx0, model.layers[il].ssm_beta_alpha, model.layers[il].ssm_beta, model.layers[il].ssm_alpha,
            model.layers[il].ssm_dt, model.layers[il].ssm_a, num_k_heads, num_v_heads, n_seqs, cur, il, cb, gf);

    // Get per-step checkpoint tensor if available
    ggml_tensor * per_step_ckpt = nullptr;
    if (save_per_step_states && il < (int)kv_self.ckpt.per_step_ssm.size()) {
        per_step_ckpt = kv_self.ckpt.per_step_ssm[il].front();
    }

    auto per_step_conv = save_per_step_states && il < (int)kv_self.ckpt.per_step_conv.size() && !kv_self.ckpt.per_step_conv[il].empty()
                       ? kv_self.ckpt.per_step_conv[il].front() : nullptr;

    ggml_tensor * ssm_state_storage = (il < (int) kv_self.s_ssm_l.size()) ? kv_self.s_ssm_l[il] : nullptr;
    auto output = build_qkv(ctx0, kv_self.s_l[il], model.layers[il].ssm_conv1d,
        qkv_mixed, inp_s_seq_qnext, beta, gate,
        head_k_dim, num_k_heads, head_v_dim, num_v_heads, hparams.ssm_d_conv,
        state_seq_id_local, qnext_state_slots, reset_state_local, hparams.f_norm_rms_eps,
        model.layers[il].ssm_beta_alpha ? 0 : 1, il, cb, gf, per_step_ckpt, per_step_conv,
        false, nullptr, nullptr, nullptr, nullptr, &lctx.fusespec.pass, false, ssm_state_storage);

    auto gated_output = build_gated_output(lctx, ctx0, model.layers[il].ssm_norm, model.layers[il].ssm_out, output, z, head_v_dim, num_v_heads, n_tok, il, cb, gate_op);
    if (inp_out_ids) {
        gated_output = ggml_get_rows(ctx0, gated_output, inp_out_ids);
        input        = ggml_get_rows(ctx0, input, inp_out_ids);
    }
    output = external_residual ? gated_output : ggml_add(ctx0, gated_output, input);
    cb(output, "ssm_output", il);
    return output;

}

ggml_tensor * delta_net::build_layer_attn_linear(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
        bool external_residual, ggml_unary_op gate_op) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);

    auto & model = lctx.model;
    auto & hparams = model.hparams;
    GGML_ASSERT(hparams.is_recurrent(il));

    GGML_ASSERT(model.layers[il].ssm_conv1d != nullptr);
    GGML_ASSERT(model.layers[il].ssm_dt != nullptr);
    GGML_ASSERT(model.layers[il].ssm_a != nullptr);
    GGML_ASSERT(model.layers[il].ssm_beta_alpha != nullptr || (model.layers[il].ssm_alpha != nullptr && model.layers[il].ssm_beta != nullptr));
    GGML_ASSERT(model.layers[il].ssm_norm != nullptr);
    GGML_ASSERT(model.layers[il].ssm_out != nullptr);
    GGML_ASSERT(model.layers[il].wqkv != nullptr || model.layers[il].ssm_in != nullptr);
    GGML_ASSERT(model.layers[il].wqkv_gate != nullptr || model.layers[il].ssm_in != nullptr);

    if (all_same_seq) {
        bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(token_seq_ids.front(), batch.pos[0]);
        return build_layer_attn_linear_core(ctx0, gf, cur, lctx.inp_s_seq_qnext, inp_out_ids, token_seq_ids.front(), reset_state, il, cb, external_residual, gate_op);
    }

    GGML_ASSERT(has_unique_seq_ids && "qwen3next mixed-sequence batches require unique sequence IDs per token");

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < batch.n_tokens; ++i) {
        ggml_tensor * cur_i = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) i * cur->nb[1]);
        ggml_tensor * inp_s_seq_qnext_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, 1, lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);

        const uint32_t state_seq_id_i = (uint32_t) token_seq_ids[i];
        const bool reset_state_i = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent((llama_seq_id) state_seq_id_i, batch.pos[i]);
        ggml_tensor * out_i = build_layer_attn_linear_core(ctx0, gf, cur_i, inp_s_seq_qnext_i, inp_out_ids, state_seq_id_i, reset_state_i, il, cb, external_residual, gate_op);

        out = out == nullptr ? out_i : ggml_concat(ctx0, out, out_i, 1);
    }

    return out;

}

ggml_tensor * delta_net::build_qwen4exp_attn_linear_core(
        ggml_context * ctx0,
        ggml_cgraph   * gf,
        ggml_tensor   * mixed_input,
        ggml_tensor   * inp_s_seq_qnext,
        ggml_tensor   * inp_out_ids,
        uint32_t        state_seq_id,
        bool            reset_state,
        int             il,
        const llm_build_cb & cb, ggml_tensor * ple_prefix_states, bool read_only) const {
    const auto & model = lctx.model;
    const auto & hparams = model.hparams;
    const auto & layer = model.layers[il];
    auto & kv_self = lctx.kv_self;

    GGML_ASSERT(hparams.is_recurrent(il));
    GGML_ASSERT(layer.wqkv && layer.wqkv_gate && layer.ssm_conv1d);
    GGML_ASSERT(layer.ssm_alpha && layer.ssm_beta && layer.ssm_dt && layer.ssm_a);
    GGML_ASSERT(layer.ssm_norm && layer.ssm_out);

    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t num_k_heads = hparams.ssm_n_group;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim = hparams.ssm_d_inner / num_v_heads;
    const int64_t n_tok = mixed_input->ne[1];

    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, layer.wqkv, layer.wqkv_gate,
            mixed_input, il, cb, gf);
    auto [beta, gate] = build_beta_gate(lctx, ctx0, nullptr, layer.ssm_beta, layer.ssm_alpha,
            layer.ssm_dt, layer.ssm_a, num_k_heads, num_v_heads, 1,
            mixed_input, il, cb, gf);

    ggml_tensor * per_step_ckpt = nullptr;
    if (save_per_step_states && il < (int) kv_self.ckpt.per_step_ssm.size()) {
        per_step_ckpt = kv_self.ckpt.per_step_ssm[il].front();
    }
    ggml_tensor * per_step_conv = save_per_step_states &&
            il < (int) kv_self.ckpt.per_step_conv.size() &&
            !kv_self.ckpt.per_step_conv[il].empty()
        ? kv_self.ckpt.per_step_conv[il].front() : nullptr;

    const bool fs_branched_q4 =
        lctx.fusespec.pass.active &&
        lctx.fusespec.pass.n_branches > 0 &&
        lctx.fusespec.pass.block_size > 0 &&
        (int64_t) lctx.fusespec.pass.n_verify + (int64_t) lctx.fusespec.pass.n_branches * lctx.fusespec.pass.block_size == n_tok;
    const int64_t n_tok_ckpt = fs_branched_q4 ? (int64_t) lctx.fusespec.pass.n_verify : n_tok;

    const int prefix_offset = kv_self.ckpt.qwen4exp_prefix_offset(state_seq_id);
    const bool direct_prefix = prefix_offset >= 0 && !kv_self.ckpt.qwen4exp_prefix_ssm.empty();
    ggml_tensor * prefix_destination = nullptr;
    ggml_tensor * deferred_ssm_dst   = nullptr;
    if (direct_prefix && n_tok_ckpt > 1) {
        auto * p_ssm  = kv_self.ckpt.qwen4exp_prefix_ssm.at(il);
        auto * p_conv = kv_self.ckpt.qwen4exp_prefix_conv.at(il);
        GGML_ASSERT(p_ssm && p_conv);
        const int64_t ssm_dim  = p_ssm->ne[0];
        const int64_t conv_dim = p_conv->ne[0];
        GGML_ASSERT(prefix_offset + n_tok_ckpt - 1 <= p_ssm->ne[1]);
        GGML_ASSERT(prefix_offset + n_tok_ckpt <= p_conv->ne[1]);
        const bool defer_ssm = !reset_state && !fs_branched_q4 &&
            llama_qwen4exp_can_defer_ssm(kv_self, hparams, (llama_seq_id) state_seq_id, prefix_offset, n_tok_ckpt);
        if (defer_ssm) {
            per_step_ckpt = ggml_view_1d(ctx0, p_ssm, std::max<int64_t>(2, n_tok_ckpt - 1) * ssm_dim,
                    size_t(state_seq_id) * p_ssm->nb[2]);
            deferred_ssm_dst = ggml_view_2d(ctx0, p_ssm, ssm_dim, 1, p_ssm->nb[1],
                    size_t(state_seq_id) * p_ssm->nb[2]);
        } else {
            per_step_ckpt = ggml_view_1d(ctx0, p_ssm, (n_tok_ckpt - 1) * ssm_dim,
                    size_t(state_seq_id) * p_ssm->nb[2] + size_t(prefix_offset) * p_ssm->nb[1]);
        }
        per_step_conv = ggml_view_1d(ctx0, p_conv, n_tok_ckpt * conv_dim,
                size_t(state_seq_id) * p_conv->nb[2] + size_t(prefix_offset) * p_conv->nb[1]);
        if (ple_prefix_states != nullptr) {
            auto * p_ple = kv_self.ckpt.qwen4exp_prefix_ple.at(il);
            GGML_ASSERT(p_ple && prefix_offset + n_tok_ckpt <= p_ple->ne[1]);
            const int64_t ple_dim = p_ple->ne[0];
            auto * ple_src = ggml_reshape_2d(ctx0, ple_prefix_states, ple_dim, n_tok_ckpt);
            auto * ple_dst = ggml_view_2d(ctx0, p_ple, ple_dim, n_tok_ckpt, p_ple->nb[1],
                    size_t(state_seq_id) * p_ple->nb[2] + size_t(prefix_offset) * p_ple->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ple_src, ple_dst));
        }
    } else if (prefix_offset >= 0 && !kv_self.ckpt.qwen4exp_prefix_state.empty() && n_tok_ckpt > 0) {
        prefix_destination = ggml_view_2d(ctx0, kv_self.ckpt.qwen4exp_prefix_state.at(il),
                kv_self.ckpt.qwen4exp_prefix_state.at(il)->ne[0], n_tok_ckpt,
                kv_self.ckpt.qwen4exp_prefix_state.at(il)->nb[1],
                size_t(state_seq_id) * kv_self.ckpt.qwen4exp_prefix_state.at(il)->nb[2] +
                size_t(prefix_offset) * kv_self.ckpt.qwen4exp_prefix_state.at(il)->nb[1]);
    }

    const uint32_t state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    ggml_tensor * ssm_state_storage = (il < (int) kv_self.s_ssm_l.size()) ? kv_self.s_ssm_l[il] : nullptr;
    ggml_tensor * output = build_qkv(ctx0, kv_self.s_l[il], layer.ssm_conv1d,
            qkv_mixed, inp_s_seq_qnext, beta, gate,
            head_k_dim, num_k_heads, head_v_dim, num_v_heads, hparams.ssm_d_conv,
            state_seq_id, state_slots, reset_state, hparams.f_norm_rms_eps,
            qwen4exp_repeat_type, il, cb, gf,
            read_only ? nullptr : per_step_ckpt,
            read_only ? nullptr : per_step_conv,
            true,
            read_only ? nullptr : prefix_destination,
            (!read_only && prefix_destination) ? ple_prefix_states : nullptr,
            nullptr,
            read_only ? nullptr : deferred_ssm_dst,
            read_only ? nullptr : &lctx.fusespec.pass,
            read_only,
            ssm_state_storage);
    output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out,
            output, z, head_v_dim, num_v_heads, n_tok, il, cb);
    if (inp_out_ids != nullptr) {
        output = ggml_get_rows(ctx0, output, inp_out_ids);
    }
    cb(output, "qwen4exp_linear_attn_output", il);
    return output;
}

ggml_tensor * delta_net::build_qwen4exp_attn_linear(
        ggml_context * ctx0,
        ggml_cgraph   * gf,
        ggml_tensor   * mixed_input,
        ggml_tensor   * inp_out_ids,
        int             il,
        const llm_build_cb & cb, ggml_tensor * ple_prefix_states, bool read_only) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);
    const auto & model   = lctx.model;
    const auto & hparams = model.hparams;
    const auto & layer   = model.layers[il];
    auto & kv_self       = lctx.kv_self;

    const int64_t head_k_dim     = hparams.ssm_d_state;
    const int64_t num_k_heads    = hparams.ssm_n_group;
    const int64_t num_v_heads    = hparams.ssm_dt_rank;
    const int64_t head_v_dim     = hparams.ssm_d_inner / num_v_heads;
    const bool use_ms_runs = (lctx.inp_delta_net_runs != nullptr) &&
            head_k_dim == head_v_dim && (head_v_dim == 64 || head_v_dim == 128) &&
            lctx.cparams.cb_eval == nullptr;

    if (all_same_seq && !use_ms_runs) {
        const bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(token_seq_ids.front(), batch.pos[0]);
        return build_qwen4exp_attn_linear_core(ctx0, gf, mixed_input, lctx.inp_s_seq_qnext,
                inp_out_ids, token_seq_ids.front(), reset_state, il, cb, ple_prefix_states, read_only);
    }

    GGML_ASSERT((has_unique_seq_ids || has_disjoint_seq_runs) &&
            "Qwen4Exp mixed-sequence batches require unique sequence IDs or disjoint contiguous runs");

    const int64_t key_dim        = head_k_dim * num_k_heads;
    const int64_t value_dim      = head_v_dim * num_v_heads;
    const int64_t conv_dim       = key_dim * 2 + value_dim;
    const int64_t conv_state_dim = (hparams.ssm_d_conv - 1) * conv_dim;
    const int64_t n_tok          = mixed_input->ne[1];
    const uint32_t state_slots   = llm_build_context::llama_kv_qnext_state_slots(kv_self);

    // Phase 1a: Hoist all three dense projections (wqkv+gate, beta+alpha, ssm_out) OUTSIDE
    // the per-sequence dimension so weights are read ONCE per decode step instead of N times.
    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, layer.wqkv, layer.wqkv_gate,
            mixed_input, il, cb, gf);
    auto [beta, gate] = build_beta_gate(lctx, ctx0, nullptr, layer.ssm_beta, layer.ssm_alpha,
            layer.ssm_dt, layer.ssm_a, num_k_heads, num_v_heads, 1,
            mixed_input, il, cb, gf);

    if (has_unique_seq_ids && !use_ms_runs && lctx.inp_delta_net_seq_ids != nullptr && head_k_dim == head_v_dim &&
        (head_v_dim == 64 || head_v_dim == 128) && lctx.cparams.cb_eval == nullptr) {
        // Phase 1b: 1-launch CUDA-Graph-safe indexed conv1d+SiLU + 1-launch indexed DeltaNet.
        ggml_tensor * state_storage = kv_self.s_l[il];
        ggml_tensor * conv_s_all = ggml_view_3d(ctx0, state_storage,
                hparams.ssm_d_conv - 1, conv_dim, state_slots,
                (size_t) (hparams.ssm_d_conv - 1) * sizeof(float),
                state_storage->nb[1], 0);
        ggml_tensor * qkv_2d = ggml_view_2d(ctx0, qkv_mixed, conv_dim, n_tok, qkv_mixed->nb[1], 0);
        ggml_tensor * conv_silu = ggml_ssm_conv_indexed(ctx0, conv_s_all, qkv_2d,
                layer.ssm_conv1d, lctx.inp_delta_net_seq_ids,
                /*apply_silu=*/ true, /*read_only=*/ read_only);
        cb(conv_silu, "conv_output_silu", il);
        ggml_build_forward_expand(gf, conv_silu);

        ggml_tensor * ssm_src = (il < (int) kv_self.s_ssm_l.size() && kv_self.s_ssm_l[il] != nullptr)
                ? kv_self.s_ssm_l[il] : nullptr;
        ggml_tensor * ssm_all = nullptr;
        if (ssm_src != nullptr) {
            const size_t row_sz = ggml_row_size(ssm_src->type, head_v_dim);
            ssm_all = ggml_view_3d(ctx0, ssm_src,
                    head_v_dim, head_v_dim * num_v_heads, state_slots,
                    row_sz, ssm_src->nb[1], 0);
        } else {
            const size_t elem_sz = ggml_element_size(state_storage);
            ssm_all = ggml_view_3d(ctx0, state_storage,
                    head_v_dim, head_v_dim * num_v_heads, state_slots,
                    (size_t) head_v_dim * elem_sz, state_storage->nb[1],
                    (size_t) conv_state_dim * elem_sz);
        }
        ggml_tensor * output = ggml_delta_net_indexed(ctx0, conv_silu, gate, beta,
                ssm_all, lctx.inp_delta_net_seq_ids,
                (int32_t) head_k_dim, (int32_t) num_k_heads, (int32_t) head_v_dim, (int32_t) num_v_heads,
                qwen4exp_repeat_type, /*qwen4exp_l2=*/ true, /*read_only=*/ read_only);
        cb(output, "attn_output", il);
        ggml_build_forward_expand(gf, output);

        output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out,
                output, z, head_v_dim, num_v_heads, n_tok, il, cb);
        if (inp_out_ids != nullptr) {
            output = ggml_get_rows(ctx0, output, inp_out_ids);
        }
        cb(output, "qwen4exp_linear_attn_output", il);
        return output;
    }

    if (use_ms_runs) {
        // Phase 1c: 1-launch fused multi-run conv1d+SiLU + 1-launch fused multi-run DeltaNet!
        // Handles BOTH multi-slot Radix prompt fan-out AND zero-replay multi-slot speculative verification
        // in 60 total CUDA launches across 30 layers instead of 1,000+ per-run subgraphs.
        ggml_tensor * state_storage = kv_self.s_l[il];
        ggml_tensor * conv_s_all = ggml_view_3d(ctx0, state_storage,
                hparams.ssm_d_conv - 1, conv_dim, state_slots,
                (size_t) (hparams.ssm_d_conv - 1) * sizeof(float),
                state_storage->nb[1], 0);
        ggml_tensor * qkv_2d = ggml_view_2d(ctx0, qkv_mixed, conv_dim, n_tok, qkv_mixed->nb[1], 0);
        ggml_tensor * conv_log = (!read_only && kv_self.ckpt.ms_allocated && il < (int) kv_self.ckpt.ms_conv_log.size())
                ? kv_self.ckpt.ms_conv_log[il] : nullptr;
        ggml_tensor * conv_silu = ggml_ssm_conv_indexed_runs(ctx0, conv_s_all, qkv_2d,
                layer.ssm_conv1d, lctx.inp_delta_net_runs, conv_log,
                /*apply_silu=*/ true, /*read_only=*/ read_only);
        cb(conv_silu, "conv_output_silu", il);
        ggml_build_forward_expand(gf, conv_silu);

        ggml_tensor * ssm_src = (il < (int) kv_self.s_ssm_l.size() && kv_self.s_ssm_l[il] != nullptr)
                ? kv_self.s_ssm_l[il] : nullptr;
        ggml_tensor * ssm_all = nullptr;
        if (ssm_src != nullptr) {
            const size_t row_sz = ggml_row_size(ssm_src->type, head_v_dim);
            ssm_all = ggml_view_3d(ctx0, ssm_src,
                    head_v_dim, head_v_dim * num_v_heads, state_slots,
                    row_sz, ssm_src->nb[1], 0);
        } else {
            const size_t elem_sz = ggml_element_size(state_storage);
            ssm_all = ggml_view_3d(ctx0, state_storage,
                    head_v_dim, head_v_dim * num_v_heads, state_slots,
                    (size_t) head_v_dim * elem_sz, state_storage->nb[1],
                    (size_t) conv_state_dim * elem_sz);
        }
        ggml_tensor * dn_log = (!read_only && kv_self.ckpt.ms_allocated && il < (int) kv_self.ckpt.ms_dn_log.size())
                ? kv_self.ckpt.ms_dn_log[il] : nullptr;
        ggml_tensor * output = ggml_delta_net_indexed_runs(ctx0, conv_silu, gate, beta,
                ssm_all, lctx.inp_delta_net_runs, dn_log,
                (int32_t) head_k_dim, (int32_t) num_k_heads, (int32_t) head_v_dim, (int32_t) num_v_heads,
                qwen4exp_repeat_type, /*qwen4exp_l2=*/ true, /*read_only=*/ read_only);
        cb(output, "attn_output", il);
        ggml_build_forward_expand(gf, output);

        output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out,
                output, z, head_v_dim, num_v_heads, n_tok, il, cb);
        if (inp_out_ids != nullptr) {
            output = ggml_get_rows(ctx0, output, inp_out_ids);
        }
        cb(output, "qwen4exp_linear_attn_output", il);
        return output;
    }

    // Multi-sequence contiguous runs (speculative verification, batched replay) or cb_eval fallback:
    // dense projections (wqkv+gate, beta+alpha, ssm_out) & MoE weights stay hoisted across all tokens,
    // while each contiguous sequence run advances its own recurrent state via build_qkv.
    ggml_tensor * ssm_state_storage = (il < (int) kv_self.s_ssm_l.size()) ? kv_self.s_ssm_l[il] : nullptr;
    std::vector<ggml_tensor *> seq_outputs;
    seq_outputs.reserve((size_t) n_tok);
    for (int64_t i = 0; i < n_tok; ) {
        const llama_seq_id seq_id_run = token_seq_ids[(size_t) i];
        int64_t run = 1;
        while (i + run < n_tok &&
               token_seq_ids[(size_t) (i + run)] == seq_id_run &&
               (batch.pos == nullptr || batch.pos[i + run] != 0)) {
            ++run;
        }
        ggml_tensor * qkv_i = ggml_view_3d(ctx0, qkv_mixed, conv_dim, run, 1,
                qkv_mixed->nb[1], qkv_mixed->nb[2], (size_t) i * qkv_mixed->nb[1]);
        ggml_tensor * seq_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, run,
                lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);
        ggml_tensor * beta_i = ggml_view_4d(ctx0, beta, num_v_heads, 1, run, 1,
                beta->nb[1], beta->nb[2], beta->nb[3], (size_t) i * beta->nb[2]);
        ggml_tensor * gate_i = ggml_view_3d(ctx0, gate, num_v_heads, run, 1,
                gate->nb[1], gate->nb[2], (size_t) i * gate->nb[1]);
        const bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(seq_id_run, batch.pos[i]);
        ggml_tensor * out_i = build_qkv(ctx0, kv_self.s_l[il], layer.ssm_conv1d,
                qkv_i, seq_i, beta_i, gate_i,
                head_k_dim, num_k_heads, head_v_dim, num_v_heads, hparams.ssm_d_conv,
                seq_id_run, state_slots, reset_state, hparams.f_norm_rms_eps,
                qwen4exp_repeat_type, il, cb, gf,
                nullptr, nullptr, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                read_only, ssm_state_storage);
        seq_outputs.push_back(out_i);
        i += run;
    }
    while (seq_outputs.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((seq_outputs.size() + 1) / 2);
        for (size_t p = 0; p < seq_outputs.size(); p += 2) {
            if (p + 1 < seq_outputs.size()) {
                next.push_back(ggml_concat(ctx0, seq_outputs[p], seq_outputs[p + 1], 2));
            } else {
                next.push_back(seq_outputs[p]);
            }
        }
        seq_outputs = std::move(next);
    }
    ggml_tensor * output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out,
            seq_outputs.front(), z, head_v_dim, num_v_heads, n_tok, il, cb);
    if (inp_out_ids != nullptr) {
        output = ggml_get_rows(ctx0, output, inp_out_ids);
    }
    cb(output, "qwen4exp_linear_attn_output", il);
    return output;
}

ggml_tensor * delta_net::snapshot_qwen4exp_conv_state(
        ggml_context * ctx0,
        ggml_cgraph   * gf,
        int             il) const {
    const auto & hparams = lctx.model.hparams;
    auto & kv_self       = lctx.kv_self;
    if (!hparams.is_recurrent(il) || !all_same_seq || token_seq_ids.empty()) {
        return nullptr;
    }
    const int64_t head_k_dim     = hparams.ssm_d_state;
    const int64_t num_k_heads    = hparams.ssm_n_group;
    const int64_t num_v_heads    = hparams.ssm_dt_rank;
    const int64_t head_v_dim     = hparams.ssm_d_inner / num_v_heads;
    const int64_t key_dim        = head_k_dim * num_k_heads;
    const int64_t value_dim      = head_v_dim * num_v_heads;
    const int64_t conv_dim       = key_dim * 2 + value_dim;
    const int64_t conv_state_dim = (hparams.ssm_d_conv - 1) * conv_dim;
    const int64_t ssm_state_dim  = head_v_dim * head_v_dim * num_v_heads;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;
    const uint32_t state_slots   = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    const uint32_t seq_id        = token_seq_ids.front();
    const bool reset_state       = batch.pos != nullptr && kv_self.should_reset_recurrent((llama_seq_id) seq_id, batch.pos[0]);

    ggml_tensor * state_storage  = kv_self.s_l[il];
    const size_t state_row_size  = state_storage->nb[1];
    GGML_ASSERT(state_storage->ne[0] >= conv_state_dim);
    ggml_tensor * conv_flat      = ggml_view_2d(ctx0, state_storage, conv_state_dim, 1,
            state_row_size, seq_id * state_row_size);
    ggml_tensor * conv_snap      = reset_state ? ggml_scale(ctx0, conv_flat, 0.0f) : ggml_dup(ctx0, conv_flat);
    ggml_build_forward_expand(gf, conv_snap);
    return conv_snap;
}

ggml_tensor * delta_net::build_qwen4exp_attn_linear_readonly(
        ggml_context * ctx0,
        ggml_cgraph   * gf,
        ggml_tensor   * mixed_input,
        int             il,
        const llm_build_cb & cb,
        ggml_tensor   * conv_state_pre) const {
    const auto & model   = lctx.model;
    const auto & hparams = model.hparams;
    const auto & layer   = model.layers[il];
    auto & kv_self       = lctx.kv_self;

    GGML_ASSERT(hparams.is_recurrent(il));
    GGML_ASSERT(layer.wqkv && layer.wqkv_gate && layer.ssm_norm && layer.ssm_out);
    GGML_ASSERT(all_same_seq && mixed_input->ne[1] == 1);

    const int64_t head_k_dim     = hparams.ssm_d_state;
    const int64_t num_k_heads    = hparams.ssm_n_group;
    const int64_t num_v_heads    = hparams.ssm_dt_rank;
    const int64_t head_v_dim     = hparams.ssm_d_inner / num_v_heads;
    const int64_t key_dim        = head_k_dim * num_k_heads;
    const int64_t value_dim      = head_v_dim * num_v_heads;
    const int64_t conv_dim       = key_dim * 2 + value_dim;
    const int64_t conv_state_dim = (hparams.ssm_d_conv - 1) * conv_dim;
    const int64_t ssm_state_dim  = head_v_dim * head_v_dim * num_v_heads;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;
    const uint32_t state_slots   = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    const uint32_t seq_id        = token_seq_ids.front();

    // Project refined Q and output gate Z (preserving any attached Loop-0 LoRA on wqkv/wqkv_gate)
    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, layer.wqkv, layer.wqkv_gate,
            mixed_input, il, cb, gf);

    // Apply exact causal ssm_conv1d using Loop-0's pre-step conv_state snapshot (zero state writes!)
    ggml_tensor * q_raw = nullptr;
    if (conv_state_pre != nullptr && layer.ssm_conv1d != nullptr && lctx.inp_s_seq_qnext != nullptr) {
        ggml_tensor * conv_states = ggml_reshape_3d(ctx0, conv_state_pre, hparams.ssm_d_conv - 1, conv_dim, 1);
        ggml_tensor * conv_out_raw = ggml_ssm_conv(ctx0, conv_states, qkv_mixed, layer.ssm_conv1d, lctx.inp_s_seq_qnext, nullptr);
        ggml_tensor * conv_out = ggml_view_2d(ctx0, conv_out_raw, conv_dim, 1, conv_dim * ggml_element_size(conv_out_raw), 0);
        ggml_tensor * conv_silu = ggml_silu(ctx0, conv_out);
        q_raw = ggml_view_2d(ctx0, conv_silu, key_dim, 1, conv_silu->nb[1], 0);
    } else {
        q_raw = ggml_view_2d(ctx0, qkv_mixed, key_dim, 1, qkv_mixed->nb[1], 0);
        q_raw = ggml_silu(ctx0, q_raw);
    }
    ggml_tensor * q_3d = ggml_reshape_3d(ctx0, q_raw, head_k_dim, num_k_heads, 1);
    ggml_tensor * q_norm = qwen4exp_build_l2_norm(ctx0, q_3d, 1.0e-6f);
    q_norm = ggml_scale(ctx0, q_norm, 1.0f / std::sqrt(float(head_k_dim)));

    // Expand K heads -> V heads matching Qwen4Exp cyclic repeat_type = 1 (head_v % num_k_heads)
    // Layout for mul_mat: [head_k_dim, 1, num_v_heads, 1]
    ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_norm, 0, 2, 1, 3)); // [head_k_dim, 1, num_k_heads, 1]
    ggml_tensor * q_v = q_perm;
    const int64_t gqa_ratio = num_v_heads / num_k_heads;
    for (int64_t rep = 1; rep < gqa_ratio; ++rep) {
        q_v = ggml_concat(ctx0, q_v, q_perm, 2);
    }

    // Read Loop-0's ALREADY-COMMITTED S_t in kv_self.s_ssm_l[il] (BF16) or kv_self.s_l[il] (F32)
    ggml_tensor * ssm_flat = nullptr;
    if (il < (int) kv_self.s_ssm_l.size() && kv_self.s_ssm_l[il] != nullptr) {
        ggml_tensor * ssm_storage = kv_self.s_ssm_l[il];
        ssm_flat = ggml_view_2d(ctx0, ssm_storage, ssm_state_dim, 1,
                ssm_storage->nb[1], seq_id * ssm_storage->nb[1]);
    } else {
        ggml_tensor * state_storage = kv_self.s_l[il];
        const size_t state_row_size = state_storage->nb[1];
        ggml_tensor * state_all = ggml_view_2d(ctx0, state_storage, state_dim, state_slots, state_row_size, 0);
        ggml_tensor * state_row = ggml_view_2d(ctx0, state_all, state_dim, 1, state_row_size, seq_id * state_row_size);
        ssm_flat = ggml_view_2d(ctx0, state_row, ssm_state_dim, 1, state_row->nb[1],
                conv_state_dim * ggml_element_size(state_row));
    }
    ggml_tensor * state_4d = ggml_reshape_4d(ctx0, ssm_flat, head_k_dim, head_v_dim, num_v_heads, 1);

    // Pure associative memory read: y = S_t @ (q_r * scale) -> [head_v_dim, 1, num_v_heads, 1]
    // Zero conv writes, zero SSM writes, zero extra VRAM!
    ggml_tensor * y = ggml_mul_mat(ctx0, state_4d, q_v);
    // Reshape to match build_gated_output expectation: [head_v_dim, num_v_heads, 1]
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 0, 2, 1, 3));
    y = ggml_reshape_3d(ctx0, y, head_v_dim, num_v_heads, 1);

    ggml_tensor * output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out,
            y, z, head_v_dim, num_v_heads, 1, il, cb);
    cb(output, "qwen4exp_linear_attn_readonly_output", il);
    return output;
}

ggml_tensor * delta_net::build_layer_kda_core(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * input, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
        uint32_t state_seq_id, bool reset_state, int il, const llm_build_cb & cb) const {
    const auto & hparams = lctx.model.hparams;
    const auto & layer   = lctx.model.layers[il];
    auto & kv_self       = lctx.kv_self;

    const int64_t head_dim = hparams.n_embd_head_kda;
    const int64_t n_heads  = hparams.n_head(il);
    const int64_t n_tok    = input->ne[1];
    const int64_t inner    = head_dim * n_heads;

    auto cur = llm_build_context::llm_build_norm(ctx0, input, hparams,
            layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);

    auto q = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.wq, cur);
    auto k = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.wk, cur);
    auto v = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.wv, cur);
    auto qkv = ggml_concat(ctx0, ggml_concat(ctx0, q, k, 0), v, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, 3 * inner, n_tok, 1);

    auto wq_conv = ggml_reshape_2d(ctx0, layer.ssm_q_conv, hparams.ssm_d_conv, inner);
    auto wk_conv = ggml_reshape_2d(ctx0, layer.ssm_k_conv, hparams.ssm_d_conv, inner);
    auto wv_conv = ggml_reshape_2d(ctx0, layer.ssm_v_conv, hparams.ssm_d_conv, inner);
    auto conv_w = ggml_concat(ctx0, ggml_concat(ctx0, wq_conv, wk_conv, 1), wv_conv, 1);

    auto f = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_f_a, cur);
    f = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_f_b, f);
    f = ggml_softplus(ctx0, ggml_add(ctx0, f, layer.ssm_dt_b));
    f = ggml_reshape_3d(ctx0, f, head_dim, n_heads, n_tok);
    auto a = ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_heads, 1);
    auto gate = ggml_mul(ctx0, f, a);
    gate = ggml_permute(ctx0, gate, 0, 2, 1, 3); // [head_dim, token, head, seq]
    gate = ggml_cont_4d(ctx0, gate, head_dim, n_tok, n_heads, 1);

    auto beta = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_beta, cur);
    beta = ggml_reshape_4d(ctx0, beta, n_heads, 1, n_tok, 1);

    const uint32_t state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    auto output = build_qkv(ctx0, kv_self.s_l[il], conv_w, qkv, inp_s_seq_qnext, beta, gate,
            head_dim, n_heads, head_dim, n_heads, hparams.ssm_d_conv,
            state_seq_id, state_slots, reset_state, hparams.f_norm_rms_eps,
            1, il, cb, gf);

    auto g2 = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_g_a, cur);
    g2 = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_g_b, g2);
    g2 = ggml_reshape_2d(ctx0, g2, head_dim, n_heads * n_tok);

    auto out2 = ggml_reshape_2d(ctx0, output, head_dim, n_heads * n_tok);
    out2 = llm_build_context::llm_build_norm(ctx0, out2, hparams,
            layer.ssm_o_norm, nullptr, LLM_NORM_RMS, cb, il);
    out2 = ggml_mul(ctx0, out2, ggml_sigmoid(ctx0, g2));
    out2 = ggml_reshape_2d(ctx0, out2, inner, n_tok);
    auto projected = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.wo, out2);

    if (inp_out_ids) {
        projected = ggml_get_rows(ctx0, projected, inp_out_ids);
        input = ggml_get_rows(ctx0, input, inp_out_ids);
    }
    auto result = ggml_add(ctx0, projected, input);
    cb(result, "kda_output", il);
    return result;
}

ggml_tensor * delta_net::build_layer_kda(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);
    GGML_ASSERT(lctx.model.hparams.n_embd_head_kda > 0);

    if (all_same_seq) {
        const bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(token_seq_ids.front(), batch.pos[0]);
        return build_layer_kda_core(ctx0, gf, cur, lctx.inp_s_seq_qnext, inp_out_ids,
                token_seq_ids.front(), reset_state, il, cb);
    }

    GGML_ASSERT(has_unique_seq_ids && "KDA mixed-sequence batches require unique sequence IDs per token");
    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < batch.n_tokens; ++i) {
        auto cur_i = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) i * cur->nb[1]);
        auto seq_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, 1,
                lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);
        const bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(token_seq_ids[i], batch.pos[i]);
        auto out_i = build_layer_kda_core(ctx0, gf, cur_i, seq_i, inp_out_ids,
                token_seq_ids[i], reset_state, il, cb);
        out = out == nullptr ? out_i : ggml_concat(ctx0, out, out_i, 1);
    }
    return out;
}

ggml_tensor * delta_net::build_nemochonk_gdp_core(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
        uint32_t state_seq_id, bool reset_state, int il, const llm_build_cb & cb) const {
    const auto & hparams = lctx.model.hparams;
    const auto & l       = lctx.model.layers[il];
    auto & kv_self       = lctx.kv_self;

    const int64_t h        = hparams.ssm_n_group;
    const int64_t d        = hparams.ssm_d_state;
    const int64_t v        = hparams.ssm_d_inner / h;
    const int64_t r        = hparams.ssm_householder_count;
    const int64_t k_conv   = hparams.ssm_d_conv;
    const int64_t n_tok    = cur->ne[1];
    const int64_t channels = h * (d + r * (d + v));
    const int64_t conv_state_dim = (k_conv - 1) * channels;
    const int64_t ssm_state_dim  = d * v * h;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;

    GGML_ASSERT(r >= 2 && d >= v);
    const uint32_t state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    ggml_tensor * state_storage = kv_self.s_l[il];
    GGML_ASSERT(state_storage != nullptr && state_storage->type == GGML_TYPE_F32);
    GGML_ASSERT(state_storage->ne[0] >= state_dim);
    GGML_ASSERT((uint32_t) state_storage->ne[1] == state_slots);
    const size_t state_row_size = state_storage->nb[1];

    ggml_tensor * state_all = ggml_view_2d(ctx0, state_storage, state_dim, state_slots, state_row_size, 0);
    ggml_tensor * state_dst = ggml_view_2d(ctx0, state_all, state_dim, 1, state_row_size,
            (size_t) state_seq_id * state_row_size);
    ggml_tensor * state_f32 = state_dst;
    if (reset_state) {
        state_f32 = ggml_scale(ctx0, state_f32, 0.0f);
        cb(state_f32, "state_reset", il);
    }

    ggml_tensor * conv_state_flat = ggml_view_2d(ctx0, state_f32, conv_state_dim, 1, state_f32->nb[1], 0);
    ggml_tensor * ssm_state_flat  = ggml_view_2d(ctx0, state_f32, ssm_state_dim, 1, state_f32->nb[1],
            conv_state_dim * ggml_element_size(state_f32));
    ggml_tensor * conv_states = ggml_reshape_3d(ctx0, conv_state_flat, k_conv - 1, channels, 1);
    ggml_tensor * state       = ggml_reshape_3d(ctx0, ssm_state_flat, d, v, h);
    cb(conv_states, "gdp_conv_states", il);
    cb(state,       "gdp_state_in",    il);
    ggml_build_forward_expand(gf, state);

    // Project Q, K (r steps), V (r steps) and run depthwise conv1d + SiLU
    ggml_tensor * q_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wq, cur);
    ggml_tensor * k_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wk, cur);
    ggml_tensor * v_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wv, cur);
    ggml_tensor * qkv    = ggml_concat(ctx0, ggml_concat(ctx0, q_proj, k_proj, 0), v_proj, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, n_tok, 1);

    ggml_tensor * per_step_conv = (save_per_step_states && il < (int) kv_self.ckpt.per_step_conv.size() &&
            !kv_self.ckpt.per_step_conv[il].empty())
        ? kv_self.ckpt.per_step_conv[il].front() : nullptr;
    ggml_tensor * per_step_ssm  = (save_per_step_states && il < (int) kv_self.ckpt.per_step_ssm.size() &&
            !kv_self.ckpt.per_step_ssm[il].empty())
        ? kv_self.ckpt.per_step_ssm[il].front() : nullptr;

    ggml_tensor * conv_output_raw = ggml_ssm_conv(ctx0, conv_states, qkv, l.ssm_conv1d, inp_s_seq_qnext, per_step_conv);
    cb(conv_output_raw, "gdp_conv_raw", il);
    ggml_tensor * conv_output = ggml_view_2d(ctx0, conv_output_raw, channels, n_tok,
            channels * ggml_element_size(conv_output_raw), 0);
    ggml_tensor * mixed = ggml_silu(ctx0, conv_output);
    cb(mixed, "gdp_mixed", il);
    ggml_build_forward_expand(gf, mixed);

    // Update persistent conv state immediately after SiLU
    ggml_tensor * new_conv_states = ggml_view_2d(ctx0, conv_output_raw, k_conv - 1, channels,
            k_conv * ggml_element_size(conv_output_raw),
            (1 + channels * n_tok) * ggml_element_size(conv_output_raw));
    ggml_tensor * conv_state_dst = ggml_view_2d(ctx0, state_dst, k_conv - 1, channels,
            (k_conv - 1) * ggml_element_size(state_dst), 0);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_conv_states, conv_state_dst));

    // Decay g [h, n_tok] and raw beta [h * r, n_tok]
    ggml_tensor * alpha = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.ssm_alpha, cur);
    ggml_tensor * g     = ggml_softplus(ctx0, ggml_add(ctx0, alpha, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    ggml_tensor * beta_raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.ssm_beta, cur);

    // Native rectangular [d=128, v=64] r=3 fused GDP kernel (eliminates 50% zero-padding,
    // 2 dummy q=0 steps, and 13 separate slice/norm/pad/concat/permute kernels per layer!).
    ggml_tensor * gdp_res = ggml_delta_net_gdp(
            ctx0, mixed, g, beta_raw, state, per_step_ssm,
            (int32_t) h, (int32_t) d, (int32_t) v, (int32_t) r);
    cb(gdp_res, "gdp_fused", il);

    const int64_t output_elems = v * h * n_tok;
    ggml_tensor * new_ssm_flat = ggml_view_2d(ctx0, gdp_res, ssm_state_dim, 1,
            ssm_state_dim * ggml_element_size(gdp_res),
            output_elems * ggml_element_size(gdp_res));
    ggml_tensor * ssm_dst = ggml_view_2d(ctx0, state_dst, ssm_state_dim, 1, state_row_size,
            conv_state_dim * ggml_element_size(state_dst));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_ssm_flat, ssm_dst));

    ggml_tensor * out = ggml_view_2d(ctx0, gdp_res, v * h, n_tok,
            v * h * ggml_element_size(gdp_res), 0);

    // Mamba2-style output gate FIRST, then per-head RMS norm, then ssm_norm scale, then wo
    ggml_tensor * gate_out = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.attn_gate, cur);
    out = ggml_fused_mul_unary(ctx0, gate_out, out, GGML_UNARY_OP_SILU);
    if (l.ssm_norm->ne[0] == v * h && (v % 32) == 0) {
        out = ggml_fused_grouped_rms_norm(ctx0, out, l.ssm_norm, hparams.f_norm_rms_eps, h);
    } else {
        out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tok), hparams.f_norm_rms_eps);
        out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v * h, n_tok), l.ssm_norm);
    }
    out = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wo, out);
    if (inp_out_ids != nullptr) {
        out = ggml_get_rows(ctx0, out, inp_out_ids);
    }
    cb(out, "gdp_out", il);
    return out;
}

static ggml_tensor * concat_tokens_dim1(ggml_context * ctx0, std::vector<ggml_tensor *> & parts) {
    GGML_ASSERT(!parts.empty());
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((parts.size() + 1) / 2);
        for (size_t i = 0; i < parts.size(); i += 2) {
            if (i + 1 < parts.size()) {
                next.push_back(ggml_concat(ctx0, parts[i], parts[i + 1], 1));
            } else {
                next.push_back(parts[i]);
            }
        }
        parts = std::move(next);
    }
    return parts[0];
}

ggml_tensor * delta_net::build_nemochonk_gdp(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);
    GGML_ASSERT(lctx.model.hparams.is_recurrent(il));

    if (all_same_seq) {
        const bool reset_state = batch.pos != nullptr && lctx.kv_self.should_reset_recurrent(token_seq_ids.front(), batch.pos[0]);
        return build_nemochonk_gdp_core(ctx0, gf, cur, lctx.inp_s_seq_qnext, inp_out_ids,
                token_seq_ids.front(), reset_state, il, cb);
    }

    GGML_ASSERT(has_unique_seq_ids && "NemoChonk GDP mixed-sequence batches require unique sequence IDs per token");

    const auto & hparams = lctx.model.hparams;
    const auto & l       = lctx.model.layers[il];
    auto & kv_self       = lctx.kv_self;

    const int64_t h        = hparams.ssm_n_group;
    const int64_t d        = hparams.ssm_d_state;
    const int64_t v        = hparams.ssm_d_inner / h;
    const int64_t r        = hparams.ssm_householder_count;
    const int64_t k_conv   = hparams.ssm_d_conv;
    const int64_t n_tok    = cur->ne[1];
    const int64_t channels = h * (d + r * (d + v));
    const int64_t conv_state_dim = (k_conv - 1) * channels;
    const int64_t ssm_state_dim  = d * v * h;
    const int64_t state_dim      = conv_state_dim + ssm_state_dim;

    GGML_ASSERT(r >= 2 && d >= v);
    GGML_ASSERT(n_tok == batch.n_tokens);
    const uint32_t state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    ggml_tensor * state_storage = kv_self.s_l[il];
    GGML_ASSERT(state_storage != nullptr && state_storage->type == GGML_TYPE_F32);
    GGML_ASSERT(state_storage->ne[0] >= state_dim);
    GGML_ASSERT((uint32_t) state_storage->ne[1] == state_slots);
    const size_t state_row_size = state_storage->nb[1];
    ggml_tensor * state_all = ggml_view_2d(ctx0, state_storage, state_dim, state_slots, state_row_size, 0);

    // Batched token-independent input projections (+ LoRA) across all n_tok sequences at once
    ggml_tensor * q_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wq, cur);
    ggml_tensor * k_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wk, cur);
    ggml_tensor * v_proj = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wv, cur);
    ggml_tensor * qkv    = ggml_concat(ctx0, ggml_concat(ctx0, q_proj, k_proj, 0), v_proj, 0); // [channels, n_tok]

    ggml_tensor * alpha = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.ssm_alpha, cur);
    ggml_tensor * g     = ggml_softplus(ctx0, ggml_add(ctx0, alpha, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    ggml_tensor * beta_raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.ssm_beta, cur);

    ggml_build_forward_expand(gf, qkv);
    ggml_build_forward_expand(gf, g);
    ggml_build_forward_expand(gf, beta_raw);

    // Per-sequence recurrent depthwise conv1d + Householder GDP state update
    std::vector<ggml_tensor *> outputs;
    outputs.reserve((size_t) n_tok);
    for (int64_t i = 0; i < n_tok; ++i) {
        const uint32_t state_seq_id = (uint32_t) token_seq_ids[i];
        const bool reset_state = batch.pos != nullptr && kv_self.should_reset_recurrent((llama_seq_id) state_seq_id, batch.pos[i]);

        ggml_tensor * state_dst = ggml_view_2d(ctx0, state_all, state_dim, 1, state_row_size,
                (size_t) state_seq_id * state_row_size);
        ggml_tensor * state_f32 = state_dst;
        if (reset_state) {
            state_f32 = ggml_scale(ctx0, state_f32, 0.0f);
            cb(state_f32, "state_reset", il);
        }

        ggml_tensor * conv_state_flat = ggml_view_2d(ctx0, state_f32, conv_state_dim, 1, state_f32->nb[1], 0);
        ggml_tensor * ssm_state_flat  = ggml_view_2d(ctx0, state_f32, ssm_state_dim, 1, state_f32->nb[1],
                conv_state_dim * ggml_element_size(state_f32));
        ggml_tensor * conv_states = ggml_reshape_3d(ctx0, conv_state_flat, k_conv - 1, channels, 1);
        ggml_tensor * state       = ggml_reshape_3d(ctx0, ssm_state_flat, d, v, h);
        cb(conv_states, "gdp_conv_states", il);
        cb(state,       "gdp_state_in",    il);
        ggml_build_forward_expand(gf, state);

        ggml_tensor * qkv_i = ggml_view_3d(ctx0, qkv, channels, 1, 1,
                qkv->nb[1], qkv->nb[1], (size_t) i * qkv->nb[1]);
        ggml_tensor * seq_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, 1,
                lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);

        ggml_tensor * conv_output_raw = ggml_ssm_conv(ctx0, conv_states, qkv_i, l.ssm_conv1d, seq_i, nullptr);
        cb(conv_output_raw, "gdp_conv_raw", il);
        ggml_tensor * conv_output = ggml_view_2d(ctx0, conv_output_raw, channels, 1,
                channels * ggml_element_size(conv_output_raw), 0);
        ggml_tensor * mixed = ggml_silu(ctx0, conv_output);
        cb(mixed, "gdp_mixed", il);
        ggml_build_forward_expand(gf, mixed);

        ggml_tensor * new_conv_states = ggml_view_2d(ctx0, conv_output_raw, k_conv - 1, channels,
                k_conv * ggml_element_size(conv_output_raw),
                (1 + channels) * ggml_element_size(conv_output_raw));
        ggml_tensor * conv_state_dst = ggml_view_2d(ctx0, state_dst, k_conv - 1, channels,
                (k_conv - 1) * ggml_element_size(state_dst), 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_conv_states, conv_state_dst));

        ggml_tensor * g_i    = ggml_view_2d(ctx0, g, g->ne[0], 1, g->nb[1], (size_t) i * g->nb[1]);
        ggml_tensor * beta_i = ggml_view_2d(ctx0, beta_raw, beta_raw->ne[0], 1, beta_raw->nb[1],
                (size_t) i * beta_raw->nb[1]);

        ggml_tensor * gdp_res = ggml_delta_net_gdp(
                ctx0, mixed, g_i, beta_i, state, nullptr,
                (int32_t) h, (int32_t) d, (int32_t) v, (int32_t) r);
        cb(gdp_res, "gdp_fused", il);

        const int64_t output_elems = v * h;
        ggml_tensor * new_ssm_flat = ggml_view_2d(ctx0, gdp_res, ssm_state_dim, 1,
                ssm_state_dim * ggml_element_size(gdp_res),
                output_elems * ggml_element_size(gdp_res));
        ggml_tensor * ssm_dst = ggml_view_2d(ctx0, state_dst, ssm_state_dim, 1, state_row_size,
                conv_state_dim * ggml_element_size(state_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_ssm_flat, ssm_dst));

        ggml_tensor * out_i = ggml_view_2d(ctx0, gdp_res, v * h, 1,
                v * h * ggml_element_size(gdp_res), 0);
        outputs.push_back(out_i);
    }

    ggml_tensor * out = concat_tokens_dim1(ctx0, outputs); // [v * h, n_tok]

    // Batched Mamba2-style output gate, per-head RMS norm, and o_proj (+ LoRA)
    ggml_tensor * gate_out = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.attn_gate, cur);
    out = ggml_fused_mul_unary(ctx0, gate_out, out, GGML_UNARY_OP_SILU);
    if (l.ssm_norm->ne[0] == v * h && (v % 32) == 0) {
        out = ggml_fused_grouped_rms_norm(ctx0, out, l.ssm_norm, hparams.f_norm_rms_eps, h);
    } else {
        out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tok), hparams.f_norm_rms_eps);
        out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v * h, n_tok), l.ssm_norm);
    }
    out = llm_build_context::llm_build_lora_mm(lctx, ctx0, l.wo, out);
    if (inp_out_ids != nullptr) {
        out = ggml_get_rows(ctx0, out, inp_out_ids);
    }
    cb(out, "gdp_out", il);
    return out;
}
