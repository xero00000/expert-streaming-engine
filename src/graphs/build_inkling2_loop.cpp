#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>


// Inkling-2: no RoPE. Attention carries a learned relative-position bias, K/V pass through
// causal short convolutions whose history lives in the per-slot recurrent state, and every
// attn_res.block_size layers start a new residual stream that later layers mix back in.
// The inkling2_loop core layers [loop.start, loop.end) run loop.count times; each pass after
// the first reads the previous pass's block outputs through learned controller gates, yet
// shares the physical weights and keeps its own KV and convolution state.

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llm_build_context::build_inkling_clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llm_build_context::build_inkling_mix(const std::vector<ggml_tensor *> & blocks,
        ggml_tensor * cur, ggml_tensor * query) {
    ggml_tensor * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    for (ggml_tensor * block : blocks) {
        states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    ggml_tensor * queries = ggml_repeat(ctx0, query,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head.
// The last n_conv - 1 inputs of the sequence live in the layer's state row at channel offset `offset`.
ggml_tensor * llm_build_context::build_inkling_convolve(ggml_tensor * cur, ggml_tensor * weight,
        ggml_tensor * dynamic, int64_t offset, int il) {
    const int64_t n_conv     = hparams.n_shortconv_l_cache;
    const int64_t n_channels = cur->ne[0];
    const int64_t n_seqs     = 1;

    GGML_ASSERT(kv_self.s_l[il] != nullptr);
    GGML_ASSERT(ggml_is_contiguous(cur));

    // one state row per sequence slot; this graph runs a single sequence per ubatch
    ggml_tensor * state_all  = kv_self.s_l[il];
    const int64_t slot       = 0;
    const size_t  es         = ggml_element_size(state_all);
    const int64_t state_dim  = int64_t(hparams.n_sconv_channels) * (n_conv - 1);
    GGML_ASSERT((int64_t) state_all->ne[0] == state_dim);

    ggml_tensor * state = ggml_view_2d(ctx0, state_all, state_dim, 1, state_all->nb[1], slot*state_all->nb[1]);

    ggml_tensor * history = ggml_reshape_3d(ctx0, state, n_conv - 1, hparams.n_sconv_channels, n_seqs);
    if (batch.pos != nullptr && batch.pos[0] == 0) {
        // a new sequence starts with an empty convolution window
        history = ggml_scale(ctx0, history, 0.0f);
        cb(history, "conv_state_reset", il);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs,
            history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);
    cb(x, "conv_x", il);

    // keep the last n_conv - 1 inputs of each channel in the state row
    {
        ggml_tensor * last = ggml_view_3d(ctx0, x, n_conv - 1, n_channels, n_seqs,
                x->nb[1], x->nb[2], ggml_row_size(x->type, n_tokens));
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, n_seqs,
                state->nb[1], offset*(n_conv - 1)*es);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
    }

    ggml_tensor * conv_raw = ggml_ssm_conv_m2(ctx0, x, weight);
    ggml_tensor * out = ggml_reshape_2d(ctx0, conv_raw, n_channels, n_tokens);
    cb(out, "conv_out", il);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens,
                    dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_tokens, n_channels, n_seqs,
                    x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message,
// both gated on cur and message
ggml_tensor * llm_build_context::build_inkling_control(ggml_tensor * cur, ggml_tensor * message,
        const llama_layer & layer, int ctrl, int il) {
    ggml_tensor * gate = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f),
            ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = llm_build_lora_mm(lctx, ctx0, layer.loop_ctrl_down[ctrl], gate);
    cb(gate, "loop_ctrl_gate", il);

    ggml_tensor * gain   = ggml_tanh(ctx0, llm_build_lora_mm(lctx, ctx0, layer.loop_ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, llm_build_lora_mm(lctx, ctx0, layer.loop_ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llm_build_context::build_inkling2_layer(int il, int ip, ggml_tensor * cur,
        std::vector<ggml_tensor *> & blocks, ggml_tensor * messages) {
    GGML_ASSERT(!messages || (messages->ne[1] == 4 && messages->ne[0] == n_embd));

    const auto & layer = model.layers[il];
    const auto & loop  = model.layers[ip];

    const bool    is_swa       = hparams.swa_layers[il] != 0;
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]));
    };

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = build_inkling_mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2],
                    (is_swa ? 0 : j)*mixed->nb[1]));
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_inkling_control(inputs[j], message(j), loop, j, il);
            cb(inputs[j], "loop_ctrl_in", il);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = llm_build_norm(ctx0, inputs[j], hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        }
    } else if (is_swa) {
        inputs[0] = llm_build_norm(ctx0, inputs[0], hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = llm_build_norm(ctx0, inputs[0], hparams, layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, cb, il);
        inputs[1] = llm_build_norm(ctx0, inputs[1], hparams, layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, cb, il);
        inputs[2] = llm_build_norm(ctx0, inputs[2], hparams, layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, cb, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur = llm_build_lora_mm(lctx, ctx0, layer.wq, inputs[0]);
        ggml_tensor * Kcur = build_inkling_convolve(llm_build_lora_mm(lctx, ctx0, layer.wk, inputs[1]),
                layer.attn_k_conv,
                is_swa ? nullptr : llm_build_lora_mm(lctx, ctx0, layer.attn_k_conv_proj, inputs[1]),
                0, il);
        ggml_tensor * Vcur = build_inkling_convolve(llm_build_lora_mm(lctx, ctx0, layer.wv, inputs[2]),
                layer.attn_v_conv,
                is_swa ? nullptr : llm_build_lora_mm(lctx, ctx0, layer.attn_v_conv_proj, inputs[2]),
                n_embd_k_gqa, il);
        ggml_tensor * Rcur = llm_build_lora_mm(lctx, ctx0, layer.attn_rel, inputs[0]);

        Qcur = build_inkling_clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = build_inkling_clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = build_inkling_clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * rel_pos = is_swa ? lctx.inp_rel_pos_swa : lctx.inp_rel_pos;
        GGML_ASSERT(rel_pos != nullptr);

        const int64_t n_kv = rel_pos->ne[0];

        ggml_tensor * sinks = llm_build_lora_mm(lctx, ctx0, layer.attn_sink_proj, inputs[0]);

        // project r on the bias table first, then gather by distance: only the gathered bias
        // is n_kv x n_tokens x n_head
        ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

        table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));

        // shift each query's keys down by its sink logit; with the sink competing in the softmax
        // denominator this normalises as exp(s)/(exp(t) + sum(exp(s))). The CPU backend of this fork
        // has no softmax sink kernel, so the shift is the part carried here.
        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))).
        // This fork's CPU backend has no softmax sink kernel, so only the shift is carried here.
        ggml_tensor * kq_b = ggml_get_rows(ctx0, table, rel_pos);
        kq_b = ggml_sub(ctx0, kq_b, ggml_reshape_3d(ctx0, sinks, n_head, 1, n_tokens));
        kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));
        cb(kq_b, "kq_b", il);

        // store the convolved K/V, then attend over the cache with the relative bias
        llm_build_kv_store(lctx, ctx0, hparams, cparams, kv_self, gf, Kcur, Vcur, n_tokens, kv_head, cb, il);

        ggml_tensor * k_cache = kv_self.k_l[il];
        ggml_tensor * v_cache = kv_self.v_l[il];
        GGML_ASSERT(k_cache != nullptr && v_cache != nullptr);

        const int64_t n_embd_head_v = hparams.n_embd_head_v(il);

        const int64_t cache_head_k = k_cache->ne[0];
        GGML_ASSERT(cache_head_k >= n_embd_head);

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        {
            k = ggml_view_3d(ctx0, k_cache, cache_head_k, n_kv, n_head_kv,
                    ggml_row_size(k_cache->type, cache_head_k)*n_head_kv,
                    ggml_row_size(k_cache->type, cache_head_k), 0);

            const int64_t cache_v_gqa  = v_cache->ne[0]/kv_self.size;
            const int64_t cache_head_v = cache_v_gqa/n_head_kv;
            GGML_ASSERT(cache_v_gqa % n_head_kv == 0 && cache_head_v >= n_embd_head_v);
            v = ggml_view_3d(ctx0, v_cache, n_embd_head_v, n_kv, n_head_kv,
                    ggml_row_size(v_cache->type, cache_v_gqa),
                    ggml_row_size(v_cache->type, cache_head_v), 0);
            // Quantized cache blocks are laid out along the head dimension.  A transpose
            // would move that block dimension, which cannot be copied as Q4_0 to Q4_0.
            // Dequantize while the cache rows are still in their original layout.  A
            // single-token decode uses F32 V directly and avoids the pedantic GEMM; for
            // batched prefill F16 V plus an explicit F32 request is faster and preserves
            // the precision of the probabilities.
            if (v->type == GGML_TYPE_Q4_0) {
                v = ggml_cast(ctx0, v, n_tokens == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16);
            }
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v)); // [n_kv, n_embd_head_v, n_head_kv]
        }
        cb(k, "k_attn", il);
        cb(v, "v_attn", il);

        // q as [n_embd_head, n_tokens, n_head]: the query heads cycle over the kv heads, so any
        // number of tokens works
        ggml_tensor * q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        if (n_embd_head < cache_head_k) {
            q = ggml_pad(ctx0, q, cache_head_k - n_embd_head, 0, 0, 0);
        }

        const float kq_scale = 1.0f/sqrtf(n_embd_head);

        // Upstream adds the relative bias (and the sink shift) in the *scaled* score domain, after
        // kq_scale. Folding 1/kq_scale into the bias makes the softmax's scaled sum reproduce
        // kq_scale*dot + bias exactly; adding the raw bias before the scale would dilute it ~11x.
        kq_b = ggml_scale(ctx0, kq_b, 1.0f/kq_scale);

        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q); // [n_kv, n_tokens, n_head]
        // Avoid the quantized activation path's different batched and decode
        // arithmetic for Q4 cache rows; compute the dequantized dot in F32.
        if (k->type == GGML_TYPE_Q4_0) {
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        }
        kq = ggml_add(ctx0, kq, kq_b);

        ggml_tensor * kq_mask = is_swa ? lctx.inp_KQ_mask_swa : lctx.inp_KQ_mask;

        // the sink logit t competes with the keys: p = exp(x)/(exp(t) + sum(exp(x)))
        ggml_tensor * kqv = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);
        // upstream passes zero sink logits (it shifts the bias by -sink instead), and a zero sink is
        // not a no-op: it is a null key with score 0 competing in the denominator.
        ggml_tensor * sink_zero = ggml_scale(ctx0, sinks, 0.0f);
        ggml_soft_max_add_sinks(kqv, sink_zero);
        cb(kqv, "kqv", il);

        // Q4 prefill uses two F16 tensor-core products against a compensating
        // residual of the probabilities.  Each product accumulates in F32; the
        // pair recovers essentially the full F32 probability precision without
        // the pedantic F32 GEMM.  Decode and F32 caches keep the existing paths.
        static const bool pedantic_v = std::getenv("ESE_INKLING_ATTN_PEDANTIC_V") != nullptr;
        const bool split_v = k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_F16 &&
                n_tokens > 1 && !pedantic_v;
        ggml_tensor * v_out = nullptr; // [n_embd_head_v, n_tokens, n_head]
        if (split_v) {
            ggml_tensor * p_hi = ggml_cast(ctx0, kqv, GGML_TYPE_F16);
            ggml_tensor * p_lo = ggml_cast(ctx0,
                    ggml_sub(ctx0, kqv, ggml_cast(ctx0, p_hi, GGML_TYPE_F32)), GGML_TYPE_F16);
            ggml_tensor * out_hi = ggml_mul_mat(ctx0, v, p_hi);
            ggml_tensor * out_lo = ggml_mul_mat(ctx0, v, p_lo);
            ggml_mul_mat_set_prec(out_hi, GGML_PREC_F32_ACC);
            ggml_mul_mat_set_prec(out_lo, GGML_PREC_F32_ACC);
            v_out = ggml_add(ctx0, out_hi, out_lo);
        } else {
            v_out = ggml_mul_mat(ctx0, v, kqv);
            // With F16 V a default batched GEMM rounds the probabilities and
            // accumulates in F16.  F32 V (F32 cache, or Q4 decode) already uses
            // the full-F32 path without the slower pedantic GEMM.
            if (v->type != GGML_TYPE_F32) {
                ggml_mul_mat_set_prec(v_out, GGML_PREC_F32);
            }
        }
        ggml_tensor * v_perm = ggml_cont(ctx0, ggml_permute(ctx0, v_out, 0, 2, 1, 3));
        cur = ggml_reshape_2d(ctx0, v_perm, n_embd_head_v*n_head, n_tokens);

        // the attention output is gated by the layer's qkv gate projection
        {
            ggml_tensor * gate_logits = llm_build_lora_mm(lctx, ctx0, layer.wqkv_gate, inputs[0]);
            cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate_logits));
        }

        cur = llm_build_lora_mm(lctx, ctx0, layer.wo, cur);

        cur = build_inkling_convolve(cur, layer.attn_post_conv,
                nullptr, 2*n_embd_k_gqa, il);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, build_inkling_mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = build_inkling_control(cur, message(3), loop, 3, il);
    }
    cur = llm_build_norm(ctx0, cur, hparams, layer.ffn_norm, nullptr, LLM_NORM_RMS, cb, il);

    // MoE: sigmoid routing over the biased probs, normalised weights, then the merged
    // gate/up experts with the SITU activation. The fused up_gate op has no SITU kernel,
    // so the two halves are split here.
    {
        const int64_t n_expert      = hparams.n_expert;
        const int64_t n_expert_used = hparams.n_expert_used_layer(il);

        ggml_tensor * logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);

        ggml_tensor * probs = ggml_sigmoid(ctx0, logits);
        cb(probs, "ffn_moe_probs", il);

        // the selection bias only moves the top-k cutoff, the weights stay unbiased
        ggml_tensor * selection = layer.ffn_exp_probs_b ? ggml_add(ctx0, probs, layer.ffn_exp_probs_b) : probs;

        ggml_tensor * ids = ggml_top_k(ctx0, selection, n_expert_used); // [n_expert_used, n_tokens]
        cb(ids, "ffn_moe_topk", il);

        ggml_tensor * weights = ggml_get_rows(ctx0,
                ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), ids); // [1, n_expert_used, n_tokens]
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
        weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0, 1e-20);
        cb(weights_sum, "ffn_moe_weights_sum", il);
        weights = ggml_div(ctx0, weights, weights_sum);
        cb(weights, "ffn_moe_weights", il);
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        if (std::abs(hparams.expert_weights_scale - 1.0f) > 1e-5f) {
            weights = ggml_scale(ctx0, weights, hparams.expert_weights_scale);
            cb(weights, "ffn_moe_weights_scaled", il);
        }

        ggml_tensor * cur3 = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
        ggml_tensor * gate_up = ggml_mul_mat_id(ctx0, layer.ffn_up_gate_exps, cur3, ids); // [2*n_ff, n_expert_used, n_tokens]
        cb(gate_up, "ffn_moe_gate_up", il);

        const int64_t n_ff = gate_up->ne[0]/2;
        // the row stride of a half is the full gate_up row, so make both halves contiguous
        ggml_tensor * gate = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], 0));
        ggml_tensor * up = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], n_ff*gate_up->nb[0]));
        cb(gate, "ffn_moe_gate", il);
        cb(up, "ffn_moe_up", il);

        // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
        const float beta = hparams.situ_beta;
        const float lb   = hparams.situ_linear_beta;
        ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, gate, 1.0f/beta)), beta);
        act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, gate));
        if (lb > 0.0f) {
            up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
        }
        ggml_tensor * par = ggml_mul(ctx0, act, up);
        cb(par, "ffn_moe_gate_par", il);

        ggml_tensor * experts = ggml_mul_mat_id(ctx0, layer.ffn_down_exps, par, ids); // [n_embd, n_expert_used, n_tokens]
        cb(experts, "ffn_moe_down", il);

        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);

        // sum the experts explicitly: GGML_OP_MULTI_ADD has no CPU kernel
        {
            ggml_tensor * acc = nullptr;
            for (int64_t ie = 0; ie < n_expert_used; ++ie) {
                ggml_tensor * part = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], ie*experts->nb[1]);
                acc = acc == nullptr ? ggml_cont(ctx0, part) : ggml_add(ctx0, acc, part);
            }
            cur = acc;
        }
    }
    cb(cur, "ffn_out", il);


    // the FFN output rejoins the stream through its own short convolution
    cur = build_inkling_convolve(cur, layer.ffn_post_conv, nullptr, 2*n_embd_k_gqa + n_embd, il);
    cb(cur, "ffn_conv_out", il);

    return ggml_add(ctx0, ffn_inp, cur);
}

ggml_cgraph * llm_build_context::build_inkling2_loop() {
    gf = new_graph_custom();
    ggml_cgraph * gf = this->gf;

    const int start = hparams.n_loop_start;
    const int end   = hparams.n_loop_end;
    const int phys  = hparams.n_layer_phys;
    const int n_pass = hparams.n_loop_passes;

    GGML_ASSERT(n_tokens == (int32_t) batch.n_tokens);
    GGML_ASSERT(hparams.n_sconv_channels > 0);
    GGML_ASSERT(ggml_is_contiguous(model.tok_embd));

    // a single sequence per ubatch: the convolution state is one row per sequence slot
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (batch.n_seq_id && batch.seq_id) {
            if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != 0) {
                LLAMA_LOG_ERROR("%s: the convolution state currently supports a single sequence 0 per batch (use -np 1)\n", __func__);
                return nullptr;
            }
        } else if (batch.all_seq_id != 0) {
            LLAMA_LOG_ERROR("%s: the convolution state currently supports a single sequence 0 per batch (use -np 1, got seq_id %d)\n",
                    __func__, (int) batch.all_seq_id);
            return nullptr;
        }
    }

    // the log-scaled positions read the float input created below, so the I32 position
    // input is not built at all
    lctx.inp_pos = nullptr;
    build_inp_KQ_mask();
    ggml_tensor * KQ_mask_swa = hparams.n_swa > 0 ? build_inp_KQ_mask_swa() : nullptr;
    ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs < n_tokens) ? build_inp_out_ids() : nullptr;

    // per-key distances: min(pos_q - pos_k, extent); empty cells and future keys are masked
    lctx.inp_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    cb(lctx.inp_rel_pos, "inp_rel_pos", -1);
    ggml_set_input(lctx.inp_rel_pos);
    if (KQ_mask_swa) {
        lctx.inp_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
        cb(lctx.inp_rel_pos_swa, "inp_rel_pos_swa", -1);
        ggml_set_input(lctx.inp_rel_pos_swa);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the
    // full-attention layers
    // the positions as floats: the I32 input itself has no float cast on the CPU backend
    lctx.inp_pos_f32 = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_tokens);
    cb(lctx.inp_pos_f32, "inp_pos_f32", -1);
    ggml_set_input(lctx.inp_pos_f32);
    tau = ggml_scale_bias(ctx0, lctx.inp_pos_f32, 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    cb(tau, "log_pos_tau", -1);

    ggml_tensor * cur = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    cur = llm_build_norm(ctx0, cur, hparams, model.tok_norm, nullptr, LLM_NORM_RMS, cb, -1);
    cb(cur, "tok_norm", -1);

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < start; ++il) {
        cur = build_inkling2_layer(il, il, cur, blocks, nullptr);
        cb(cur, "l_out", il);
    }

    // every pass starts from the prelude output
    ggml_tensor * prelude = cur;
    const std::vector<ggml_tensor *> prelude_blocks = blocks;

    for (int pass = 0; pass < n_pass; ++pass) {
        // the bank of the previous pass: its block outputs after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }

        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : phys + (pass - 1)*(end - start) + (ip - start);
            ggml_tensor * messages = nullptr;
            if (pass > 0) {
                messages = build_inkling_mix(bank, bank_out, model.layers[ip].loop_msg_query);
                cb(messages, "loop_messages", il);
            }
            cur = build_inkling2_layer(il, ip, cur, blocks, messages);
            cb(cur, "l_out", il);
        }
    }

    for (int il = end; il < phys; ++il) {
        cur = build_inkling2_layer(il, il, cur, blocks, nullptr);
        cb(cur, "l_out", il);
    }

    // final depth mix, output norm and the padded lm head
    cur = ggml_reshape_2d(ctx0, build_inkling_mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = llm_build_norm(ctx0, cur, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);

    cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;
        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
