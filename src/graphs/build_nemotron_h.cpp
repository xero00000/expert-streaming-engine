#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

// Nemotron-H: Mamba-2 + NoPE attention + relu^2 FFN / LatentMoE + native NextN/MTP.
// Single sequence per context. Ported from upstream llama.cpp (src/models/nemotron-h.cpp, mamba-base.cpp).

ggml_tensor * llm_build_context::build_nemotron_ffn(ggml_cgraph * gf, ggml_tensor * cur, int il, bool is_mtp) {
    const auto & layer = model.layers[il];

    if (layer.ffn_gate_inp != nullptr) {
        ggml_tensor * inp_emb = cur;
        ggml_tensor * inp_latent = cur;
        if (layer.ffn_latent_down) {
            inp_latent = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_down, cur);
            cb(inp_latent, is_mtp ? "mtp_ffn_moe_latent_down" : "ffn_moe_latent_down", il);
        }

        // the router reads the full-width input; the experts may read the latent
        ggml_tensor * router_logits = nullptr;
        ggml_tensor * gate_inp = layer.ffn_gate_inp;
        if (layer.ffn_latent_down) {
            router_logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, cur);
            cb(router_logits, is_mtp ? "mtp_ffn_moe_logits" : "ffn_moe_logits", il);
            gate_inp = nullptr;
        }

        const int64_t n_expert_il = layer.ffn_up_exps->ne[2]; // per-layer expert count
        int64_t n_expert_used_il  = (int64_t) hparams.n_expert_used_layer(il);
        if (n_expert_used_il <= 0) {
            n_expert_used_il = (int64_t) hparams.n_expert_used;
        }
        if (is_mtp && n_expert_used_il >= 6) {
            static const int64_t mtp_k = []() -> int64_t {
                const char * e = std::getenv("ESE_MTP_EXPERTS");
                if (e && e[0]) {
                    const int v = std::atoi(e);
                    return v > 0 ? (int64_t) v : 0;
                }
                return 0; // Full experts by default for exact parity; opt-in ESE_MTP_EXPERTS=k
            }();
            if (mtp_k > 0 && mtp_k < n_expert_used_il) {
                n_expert_used_il = mtp_k;
            }
        }

        ggml_tensor * moe_out = llm_build_moe_ffn(ctx0, lctx, inp_latent,
                gate_inp,            nullptr,
                layer.ffn_up_exps,   nullptr,
                nullptr,             nullptr, // no gate — relu^2(up)
                layer.ffn_down_exps, nullptr,
                layer.ffn_exp_probs_b,
                n_expert_il, n_expert_used_il,
                LLM_FFN_RELU_SQR,
                hparams.expert_weights_norm,
                hparams.expert_weights_scale > 0.0f && hparams.expert_weights_scale != 1.0f,
                hparams.expert_weights_scale,
                LLM_EXPERT_GATING_FUNC_SIGMOID,
                cb, il, gf, false,
                nullptr, nullptr,
                router_logits, nullptr, nullptr);
        cb(moe_out, is_mtp ? "mtp_ffn_moe_out" : "ffn_moe_out", il);

        if (layer.ffn_latent_up) {
            moe_out = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_up, moe_out);
            cb(moe_out, is_mtp ? "mtp_ffn_moe_latent_up" : "ffn_moe_latent_up", il);
        }

        if (layer.ffn_up_shexp && layer.ffn_down_shexp) {
            ggml_tensor * shexp = llm_build_ffn(ctx0, lctx, /*ffn_norm*/ nullptr, inp_emb,
                    layer.ffn_up_shexp,   nullptr, nullptr,
                    nullptr,              nullptr, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, cb, il);
            cb(shexp, is_mtp ? "mtp_ffn_shexp" : "ffn_shexp", il);
            cur = ggml_add(ctx0, moe_out, shexp);
        } else {
            cur = moe_out;
        }
        cb(cur, is_mtp ? "mtp_ffn_out" : "ffn_out", il);
    } else {
        // dense FFN: up/down only, relu^2 (no gate)
        cur = llm_build_ffn(ctx0, lctx, /*ffn_norm*/ nullptr, cur,
                layer.ffn_up,   layer.ffn_up_b,   nullptr,
                nullptr,        nullptr,          nullptr,
                layer.ffn_down, layer.ffn_down_b, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, cb, il);
        cb(cur, is_mtp ? "mtp_ffn_out" : "ffn_out", il);
    }

    return cur;
}

ggml_cgraph * llm_build_context::build_nemotron_h_mtp() {
    ggml_cgraph * gf = new_graph_custom();

    GGML_ASSERT(model.mtp && hparams.nextn_predict_layers > 0);
    GGML_ASSERT(n_layer > (int) hparams.nextn_predict_layers);

    const int n_trunk       = n_layer - (int) hparams.nextn_predict_layers;
    const int n_heads_model = (int) hparams.nextn_predict_layers;
    const int n_heads       = lctx.mtp_n_heads > 0
        ? std::max(1, std::min((int) lctx.mtp_n_heads, n_heads_model))
        : n_heads_model;
    const int step          = std::max(0, std::min((int) lctx.mtp_step_idx, n_heads - 1));

    ggml_tensor * hidden_states = build_inp_mtp_states(hparams.n_embd);
    ggml_tensor * KQ_mask       = build_inp_KQ_mask();
    ggml_tensor * inp_out_ids   = (n_tokens > 1 && n_outputs < n_tokens && n_outputs > 0)
        ? build_inp_out_ids() : nullptr;

    // Cache token embeddings for model.tok_embd across heads during multi-head warmup/sync
    // (build_inp_embd_mtp reuses lctx.inp_tokens / lctx.inp_embd within a graph).
    ggml_tensor * shared_tok_emb = nullptr;
    auto get_head_token_emb = [&](ggml_tensor * tok_embd_w) -> ggml_tensor * {
        GGML_ASSERT(tok_embd_w != nullptr);
        if (tok_embd_w == model.tok_embd && shared_tok_emb != nullptr) {
            return shared_tok_emb;
        }
        ggml_tensor * emb = build_inp_embd_mtp(tok_embd_w);
        if (tok_embd_w == model.tok_embd) {
            shared_tok_emb = emb;
        }
        return emb;
    };

    auto build_one_head = [&](int head_il, bool emit_logits) -> ggml_tensor * {
        const auto & mtp_layer = model.layers[head_il];
        GGML_ASSERT(mtp_layer.nextn.enorm != nullptr && mtp_layer.nextn.hnorm != nullptr);

        ggml_tensor * tok_embd_w = mtp_layer.nextn.embed_tokens ? mtp_layer.nextn.embed_tokens : model.tok_embd;
        ggml_tensor * token_emb  = get_head_token_emb(tok_embd_w);

        // Input fusion: eh_proj([RMSNorm(token_emb, enorm) || RMSNorm(hidden_states, hnorm)])
        ggml_tensor * cur = build_mtp_input(mtp_layer, hidden_states, token_emb, head_il, "mtp_eh_proj");

        // Sub-layer 0 (mtp.layers.0): dense NoPE GQA self-attention + residual
        if (mtp_layer.wq != nullptr && mtp_layer.wk != nullptr &&
            mtp_layer.wv != nullptr && mtp_layer.wo != nullptr) {
            GGML_ASSERT(head_il < (int) kv_self.k_l.size() && head_il < (int) kv_self.v_l.size());
            if (!kv_self.k_l[head_il] || !kv_self.v_l[head_il]) {
                LLAMA_LOG_ERROR("%s: KV cache not allocated for Nemotron MTP layer %d (k=%p, v=%p)\n",
                        __func__, head_il, (void *) kv_self.k_l[head_il], (void *) kv_self.v_l[head_il]);
                GGML_ABORT("KV cache not allocated for Nemotron MTP layer");
            }
            const int64_t n_embd_head = hparams.n_embd_head_k(head_il);
            const float kq_scale_l = hparams.f_attention_scale == 0.0f
                ? 1.0f / sqrtf(float(n_embd_head))
                : hparams.f_attention_scale;
            ggml_tensor * inpSA = cur;
            ggml_tensor * attn_out = build_std_attention(gf, mtp_layer.attn_norm, cur,
                    /*inp_pos*/ nullptr, /*inp_out_ids*/ nullptr, /*rope_factors*/ nullptr,
                    KQ_mask, mtp_layer.attn_sinks, /*inp_attn_scale*/ nullptr,
                    kq_scale_l, /*f_attn_scale*/ 0.0f, /*n_swa*/ 0, head_il,
                    /*do_rope*/ false, /*add_graph_split*/ false, /*add_input*/ false);
            cb(attn_out, "mtp_attn_out", head_il);
            cur = ggml_add(ctx0, attn_out, inpSA);
            cb(cur, "mtp_attn_residual", head_il);
        }

        // Warmup only needs to populate the MTP attention KV cache; skip stateless MoE + LM head.
        if (!emit_logits) {
            return cur;
        }

        // Gather kept output rows before the MoE/FFN sub-layer so accepted-prefix updates only
        // run MoE + LM head on the final token(s).
        if (inp_out_ids != nullptr) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        // Sub-layer 1 (mtp.layers.1): MoE / LatentMoE / dense FFN + residual
        if (mtp_layer.ffn_gate_inp != nullptr || (mtp_layer.ffn_up != nullptr && mtp_layer.ffn_down != nullptr)) {
            ggml_tensor * ffn_residual = cur;
            ggml_tensor * ffn_norm_w   = mtp_layer.attn_post_norm ? mtp_layer.attn_post_norm : mtp_layer.ffn_norm;
            if (ffn_norm_w != nullptr) {
                cur = llm_build_norm(ctx0, cur, hparams, ffn_norm_w, NULL, LLM_NORM_RMS, cb, head_il);
                cb(cur, "mtp_attn_post_norm", head_il);
            }
            cur = build_nemotron_ffn(gf, cur, head_il, /*is_mtp=*/ true);
            cur = ggml_add(ctx0, cur, ffn_residual);
            cur = lctx.cvec.apply_to(ctx0, cur, head_il);
            cb(cur, "mtp_post_ffn", head_il);
        }

        // Final head RMSNorm (Megatron-Core / TensorRT-LLM / SGLang final_layernorm is RMSNorm)
        ggml_tensor * head_norm = mtp_layer.nextn.shared_head_norm
            ? mtp_layer.nextn.shared_head_norm
            : model.output_norm;
        if (head_norm != nullptr) {
            cur = llm_build_norm(ctx0, cur, hparams, head_norm, NULL, LLM_NORM_RMS, cb, -1);
        }
        cb(cur, "result_norm", -1);
        // Preserved for chained multi-step drafting (repeated or multi-head MTP)
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        // Shared or dedicated LM head
        ggml_tensor * head_w = mtp_layer.nextn.shared_head_head
            ? mtp_layer.nextn.shared_head_head
            : (model.output_mtp ? model.output_mtp : model.output);
        GGML_ASSERT(head_w != nullptr);
        cur = build_output(lctx, ctx0, cur, head_w, cb);
        cb(cur, "result_output", -1);
        return cur;
    };

    const bool multi_head_sync = n_heads > 1 &&
        (cparams.mtp_op_type == MTP_OP_WARMUP || cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED);
    if (multi_head_sync) {
        // Warm all dedicated MTP head KV caches; only head 0 emits logits on UPDATE_ACCEPTED.
        for (int h = n_heads - 1; h >= 0; --h) {
            const bool emit_logits = (h == 0) && (cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED);
            ggml_tensor * out = build_one_head(n_trunk + h, emit_logits);
            ggml_build_forward_expand(gf, out);
        }
        return gf;
    }

    // During DRAFT_GEN with multiple dedicated heads, pre-fill deeper heads' KV cache at the
    // current draft position so no unwritten KV hole exists when later steps select head > step.
    if (cparams.mtp_op_type == MTP_OP_DRAFT_GEN && step + 1 < n_heads) {
        for (int h = n_heads - 1; h > step; --h) {
            ggml_tensor * kv_fill = build_one_head(n_trunk + h, /*emit_logits=*/ false);
            ggml_build_forward_expand(gf, kv_fill);
        }
    }

    const bool emit_logits = cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
                             cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;
    ggml_tensor * out = build_one_head(n_trunk + step, emit_logits);
    ggml_build_forward_expand(gf, out);
    return gf;
}

ggml_tensor * llm_build_context::build_nemotron_mamba2(ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ssm_ids, int il) {
    const auto & layer = model.layers[il];

    const int64_t d_conv   = hparams.ssm_d_conv;
    const int64_t d_inner  = hparams.ssm_d_inner;
    const int64_t d_state  = hparams.ssm_d_state;
    const int64_t n_head   = hparams.ssm_dt_rank;   // Mamba-2: dt_rank == n_ssm_heads
    const int64_t head_dim = d_inner / n_head;
    const int64_t n_group  = hparams.ssm_n_group;
    const int64_t n_seqs   = ssm_ids->ne[0];
    const int64_t n_seq_tokens = n_tokens / n_seqs;
    const int64_t ch       = d_inner + 2 * n_group * d_state; // wide conv channel count

    if (n_seqs != 1) {
        // llama_kv_cache_init already rejects n_seq_max > 1 for this arch with a clean message;
        // this is the backstop for a context built some other way (a throw would escape through
        // llama_build_graph's extern "C" boundary and terminate without the message)
        GGML_ABORT("Nemotron-H: the Mamba-2 path supports a single sequence per batch "
                   "(use -np 1 / n_seq_max = 1; multi-sequence state slots are not implemented)");
    }
    GGML_ASSERT(n_seq_tokens == n_tokens);
    GGML_ASSERT(d_inner % n_head  == 0);
    GGML_ASSERT(d_inner % n_group == 0);

    // recurrent state: rolling conv state in k_l, SSM state in s_l
    ggml_tensor * conv_states_all = kv_self.k_l[il]; // 2D {embd_r, slots}
    ggml_tensor * ssm_states_all  = kv_self.s_l[il]; // 2D {embd_s, slots}
    GGML_ASSERT(conv_states_all != nullptr && ssm_states_all != nullptr);
    const int64_t state_slots = ssm_states_all->ne[1];
    GGML_ASSERT((int64_t) conv_states_all->ne[0] == (d_conv - 1) * ch);
    GGML_ASSERT((int64_t) conv_states_all->ne[1] == state_slots);
    GGML_ASSERT((int64_t) ssm_states_all->ne[0] == d_state * d_inner);
    if (state_slots != 1) {
        GGML_ABORT("Nemotron-H: the recurrent state cache has %d slots but the Mamba-2 graph "
                   "implements one (use -np 1 / n_seq_max = 1)", (int) state_slots);
    }

    // conv state -> {d_conv - 1, ch, n_seqs}
    ggml_tensor * conv = ggml_reshape_3d(ctx0, conv_states_all, d_conv - 1, ch, n_seqs);

    // A sequence that starts at position 0 must not inherit the previous one's recurrent state:
    // llama_kv_cache_seq_rm() only frees the cell, it does not zero the buffers. This is the same
    // reset LFM2/LFM3 do for their shortconv state.
    const bool reset_state = batch.pos != nullptr && batch.pos[0] == 0;
    if (reset_state) {
        conv = ggml_scale(ctx0, conv, 0.0f);
        cb(conv, "conv_state_reset", il);
    }

    // d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head
    // {n_embd, d_in_proj} @ {n_embd, n_tokens} => {d_in_proj, n_tokens}
    ggml_tensor * zxBCdt = llm_build_lora_mm(lctx, ctx0, layer.ssm_in, cur);
    cb(zxBCdt, "ssm_in", il);

    // split into z / xBC / dt
    ggml_tensor * z   = ggml_view_2d(ctx0, zxBCdt, d_inner, n_tokens, zxBCdt->nb[1], 0);
    ggml_tensor * xBC = ggml_view_3d(ctx0, zxBCdt, ch, n_tokens, 1, zxBCdt->nb[1], zxBCdt->nb[1]*n_tokens,
                                     d_inner * ggml_element_size(zxBCdt));
    ggml_tensor * dt  = ggml_view_2d(ctx0, zxBCdt, n_head, n_tokens, zxBCdt->nb[1],
                                     (2 * d_inner + 2 * n_group * d_state) * ggml_element_size(zxBCdt));

    // conv
    {
        // => {d_conv - 1 + n_seq_tokens, ch, n_seqs}
        ggml_tensor * conv_x = ggml_concat(ctx0, conv, ggml_transpose(ctx0, xBC), 0);

        // copy the last (d_conv - 1) columns back into the state cache
        ggml_tensor * last_conv = ggml_view_3d(ctx0, conv_x, d_conv - 1, ch, n_seqs, conv_x->nb[1], conv_x->nb[2],
                                               n_seq_tokens * conv_x->nb[0]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv, ggml_view_1d(ctx0, conv_states_all, (d_conv - 1)*ch*n_seqs, 0)));

        // 1D convolution over the sliding window (Mamba-2 layout)
        xBC = ggml_ssm_conv_m2(ctx0, conv_x, layer.ssm_conv1d);
        cb(xBC, "ssm_conv", il);

        // bias
        if (layer.ssm_conv1d_b) {
            xBC = ggml_add(ctx0, xBC, layer.ssm_conv1d_b);
        }

        xBC = ggml_silu(ctx0, xBC);
        cb(xBC, "ssm_xBC", il);
    }

    // ssm
    {
        ggml_tensor * x = ggml_view_4d(ctx0, xBC, head_dim, n_head, n_seq_tokens, n_seqs,
                                       head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
        ggml_tensor * B = ggml_view_4d(ctx0, xBC, d_state, n_group, n_seq_tokens, n_seqs,
                                       d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2], d_inner * ggml_element_size(xBC));
        ggml_tensor * C = ggml_view_4d(ctx0, xBC, d_state, n_group, n_seq_tokens, n_seqs,
                                       d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2], (d_inner + n_group*d_state) * ggml_element_size(xBC));

        // {n_head, n_seq_tokens, n_seqs}
        dt = ggml_reshape_3d(ctx0, ggml_cont(ctx0, dt), n_head, n_seq_tokens, n_seqs);
        dt = ggml_add(ctx0, dt, layer.ssm_dt_b);

        // states: {embd_s, slots} -> {d_state, head_dim, n_head, slots}
        ggml_tensor * ssm_cache = ggml_reshape_4d(ctx0, ssm_states_all, d_state, head_dim, n_head, state_slots);
        ggml_tensor * ssm = ssm_cache;
        if (reset_state) {
            ssm = ggml_scale(ctx0, ssm, 0.0f);
            cb(ssm, "ssm_state_reset", il);
        }

        // The scan writes the new state straight into the cache (state_out): copying a 3 MB block
        // back per layer per token cost more than the scan itself.
        struct ggml_tensor * y_ssm = ggml_ssm_scan_m2(ctx0, ssm, x, dt, layer.ssm_a, B, C, ssm_ids, 1, ssm_cache);
        cb(y_ssm, "ssm_scan", il);

        // y = first nelements(x) values of y_ssm
        ggml_tensor * y = ggml_view_4d(ctx0, y_ssm, head_dim, n_head, n_seq_tokens, n_seqs,
                                       x->nb[1], n_head * x->nb[1], n_seq_tokens * n_head * x->nb[1], 0);

        // y = y + x * D
        y = ggml_add(ctx0, y, ggml_mul(ctx0, x, layer.ssm_d));

        // y = swiglu(z, y)
        y = ggml_swiglu_split(ctx0, ggml_reshape_4d(ctx0, ggml_cont(ctx0, z), head_dim, n_head, n_seq_tokens, n_seqs), y);

        // grouped RMS norm.
        // The weight is one gamma per (group, channel), i.e. {d_inner/n_group, n_group}, so the
        // generic fused norm (which needs a single row of gammas) falls back to RMS_NORM + MUL.
        // Fold the group axis into the row width and use the grouped fused kernel instead, the
        // same way the qwen4exp graph does: one GGML_OP_FUSED_RMS_NORM per layer.
        if (layer.ssm_norm) {
            y = ggml_reshape_2d(ctx0, y, d_inner, n_seq_tokens * n_seqs);
            if (n_group > 1) {
                ggml_tensor * gamma = ggml_reshape_1d(ctx0, layer.ssm_norm, d_inner);
                y = ggml_fused_grouped_rms_norm(ctx0, y, gamma, hparams.f_norm_rms_eps, (int) n_group);
            } else {
                y = llm_build_norm(ctx0, y, hparams, layer.ssm_norm, NULL, LLM_NORM_RMS, cb, il);
            }
            cb(y, "ssm_norm", il);
            y = ggml_reshape_4d(ctx0, y, d_inner / n_group, n_group, n_seq_tokens, n_seqs);
        }

        y = ggml_reshape_2d(ctx0, y, d_inner, n_seq_tokens * n_seqs);

        // {d_inner, n_embd} @ {d_inner, n_tokens} => {n_embd, n_tokens}
        cur = llm_build_lora_mm(lctx, ctx0, layer.ssm_out, y);
    }

    return cur;
}

ggml_cgraph * llm_build_context::build_nemotron_h() {
    if (cparams.mtp_op_type != MTP_OP_NONE) {
        return build_nemotron_h_mtp();
    }

    ggml_cgraph * gf = new_graph_custom();

    struct ggml_tensor * cur;
    struct ggml_tensor * inpL;

    // {n_embd, n_tokens}
    inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_build_forward_expand(gf, inpL);

    // source state ids for the ssm scan: one slot, filled with 0 at runtime
    lctx.inp_ssm_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    cb(lctx.inp_ssm_ids, "inp_ssm_ids", -1);
    ggml_set_input(lctx.inp_ssm_ids);

    // KQ_mask for the attention layers
    struct ggml_tensor * KQ_mask = build_inp_KQ_mask();

    // output row selection (skipped for single-token decodes, matching the other builders)
    struct ggml_tensor * inp_out_ids = (!llm_arch_requires_all_graph_output_rows(model.arch) &&
            n_tokens > 1 && n_outputs < n_tokens &&
            (!lctx.cparams.mtp || n_outputs > 0)) ? build_inp_out_ids() : nullptr;

    const int n_trunk = n_layer - (int) hparams.nextn_predict_layers;

    for (int il = 0; il < n_trunk; ++il) {
        struct ggml_tensor * inpSA = inpL;
        const bool is_attention = !hparams.is_recurrent(il) && hparams.n_ff(il) == 0;
        const bool crop_last_layer = (il == n_trunk - 1) && !lctx.cparams.mtp && (inp_out_ids != nullptr);
        struct ggml_tensor * attn_out_ids = is_attention && crop_last_layer ? inp_out_ids : nullptr;

        if (is_attention) {
            // attention layer without positional encoding: the shared builder covers the norm,
            // the QKV projections (and biases), the KV-cache write/read and the output projection
            const int64_t n_embd_head = hparams.n_embd_head_k(il);
            const float kq_scale_l = hparams.f_attention_scale == 0.0f
                ? 1.0f / sqrtf(float(n_embd_head))
                : hparams.f_attention_scale;
            cur = build_std_attention(gf, model.layers[il].attn_norm, inpL,
                    /*inp_pos*/ nullptr, attn_out_ids, /*rope_factors*/ nullptr,
                    KQ_mask, model.layers[il].attn_sinks,
                    /*inp_attn_scale*/ nullptr, kq_scale_l, /*f_attn_scale*/ 0.0f,
                    /*n_swa*/ 0, il, /*do_rope*/ false, /*add_graph_split*/ false,
                    /*add_input*/ false);
            cb(cur, "attn_out", il);
        } else {
            // pre-block norm, shared by the SSM and FFN layer kinds
            cur = llm_build_norm(ctx0, inpL, hparams, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(cur, "attn_norm", il);

            if (hparams.is_recurrent(il)) {
                // SSM (mamba2) layer
                cur = build_nemotron_mamba2(gf, cur, lctx.inp_ssm_ids, il);
            } else {
                // FFN layer: dense relu^2, or routed relu^2 experts (+ shared expert / LatentMoE)
                cur = build_nemotron_ffn(gf, cur, il, /*is_mtp=*/ false);
            }

        } // !is_attention

        if (crop_last_layer) {
            // skip computing output for unused tokens (the attention builder already applied
            // attn_out_ids inside its own graph)
            if (!is_attention) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // residual
        cur = ggml_add(ctx0, cur, inpSA);
        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    // final rmsnorm
    ggml_tensor * hidden = llm_build_norm(ctx0, inpL, hparams, model.output_norm, NULL, LLM_NORM_RMS, cb, -1);
    cb(hidden, "result_norm", -1);

    if (lctx.cparams.mtp) {
        // MTP reads all rows of result_norm after graph compute; preserve its buffer
        ggml_set_output(hidden);
        ggml_build_forward_expand(gf, hidden);
        if (n_outputs == 0) {
            return gf;
        }
        if (inp_out_ids != nullptr && hidden->ne[1] > n_outputs) {
            hidden = ggml_get_rows(ctx0, hidden, inp_out_ids);
        }
    }

    // lm_head
    cur = llm_build_lora_mm(lctx, ctx0, model.output, hidden);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
