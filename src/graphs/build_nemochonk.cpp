#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"

#include <cmath>
#include <cstdlib>

ggml_cgraph * llm_build_context::build_nemochonk_mtp() {
    ggml_cgraph * gf = new_graph_custom();

    const bool emit_logits = cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
                             cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;

    GGML_ASSERT(hparams.nextn_predict_layers == 1);

    const int il = hparams.n_layer - hparams.nextn_predict_layers;
    const auto & l = model.layers[il];
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const float kq_scale = hparams.f_attention_scale == 0.0f
        ? 1.0f / sqrtf(float(n_embd_head_k))
        : hparams.f_attention_scale;

    GGML_ASSERT(l.nextn.eh_proj != nullptr);
    GGML_ASSERT(l.nextn.enorm != nullptr);
    GGML_ASSERT(l.nextn.hnorm != nullptr);

    ggml_tensor * hidden_state = build_inp_mtp_states(n_embd);
    ggml_tensor * token_emb    = build_inp_embd_mtp(model.tok_embd);
    ggml_tensor * inp_pos      = build_inp_pos();
    ggml_tensor * pos_mask     = ggml_cast(ctx0, inp_pos, GGML_TYPE_F32);
    pos_mask = ggml_clamp(ctx0, pos_mask, 0.0f, 1.0f);
    pos_mask = ggml_reshape_2d(ctx0, pos_mask, 1, n_tokens);
    pos_mask = ggml_repeat(ctx0, pos_mask, token_emb);
    if (token_emb->type != GGML_TYPE_F32) {
        token_emb = ggml_cast(ctx0, token_emb, GGML_TYPE_F32);
    }
    token_emb = ggml_mul(ctx0, token_emb, pos_mask);
    cb(token_emb, "mtp_token_embd_pos_masked", -1);

    ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    ggml_tensor * inp_out_ids = n_tokens > 1 ? build_inp_out_ids() : nullptr;

    ggml_tensor * cur   = build_mtp_input(l, hidden_state, token_emb, il);
    ggml_tensor * inpSA = cur;

    // Pre-attention shortcut MoE routing & latent projection (mirrors trunk layers)
    ggml_tensor * shortcut   = llm_build_norm(ctx0, inpSA, hparams, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(shortcut, "ffn_pre_exp_norm", il);

    ggml_tensor * moe_logits = llm_build_lora_mm(lctx, ctx0, l.ffn_gate_inp, shortcut);
    cb(moe_logits, "ffn_moe_logits", il);

    ggml_tensor * moe_probs  = ggml_sigmoid(ctx0, moe_logits);
    ggml_tensor * moe_sel    = l.ffn_exp_probs_b
        ? ggml_add(ctx0, hparams.router_bias_on_logits ? moe_logits : moe_probs, l.ffn_exp_probs_b)
        : moe_probs;
    int64_t mtp_n_expert_used = hparams.n_expert_used_layer(il);
    if (mtp_n_expert_used >= 6) {
        static const int64_t mtp_k = []() -> int64_t {
            const char * e = std::getenv("ESE_MTP_EXPERTS");
            if (e && e[0]) {
                const int v = std::atoi(e);
                return v > 0 ? (int64_t) v : 0;
            }
            return 4; // Lossless: MTP is purely a drafter verified by exact trunk
        }();
        if (mtp_k > 0 && mtp_k < mtp_n_expert_used) {
            mtp_n_expert_used = mtp_k;
        }
    }
    ggml_tensor * moe_topk   = ggml_top_k(ctx0, moe_sel, mtp_n_expert_used);

    ggml_tensor * moe_latent = llm_build_lora_mm(lctx, ctx0, l.ffn_latent_down, shortcut);
    cb(moe_latent, "ffn_latent_down", il);

    ggml_build_forward_expand(gf, moe_latent);
    ggml_build_forward_expand(gf, moe_topk);

    ggml_tensor * attn_in = llm_build_norm(ctx0, inpSA, hparams, l.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(attn_in, "attn_norm", il);

    // NemoChonk MTP native NoPE DSA sparse indexer (top_k=2048)
    ggml_tensor * kv_idx = nullptr;
    ggml_tensor * idx_cache = (size_t) il < kv_self.kr_l.size() ? kv_self.kr_l[il] : nullptr;
    if (idx_cache && l.indexer_attn_k && l.indexer_attn_q_b && l.indexer_proj) {
        const int64_t n_ihead = hparams.indexer_n_head;
        const int64_t d_idx   = hparams.indexer_head_size;
        int64_t topk = lctx.cparams.dsa_top_k > 0 ? lctx.cparams.dsa_top_k : (int64_t) hparams.indexer_top_k;
        ggml_tensor * k_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_attn_k, attn_in);
        k_idx = llm_build_norm(ctx0, k_idx, hparams, l.indexer_k_norm, l.indexer_k_norm_b,
                l.indexer_k_norm_b ? LLM_NORM : LLM_NORM_RMS, cb, il);
        ggml_tensor * idx_w = ggml_view_2d(ctx0, idx_cache, d_idx, n_tokens, idx_cache->nb[1], kv_head * idx_cache->nb[1]);
        ggml_tensor * cpy_idx = ggml_cpy(ctx0, k_idx, idx_w);
        if ((size_t) il < lctx.dsa_cache_copies.size()) {
            lctx.dsa_cache_copies[il].cpy  = cpy_idx;
            lctx.dsa_cache_copies[il].step = idx_cache->nb[1];
        }
        ggml_build_forward_expand(gf, cpy_idx);

        if (n_kv > topk && cparams.flash_attn && cparams.fused_idx_topk && KQ_mask != nullptr) {
            ggml_tensor * q_in = l.indexer_q_norm
                ? llm_build_norm(ctx0, attn_in, hparams, l.indexer_q_norm, l.indexer_q_norm_b,
                        l.indexer_q_norm_b ? LLM_NORM : LLM_NORM_RMS, cb, il)
                : attn_in;
            ggml_tensor * q_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_attn_q_b, q_in);
            q_idx = ggml_reshape_3d(ctx0, q_idx, d_idx, n_ihead, n_tokens);
            ggml_tensor * w_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_proj, attn_in);
            ggml_tensor * k_all_idx = ggml_view_2d(ctx0, idx_cache, d_idx, n_kv, idx_cache->nb[1], 0);
            ggml_tensor * idx_mask = ggml_view_2d(ctx0, KQ_mask, n_kv, n_tokens, KQ_mask->nb[1], 0);
            if (idx_mask->type != GGML_TYPE_F32) {
                idx_mask = ggml_cast(ctx0, idx_mask, GGML_TYPE_F32);
            }
            ggml_tensor * sel_idx = ggml_indexer_topk(ctx0, k_all_idx, q_idx, w_idx, idx_mask, nullptr,
                    GGML_UNARY_OP_RELU, (int) topk, 0, false, nullptr);
            if (supports_op(sel_idx)) {
                ggml_build_forward_expand(gf, sel_idx);
                kv_idx = sel_idx;
            }
        }
    }

    ggml_tensor * attn_out = build_std_attention(gf, /*attn_norm*/ nullptr, attn_in,
            /*inp_pos*/ nullptr, /*inp_out_ids*/ nullptr, /*rope_factors*/ nullptr,
            kv_idx ? nullptr : KQ_mask, /*sinks*/ nullptr, /*inp_attn_scale*/ nullptr,
            kq_scale, /*f_attn_scale*/ 0.0f, /*n_swa*/ 0, il,
            /*do_rope*/ false, /*add_graph_split*/ false, /*add_input*/ false,
            /*is_norm*/ false, /*is_multi*/ false, /*post_norm*/ nullptr,
            /*kv_il*/ -1, /*post_norm_eps*/ 0.0f, /*pnd*/ nullptr,
            /*k_view*/ nullptr, /*v_view*/ nullptr, kv_idx);
    cb(attn_out, "attn_out", il);

    ggml_tensor * ffn_inp = ggml_add(ctx0, attn_out, inpSA);
    cb(ffn_inp, "mtp_ffn_inp", il);

    ggml_tensor * shared_out = nullptr;
    if (l.ffn_up_shexp && l.ffn_down_shexp && l.ffn_norm) {
        ggml_tensor * sh_in = llm_build_norm(ctx0, ffn_inp, hparams, l.ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(sh_in, "ffn_norm", il);
        shared_out = llm_build_ffn(ctx0, lctx, nullptr, sh_in,
                l.ffn_up_shexp,   nullptr, nullptr,
                nullptr,          nullptr, nullptr,
                l.ffn_down_shexp, nullptr, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, cb, il, nullptr);
        cb(shared_out, "ffn_shexp_out", il);
    }

    ggml_tensor * latent = llm_build_moe_ffn(ctx0, lctx, moe_latent,
            /*gate_inp*/ nullptr,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, mtp_n_expert_used,
            LLM_FFN_RELU_SQR,
            hparams.expert_weights_norm,
            hparams.expert_weights_scale > 0.0f,
            hparams.expert_weights_scale,
            (llm_expert_gating_func_type) hparams.expert_gating_func,
            cb, il, gf, /*add_input*/ false,
            /*up_gate_exps*/ nullptr, /*up_gate_exps_b*/ nullptr,
            /*input_logits*/ moe_logits,
            /*down_exps_s*/ nullptr,
            /*selected_experts*/ moe_topk,
            /*overlap_tensor*/ shared_out);
    latent = llm_build_norm(ctx0, latent, hparams, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(latent, "ffn_routed_norm", il);

    ggml_tensor * routed_out = llm_build_lora_mm(lctx, ctx0, l.ffn_latent_up, latent);
    cb(routed_out, "ffn_latent_up", il);

    ggml_tensor * ffn_out = shared_out ? ggml_add(ctx0, shared_out, routed_out) : routed_out;
    cur = ggml_add(ctx0, ffn_out, ffn_inp);
    cb(cur, "mtp_ffn_out_resid", il);

    if (!emit_logits) {
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    if (inp_out_ids != nullptr) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    ggml_tensor * head_norm = l.nextn.shared_head_norm ? l.nextn.shared_head_norm : model.output_norm;
    cur = llm_build_norm(ctx0, cur, hparams, head_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(cur, "result_norm", -1);
    cb(cur, "result_mtp_embd", -1);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_tensor * out_w = model.output;
    const bool use_mtp_argmax = lctx.mtp_argmax_only && n_outputs == 1;
    if (use_mtp_argmax && out_w != nullptr && lctx.lora_adapters.empty() && out_w->ne[1] > 65536) {
        static const int64_t draft_vocab = []() -> int64_t {
            const char * e = std::getenv("ESE_MTP_DRAFT_VOCAB");
            if (e && e[0]) {
                const int v = std::atoi(e);
                return v > 0 ? (int64_t) v : 0;
            }
            return 65536;
        }();
        if (draft_vocab > 0 && draft_vocab < out_w->ne[1]) {
            out_w = ggml_view_2d(ctx0, out_w, out_w->ne[0], draft_vocab, out_w->nb[1], 0);
        }
    }
    cur = build_output(lctx, ctx0, cur, out_w, nullptr, cb);
    cb(cur, "result_output", -1);
    if (use_mtp_argmax && cur->type == GGML_TYPE_F32) {
        ggml_tensor * argmax = ggml_argmax_prob(ctx0, cur);
        cb(argmax, "result_mtp_argmax", -1);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
        lctx.mtp_argmax_tensor = argmax;
        return gf;
    }
    ggml_build_forward_expand(gf, cur);
    return gf;
}

ggml_cgraph * llm_build_context::build_nemochonk() {
    if (lctx.cparams.mtp_op_type != MTP_OP_NONE) {
        return build_nemochonk_mtp();
    }

    ggml_cgraph * gf = new_graph_custom();

    delta_net delta(lctx, batch);

    const int64_t n_stream      = hparams.dsv4_hc_mult;
    const int64_t n_embd_head_k = hparams.n_embd_head_k(0);
    const float   kq_scale      = hparams.f_attention_scale == 0.0f
                                ? 1.0f / sqrtf(float(n_embd_head_k))
                                : hparams.f_attention_scale;

    ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_out_ids = (!llm_arch_requires_all_graph_output_rows(model.arch) &&
            (!lctx.cparams.mtp || n_outputs > 0) &&
            n_tokens > 1 && n_outputs < n_tokens) ? build_inp_out_ids() : nullptr;
    ggml_tensor * KQ_mask = build_inp_KQ_mask();

    lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
    ggml_set_input(lctx.inp_s_seq_qnext);

    // 3-stream wide residual: [n_stream, n_embd * n_tokens]
    ggml_tensor * inp_cont = ggml_is_contiguous(inpL) ? inpL : ggml_cont(ctx0, inpL);
    ggml_tensor * streams  = ggml_repeat_4d(ctx0,
            ggml_reshape_2d(ctx0, inp_cont, 1, n_embd * n_tokens),
            n_stream, n_embd * n_tokens, 1, 1);

    auto hc_read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) -> ggml_tensor * {
        ggml_tensor * sum = llm_build_lora_mm(lctx, ctx0, weights, streams);
        ggml_tensor * flat = ggml_reshape_2d(ctx0, sum, n_embd, n_tokens);
        return norm ? llm_build_norm(ctx0, flat, hparams, norm, nullptr, LLM_NORM_RMS, cb, il) : flat;
    };
    auto hc_write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_tensor * upd = ggml_is_contiguous(update) ? update : ggml_cont(ctx0, update);
        ggml_tensor * w   = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        ggml_tensor * u   = ggml_reshape_2d(ctx0, upd,     1, n_embd * n_tokens);
        streams = ggml_add(ctx0,
                llm_build_lora_mm(lctx, ctx0, mix, streams),
                llm_build_lora_mm(lctx, ctx0, w,   u));
    };

    const int n_trunk = n_layer - (int) hparams.nextn_predict_layers;

    for (int il = 0; il < n_trunk; ++il) {
        const auto & l = model.layers[il];

        ggml_tensor * cur      = hc_read(l.hc_attn_read, l.attn_norm, il);
        ggml_tensor * shortcut = l.hc_moe_read ? hc_read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        // Pre-Attention Exact MoE Routing & Overlap (inspired by Strata early-doorbell):
        // NemoChonk's Latent Shortcut MoE reads pre-attention `shortcut` (zero dependency on
        // GDP/MQA attention!). Expanding `moe_latent` + `moe_topk` BEFORE GDP/MQA lets
        // gpu_expert_cache fire async L1 miss DMA + 15-core 5950X CPU miss-compute in parallel
        // with the ENTIRE GDP/MQA attention + hc_write + hc_read + shared_out block!
        ggml_tensor * moe_logits = nullptr;
        ggml_tensor * moe_latent = nullptr;
        ggml_tensor * moe_topk   = nullptr;
        if (shortcut != nullptr && l.ffn_norm != nullptr) {
            moe_logits = llm_build_lora_mm(lctx, ctx0, l.ffn_gate_inp, shortcut);
            cb(moe_logits, "ffn_moe_logits", il);

            ggml_tensor * moe_probs = ggml_sigmoid(ctx0, moe_logits);
            ggml_tensor * moe_sel   = l.ffn_exp_probs_b
                ? ggml_add(ctx0, hparams.router_bias_on_logits ? moe_logits : moe_probs, l.ffn_exp_probs_b)
                : moe_probs;
            moe_topk = ggml_top_k(ctx0, moe_sel, hparams.n_expert_used_layer(il));

            moe_latent = llm_build_lora_mm(lctx, ctx0, l.ffn_latent_down, shortcut);
            cb(moe_latent, "ffn_latent_down", il);

            ggml_build_forward_expand(gf, moe_latent);
            ggml_build_forward_expand(gf, moe_topk);
        }

        if (hparams.is_recurrent(il)) {
            cur = delta.build_nemochonk_gdp(ctx0, gf, cur, nullptr, il, cb);
        } else {
            // NoPE MQA attention (head_dim=256, n_head_kv=1) + native top_k=2048 DSA sparse indexer
            ggml_tensor * kv_idx = nullptr;
            ggml_tensor * idx_cache = (size_t) il < kv_self.kr_l.size() ? kv_self.kr_l[il] : nullptr;
            if (idx_cache && l.indexer_attn_k && l.indexer_attn_q_b && l.indexer_proj) {
                const int64_t n_ihead = hparams.indexer_n_head;
                const int64_t d_idx   = hparams.indexer_head_size;
                int64_t topk = lctx.cparams.dsa_top_k > 0 ? lctx.cparams.dsa_top_k : (int64_t) hparams.indexer_top_k;
                ggml_tensor * k_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_attn_k, cur);
                k_idx = llm_build_norm(ctx0, k_idx, hparams, l.indexer_k_norm, l.indexer_k_norm_b,
                        l.indexer_k_norm_b ? LLM_NORM : LLM_NORM_RMS, cb, il);
                ggml_tensor * idx_w = ggml_view_2d(ctx0, idx_cache, d_idx, n_tokens, idx_cache->nb[1], kv_head * idx_cache->nb[1]);
                ggml_tensor * cpy_idx = ggml_cpy(ctx0, k_idx, idx_w);
                if ((size_t) il < lctx.dsa_cache_copies.size()) {
                    lctx.dsa_cache_copies[il].cpy  = cpy_idx;
                    lctx.dsa_cache_copies[il].step = idx_cache->nb[1];
                }
                ggml_build_forward_expand(gf, cpy_idx);

                if (n_kv > topk && cparams.flash_attn && cparams.fused_idx_topk && KQ_mask != nullptr) {
                    ggml_tensor * q_in = l.indexer_q_norm
                        ? llm_build_norm(ctx0, cur, hparams, l.indexer_q_norm, l.indexer_q_norm_b,
                                l.indexer_q_norm_b ? LLM_NORM : LLM_NORM_RMS, cb, il)
                        : cur;
                    ggml_tensor * q_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_attn_q_b, q_in);
                    q_idx = ggml_reshape_3d(ctx0, q_idx, d_idx, n_ihead, n_tokens);
                    ggml_tensor * w_idx = llm_build_lora_mm(lctx, ctx0, l.indexer_proj, cur);
                    ggml_tensor * k_all_idx = ggml_view_2d(ctx0, idx_cache, d_idx, n_kv, idx_cache->nb[1], 0);
                    ggml_tensor * idx_mask = ggml_view_2d(ctx0, KQ_mask, n_kv, n_tokens, KQ_mask->nb[1], 0);
                    if (idx_mask->type != GGML_TYPE_F32) {
                        idx_mask = ggml_cast(ctx0, idx_mask, GGML_TYPE_F32);
                    }
                    ggml_tensor * sel_idx = ggml_indexer_topk(ctx0, k_all_idx, q_idx, w_idx, idx_mask, nullptr,
                            GGML_UNARY_OP_RELU, (int) topk, 0, false, nullptr);
                    if (supports_op(sel_idx)) {
                        ggml_build_forward_expand(gf, sel_idx);
                        kv_idx = sel_idx;
                    }
                }
            }

            cur = build_std_attention(gf, /*attn_norm*/ nullptr, cur,
                    /*inp_pos*/ nullptr, /*inp_out_ids*/ nullptr, /*rope_factors*/ nullptr,
                    kv_idx ? nullptr : KQ_mask, /*sinks*/ nullptr, /*inp_attn_scale*/ nullptr,
                    kq_scale, /*f_attn_scale*/ 0.0f, /*n_swa*/ 0, il,
                    /*do_rope*/ false, /*add_graph_split*/ false, /*add_input*/ false,
                    /*is_norm*/ false, /*is_multi*/ false, /*post_norm*/ nullptr,
                    /*kv_il*/ -1, /*post_norm_eps*/ 0.0f, /*pnd*/ nullptr,
                    /*k_view*/ nullptr, /*v_view*/ nullptr, kv_idx);
            cb(cur, "attn_out", il);
        }

        hc_write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm != nullptr) {
            cur = hc_read(l.hc_ffn_read, l.ffn_norm, il);
            cb(cur, "ffn_norm", il);

            if (shortcut != nullptr) {
                // Shared expert runs on post-attention FFN stream; also acts as overlap tensor for GPU expert streaming
                ggml_tensor * shared_out = llm_build_ffn(ctx0, lctx, nullptr, cur,
                        l.ffn_up_shexp,   nullptr, nullptr,
                        nullptr,          nullptr, nullptr,
                        l.ffn_down_shexp, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, cb, il, nullptr);
                cb(shared_out, "ffn_shexp_out", il);

                ggml_tensor * latent = llm_build_moe_ffn(ctx0, lctx, moe_latent,
                        /*gate_inp*/ nullptr,
                        l.ffn_up_exps,
                        nullptr,
                        l.ffn_down_exps,
                        l.ffn_exp_probs_b,
                        hparams.n_expert, hparams.n_expert_used_layer(il),
                        LLM_FFN_RELU_SQR,
                        hparams.expert_weights_norm,
                        hparams.expert_weights_scale > 0.0f,
                        hparams.expert_weights_scale,
                        (llm_expert_gating_func_type) hparams.expert_gating_func,
                        cb, il, gf, /*add_input*/ false,
                        /*up_gate_exps*/ nullptr, /*up_gate_exps_b*/ nullptr,
                        /*input_logits*/ moe_logits,
                        /*down_exps_s*/ nullptr,
                        /*selected_experts*/ moe_topk,
                        /*overlap_tensor*/ shared_out);
                latent = llm_build_norm(ctx0, latent, hparams, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, cb, il);
                cb(latent, "ffn_routed_norm", il);

                ggml_tensor * routed_out = llm_build_lora_mm(lctx, ctx0, l.ffn_latent_up, latent);
                cb(routed_out, "ffn_latent_up", il);

                cur = ggml_add(ctx0, shared_out, routed_out);
                cb(cur, "ffn_out", il);
            } else {
                cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, cb, il, gf);
                cb(cur, "ffn_out", il);
            }

            hc_write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }

        if (ggml_tensor * cvec_dir = lctx.cvec.tensor_for(il)) {
            ggml_tensor * s3 = ggml_reshape_3d(ctx0, streams, n_stream, n_embd, n_tokens);
            ggml_tensor * d3 = ggml_reshape_3d(ctx0, cvec_dir, 1, n_embd, 1);
            streams = ggml_reshape_2d(ctx0, ggml_add(ctx0, s3, d3), n_stream, n_embd * n_tokens);
        }

        cb(streams, "l_out", il);
    }

    ggml_tensor * pre_out = hc_read(model.hc_head_read, nullptr, -1);
    ggml_tensor * out = llm_build_norm(ctx0, pre_out, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
    if (lctx.cparams.mtp) {
        cb(out, "result_mtp_embd", -1);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        if (n_outputs == 0) {
            return gf;
        }
    }
    if (inp_out_ids != nullptr) {
        out = ggml_get_rows(ctx0, out, inp_out_ids);
    }
    cb(out, "result_norm", -1);

    ggml_tensor * logits = llm_build_lora_mm(lctx, ctx0, model.output, out);
    cb(logits, "result_output", -1);
    ggml_build_forward_expand(gf, logits);

    return gf;
}
