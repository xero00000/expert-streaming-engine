#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"

#include <cstdlib>
#include <cstring>

ggml_cgraph * llm_build_context::build_qwen35moe() {

    ggml_cgraph * gf = new_graph_custom();

    const int64_t n_embd_head = hparams.n_embd_head_v(0);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(0));

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * cur = nullptr;

    if (cparams.mtp_op_type != MTP_OP_NONE) {
        ggml_tensor * hidden_states_from_main_model = build_inp_mtp_states(hparams.n_embd);

        const int il_mtp = hparams.n_layer - 1;
        const auto & mtp_layer = model.layers[il_mtp];

        const bool emit_logits = cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
                cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;
        cur = build_qwen35moe_mtp(mtp_layer, hidden_states_from_main_model, n_embd_head, gf, inp_pos, emit_logits);
    } else {
        delta_net delta(lctx, batch);

        ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
        ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs < n_tokens &&
                (!lctx.cparams.mtp || n_outputs > 0)) ? build_inp_out_ids() : nullptr;
        ggml_tensor * KQ_mask = build_inp_KQ_mask();

        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
        ggml_set_input(lctx.inp_s_seq_qnext);

        float KQ_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

        const int n_transformer_layers = n_layer - hparams.nextn_predict_layers;
        for (int il = 0; il < n_transformer_layers; ++il) {
            // Pre-attention cross-layer lookahead router for GPU-resident expert prefetch:
            // computes predicted routing logits from pre-attention hidden state so predicted
            // misses stream over PCIe concurrently with DeltaNet / Full Attention!
            if (n_tokens == 1 && lctx.gpu_expert_cache.active && !lctx.cparams.warmup &&
                !llm_lora_touches_any(lctx, {model.layers[il].ffn_gate_inp, model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps, model.layers[il].ffn_up_gate_exps}) && !lctx.moe_cache &&
                il >= 0 && (size_t) il < lctx.gpu_expert_cache.layers.size() &&
                lctx.gpu_expert_cache.layers[(size_t) il].device >= 0 &&
                lctx.gpu_expert_cache.layers[(size_t) il].n_slots >= (uint32_t) n_expert_used &&
                lctx.gpu_expert_cache.layers[(size_t) il].n_slots < (uint32_t) n_expert &&
                model.layers[il].ffn_gate_inp != nullptr &&
                model.layers[il].ffn_gate_inp->buffer != nullptr &&
                !ggml_backend_buffer_is_host(model.layers[il].ffn_gate_inp->buffer) &&
                model.layers[il].ffn_norm != nullptr) {
                static const int lookahead_mode = []() -> int {
                    const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD");
                    if (!e || !e[0] || std::strcmp(e, "auto") == 0) return -1;
                    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
                    if (std::strcmp(e, "probe") == 0 || std::strcmp(e, "2") == 0) return 2;
                    if (std::strcmp(e, "full") == 0 || std::strcmp(e, "adaptive") == 0 || std::strcmp(e, "3") == 0) return 3;
                    return 1;
                }();
                const bool is_full_attn = !hparams.is_recurrent(il);
                const auto & ge_lay = lctx.gpu_expert_cache.layers[(size_t) il];
                const bool auto_profitable = is_full_attn && ge_lay.bytes_per_slot >= (2ULL << 20) &&
                                             (ge_lay.n_slots * 100u < (uint32_t) n_expert * 30u);
                const bool layer_want_la = (lookahead_mode == 1 || lookahead_mode == 2) ||
                                           (lookahead_mode == 3 && is_full_attn) ||
                                           (lookahead_mode == -1 && auto_profitable);
                if (layer_want_la) {
                    ggml_tensor * pred_in = llm_build_norm(ctx0, inpL, hparams, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
                    ggml_tensor * pred_logits = llm_build_lora_mm(lctx, ctx0, model.layers[il].ffn_gate_inp, pred_in);
                    ggml_build_forward_expand(gf, pred_logits);
                    const uint32_t adaptive_pf = is_full_attn ? (n_kv > 32768 ? 3u : 2u) : 1u;
                    ggml_gpu_expert_step pf_step = {};
                    pf_step.cache                = lctx.gpu_expert_cache.handle;
                    pf_step.layer_idx            = il;
                    pf_step.device               = ge_lay.device;
                    pf_step.n_expert_used        = (uint32_t) n_expert_used;
                    pf_step.n_tokens             = 1u;
                    pf_step.ids_row_stride_elems = adaptive_pf;
                    pf_step.mode                 = GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD;
                    pf_step.ids_tensor           = pred_logits;
                    pf_step.route_ready_node     = pred_logits;
                    lctx.gpu_expert_steps.push_back(pf_step);
                }
            }

            if (hparams.is_recurrent(il)) {
                cur = delta.build_layer_attn_linear(ctx0, gf, inpL, il == n_transformer_layers - 1 && !lctx.cparams.mtp ? inp_out_ids : nullptr, il, cb);
            } else {
                cur = build_std_attention(gf, model.layers[il].attn_norm, inpL, inp_pos,
                        il == n_transformer_layers - 1 && !lctx.cparams.mtp ? inp_out_ids : nullptr, nullptr,
                        KQ_mask, nullptr, nullptr, KQ_scale, 0.0f, 0, il, true, false, true, false, true);
            }

            cur = llm_build_std_moe_ffn(ctx0, lctx, model.layers[il].ffn_norm, cur,
                    model.layers[il].ffn_gate_inp,  nullptr,
                    model.layers[il].ffn_up_exps,   nullptr,
                    model.layers[il].ffn_gate_exps, nullptr,
                    model.layers[il].ffn_down_exps, nullptr,
                    nullptr,
                    model.layers[il].ffn_up_shexp,    nullptr, // we don't have shared expert biases?
                    model.layers[il].ffn_gate_shexp,  nullptr,
                    model.layers[il].ffn_down_shexp,  nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, true, false, 0.0f,
                    LLM_EXPERT_GATING_FUNC_SOFTMAX,
                    LLM_FFN_SILU, cb, il, gf, true, model.layers[il].ffn_up_gate_exps, nullptr, model.layers[il].ffn_gate_inp_shexp);

            cur = lctx.cvec.apply_to(ctx0, cur, il);
            cb(cur, "l_out", il);

            inpL = cur;
        }

        if (n_outputs == 0) {
            cur = llm_build_norm(ctx0, inpL, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
            cb(cur, "result_norm", -1);
        } else if (lctx.cparams.mtp) {
            auto hidden = llm_build_norm(ctx0, inpL, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
            cb(hidden, "result_norm", -1);
            // MTP reads this after graph compute; do not recycle its buffer
            ggml_set_output(hidden);
            if (inp_out_ids && hidden->ne[1] > n_outputs) {
                inpL = ggml_get_rows(ctx0, hidden, inp_out_ids);
            } else {
                inpL = hidden;
            }
            cur = build_output(lctx, ctx0, inpL, model.output, nullptr, cb);
            cb(cur, "result_output", -1);
        } else {
            cur = build_output(lctx, ctx0, inpL, model.output, model.output_norm, cb);
            cb(cur, "result_output", -1);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}

ggml_cgraph * llm_build_context::build_qwen35() {

    ggml_cgraph * gf = new_graph_custom();

    const int64_t n_embd_head = hparams.n_embd_head_v(0);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(0));

    ggml_tensor * cur;

    ggml_tensor * inp_pos = build_inp_pos();

    if (cparams.mtp_op_type != MTP_OP_NONE) {
        // MTP tail-only graph
        ggml_tensor * hidden_states_from_main_model = build_inp_mtp_states(hparams.n_embd);

        const int il_mtp = hparams.n_layer - 1;
        const auto & mtp_layer = model.layers[il_mtp];

        const bool emit_logits = cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
                cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;
        cur = build_qwen35_mtp(mtp_layer, hidden_states_from_main_model, n_embd_head, gf, inp_pos, emit_logits);
    } else {
        delta_net delta(lctx, batch);

        ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
        ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs < n_tokens &&
                (!lctx.cparams.mtp || n_outputs > 0)) ? build_inp_out_ids() : nullptr;
        ggml_tensor * KQ_mask = build_inp_KQ_mask();

        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
        ggml_set_input(lctx.inp_s_seq_qnext);

        float KQ_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

        cur = nullptr;

        const int n_transformer_layers = n_layer - hparams.nextn_predict_layers;
        for (int il = 0; il < n_transformer_layers; ++il) {

            if (hparams.is_recurrent(il)) {
                cur = delta.build_layer_attn_linear(ctx0, gf, inpL, il == n_transformer_layers - 1 && !lctx.cparams.mtp ? inp_out_ids : nullptr, il, cb);
            } else {
                cur = build_std_attention(gf, model.layers[il].attn_norm, inpL, inp_pos,
                        il == n_transformer_layers - 1 && !lctx.cparams.mtp ? inp_out_ids : nullptr, nullptr,
                        KQ_mask, nullptr, nullptr, KQ_scale, 0.0f, 0, il, true, false, true, false, true);
            }

            cur = llm_build_ffn(ctx0, lctx, model.layers[il].ffn_norm, cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, true, false);

            cur = lctx.cvec.apply_to(ctx0, cur, il);
            cb(cur, "l_out", il);

            inpL = cur;
        }

        if (n_outputs == 0) {
            cur = llm_build_norm(ctx0, inpL, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
            cb(cur, "result_norm", -1);
        } else if (lctx.cparams.mtp) {
            auto hidden = llm_build_norm(ctx0, inpL, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
            cb(hidden, "result_norm", -1);
            // MTP reads this after graph compute; do not recycle its buffer
            ggml_set_output(hidden);
            if (inp_out_ids && hidden->ne[1] > n_outputs) {
                inpL = ggml_get_rows(ctx0, hidden, inp_out_ids);
            } else {
                inpL = hidden;
            }
            cur = build_output(lctx, ctx0, inpL, model.output, nullptr, cb);
            cb(cur, "result_output", -1);
        } else {
            cur = build_output(lctx, ctx0, inpL, model.output, model.output_norm, cb);
            cb(cur, "result_output", -1);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}

struct ggml_tensor * llm_build_context::build_qwen35moe_mtp(
    const llama_layer & mtp_layer,
    struct ggml_tensor * prev_embeddings,
    int64_t n_embd_head,
    struct ggml_cgraph * gf,
    struct ggml_tensor * inp_pos,
    bool emit_logits) {

    const int il = hparams.n_layer - 1;

    struct ggml_tensor * KQ_mask = build_inp_KQ_mask();
    struct ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs < n_tokens) ? build_inp_out_ids() : nullptr;

    ggml_tensor * token_emb = build_inp_embd_mtp(model.tok_embd);

    ggml_tensor * cur = build_mtp_input(mtp_layer, prev_embeddings, token_emb, il, "mtp_fused");

    GGML_ASSERT(il < (int)kv_self.k_l.size() && il < (int)kv_self.v_l.size());
    if (!kv_self.k_l[il] || !kv_self.v_l[il]) {
        LLAMA_LOG_ERROR("%s: KV cache not allocated for MTP layer %d (k=%p, v=%p)\n",
                __func__, il, (void*)kv_self.k_l[il], (void*)kv_self.v_l[il]);
        GGML_ABORT("KV cache not allocated for MTP layer");
    }
    if (!mtp_layer.wq || !mtp_layer.wk || !mtp_layer.wv || !mtp_layer.wo) {
        LLAMA_LOG_ERROR("%s: Missing attention weights for MTP layer %d (wq=%p, wk=%p, wv=%p, wo=%p)\n",
                __func__, il, (void*)mtp_layer.wq, (void*)mtp_layer.wk,
                (void*)mtp_layer.wv, (void*)mtp_layer.wo);
        GGML_ABORT("Missing attention weights for MTP layer");
    }

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    cur = build_std_attention(gf, mtp_layer.attn_norm, cur,
            inp_pos, nullptr, nullptr,
            KQ_mask, nullptr, nullptr,
            kq_scale, 0.0f, 0, il, true, false, true, false, true, nullptr);

    if (!emit_logits) {
        return cur;
    }

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    int64_t mtp_n_expert_used = n_expert_used;
    if (mtp_n_expert_used >= 6) {
        static const int64_t mtp_k = []() -> int64_t {
            const char * e = std::getenv("ESE_MTP_EXPERTS");
            if (e && e[0]) {
                const int v = std::atoi(e);
                return v > 0 ? (int64_t) v : 0;
            }
            return 0; // Full experts by default on fine-grained MoE; opt-in ESE_MTP_EXPERTS=4 for CPU-only
        }();
        if (mtp_k > 0 && mtp_k < mtp_n_expert_used) {
            mtp_n_expert_used = mtp_k;
        }
    }
    cur = llm_build_std_moe_ffn(ctx0, lctx, mtp_layer.ffn_norm, cur,
            mtp_layer.ffn_gate_inp,  nullptr,
            mtp_layer.ffn_up_exps,   nullptr,
            mtp_layer.ffn_gate_exps, nullptr,
            mtp_layer.ffn_down_exps, nullptr,
            nullptr,
            mtp_layer.ffn_up_shexp,    nullptr,
            mtp_layer.ffn_gate_shexp,  nullptr,
            mtp_layer.ffn_down_shexp,  nullptr,
            n_expert, mtp_n_expert_used,
            LLM_FFN_SILU, true, false, 0.0f,
            LLM_EXPERT_GATING_FUNC_SOFTMAX,
            LLM_FFN_SILU, cb, il, gf, true, mtp_layer.ffn_up_gate_exps, nullptr, mtp_layer.ffn_gate_inp_shexp);

    cur = lctx.cvec.apply_to(ctx0, cur, il);
    cb(cur, "ffn_out", il);

    if (mtp_layer.nextn.shared_head_norm != nullptr) {
        cur = llm_build_norm(ctx0, cur, hparams, mtp_layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, cb, -1);
    }
    cb(cur, "result_norm", -1);
    // MTP reads this after graph compute (chained drafts); do not recycle its buffer
    ggml_set_output(cur);

    ggml_tensor * out_w = model.output_mtp;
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
    cur = build_output(lctx, ctx0, cur, out_w, cb);
    cb(cur, "result_output", -1);
    if (use_mtp_argmax && cur->type == GGML_TYPE_F32) {
        ggml_tensor * argmax = ggml_argmax_prob(ctx0, cur);
        cb(argmax, "result_mtp_argmax", -1);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
        lctx.mtp_argmax_tensor = argmax;
        return argmax;
    }

    return cur;
}

struct ggml_tensor * llm_build_context::build_qwen35_mtp(
    const llama_layer & mtp_layer,
    struct ggml_tensor * prev_embeddings,
    int64_t n_embd_head,
    struct ggml_cgraph * gf,
    struct ggml_tensor * inp_pos,
    bool emit_logits) {

    const int il = hparams.n_layer - 1;

    struct ggml_tensor * KQ_mask = build_inp_KQ_mask();

    struct ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs < n_tokens) ? build_inp_out_ids() : nullptr;

    ggml_tensor * token_emb = build_inp_embd_mtp(model.tok_embd);

    ggml_tensor * cur = build_mtp_input(mtp_layer, prev_embeddings, token_emb, il, "mtp_fused");

    // Self-Attention (wq may be shared from main model's last layer)
    GGML_ASSERT(il < (int)kv_self.k_l.size() && il < (int)kv_self.v_l.size());
    if (!kv_self.k_l[il] || !kv_self.v_l[il]) {
        LLAMA_LOG_ERROR("%s: KV cache not allocated for MTP layer %d (k=%p, v=%p)\n",
                __func__, il, (void*)kv_self.k_l[il], (void*)kv_self.v_l[il]);
        GGML_ABORT("KV cache not allocated for MTP layer");
    }
    if (!model.layers[il].wq || !model.layers[il].wk || !model.layers[il].wv || !model.layers[il].wo) {
        LLAMA_LOG_ERROR("%s: Missing attention weights for MTP layer %d (wq=%p, wk=%p, wv=%p, wo=%p)\n",
                __func__, il, (void*)model.layers[il].wq, (void*)model.layers[il].wk,
                (void*)model.layers[il].wv, (void*)model.layers[il].wo);
        GGML_ABORT("Missing attention weights for MTP layer");
    }

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    cur = build_std_attention(gf, mtp_layer.attn_norm, cur,
            inp_pos, inp_out_ids, nullptr,
            KQ_mask, nullptr, nullptr,
            kq_scale, 0.0f, 0, il, true, false, true, false, true, nullptr);

    if (!emit_logits) {
        return cur;
    }

    // Dense FFN — optional (9B and 4B don't have FFN in MTP layer)
    if (mtp_layer.ffn_gate != nullptr) {
        cur = llm_build_ffn(ctx0, lctx, mtp_layer.ffn_norm, cur,
                mtp_layer.ffn_up,   NULL, NULL,
                mtp_layer.ffn_gate, NULL, NULL,
                mtp_layer.ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, true, false);
    }

    cur = lctx.cvec.apply_to(ctx0, cur, il);
    cb(cur, "ffn_out", il);

    if (mtp_layer.nextn.shared_head_norm != nullptr) {
        cur = llm_build_norm(ctx0, cur, hparams, mtp_layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, cb, -1);
    }
    cb(cur, "result_norm", -1);
    // MTP reads this after graph compute (chained drafts); do not recycle its buffer
    ggml_set_output(cur);

    ggml_tensor * out_w = model.output_mtp;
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
    cur = build_output(lctx, ctx0, cur, out_w, cb);
    cb(cur, "result_output", -1);
    if (use_mtp_argmax && cur->type == GGML_TYPE_F32) {
        ggml_tensor * argmax = ggml_argmax_prob(ctx0, cur);
        cb(argmax, "result_mtp_argmax", -1);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
        lctx.mtp_argmax_tensor = argmax;
        return argmax;
    }

    return cur;
}
