#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

// Falcon-H1: parallel hybrid. Each layer runs attention (KV cache in k_l/v_l) and Mamba-2
// (state in s_l) on the same normed input, sums both into the residual, then a SiLU FFN.
// Dual layer layout in s_l (one row per slot): [conv window (d_conv-1)*ch | SSM state d_state*d_inner].

ggml_tensor * llm_build_context::build_falcon_mamba2(ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ssm_ids, int il) {
    const auto & layer = model.layers[il];

    const int64_t d_conv   = hparams.ssm_d_conv;
    const int64_t d_inner  = hparams.ssm_d_inner;
    const int64_t d_state  = hparams.ssm_d_state;
    const int64_t n_head   = hparams.ssm_dt_rank;
    const int64_t head_dim = d_inner / n_head;
    const int64_t n_group  = hparams.ssm_n_group;
    const int64_t n_seqs   = ssm_ids->ne[0];
    const int64_t n_seq_tokens = n_tokens / n_seqs;
    const int64_t ch       = d_inner + 2 * n_group * d_state;

    if (n_seqs != 1) {
        GGML_ABORT("Falcon-H1: the Mamba-2 path supports a single sequence per batch (use -np 1)");
    }
    GGML_ASSERT(n_seq_tokens == n_tokens);

    // one dual-layer row per slot: conv window followed by the SSM state
    ggml_tensor * state_all = kv_self.s_l[il];
    GGML_ASSERT(state_all != nullptr);
    const int64_t state_slots = state_all->ne[1];
    const int64_t conv_elems  = (d_conv - 1) * ch;
    const int64_t ssm_elems   = d_state * d_inner;
    GGML_ASSERT((int64_t) state_all->ne[0] == conv_elems + ssm_elems);
    if (state_slots != 1) {
        GGML_ABORT("Falcon-H1: the state cache has %d slots but the graph implements one (use -np 1)", (int) state_slots);
    }

    const size_t es = ggml_element_size(state_all);
    ggml_tensor * conv_states_all = ggml_view_2d(ctx0, state_all, conv_elems, 1, state_all->nb[1], 0);
    ggml_tensor * ssm_states_all  = ggml_view_2d(ctx0, state_all, ssm_elems, 1, state_all->nb[1], conv_elems * es);

    ggml_tensor * conv = ggml_reshape_3d(ctx0, conv_states_all, d_conv - 1, ch, n_seqs);

    const bool reset_state = batch.pos != nullptr && batch.pos[0] == 0;
    if (reset_state) {
        conv = ggml_scale(ctx0, conv, 0.0f);
        cb(conv, "conv_state_reset", il);
    }

    ggml_tensor * zxBCdt = llm_build_lora_mm(lctx, ctx0, layer.ssm_in, cur);
    cb(zxBCdt, "ssm_in", il);

    ggml_tensor * z   = ggml_view_2d(ctx0, zxBCdt, d_inner, n_tokens, zxBCdt->nb[1], 0);
    ggml_tensor * xBC = ggml_view_3d(ctx0, zxBCdt, ch, n_tokens, 1, zxBCdt->nb[1], zxBCdt->nb[1]*n_tokens,
                                     d_inner * ggml_element_size(zxBCdt));
    ggml_tensor * dt  = ggml_view_2d(ctx0, zxBCdt, n_head, n_tokens, zxBCdt->nb[1],
                                     (2 * d_inner + 2 * n_group * d_state) * ggml_element_size(zxBCdt));

    // conv: write the last (d_conv - 1) columns back into the row's conv window
    {
        ggml_tensor * conv_x = ggml_concat(ctx0, conv, ggml_transpose(ctx0, xBC), 0);

        ggml_tensor * last_conv = ggml_view_3d(ctx0, conv_x, d_conv - 1, ch, n_seqs, conv_x->nb[1], conv_x->nb[2],
                                               n_seq_tokens * conv_x->nb[0]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv, ggml_view_1d(ctx0, conv_states_all, conv_elems * n_seqs, 0)));

        xBC = ggml_ssm_conv_m2(ctx0, conv_x, layer.ssm_conv1d);
        cb(xBC, "ssm_conv", il);

        if (layer.ssm_conv1d_b) {
            xBC = ggml_add(ctx0, xBC, layer.ssm_conv1d_b);
        }
        xBC = ggml_silu(ctx0, xBC);
        cb(xBC, "ssm_xBC", il);
    }

    // ssm: scan writes the new state straight into the row's SSM part
    ggml_tensor * x = ggml_view_4d(ctx0, xBC, head_dim, n_head, n_seq_tokens, n_seqs,
                                   head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
    ggml_tensor * B = ggml_view_4d(ctx0, xBC, d_state, n_group, n_seq_tokens, n_seqs,
                                   d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2], d_inner * ggml_element_size(xBC));
    ggml_tensor * C = ggml_view_4d(ctx0, xBC, d_state, n_group, n_seq_tokens, n_seqs,
                                   d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2], (d_inner + n_group*d_state) * ggml_element_size(xBC));

    dt = ggml_reshape_3d(ctx0, ggml_cont(ctx0, dt), n_head, n_seq_tokens, n_seqs);
    dt = ggml_add(ctx0, dt, layer.ssm_dt_b);

    ggml_tensor * ssm_cache = ggml_reshape_4d(ctx0, ssm_states_all, d_state, head_dim, n_head, state_slots);
    ggml_tensor * ssm = ssm_cache;
    if (reset_state) {
        ssm = ggml_scale(ctx0, ssm, 0.0f);
        cb(ssm, "ssm_state_reset", il);
    }

    ggml_tensor * y_ssm = ggml_ssm_scan_m2(ctx0, ssm, x, dt, layer.ssm_a, B, C, ssm_ids, 1, ssm_cache);
    cb(y_ssm, "ssm_scan", il);

    ggml_tensor * y = ggml_view_4d(ctx0, y_ssm, head_dim, n_head, n_seq_tokens, n_seqs,
                                   x->nb[1], n_head * x->nb[1], n_seq_tokens * n_head * x->nb[1], 0);
    y = ggml_add(ctx0, y, ggml_mul(ctx0, x, layer.ssm_d));
    y = ggml_swiglu_split(ctx0, ggml_reshape_4d(ctx0, ggml_cont(ctx0, z), head_dim, n_head, n_seq_tokens, n_seqs), y);

    if (layer.ssm_norm) {
        y = ggml_reshape_2d(ctx0, y, d_inner, n_seq_tokens * n_seqs);
        if (n_group > 1) {
            ggml_tensor * gamma = ggml_reshape_1d(ctx0, layer.ssm_norm, d_inner);
            y = ggml_fused_grouped_rms_norm(ctx0, y, gamma, hparams.f_norm_rms_eps, (int) n_group);
        } else {
            y = llm_build_norm(ctx0, y, hparams, layer.ssm_norm, NULL, LLM_NORM_RMS, cb, il);
        }
        y = ggml_reshape_4d(ctx0, y, d_inner / n_group, n_group, n_seq_tokens, n_seqs);
    }

    y = ggml_reshape_2d(ctx0, y, d_inner, n_seq_tokens * n_seqs);
    cur = llm_build_lora_mm(lctx, ctx0, layer.ssm_out, y);

    return cur;
}

ggml_cgraph * llm_build_context::build_falcon_h1() {
    ggml_cgraph * gf = new_graph_custom();

    struct ggml_tensor * cur;
    struct ggml_tensor * inpL;

    inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_build_forward_expand(gf, inpL);

    lctx.inp_ssm_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    cb(lctx.inp_ssm_ids, "inp_ssm_ids", -1);
    ggml_set_input(lctx.inp_ssm_ids);

    struct ggml_tensor * inp_pos = build_inp_pos();
    struct ggml_tensor * KQ_mask = build_inp_KQ_mask();

    struct ggml_tensor * inp_out_ids = (!llm_arch_requires_all_graph_output_rows(model.arch) &&
            n_tokens > 1 && n_outputs < n_tokens) ? build_inp_out_ids() : nullptr;

    for (int il = 0; il < n_layer; ++il) {
        struct ggml_tensor * inpSA = inpL;
        // the Mamba branch is full-size, so attention must not slice by output ids either;
        // the output rows are selected once after the last layer's residual add
        struct ggml_tensor * attn_out_ids = nullptr;

        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        const float kq_scale_l = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head))
            : hparams.f_attention_scale;

        ggml_tensor * attn_out = nullptr;
        ggml_tensor * ssm_in   = nullptr;
        if (model.layers[il].wq && model.layers[il].wq->extra) {
            // Graph-split attention normalizes per-device slices inside build_std_attention.
            attn_out = build_std_attention(gf, model.layers[il].attn_norm, inpL,
                    /*inp_pos*/ inp_pos, attn_out_ids, /*rope_factors*/ nullptr,
                    KQ_mask, model.layers[il].attn_sinks,
                    /*inp_attn_scale*/ nullptr, kq_scale_l, /*f_attn_scale*/ 0.0f,
                    /*n_swa*/ 0, il, /*do_rope*/ true, /*add_graph_split*/ false,
                    /*add_input*/ false);
            ssm_in = llm_build_norm(ctx0, inpL, hparams, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, cb, il);
        } else {
            ggml_tensor * inp_normed = llm_build_norm(ctx0, inpL, hparams, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(inp_normed, "attn_norm", il);
            attn_out = build_std_attention(gf, /*the_attn_norm*/ nullptr, inp_normed,
                    /*inp_pos*/ inp_pos, attn_out_ids, /*rope_factors*/ nullptr,
                    KQ_mask, model.layers[il].attn_sinks,
                    /*inp_attn_scale*/ nullptr, kq_scale_l, /*f_attn_scale*/ 0.0f,
                    /*n_swa*/ 0, il, /*do_rope*/ true, /*add_graph_split*/ false,
                    /*add_input*/ false);
            ssm_in = inp_normed;
        }
        cb(attn_out, "attn_out", il);

        // Mamba branch reuses the normed input when not graph-split
        cb(ssm_in, "attn_norm_ssm", il);
        ggml_tensor * ssm_out = build_falcon_mamba2(gf, ssm_in, lctx.inp_ssm_ids, il);
        cb(ssm_out, "ssm_out", il);

        cur = ggml_add(ctx0, attn_out, ssm_out);
        inpSA = ggml_add(ctx0, cur, inpSA);
        cb(inpSA, "ffn_inp", il);

        if (il == n_layer - 1 && inp_out_ids != nullptr) {
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        cur = llm_build_norm(ctx0, inpSA, hparams, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);

        cur = llm_build_ffn(ctx0, lctx, /*ffn_norm*/ nullptr, cur,
                model.layers[il].ffn_up,   model.layers[il].ffn_up_b,   nullptr,
                model.layers[il].ffn_gate, model.layers[il].ffn_gate_b, nullptr,
                model.layers[il].ffn_down, model.layers[il].ffn_down_b, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, cb, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, inpSA);
        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = llm_build_norm(ctx0, inpL, hparams, model.output_norm, NULL, LLM_NORM_RMS, cb, -1);
    cb(cur, "result_norm", -1);

    cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
