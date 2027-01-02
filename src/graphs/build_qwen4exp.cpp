#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-model.h"
#include "../llama-qwen4exp-ops.h"
#include "../llama-mhc-loop.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>

ggml_cgraph * llm_build_context::build_qwen4exp() {
    ggml_cgraph * gf = new_graph_custom();
    lctx.mtp_argmax_tensor = nullptr;
    lctx.target_argmax_tensor = nullptr;

    const int64_t hidden_size = hparams.n_embd;
    const int64_t stream_count = hparams.qwen4exp_hc_count;
    const int64_t stream_width = hidden_size * stream_count;
    const bool is_mtp = lctx.cparams.mtp_op_type != MTP_OP_NONE;
    const int n_trunk = n_layer - int(hparams.nextn_predict_layers);

    const bool fs_branched_q4 =
        lctx.fusespec.pass.active &&
        lctx.fusespec.pass.n_branches > 0 &&
        lctx.fusespec.pass.block_size > 0 &&
        (int64_t) lctx.fusespec.pass.n_verify + (int64_t) lctx.fusespec.pass.n_branches * lctx.fusespec.pass.block_size == n_tokens;

    const auto & loop_cfg = lctx.mhc_loop.config;
    const auto * loop_adp = lctx.mhc_loop.adapter.get();
    const bool mhc_loop_cfg_valid = !is_mtp && !fs_branched_q4 && loop_cfg.is_valid(n_trunk);
    const bool mhc_loop_is_v2     = mhc_loop_cfg_valid && loop_adp != nullptr && loop_adp->is_v2();
    const llama_mhc_loop_graph_stage mhc_stage = mhc_loop_is_v2
        ? lctx.mhc_loop.pass.stage
        : llama_mhc_loop_graph_stage::FULL;
    const bool mhc_is_prelude   = (mhc_stage == llama_mhc_loop_graph_stage::PRELUDE);
    const bool mhc_is_loop_step = (mhc_stage == llama_mhc_loop_graph_stage::LOOP_STEP);
    const bool mhc_is_coda      = (mhc_stage == llama_mhc_loop_graph_stage::CODA);
    const bool mhc_is_split     = (mhc_stage != llama_mhc_loop_graph_stage::FULL);
    llama_mhc_loop_split_scratch * mhc_scratch = mhc_is_split ? lctx.mhc_loop.pass.scratch : nullptr;
    GGML_ASSERT(!mhc_is_split || (mhc_scratch != nullptr && n_tokens == 1));

    const bool mhc_loop_ro_commit = mhc_loop_cfg_valid && lctx.mhc_loop.pass.read_only_commit;
    const int32_t mhc_loop_start  = mhc_loop_cfg_valid ? loop_cfg.start_layer : -1;
    const int32_t mhc_loop_end    = mhc_loop_cfg_valid ? loop_cfg.end_layer   : -1;
    const int32_t mhc_active_loops = (mhc_loop_cfg_valid && !mhc_is_split)
        ? std::clamp(lctx.mhc_loop.pass.active_loops, 0, loop_cfg.max_loops)
        : 0;
    lctx.mhc_loop.pass.gate_out_tensor = nullptr;
    lctx.mhc_loop.pass.halt_out_tensor = nullptr;

    const int il_begin = is_mtp
        ? n_trunk
        : (mhc_is_coda ? mhc_loop_end : (mhc_is_loop_step ? mhc_loop_start : 0));
    const int il_end = is_mtp
        ? n_layer
        : ((mhc_is_prelude || mhc_is_loop_step) ? mhc_loop_end : n_trunk);

    const auto * lastkv = (!is_mtp && !fs_branched_q4 && flash_attn &&
            model.lastkv != nullptr && model.lastkv->is_valid() &&
            !kv_self.lastkv_ring_k_l.empty() && !kv_self.lastkv_ring_v_l.empty())
        ? model.lastkv.get() : nullptr;

    // Per-layer non-uniform expert counts (layer.ffn_gate_inp->ne[1]) + per-layer active top-k
    // (ESE_MOE_EXPERTS_ARR env override -> cparams.moe_n_expert_used CLI override -> hparams.n_expert_used_layer(il)).
    std::array<int32_t, LLAMA_MAX_LAYERS> env_moe_arr = {};
    if (const char * e = std::getenv("ESE_MOE_EXPERTS_ARR"); e && *e) {
        size_t idx = 0;
        const char * p = e;
        while (*p && idx < LLAMA_MAX_LAYERS) {
            char * endp = nullptr;
            const long v = std::strtol(p, &endp, 10);
            if (endp == p) break;
            env_moe_arr[idx++] = (int32_t) std::max<long>(0, v);
            p = (*endp == ',') ? (endp + 1) : endp;
        }
    }
    auto get_layer_moe_counts = [&](int il_q, const llama_layer & lyr_q, bool is_mtp_q) -> std::pair<int64_t, int64_t> {
        const int64_t l_n_exp = (lyr_q.ffn_gate_inp != nullptr) ? lyr_q.ffn_gate_inp->ne[1] : (int64_t) n_expert;
        if (cparams.warmup && cparams.expert_hybrid_gpu_experts == 0 && !lctx.gpu_expert_cache.active) {
            return {l_n_exp, l_n_exp};
        }
        int64_t l_k = (il_q >= 0 && il_q < LLAMA_MAX_LAYERS && env_moe_arr[(size_t) il_q] > 0)
            ? (int64_t) env_moe_arr[(size_t) il_q]
            : ((cparams.moe_n_expert_used > 0 && cparams.moe_n_expert_used <= (int32_t) l_n_exp)
                ? (int64_t) cparams.moe_n_expert_used
                : (int64_t) hparams.n_expert_used_layer((uint32_t) std::max(0, il_q)));
        if (l_k <= 0) {
            l_k = n_expert_used;
        }
        if (is_mtp_q && l_k >= 6) {
            static const int64_t mtp_k = []() -> int64_t {
                const char * e = std::getenv("ESE_MTP_EXPERTS");
                if (e && e[0]) {
                    const int v = std::atoi(e);
                    return v > 0 ? (int64_t) v : 0;
                }
                return 0;
            }();
            if (mtp_k > 0 && mtp_k < l_k) {
                l_k = mtp_k;
            }
        }
        l_k = std::clamp<int64_t>(l_k, 1, std::max<int64_t>(1, l_n_exp));
        return {l_n_exp, l_k};
    };

    bool has_ple = false;
    bool has_recurrent = false;
    bool has_lastkv_consumer = false;
    int64_t qsa_ratio = 0;
    int il_qsa = -1;
    for (int il = il_begin; il < il_end; ++il) {
        if (!mhc_is_loop_step) {
            has_ple |= hparams.qwen4exp_ple_layers[il];
        }
        if (hparams.is_recurrent(il)) {
            has_recurrent = true;
        } else if (lastkv != nullptr && lastkv->is_consumer(il)) {
            has_lastkv_consumer = true;
        } else if (qsa_ratio == 0) {
            qsa_ratio = hparams.qwen4exp_compress_ratios[il];
            il_qsa = il;
        }
    }

    ggml_tensor * inp_out_ids = (!mhc_is_prelude && !mhc_is_loop_step && n_tokens > 1 && n_outputs > 0 && n_outputs < n_tokens)
        ? build_inp_out_ids() : nullptr;
    ggml_tensor * inp_pos = (!mhc_is_split || qsa_ratio > 0 || has_lastkv_consumer) ? build_inp_pos() : nullptr;
    ggml_tensor * KQ_mask = nullptr;

    std::optional<delta_net> delta;
    if (has_recurrent) {
        delta.emplace(lctx, batch);
    }

    ggml_tensor * hidden = nullptr;
    if (mhc_is_coda) {
        GGML_ASSERT(mhc_scratch->h_cur != nullptr);
        hidden = mhc_scratch->h_cur;
    } else if (mhc_is_loop_step) {
        // Initialized below via llama_mhc_loop_build_bridge_v2 once inputs are set up.
        hidden = nullptr;
    } else if (is_mtp) {
        GGML_ASSERT(model.mtp && hparams.nextn_predict_layers == 1 && n_layer > 1);
        const auto & mtp_layer = model.layers[il_begin];
        GGML_ASSERT(mtp_layer.nextn.eh_proj && mtp_layer.nextn.enorm && mtp_layer.nextn.hnorm &&
                mtp_layer.nextn.hc_head_norm && mtp_layer.nextn.hc_head_down && mtp_layer.nextn.hc_head_up);
        ggml_tensor * hidden_state = build_inp_mtp_states(stream_width);
        ggml_tensor * token_embeddings = build_inp_embd_mtp(model.tok_embd);
        cb(token_embeddings, "qwen4exp_mtp_tok_embd", il_begin);
        ggml_tensor * eh_in = qwen4exp_build_mtp_features(
                ctx0, hidden_state, token_embeddings,
                mtp_layer.nextn.hnorm, mtp_layer.nextn.enorm,
                hidden_size, stream_count, hparams.f_norm_rms_eps);
        hidden = llm_build_lora_mm(lctx, ctx0, mtp_layer.nextn.eh_proj, eh_in);
        hidden = ggml_reshape_2d(ctx0, hidden, stream_width, n_tokens);
        cb(hidden, "qwen4exp_mtp_eh_proj", il_begin);
    } else {
        ggml_tensor * token_embeddings = llm_build_inp_embd(
                ctx0, lctx, hparams, batch, model.tok_embd, cb);
        cb(token_embeddings, "qwen4exp_token_embeddings", -1);
        hidden = qwen4exp_build_initial_streams(
                ctx0, token_embeddings, stream_count);
    }

    if (has_recurrent || has_ple) {
        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
        ggml_set_input(lctx.inp_s_seq_qnext);
    }
    if (has_recurrent) {
        lctx.inp_delta_net_seq_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        cb(lctx.inp_delta_net_seq_ids, "inp_delta_net_seq_ids", -1);
        ggml_set_input(lctx.inp_delta_net_seq_ids);

        static const float swarm_div_cfg = []() {
            const char * e = std::getenv("ESE_SWARM_EXPERT_DIV");
            return (e && *e) ? std::strtof(e, nullptr) : 0.0f;
        }();
        int64_t max_layer_n_expert = n_expert;
        for (int il_chk = 0; il_chk < n_layer; ++il_chk) {
            if (model.layers[il_chk].ffn_gate_inp != nullptr) {
                max_layer_n_expert = std::max<int64_t>(max_layer_n_expert, model.layers[il_chk].ffn_gate_inp->ne[1]);
            }
        }
        if (!is_mtp && !mhc_is_split && cparams.n_seq_max > 1 && swarm_div_cfg > 0.0f && max_layer_n_expert > 1) {
            lctx.inp_swarm_slot = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            cb(lctx.inp_swarm_slot, "inp_swarm_slot", -1);
            ggml_set_input(lctx.inp_swarm_slot);

            lctx.inp_swarm_wh = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, max_layer_n_expert, 64 * 8);
            cb(lctx.inp_swarm_wh, "inp_swarm_wh", -1);
            ggml_set_input(lctx.inp_swarm_wh);
        }

        bool any_ms_deferred = false;
        if (kv_self.ckpt.ms_allocated && !kv_self.ckpt.ms_deferred_active.empty()) {
            const bool explicit_seqs = batch.n_seq_id != nullptr && batch.seq_id != nullptr;
            for (int32_t j = 0; j < n_tokens; ++j) {
                const llama_seq_id s = explicit_seqs ? batch.seq_id[j][0] : batch.all_seq_id;
                if (s >= 0 && (size_t) s < kv_self.ckpt.ms_deferred_active.size() &&
                        kv_self.ckpt.ms_deferred_active[s] == 1) {
                    any_ms_deferred = true;
                    break;
                }
            }
        }
        const bool want_ms_runs = !is_mtp && !fs_branched_q4 && !mhc_is_split &&
                lctx.cparams.cb_eval == nullptr &&
                delta.has_value() && delta->has_disjoint_runs() &&
                ((!delta->batch_shares_one_seq() && !delta->has_unique_seqs()) || any_ms_deferred);
        if (want_ms_runs) {
            const bool explicit_seqs = batch.n_seq_id != nullptr && batch.seq_id != nullptr;
            int64_t n_runs = 0;
            for (int32_t j = 0; j < n_tokens; ) {
                const llama_seq_id s0 = explicit_seqs ? batch.seq_id[j][0] : batch.all_seq_id;
                int32_t run = 1;
                while (j + run < n_tokens) {
                    const llama_seq_id sj = explicit_seqs ? batch.seq_id[j + run][0] : batch.all_seq_id;
                    if (sj != s0 || (batch.pos != nullptr && batch.pos[j + run] == 0)) {
                        break;
                    }
                    ++run;
                }
                ++n_runs;
                j += run;
            }
            if (n_runs > 0) {
                lctx.inp_delta_net_runs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 3 * n_runs);
                cb(lctx.inp_delta_net_runs, "inp_delta_net_runs", -1);
                ggml_set_input(lctx.inp_delta_net_runs);
            }
        }
    }
    if (has_ple) {
        lctx.inp_qwen4exp_ple = ggml_new_tensor_2d(
                ctx0, GGML_TYPE_F32, hidden_size, n_tokens);
        cb(lctx.inp_qwen4exp_ple, "inp_qwen4exp_ple", -1);
        ggml_set_input(lctx.inp_qwen4exp_ple);
    }
    if (has_lastkv_consumer) {
        GGML_ASSERT(lastkv != nullptr && lastkv->is_valid());
        lctx.inp_lastkv_ring_dst = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        cb(lctx.inp_lastkv_ring_dst, "inp_lastkv_ring_dst", -1);
        ggml_set_input(lctx.inp_lastkv_ring_dst);

        lctx.inp_lastkv_loc_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, lastkv->window, n_tokens);
        cb(lctx.inp_lastkv_loc_idx, "inp_lastkv_loc_idx", -1);
        ggml_set_input(lctx.inp_lastkv_loc_idx);

        const int64_t don_cols = llama_lastkv_compute_don_cols(lctx, batch, worst_case);
        lctx.inp_lastkv_don_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, don_cols, n_tokens);
        cb(lctx.inp_lastkv_don_idx, "inp_lastkv_don_idx", -1);
        ggml_set_input(lctx.inp_lastkv_don_idx);
        lctx.lastkv_don_cols = don_cols;
    }

    auto build_lastkv_consumer_attn = [&](int il_c, ggml_tensor * attn_in_c, bool read_only) -> ggml_tensor * {
        GGML_ASSERT(lastkv != nullptr && lastkv->is_consumer(il_c));
        const auto & lyr = model.layers[il_c];
        const auto * adp_l = lastkv->layer(il_c);
        GGML_ASSERT(adp_l != nullptr && adp_l->mk != nullptr && adp_l->mv != nullptr);
        const int32_t donor = lastkv->donor_layer;
        GGML_ASSERT(donor >= 0 && (size_t) donor < kv_self.k_l.size() && kv_self.k_l[donor] != nullptr && kv_self.v_l[donor] != nullptr);
        GGML_ASSERT((size_t) il_c < kv_self.lastkv_ring_k_l.size() && kv_self.lastkv_ring_k_l[il_c] != nullptr && kv_self.lastkv_ring_v_l[il_c] != nullptr);

        const int64_t n_head_c    = hparams.n_head(il_c);
        const int64_t n_head_kv_c = hparams.n_head_kv(il_c);
        const int64_t gqa_c       = n_head_c / n_head_kv_c;
        const int64_t D_k         = hparams.n_embd_head_k(il_c);
        const int64_t D_v         = hparams.n_embd_head_v(il_c);
        const float kq_scale_c    = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(D_k))
            : hparams.f_attention_scale;

        auto [Qcur, Kcur, Vcur, gate] = llm_build_mul_mat_qkv_gated(
                gf, attn_in_c, lyr.wq, lyr.wk, lyr.wv, lyr.attn_q_norm, lyr.attn_k_norm, il_c);
        ggml_tensor * text_pos_c = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
        if (n_rot > 0) {
            Qcur = ggml_rope_ext(ctx0, Qcur, text_pos_c, nullptr, n_rot, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, text_pos_c, nullptr, n_rot, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        }
        cb(Qcur, "lastkv_Qcur", il_c);
        cb(Kcur, "lastkv_Kcur", il_c);

        // Update tiny per-slot local FP16 ring buffer (skipped on read-only loop refinement passes).
        ggml_tensor * ring_k = kv_self.lastkv_ring_k_l[il_c];
        ggml_tensor * ring_v = kv_self.lastkv_ring_v_l[il_c];
        ggml_tensor * ring_k_use = ring_k;
        ggml_tensor * ring_v_use = ring_v;
        if (!read_only) {
            ggml_tensor * k_flat = ggml_reshape_2d(ctx0, Kcur, D_k * n_head_kv_c, n_tokens);
            ring_k_use = ggml_set_rows(ctx0, ring_k, k_flat, lctx.inp_lastkv_ring_dst);
            ring_v_use = ggml_set_rows(ctx0, ring_v, Vcur,   lctx.inp_lastkv_ring_dst);
            ggml_build_forward_expand(gf, ring_k_use);
            ggml_build_forward_expand(gf, ring_v_use);
        }

        // Zone 1: Local window [max(0, pos - W + 1) .. pos] from own FP16 ring buffer -> (O_loc, LSE_loc)
        ggml_tensor * q_loc = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        ggml_tensor * k_loc = ggml_view_3d(ctx0, ring_k_use, D_k, ring_k->ne[1], n_head_kv_c,
                ring_k->nb[1], ggml_row_size(ring_k->type, D_k), 0);
        ggml_tensor * v_loc = ggml_view_3d(ctx0, ring_v_use, D_v, ring_v->ne[1], n_head_kv_c,
                ring_v->nb[1], ggml_row_size(ring_v->type, D_v), 0);
        ggml_tensor * o_loc_lse = ggml_flash_attn_ext_lse(ctx0, q_loc, k_loc, v_loc, nullptr, kq_scale_c, 0.0f, 0.0f);
        o_loc_lse->src[5] = lctx.inp_lastkv_loc_idx;
        cb(o_loc_lse, "lastkv_o_loc_lse", il_c);

        // Zone 2: Far past [0 .. pos - W] from Donor L27 global KV (BC5_TMU / F16 / Q8_0 / Q4_0) via DualSubspaceAdapter
        ggml_tensor * q_4d = ggml_reshape_4d(ctx0, Qcur, D_k, gqa_c, n_head_kv_c, n_tokens);
        ggml_tensor * q_past_4d = ggml_mul_mat(ctx0, adp_l->mk, q_4d);
        ggml_tensor * q_past = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q_past_4d, D_k, n_head_c, n_tokens), 0, 2, 1, 3);

        ggml_tensor * k_don_cache = kv_self.k_l[donor];
        ggml_tensor * v_don_cache = kv_self.v_l[donor];
        const int64_t k_don_w  = k_don_cache->ne[0];
        const int64_t v_cap_r  = kv_self.rows(donor);
        const int64_t v_don_w  = v_don_cache->ne[0] / v_cap_r / n_head_kv_c;
        const int64_t n_kv_don = v_cap_r;
        ggml_tensor * k_don = ggml_view_3d(ctx0, k_don_cache, k_don_w, n_kv_don, n_head_kv_c,
                ggml_row_size(k_don_cache->type, k_don_w) * n_head_kv_c,
                ggml_row_size(k_don_cache->type, k_don_w), 0);
        ggml_tensor * v_don = ggml_view_3d(ctx0, v_don_cache, v_don_w, n_kv_don, n_head_kv_c,
                ggml_row_size(v_don_cache->type, v_don_w) * n_head_kv_c,
                ggml_row_size(v_don_cache->type, v_don_w), 0);
        ggml_tensor * o_don_lse = ggml_flash_attn_ext_lse(ctx0, q_past, k_don, v_don, nullptr, kq_scale_c, 0.0f, 0.0f);
        o_don_lse->src[5] = lctx.inp_lastkv_don_idx;
        cb(o_don_lse, "lastkv_o_don_lse", il_c);

        ggml_tensor * o_don_raw = ggml_cont(ctx0, ggml_view_3d(ctx0, o_don_lse, D_v, n_head_c, n_tokens,
                o_don_lse->nb[1], o_don_lse->nb[2], 0));
        ggml_tensor * o_don_4d = ggml_mul_mat(ctx0, adp_l->mv,
                ggml_reshape_4d(ctx0, o_don_raw, D_v, gqa_c, n_head_kv_c, n_tokens));
        ggml_tensor * o_don = ggml_reshape_3d(ctx0, o_don_4d, D_v, n_head_c, n_tokens);

        // Exact 2-zone online-softmax merge: O = O_loc + sigmoid(LSE_don - LSE_loc) * (O_don - O_loc)
        ggml_tensor * o_loc   = ggml_cont(ctx0, ggml_view_3d(ctx0, o_loc_lse, D_v, n_head_c, n_tokens,
                o_loc_lse->nb[1], o_loc_lse->nb[2], 0));
        ggml_tensor * lse_loc = ggml_cont(ctx0, ggml_view_3d(ctx0, o_loc_lse, 1, n_head_c, n_tokens,
                o_loc_lse->nb[1], o_loc_lse->nb[2], size_t(D_v) * sizeof(float)));
        ggml_tensor * lse_don = ggml_cont(ctx0, ggml_view_3d(ctx0, o_don_lse, 1, n_head_c, n_tokens,
                o_don_lse->nb[1], o_don_lse->nb[2], size_t(D_v) * sizeof(float)));
        ggml_tensor * w_don   = ggml_sigmoid(ctx0, ggml_sub(ctx0, lse_don, lse_loc));
        ggml_tensor * o_mrg   = ggml_add(ctx0, o_loc, ggml_mul(ctx0, ggml_sub(ctx0, o_don, o_loc), w_don));

        ggml_tensor * cur_c = ggml_reshape_2d(ctx0, o_mrg, D_v * n_head_c, n_tokens);
        cur_c = ggml_fused_mul_unary(ctx0, gate, cur_c, GGML_UNARY_OP_SIGMOID);
        cb(cur_c, "lastkv_qkv_gated", il_c);
        const char * ar_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
        const auto wo_prec = (ar_env && std::strcmp(ar_env, "1") == 0) ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
        cur_c = llm_build_lora_mm(lctx, ctx0, lyr.wo, cur_c, wo_prec);
        if (lyr.bo) {
            cur_c = ggml_add(ctx0, cur_c, lyr.bo);
        }
        cb(cur_c, "lastkv_attn_out", il_c);
        return cur_c;
    };

    ggml_tensor * mhc_loop_h_in_0 = nullptr;
    std::vector<ggml_tensor *> mhc_loop_gdn_out_0((size_t) std::max(0, n_trunk), nullptr);
    std::vector<ggml_tensor *> mhc_loop_conv_pre((size_t) std::max(0, n_trunk), nullptr);
    std::vector<ggml_tensor *> mhc_loop_x_prev((size_t) std::max(0, n_trunk), nullptr);

    bool qwen4exp_gpu_sparse_decode = false;
    if (lastkv == nullptr && qsa_ratio > 0 && !is_mtp && !fs_branched_q4 && !mhc_is_split && n_tokens >= 1 && n_tokens <= 8 && lctx.cparams.cb_eval == nullptr &&
        kv_self.has_streamed_layers() && kv_self.stream.sparse != nullptr &&
        kv_head >= 0 && (size_t) kv_head < kv_self.cells.size()) {
        const uint32_t ptoks  = kv_self.stream.sparse->page_tokens();
        const uint32_t topk   = kv_self.stream.sparse->default_top_k_pages();
        const uint32_t poolk  = (kv_self.stream.gpu_sparse != nullptr && kv_self.stream.sparse_pool_pages >= topk)
            ? kv_self.stream.sparse_pool_pages : topk;
        const uint32_t tpages = (uint32_t) (kv_head / (int32_t) ptoks) + 1u;
        const uint32_t pad    = llama_kv_cache::get_padding(flash_attn);

        bool all_qsa_sparse = (topk >= 3u);
        bool any_nvme_qsa   = false;
        bool any_gpu_qsa    = false;
        for (int il = il_begin; all_qsa_sparse && il < il_end; ++il) {
            if (hparams.is_recurrent(il)) continue;
            if (!kv_self.stream.sparse->has_layer(il) || kv_self.is_compacted(il)) {
                all_qsa_sparse = false;
                break;
            }
            const bool layer_gpu  = kv_self.has_gpu_sparse(il);
            const bool layer_nvme = kv_self.is_nvme_streamed(il);
            if (!layer_gpu && !layer_nvme) {
                all_qsa_sparse = false;
                break;
            }
            any_gpu_qsa  = any_gpu_qsa  || layer_gpu;
            any_nvme_qsa = any_nvme_qsa || layer_nvme;
            const uint32_t l_pool = layer_gpu ? poolk : topk;
            const bool layer_resident = (layer_gpu && tpages >= 1u && tpages <= l_pool);
            const int32_t l_compact_store = layer_resident
                ? kv_head
                : ((int32_t) ((l_pool - 1u) * ptoks) + (kv_head % (int32_t) ptoks));
            const int32_t l_compact_n_kv  = std::min<int32_t>(
                (int32_t) kv_self.rows(il),
                (int32_t) GGML_PAD((int64_t) l_pool * ptoks, pad));
            if ((!layer_resident && tpages <= l_pool) ||
                l_compact_store + n_tokens - 1 >= l_compact_n_kv ||
                (!layer_resident && l_compact_n_kv >= n_kv) ||
                l_compact_n_kv > (int32_t) kv_self.rows(il)) {
                all_qsa_sparse = false;
                break;
            }
        }
        // Phase 5B NVMe sparse supports n_tokens == 1; Phase 6 GPU sparse supports n_tokens = 1..8 within one page.
        const bool batch_ok = any_nvme_qsa
            ? (n_tokens == 1)
            : (n_tokens == 1 || (((kv_head % (int32_t) ptoks) + n_tokens) <= (int32_t) ptoks));
        if (all_qsa_sparse && (any_gpu_qsa || any_nvme_qsa) && batch_ok) {
            {
                bool single_identity = true;
                llama_seq_id seq0 = batch.all_seq_id;
                for (int32_t t = 0; t < n_tokens; ++t) {
                    if (batch.n_seq_id && batch.seq_id) {
                        if (batch.n_seq_id[t] != 1 || batch.seq_id[t] == nullptr) {
                            single_identity = false;
                            break;
                        }
                        if (t == 0) {
                            seq0 = batch.seq_id[0][0];
                        } else if (batch.seq_id[t][0] != seq0) {
                            single_identity = false;
                            break;
                        }
                    }
                }
                if (single_identity) {
                    single_identity = kv_self.is_qwen4exp_identity(seq0);
                }
                if (!single_identity) {
                    const auto layout = llama_qwen4exp_attention_layout(
                            lctx, batch, n_kv > int32_t(kv_self.n) ? n_kv : 0, false);
                    single_identity = (layout.size() == 1 && layout[0].identity_order && layout[0].query_count == n_tokens);
                }
                if (single_identity) {
                    if (lctx.flash_kv_sparse_prefix_checked < 0) {
                        bool prefix_ok = false;
                        if (kv_self.qwen4exp_identity_len > 0 && kv_self.qwen4exp_identity_len == kv_self.used &&
                            (uint32_t) kv_head < kv_self.qwen4exp_identity_len) {
                            prefix_ok = true;
                        } else {
                            const auto & cur_cell = kv_self.cells[kv_head];
                            prefix_ok = !cur_cell.is_empty() && cur_cell.seq_id.size() == 1;
                            if (prefix_ok) {
                                const llama_seq_id pseq0 = *cur_cell.seq_id.begin();
                                const llama_pos q_pos = cur_cell.pos;
                                for (int32_t r = 0; r < kv_head; ++r) {
                                    const auto & c = kv_self.cells[r];
                                    if (c.is_empty() || c.pos < 0 || c.pos > q_pos || !c.has_seq_id(pseq0)) {
                                        prefix_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        lctx.flash_kv_sparse_prefix_checked = prefix_ok ? 1 : 0;
                    }
                    if (lctx.flash_kv_sparse_prefix_checked == 1) {
                        qwen4exp_gpu_sparse_decode = true;
                    }
                }
            }
        }
    }

    lctx.qwen4exp_kp_pending_commit   = false;
    lctx.qwen4exp_kp_graph_non_sparse = false;
    bool qwen4exp_kp_only_mode = false;
    int64_t qwen4exp_kp_tail_cap = 0;
    if (il_qsa >= 0 && (size_t) il_qsa < kv_self.kp_l.size() && kv_self.kp_l[il_qsa] != nullptr &&
        (size_t) il_qsa < kv_self.kr_tail_l.size() && kv_self.kr_tail_l[il_qsa] != nullptr &&
        ((size_t) il_qsa >= kv_self.kr_l.size() || kv_self.kr_l[il_qsa] == nullptr)) {
        qwen4exp_kp_only_mode = true;
        qwen4exp_kp_tail_cap  = kv_self.kr_tail_l[il_qsa]->ne[1];
    }
    if (qwen4exp_gpu_sparse_decode && qwen4exp_kp_only_mode) {
        const int64_t rel = int64_t(kv_head) - int64_t(kv_self.qwen4exp_kp_tail_base);
        if (rel < 0 || rel + n_tokens > qwen4exp_kp_tail_cap) {
            // Flush accumulated kr_tail_l rows into kp_l on this single step, then resume GPU sparse decode.
            qwen4exp_gpu_sparse_decode = false;
        }
    }

    if (qsa_ratio > 0 && !qwen4exp_gpu_sparse_decode) {
        lctx.qwen4exp_attention_inputs = llama_qwen4exp_attention_layout(
                lctx, batch, n_kv > int32_t(kv_self.n) ? n_kv : 0, false);
        int64_t cache_heads = 1;
        for (int il = il_begin; il < il_end; ++il)
            if (!hparams.is_recurrent(il)) cache_heads = std::max(cache_heads, int64_t(hparams.n_head_kv(il)));
        static const bool disable_compact_qsa = []() {
            const char * e = std::getenv("ESE_DISABLE_IMPLICIT_CAUSAL_MASK");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        bool has_cuda_backend = false;
#ifdef GGML_USE_CUDA
        for (ggml_backend_t b : lctx.backends) {
            if (ggml_backend_is_cuda(b)) {
                has_cuda_backend = true;
                break;
            }
        }
#endif
        const char * explicit_f32_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
        const bool explicit_f32 = explicit_f32_env && std::strcmp(explicit_f32_env, "1") == 0;
        bool qsa_dims_ok = (il_qsa >= 0);
        for (int il = il_begin; qsa_dims_ok && il < il_end; ++il) {
            if (hparams.is_recurrent(il)) continue;
            const int64_t nh = hparams.n_head(il);
            const int64_t nkv = hparams.n_head_kv(il);
            if (hparams.n_embd_head_k(il) != 256 || hparams.n_embd_head_v(il) != 256 ||
                    nkv <= 0 || (nh % nkv) != 0 || (nh / nkv) != 8) {
                qsa_dims_ok = false;
            }
        }
        const bool allow_compact_qsa = !disable_compact_qsa && !fs_branched_q4 && has_cuda_backend && flash_attn &&
                lctx.cparams.cb_eval == nullptr && !explicit_f32 && qsa_dims_ok;
        const int64_t top_blocks_limit = hparams.indexer_top_k / qsa_ratio;
        const int64_t qsa_sel_cols     = GGML_PAD(hparams.indexer_top_k + qsa_ratio - 1, 256);
        const bool use_direct_phys_batch = allow_compact_qsa && !kv_self.v_trans && !mhc_is_split &&
                qsa_sel_cols <= 8192 && !lctx.qwen4exp_attention_inputs.empty() &&
                (lctx.qwen4exp_attention_inputs.size() > 1 || !lctx.qwen4exp_attention_inputs[0].identity_order);
        bool any_slot_needs_qsa_sel = false;
        int64_t max_phys_kv_cols = 0;
        if (use_direct_phys_batch) {
            for (const auto & inp : lctx.qwen4exp_attention_inputs) {
                const int64_t blk = inp.key_count / qsa_ratio;
                const bool need_sel = (blk > top_blocks_limit || lctx.cparams.cb_eval != nullptr);
                if (need_sel) any_slot_needs_qsa_sel = true;
                const int64_t cols = need_sel ? qsa_sel_cols : GGML_PAD(inp.key_count, 256);
                if (cols > max_phys_kv_cols) max_phys_kv_cols = cols;
            }
            if (!any_slot_needs_qsa_sel && max_phys_kv_cols > 0) {
                lctx.inp_qwen4exp_phys_kv_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, max_phys_kv_cols, n_tokens);
                ggml_set_input(lctx.inp_qwen4exp_phys_kv_idx);
            }
        }
        for (auto & input : lctx.qwen4exp_attention_inputs) {
            const int64_t keys = input.key_count;
            const int64_t queries = input.query_count;
            const int64_t blocks = keys / qsa_ratio;
            GGML_ASSERT(blocks > 0);
            input.use_compact_mask = allow_compact_qsa && (qsa_sel_cols <= 8192);
            input.direct_phys_kv_idx = use_direct_phys_batch && input.use_compact_mask;
            input.phys_kv_idx_cols   = input.direct_phys_kv_idx ? (int32_t) max_phys_kv_cols : 0;
            const bool slot_needs_sel = (blocks > top_blocks_limit || lctx.cparams.cb_eval != nullptr);
            if (!input.direct_phys_kv_idx || slot_needs_sel) {
                input.rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, keys, cache_heads);
                ggml_set_input(input.rows);
            }
            if (input.direct_phys_kv_idx && !slot_needs_sel && lctx.inp_qwen4exp_phys_kv_idx == nullptr) {
                input.phys_kv_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, max_phys_kv_cols, queries);
                ggml_set_input(input.phys_kv_idx);
            }
            if (input.use_compact_mask) {
                input.n_visible = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, GGML_PAD(queries, GGML_KQ_MASK_PAD));
                input.n_visible_blocks = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, queries);
                ggml_set_input(input.n_visible);
                ggml_set_input(input.n_visible_blocks);
            } else {
                input.causal_mask = ggml_new_tensor_2d(ctx0, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, keys, GGML_PAD(queries, GGML_KQ_MASK_PAD));
                ggml_set_input(input.causal_mask);
            }
            input.block_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, blocks);
            input.block_end = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, blocks);
            input.block_map = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, qsa_ratio, blocks);
            input.tail = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, qsa_ratio - 1, queries);
            input.tail_enabled = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, queries);
            input.layer_masks.resize(n_layer, nullptr);
            input.layer_kv_idx.resize(n_layer, nullptr);
            input.layer_kv_idx_is_physical.resize(n_layer, 0);
            for (auto * tensor : {input.block_pos, input.block_end,
                    input.block_map, input.tail, input.tail_enabled}) ggml_set_input(tensor);
            // Compute block_mask once per attention layout only when QSA actually needs
            // sparse block selection (blocks > indexer_top_k / qsa_ratio) or eval tracing.
            if (!mhc_is_loop_step && slot_needs_sel) {
                if (input.use_compact_mask) {
                    // Compact QSA uses fused ggml_qsa_score_mask directly from n_visible_blocks:
                    // zero persistent [blocks, queries] block_mask allocation at every context length.
                    input.block_mask = nullptr;
                } else {
                    ggml_tensor * mask_transposed = ggml_cont(ctx0, ggml_transpose(ctx0, input.causal_mask));
                    ggml_tensor * block_mask = ggml_get_rows(ctx0, mask_transposed, input.block_end);
                    block_mask = ggml_cont(ctx0, ggml_transpose(ctx0, block_mask));
                    if (block_mask->ne[1] != queries) {
                        block_mask = ggml_view_2d(ctx0, block_mask, blocks, queries, block_mask->nb[1], 0);
                    }
                    if (block_mask->type != GGML_TYPE_F32) {
                        block_mask = ggml_cast(ctx0, block_mask, GGML_TYPE_F32);
                    }
                    input.block_mask = block_mask;
                    ggml_build_forward_expand(gf, input.block_mask);
                }
            }
        }
    }

    const bool has_ple_seq_meta = batch.n_seq_id && batch.seq_id;
    bool ple_all_same_seq = true;
    const llama_seq_id prefix_seq = has_ple_seq_meta ? batch.seq_id[0][0] : batch.all_seq_id;
    for (int64_t i = 1; has_ple_seq_meta && i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] <= 0 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != prefix_seq) {
            ple_all_same_seq = false;
            break;
        }
    }
    const int64_t ple_save_n_tokens = fs_branched_q4 ? (int64_t) lctx.fusespec.pass.n_verify : n_tokens;
    const bool save_prefixes = ple_all_same_seq && ple_save_n_tokens > 0 && kv_self.ckpt.qwen4exp_prefix_offset(prefix_seq) >= 0;
    if (save_prefixes && has_ple) {
        const int64_t length = (hparams.qwen4exp_ple_conv_kernel - 1) * hparams.qwen4exp_ple_ngram_size;
        lctx.inp_qwen4exp_prefix_columns = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, length * ple_save_n_tokens);
        ggml_set_input(lctx.inp_qwen4exp_prefix_columns);
        cb(lctx.inp_qwen4exp_prefix_columns, "inp_qwen4exp_prefix_columns", -1);
    }

    // Graph 2 (`gf_loop_step`): Schedule-agnostic read-only mHC-LoopMoE v2 refinement step.
    // Dispatched 0..max_loops times on single-token decode while cum_halt < halt_threshold.
    // Zero KV writes, zero DeltaNet state mutation, full State-Aware MoE Delta Routing (z = W*x + D*dx).
    if (mhc_is_loop_step) {
        GGML_ASSERT(loop_adp != nullptr && loop_adp->is_v2());
        GGML_ASSERT(mhc_scratch->h_in_0 != nullptr && mhc_scratch->h_cur != nullptr && mhc_scratch->h_prev != nullptr);
        ggml_tensor * h_cur_in  = mhc_scratch->h_cur;
        ggml_tensor * h_prev_in = mhc_scratch->h_prev;
        hidden = llama_mhc_loop_build_bridge_v2(ctx0, *loop_adp, mhc_scratch->h_in_0, h_cur_in, h_prev_in);
        cb(hidden, "mhc_loop_bridge_v2_out", mhc_loop_start);
        ggml_build_forward_expand(gf, hidden);

        for (int il_r = mhc_loop_start; il_r < mhc_loop_end; ++il_r) {
            const int32_t core_idx = il_r - mhc_loop_start;
            const auto & lyr = model.layers[il_r];
            const auto * lw  = loop_adp->layer_weights(il_r);

            // Skip PLE on k >= 1 (already injected in Loop-0; preserves PLE conv state).
            const auto attn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                    lyr.qwen4exp_hc_attn_norm, lyr.qwen4exp_hc_attn_down,
                    lyr.qwen4exp_hc_attn_up, lyr.qwen4exp_hc_attn_inject,
                    hidden_size, stream_count, hparams.f_norm_rms_eps);
            ggml_tensor * attn_in_r = attn_gr_r.mixed_input;
            if (lw && lw->attn_embd_v2 != nullptr) {
                attn_in_r = ggml_add(ctx0, attn_in_r, lw->attn_embd_v2);
            }

            ggml_tensor * attn_out_r = nullptr;
            if (hparams.is_recurrent(il_r)) {
                ggml_tensor * conv_pre_il = (core_idx >= 0 && (size_t) core_idx < mhc_scratch->conv_pre.size())
                    ? mhc_scratch->conv_pre[(size_t) core_idx]
                    : nullptr;
                attn_out_r = delta->build_qwen4exp_attn_linear_readonly(
                        ctx0, gf, attn_in_r, il_r, cb, conv_pre_il);
            } else if (lastkv != nullptr && lastkv->is_consumer(il_r)) {
                attn_out_r = build_lastkv_consumer_attn(il_r, attn_in_r, /*read_only=*/true);
            } else {
                for (auto & input : lctx.qwen4exp_attention_inputs) {
                    if (input.use_compact_mask) {
                        const int64_t saved_cols = (core_idx >= 0 && (size_t) core_idx < mhc_scratch->qsa_kv_idx_cols.size())
                            ? mhc_scratch->qsa_kv_idx_cols[(size_t) core_idx] : 0;
                        ggml_tensor * base_idx = (saved_cols > 0 && (size_t) core_idx < mhc_scratch->qsa_kv_idx.size())
                            ? mhc_scratch->qsa_kv_idx[(size_t) core_idx] : nullptr;
                        if (base_idx != nullptr && saved_cols > 0 && saved_cols <= base_idx->ne[0]) {
                            input.layer_kv_idx[il_r] = ggml_view_2d(ctx0, base_idx, saved_cols, 1, base_idx->nb[1], 0);
                            input.layer_masks[il_r]  = nullptr;
                        } else {
                            input.layer_kv_idx[il_r] = nullptr;
                            input.layer_masks[il_r]  = input.n_visible;
                        }
                    } else {
                        const bool has_saved_mask =
                            core_idx >= 0 &&
                            (size_t) core_idx < mhc_scratch->qsa_mask_active.size() &&
                            mhc_scratch->qsa_mask_active[(size_t) core_idx] &&
                            (size_t) core_idx < mhc_scratch->qsa_mask.size() &&
                            mhc_scratch->qsa_mask[(size_t) core_idx] != nullptr;
                        if (has_saved_mask) {
                            input.layer_masks[il_r] = mhc_scratch->qsa_mask[(size_t) core_idx];
                        } else {
                            ggml_tensor * sm = input.causal_mask;
                            if (!flash_attn && sm->ne[1] != input.query_count) {
                                sm = ggml_view_2d(ctx0, sm, input.key_count, input.query_count, sm->nb[1], 0);
                            }
                            input.layer_masks[il_r] = sm;
                        }
                        input.layer_kv_idx[il_r] = nullptr;
                    }
                }
                const float kq_scale_r = hparams.f_attention_scale == 0.0f
                    ? 1.0f / sqrtf(float(hparams.n_embd_head_k(il_r)))
                    : hparams.f_attention_scale;
                ggml_tensor * text_pos_r = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
                attn_out_r = build_std_attention(gf, nullptr, attn_in_r,
                        text_pos_r, nullptr, nullptr, KQ_mask, nullptr, nullptr,
                        kq_scale_r, 0.0f, 0, il_r, true, false, false, false, false,
                        nullptr, -1, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, true);
            }
            if (lw && lw->attn_wo_lora_a && lw->attn_wo_lora_b) {
                attn_out_r = llama_mhc_loop_apply_lora(ctx0, attn_out_r, attn_in_r,
                        lw->attn_wo_lora_a, lw->attn_wo_lora_b, lw->lora_scale);
            }
            hidden = qwen4exp_build_stream_injection(ctx0, attn_gr_r.hyper_input,
                    attn_out_r, attn_gr_r.injection_weights, hidden_size, stream_count);

            const auto ffn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                    lyr.qwen4exp_hc_ffn_norm, lyr.qwen4exp_hc_ffn_down,
                    lyr.qwen4exp_hc_ffn_up, lyr.qwen4exp_hc_ffn_inject,
                    hidden_size, stream_count, hparams.f_norm_rms_eps);
            ggml_tensor * ffn_in_r = ffn_gr_r.mixed_input;
            if (lw && lw->ffn_embd_v2 != nullptr) {
                ffn_in_r = ggml_add(ctx0, ffn_in_r, lw->ffn_embd_v2);
            }
            ggml_tensor * x_prev_il = (core_idx >= 0 && (size_t) core_idx < mhc_scratch->x_prev.size())
                ? mhc_scratch->x_prev[(size_t) core_idx] : nullptr;
            ggml_tensor * router_delta = llama_mhc_loop_build_router_delta(
                    ctx0, *loop_adp, il_r, ffn_in_r, x_prev_il);
            if (router_delta != nullptr) {
                cb(router_delta, "mhc_loop_router_delta", il_r);
            }
            const auto [l_n_exp_r, l_k_r] = get_layer_moe_counts(il_r, lyr, false);
            ggml_tensor * ffn_out_r = llm_build_std_moe_ffn(ctx0, lctx, nullptr, ffn_in_r,
                    lyr.ffn_gate_inp, router_delta,
                    lyr.ffn_up_exps, nullptr, lyr.ffn_gate_exps, nullptr,
                    lyr.ffn_down_exps, nullptr, nullptr,
                    lyr.ffn_up_shexp, nullptr, lyr.ffn_gate_shexp, nullptr,
                    lyr.ffn_down_shexp, nullptr, l_n_exp_r, l_k_r,
                    LLM_FFN_SILU, true, false, 0.0f,
                    LLM_EXPERT_GATING_FUNC_SOFTMAX, LLM_FFN_SILU,
                    cb, il_r, gf, false, nullptr, nullptr, lyr.ffn_gate_inp_shexp);
            if (lw && lw->ffn_shexp_down_lora_a && lw->ffn_shexp_down_lora_b) {
                ffn_out_r = llama_mhc_loop_apply_lora(ctx0, ffn_out_r, ffn_in_r,
                        lw->ffn_shexp_down_lora_a, lw->ffn_shexp_down_lora_b, lw->lora_scale);
            }
            hidden = qwen4exp_build_stream_injection(ctx0, ffn_gr_r.hyper_input,
                    ffn_out_r, ffn_gr_r.injection_weights, hidden_size, stream_count);
            ggml_build_forward_expand(gf, hidden);

            // Persist x_k -> x_prev[il_r] strictly AFTER router_delta + layer FFN have been expanded!
            if (x_prev_il != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, ffn_in_r, x_prev_il));
            }
        }

        if (loop_adp->has_halt_head()) {
            ggml_tensor * halt_prob = llama_mhc_loop_build_halt_head(ctx0, *loop_adp, hidden, h_cur_in);
            cb(halt_prob, "mhc_loop_halt_out", mhc_loop_end - 1);
            ggml_set_output(halt_prob);
            ggml_build_forward_expand(gf, halt_prob);
            lctx.mhc_loop.pass.halt_out_tensor = halt_prob;
        }

        // Advance persistent scratch state in strict safe order:
        //   1) h_prev <- h_cur (all reads of h_prev in bridge_v2 and h_cur in halt_head are already expanded above)
        //   2) h_cur  <- hidden
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, h_cur_in, mhc_scratch->h_prev));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, hidden, mhc_scratch->h_cur));
        return gf;
    }

    for (int il = il_begin; il < il_end; ++il) {
        if (mhc_loop_cfg_valid && il == mhc_loop_start) {
            mhc_loop_h_in_0 = hidden;
            if (mhc_is_prelude) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, hidden, mhc_scratch->h_in_0));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, hidden, mhc_scratch->h_prev));
            }
        }
        const auto & layer = model.layers[il];
        ggml_tensor * ple_prefix_states = nullptr;

        if (hparams.qwen4exp_ple_layers[il]) {
            GGML_ASSERT(batch.n_tokens > 0);
            const bool has_sequence_metadata = has_ple_seq_meta;
            const int64_t state_length =
                (hparams.qwen4exp_ple_conv_kernel - 1) * hparams.qwen4exp_ple_ngram_size;
            const int64_t base_state = kv_self.s_l[il]->ne[0] - hparams.qwen4exp_ple_conv_state_size(il);

            qwen4exp_ple_gate_trace gate_trace;
            const auto gate = qwen4exp_build_ple_gate(ctx0, hidden, lctx.inp_qwen4exp_ple,
                    layer.qwen4exp_ple_key, layer.qwen4exp_ple_value,
                    layer.qwen4exp_ple_norm_key, layer.qwen4exp_ple_norm_query,
                    layer.qwen4exp_ple_norm_conv, hidden_size, stream_count,
                    hparams.f_norm_rms_eps, &gate_trace);
            const char * explicit_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
            if (explicit_env && std::strcmp(explicit_env, "1") == 0) {
                // Preserve the F32 embedding when projecting BF16 weights.
                // Rounding it/output to BF16 is amplified by key RMSNorm.
                ggml_mul_mat_set_prec(gate_trace.key_projected, GGML_PREC_F32);
                ggml_mul_mat_set_prec(gate_trace.value_projected, GGML_PREC_F32);
            }
            cb(gate_trace.key_projected, "qwen4exp_ple_key_projected", il);
            cb(gate_trace.key_normed, "qwen4exp_ple_key_normed", il);
            cb(gate_trace.query_normed, "qwen4exp_ple_query_normed", il);
            cb(gate_trace.gate_dot, "qwen4exp_ple_gate_dot", il);
            cb(gate_trace.gate_sigmoid, "qwen4exp_ple_gate_sigmoid", il);
            cb(gate_trace.value_projected, "qwen4exp_ple_value_projected", il);
            cb(gate.gated_value, "qwen4exp_ple_gated_value", il);
            cb(gate.gated_value_normed, "qwen4exp_ple_gated_value_normed", il);

            ggml_tensor * conv_output = nullptr;
            if (ple_all_same_seq && fs_branched_q4) {
                const llama_seq_id seq_id = has_sequence_metadata ? batch.seq_id[0][0] : 0;
                GGML_ASSERT(seq_id >= 0 && (uint64_t) seq_id < kv_self.s_l[il]->ne[1]);
                const bool reset_state = has_sequence_metadata && batch.pos && batch.pos[0] == 0;
                const auto state = qwen4exp_build_ple_state(ctx0, kv_self.s_l[il],
                        base_state, seq_id, stream_width, state_length, reset_state);
                const int32_t fs_nv = lctx.fusespec.pass.n_verify;
                const int32_t fs_bs = lctx.fusespec.pass.block_size;
                const int32_t fs_nb = lctx.fusespec.pass.n_branches;

                ggml_tensor * verify_history = state.prior_state;
                if (fs_nv > 0) {
                    ggml_tensor * norm_v = ggml_view_2d(ctx0, gate.gated_value_normed,
                            stream_width, fs_nv, gate.gated_value_normed->nb[1], 0);
                    const auto conv_v = qwen4exp_build_ple_dilated_conv(ctx0,
                            norm_v, layer.qwen4exp_ple_conv,
                            state.prior_state, hparams.qwen4exp_ple_conv_kernel,
                            hparams.qwen4exp_ple_ngram_size,
                            save_prefixes ? &ple_prefix_states : nullptr,
                            save_prefixes ? lctx.inp_qwen4exp_prefix_columns : nullptr);
                    conv_output = conv_v.output;
                    ggml_build_forward_expand(gf,
                            qwen4exp_build_ple_state_write(ctx0, conv_v.next_state, state.destination));
                    verify_history = ggml_concat(ctx0, state.prior_state, norm_v, 1);
                }
                for (int32_t b = 0; b < fs_nb; ++b) {
                    const int32_t k = std::clamp(lctx.fusespec.pass.branch_k[b], 0, fs_nv);
                    ggml_tensor * branch_prior = ggml_view_2d(ctx0, verify_history,
                            stream_width, state_length, verify_history->nb[1],
                            (size_t) k * verify_history->nb[1]);
                    const int64_t off = (int64_t) fs_nv + (int64_t) b * fs_bs;
                    ggml_tensor * norm_b = ggml_view_2d(ctx0, gate.gated_value_normed,
                            stream_width, fs_bs, gate.gated_value_normed->nb[1],
                            (size_t) off * gate.gated_value_normed->nb[1]);
                    const auto conv_b = qwen4exp_build_ple_dilated_conv(ctx0,
                            norm_b, layer.qwen4exp_ple_conv,
                            branch_prior, hparams.qwen4exp_ple_conv_kernel,
                            hparams.qwen4exp_ple_ngram_size, nullptr, nullptr);
                    conv_output = conv_output ? ggml_concat(ctx0, conv_output, conv_b.output, 1) : conv_b.output;
                }
            } else if (ple_all_same_seq) {
                const llama_seq_id seq_id = has_sequence_metadata ? batch.seq_id[0][0] : 0;
                GGML_ASSERT(seq_id >= 0 && (uint64_t) seq_id < kv_self.s_l[il]->ne[1]);
                const bool reset_state = has_sequence_metadata && batch.pos && batch.pos[0] == 0;
                const auto state = qwen4exp_build_ple_state(ctx0, kv_self.s_l[il],
                        base_state, seq_id, stream_width, state_length, reset_state);
                const auto conv = qwen4exp_build_ple_dilated_conv(ctx0,
                        gate.gated_value_normed, layer.qwen4exp_ple_conv,
                        state.prior_state, hparams.qwen4exp_ple_conv_kernel,
                        hparams.qwen4exp_ple_ngram_size,
                        save_prefixes ? &ple_prefix_states : nullptr,
                        save_prefixes ? lctx.inp_qwen4exp_prefix_columns : nullptr);
                conv_output = conv.output;
                const bool ms_def_ple = !mhc_loop_ro_commit && !reset_state &&
                        kv_self.ckpt.ms_allocated &&
                        il < (int) kv_self.ckpt.ms_ple_log.size() &&
                        kv_self.ckpt.ms_ple_log[il] != nullptr &&
                        (size_t) seq_id < kv_self.ckpt.ms_deferred_active.size() &&
                        kv_self.ckpt.ms_deferred_active[seq_id] == 1 &&
                        batch.n_tokens <= kv_self.ckpt.ms_max_steps;
                if (ms_def_ple) {
                    ggml_tensor * ple_log = kv_self.ckpt.ms_ple_log[il];
                    ggml_tensor * ple_dst = ggml_view_2d(ctx0, ple_log, stream_width, batch.n_tokens,
                            ple_log->nb[1], size_t(seq_id) * ple_log->nb[2]);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, gate.gated_value_normed, ple_dst));
                } else if (!mhc_loop_ro_commit) {
                    ggml_build_forward_expand(gf,
                            qwen4exp_build_ple_state_write(ctx0, conv.next_state, state.destination));
                }
            } else {
                // Batched multi-sequence decode / speculative verification: group contiguous
                // same-seq_id runs so each sequence advances its PLE conv state cleanly.
                GGML_ASSERT(has_sequence_metadata);
                std::vector<ggml_tensor *> conv_parts;
                conv_parts.reserve((size_t) batch.n_tokens);
                for (int64_t t = 0; t < batch.n_tokens; ) {
                    GGML_ASSERT(batch.n_seq_id[t] > 0 && batch.seq_id[t] != nullptr);
                    const llama_seq_id seq_t = batch.seq_id[t][0];
                    GGML_ASSERT(seq_t >= 0 && (uint64_t) seq_t < kv_self.s_l[il]->ne[1]);
                    int64_t run = 1;
                    while (t + run < batch.n_tokens &&
                           batch.n_seq_id[t + run] > 0 &&
                           batch.seq_id[t + run] != nullptr &&
                           batch.seq_id[t + run][0] == seq_t &&
                           (!batch.pos || batch.pos[t + run] != 0)) {
                        ++run;
                    }
                    const bool reset_t = batch.pos && batch.pos[t] == 0;
                    const auto state_t = qwen4exp_build_ple_state(ctx0, kv_self.s_l[il],
                            base_state, seq_t, stream_width, state_length, reset_t);
                    ggml_tensor * norm_t = ggml_view_2d(ctx0, gate.gated_value_normed,
                            stream_width, run, gate.gated_value_normed->nb[1],
                            size_t(t) * gate.gated_value_normed->nb[1]);
                    const auto conv_t = qwen4exp_build_ple_dilated_conv(ctx0,
                            norm_t, layer.qwen4exp_ple_conv,
                            state_t.prior_state, hparams.qwen4exp_ple_conv_kernel,
                            hparams.qwen4exp_ple_ngram_size, nullptr, nullptr);
                    const bool ms_def_ple = !mhc_loop_ro_commit && !reset_t &&
                            kv_self.ckpt.ms_allocated &&
                            il < (int) kv_self.ckpt.ms_ple_log.size() &&
                            kv_self.ckpt.ms_ple_log[il] != nullptr &&
                            (size_t) seq_t < kv_self.ckpt.ms_deferred_active.size() &&
                            kv_self.ckpt.ms_deferred_active[seq_t] == 1 &&
                            run <= kv_self.ckpt.ms_max_steps;
                    if (ms_def_ple) {
                        ggml_tensor * ple_log = kv_self.ckpt.ms_ple_log[il];
                        ggml_tensor * ple_dst = ggml_view_2d(ctx0, ple_log, stream_width, run,
                                ple_log->nb[1], size_t(seq_t) * ple_log->nb[2]);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, norm_t, ple_dst));
                    } else if (!mhc_loop_ro_commit) {
                        ggml_build_forward_expand(gf,
                                qwen4exp_build_ple_state_write(ctx0, conv_t.next_state, state_t.destination));
                    }
                    conv_parts.push_back(conv_t.output);
                    t += run;
                }
                while (conv_parts.size() > 1) {
                    std::vector<ggml_tensor *> next;
                    next.reserve((conv_parts.size() + 1) / 2);
                    for (size_t p = 0; p < conv_parts.size(); p += 2) {
                        if (p + 1 < conv_parts.size()) {
                            next.push_back(ggml_concat(ctx0, conv_parts[p], conv_parts[p + 1], 1));
                        } else {
                            next.push_back(conv_parts[p]);
                        }
                    }
                    conv_parts = std::move(next);
                }
                conv_output = conv_parts.front();
            }
            cb(conv_output, "qwen4exp_ple_conv_output", il);
            hidden = ggml_add(ctx0, hidden,
                    qwen4exp_build_ple_output(ctx0, gate.gated_value, conv_output));
            cb(hidden, "qwen4exp_ple_residual", il);
        }

        const auto attn_gr = qwen4exp_build_gated_residual(ctx0, hidden,
                layer.qwen4exp_hc_attn_norm, layer.qwen4exp_hc_attn_down,
                layer.qwen4exp_hc_attn_up, layer.qwen4exp_hc_attn_inject,
                hidden_size, stream_count, hparams.f_norm_rms_eps);
        cb(attn_gr.mixed_input, "qwen4exp_attn_input", il);

        // ESE v0.9.0: Pre-attention cross-layer lookahead router for GPU-resident expert prefetch.
        // Computes predicted routing logits from the pre-attention residual stream so predicted
        // cache misses can stream over PCIe concurrently with DeltaNet / FlashKV Attention!
        if (!is_mtp && n_tokens == 1 && lctx.gpu_expert_cache.active && !lctx.cparams.warmup &&
            !llm_lora_touches_any(lctx, {layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_up_gate_exps}) && !lctx.moe_cache &&
            il >= 0 && (size_t) il < lctx.gpu_expert_cache.layers.size() &&
            lctx.gpu_expert_cache.layers[(size_t) il].device >= 0 &&
            lctx.gpu_expert_cache.layers[(size_t) il].n_slots >= (uint32_t) n_expert_used &&
            lctx.gpu_expert_cache.layers[(size_t) il].n_slots < (uint32_t) n_expert &&
            layer.ffn_gate_inp != nullptr &&
            layer.ffn_gate_inp->buffer != nullptr &&
            !ggml_backend_buffer_is_host(layer.ffn_gate_inp->buffer) &&
            layer.qwen4exp_hc_ffn_norm != nullptr &&
            layer.qwen4exp_hc_ffn_down != nullptr &&
            layer.qwen4exp_hc_ffn_up != nullptr) {
            // -1 = auto (full-attn layers when large experts >= 2 MiB & constrained < 30% coverage),
            //  0 = off, 1 = all layers, 2 = probe, 3 = full-attention layers only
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
            const bool auto_profitable =
                (is_full_attn && ge_lay.bytes_per_slot >= (2ULL << 20) &&
                 (ge_lay.n_slots * 100u < (uint32_t) n_expert * 30u)) ||
                (!is_full_attn && ge_lay.bytes_per_slot >= (2ULL << 20) &&
                 (ge_lay.n_slots * 100u < (uint32_t) n_expert * 25u));
            const bool layer_want_la = (lookahead_mode == 1 || lookahead_mode == 2) ||
                                       (lookahead_mode == 3 && is_full_attn) ||
                                       (lookahead_mode == -1 && auto_profitable);
            if (layer_want_la) {
                static const bool full_gr = []() {
                    const char * e = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_FULL_GR");
                    if (!e || !e[0]) return true; // hc_ffn GR boosts Qwen4 lookahead precision from 26.5% -> 66.8-70.3%
                    return std::strcmp(e, "0") != 0;
                }();
                ggml_tensor * pred_in = attn_gr.mixed_input;
                if (full_gr) {
                    const auto pred_gr = qwen4exp_build_gated_residual(ctx0, hidden,
                            layer.qwen4exp_hc_ffn_norm, layer.qwen4exp_hc_ffn_down,
                            layer.qwen4exp_hc_ffn_up, nullptr,
                            hidden_size, stream_count, hparams.f_norm_rms_eps);
                    pred_in = pred_gr.mixed_input;
                }
                ggml_tensor * pred_logits = llm_build_lora_mm(
                        lctx, ctx0, layer.ffn_gate_inp, pred_in);
                ggml_build_forward_expand(gf, pred_logits);
                // Adaptive max_pf hint (passed via ids_row_stride_elems): wider PCIe window on
                // Full-Attention layers (especially at long context), conservative 1 on fast DeltaNet.
                const uint32_t adaptive_pf = is_full_attn
                    ? (n_kv > 32768 ? 3u : 2u)
                    : 1u;
                ggml_gpu_expert_step pf_step = {};
                pf_step.cache                = lctx.gpu_expert_cache.handle;
                pf_step.layer_idx            = il;
                pf_step.device               = lctx.gpu_expert_cache.layers[(size_t) il].device;
                pf_step.n_expert_used        = (uint32_t) n_expert_used;
                pf_step.n_tokens             = 1u;
                pf_step.ids_row_stride_elems = adaptive_pf;
                pf_step.mode                 = GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD;
                pf_step.ids_tensor           = pred_logits;
                pf_step.route_ready_node     = pred_logits;
                lctx.gpu_expert_steps.push_back(pf_step);
            }
        }

        ggml_tensor * block_output = nullptr;
        if (hparams.is_recurrent(il)) {
            if ((mhc_is_prelude || mhc_active_loops > 0) && il >= mhc_loop_start && il < mhc_loop_end &&
                n_tokens == 1 && delta->batch_shares_one_seq()) {
                // Capture pre-step conv_state BEFORE Loop-0 updates s_l[il] so Loop-1+ runs exact ssm_conv1d!
                ggml_tensor * conv_snap = delta->snapshot_qwen4exp_conv_state(ctx0, gf, il);
                mhc_loop_conv_pre[(size_t) il] = conv_snap;
                if (mhc_is_prelude && conv_snap != nullptr) {
                    const int32_t core_idx = il - mhc_loop_start;
                    if (core_idx >= 0 && (size_t) core_idx < mhc_scratch->conv_pre.size() &&
                        mhc_scratch->conv_pre[(size_t) core_idx] != nullptr) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_snap, mhc_scratch->conv_pre[(size_t) core_idx]));
                    }
                }
            }
            if (mhc_loop_ro_commit && n_tokens == 1 && delta->batch_shares_one_seq()) {
                block_output = delta->build_qwen4exp_attn_linear_readonly(
                        ctx0, gf, attn_gr.mixed_input, il, cb, nullptr);
            } else {
                block_output = delta->build_qwen4exp_attn_linear(
                        ctx0, gf, attn_gr.mixed_input, nullptr, il, cb, ple_prefix_states, mhc_loop_ro_commit);
            }
            if (mhc_active_loops > 0 && il >= mhc_loop_start && il < mhc_loop_end) {
                mhc_loop_gdn_out_0[(size_t) il] = block_output;
            }
        } else if (lastkv != nullptr && lastkv->is_consumer(il)) {
            block_output = build_lastkv_consumer_attn(il, attn_gr.mixed_input, mhc_loop_ro_commit);
        } else {
            const int64_t ratio = hparams.qwen4exp_compress_ratios[il];
            GGML_ASSERT(ratio == qsa_ratio && ratio > 0);
            const char * arithmetic_policy = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
            const auto indexer_precision = arithmetic_policy && std::strcmp(arithmetic_policy, "1") == 0
                ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
            ggml_tensor * raw_key = llm_build_lora_mm(
                    lctx, ctx0, layer.qwen4exp_indexer_k_proj, attn_gr.mixed_input, indexer_precision);
            cb(raw_key, "qwen4exp_indexer_key", il);

            const bool layer_kp_only = qwen4exp_kp_only_mode &&
                    (size_t) il < kv_self.kp_l.size() && kv_self.kp_l[il] != nullptr &&
                    (size_t) il < kv_self.kr_tail_l.size() && kv_self.kr_tail_l[il] != nullptr;
            qwen4exp_qsa_cache_result cached = {};
            if (!mhc_loop_ro_commit) {
                if (layer_kp_only) {
                    ggml_tensor * kp_cache   = kv_self.kp_l[il];
                    ggml_tensor * tail_cache = kv_self.kr_tail_l[il];
                    const int64_t tail_base  = worst_case ? 0 : int64_t(kv_self.qwen4exp_kp_tail_base);
                    const int64_t pending    = worst_case ? 0 : std::max<int64_t>(0, int64_t(kv_head) - tail_base);
                    if (qwen4exp_gpu_sparse_decode) {
                        GGML_ASSERT(pending >= 0 && pending + n_tokens <= tail_cache->ne[1]);
                        ggml_tensor * dst_tail = ggml_view_2d(ctx0, tail_cache,
                                tail_cache->ne[0], n_tokens, tail_cache->nb[1],
                                size_t(pending) * tail_cache->nb[1]);
                        ggml_tensor * write = ggml_cpy(ctx0, raw_key, dst_tail);
                        if ((size_t) il < lctx.dsa_cache_copies.size()) {
                            lctx.dsa_cache_copies[il].cpy  = write;
                            lctx.dsa_cache_copies[il].step = tail_cache->nb[1];
                        }
                        ggml_build_forward_expand(gf, write);
                    } else {
                        GGML_ASSERT(!lctx.qwen4exp_attention_inputs.empty());
                        const auto & input0 = lctx.qwen4exp_attention_inputs[0];
                        const int64_t total_raw    = pending + n_tokens;
                        const int64_t n_new_blocks = total_raw / ratio;
                        const int64_t n_new_tail   = total_raw % ratio;
                        const int64_t first_block  = tail_base / ratio;

                        if (n_new_blocks > 0) {
                            ggml_tensor * src_keys = raw_key;
                            if (pending > 0) {
                                GGML_ASSERT(pending <= tail_cache->ne[1]);
                                ggml_tensor * prev_tail = ggml_view_2d(ctx0, tail_cache,
                                        tail_cache->ne[0], pending, tail_cache->nb[1], 0);
                                if (prev_tail->type != raw_key->type) {
                                    prev_tail = ggml_cast(ctx0, prev_tail, raw_key->type);
                                }
                                src_keys = ggml_concat(ctx0, prev_tail, raw_key, 1);
                            }
                            GGML_ASSERT(input0.block_pos && first_block + n_new_blocks <= input0.block_pos->ne[0]);
                            GGML_ASSERT(first_block + n_new_blocks <= kp_cache->ne[1]);
                            ggml_tensor * new_bk = qwen4exp_build_qsa_pooled_keys(ctx0,
                                    src_keys, layer.qwen4exp_indexer_k_norm,
                                    ratio, n_new_blocks, hparams.f_norm_rms_eps);
                            new_bk = ggml_reshape_3d(ctx0, new_bk, hparams.indexer_head_size, 1, n_new_blocks);
                            ggml_tensor * new_bp = ggml_view_1d(ctx0, input0.block_pos,
                                    n_new_blocks, size_t(first_block) * input0.block_pos->nb[0]);
                            new_bk = qwen4exp_build_qsa_rope(ctx0, new_bk, new_bp, n_rot,
                                    n_ctx_orig, freq_base, freq_scale,
                                    ext_factor, attn_factor, beta_fast, beta_slow);
                            new_bk = ggml_reshape_2d(ctx0, new_bk, hparams.indexer_head_size, n_new_blocks);
                            ggml_tensor * kp_dst = ggml_view_2d(ctx0, kp_cache,
                                    kp_cache->ne[0], n_new_blocks, kp_cache->nb[1],
                                    size_t(first_block) * kp_cache->nb[1]);
                            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_bk, kp_dst));

                            if (n_new_tail > 0) {
                                ggml_tensor * tail_src = n_new_tail <= n_tokens
                                        ? ggml_view_2d(ctx0, raw_key, raw_key->ne[0], n_new_tail, raw_key->nb[1],
                                                size_t(n_tokens - n_new_tail) * raw_key->nb[1])
                                        : ggml_view_2d(ctx0, src_keys, src_keys->ne[0], n_new_tail, src_keys->nb[1],
                                                size_t(n_new_blocks * ratio) * src_keys->nb[1]);
                                ggml_tensor * tail_dst = ggml_view_2d(ctx0, tail_cache,
                                        tail_cache->ne[0], n_new_tail, tail_cache->nb[1], 0);
                                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail_src, tail_dst));
                            }
                        } else if (n_tokens > 0) {
                            GGML_ASSERT(pending + n_tokens <= tail_cache->ne[1]);
                            ggml_tensor * tail_dst = ggml_view_2d(ctx0, tail_cache,
                                    tail_cache->ne[0], n_tokens, tail_cache->nb[1],
                                    size_t(pending) * tail_cache->nb[1]);
                            ggml_build_forward_expand(gf, ggml_cpy(ctx0, raw_key, tail_dst));
                        }
                        lctx.qwen4exp_kp_graph_non_sparse = true;
                        if (!worst_case) {
                            lctx.qwen4exp_kp_pending_tail_base = uint32_t(tail_base + n_new_blocks * ratio);
                            lctx.qwen4exp_kp_pending_commit    = true;
                        }
                    }
                } else {
                    GGML_ASSERT((size_t) il < kv_self.kr_l.size() && kv_self.kr_l[il]);
                    cached = qwen4exp_build_qsa_cached_keys(
                            ctx0, raw_key, kv_self.kr_l[il], kv_head, n_kv);
                    if ((size_t) il < lctx.dsa_cache_copies.size()) {
                        lctx.dsa_cache_copies[il].cpy = cached.write;
                        lctx.dsa_cache_copies[il].step = kv_self.kr_l[il]->nb[1];
                    }
                    ggml_build_forward_expand(gf, cached.write);
                }
            } else if (!layer_kp_only) {
                GGML_ASSERT((size_t) il < kv_self.kr_l.size() && kv_self.kr_l[il]);
                cached.cached_keys = ggml_view_2d(ctx0, kv_self.kr_l[il],
                        kv_self.kr_l[il]->ne[0], n_kv, kv_self.kr_l[il]->nb[1], 0);
            }

            // Hoist QSA indexer_q_proj + RMSNorm + RoPE ONCE across all sequences whenever
            // any sequence needs QSA top-k block selection (> indexer_top_k tokens).
            ggml_tensor * batched_index_query = nullptr;
            if (lctx.qwen4exp_attention_inputs.size() > 1 && lctx.cparams.cb_eval == nullptr) {
                bool any_need_sel = false;
                for (const auto & inp : lctx.qwen4exp_attention_inputs) {
                    const int64_t cb_n = inp.key_count / ratio;
                    if (cb_n > 0 && cb_n > (hparams.indexer_top_k / ratio)) {
                        any_need_sel = true;
                        break;
                    }
                }
                if (any_need_sel) {
                    batched_index_query = llm_build_lora_mm(
                            lctx, ctx0, layer.qwen4exp_indexer_q_proj, attn_gr.mixed_input, indexer_precision);
                    cb(batched_index_query, "qwen4exp_indexer_query", il);
                    batched_index_query = ggml_reshape_3d(ctx0, batched_index_query,
                            hparams.indexer_head_size, hparams.indexer_n_head, n_tokens);
                    batched_index_query = llm_build_norm(ctx0, batched_index_query, hparams,
                            layer.qwen4exp_indexer_q_norm, nullptr, LLM_NORM_RMS, cb, il);
                    batched_index_query = qwen4exp_build_qsa_rope(ctx0, batched_index_query, inp_pos, n_rot,
                            n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow);
                }
            }

            for (auto & input : lctx.qwen4exp_attention_inputs) {
                const int64_t sequence_keys = input.key_count;
                const int64_t sequence_queries = input.query_count;
                ggml_tensor * KQ_mask = input.causal_mask;
                ggml_tensor * sparse_mask = KQ_mask;
                const int64_t complete_blocks = sequence_keys / ratio;
                const bool need_qsa_selection =
                    complete_blocks > (hparams.indexer_top_k / ratio) || lctx.cparams.cb_eval != nullptr;
                if (complete_blocks > 0 && need_qsa_selection) {
                    ggml_tensor * block_keys = nullptr;
                    if (layer_kp_only) {
                        GGML_ASSERT(input.identity_order && complete_blocks <= kv_self.kp_l[il]->ne[1]);
                        input.uses_identity_order = true;
                        block_keys = ggml_view_2d(ctx0, kv_self.kp_l[il],
                                hparams.indexer_head_size, complete_blocks, kv_self.kp_l[il]->nb[1], 0);
                    } else {
                        ggml_tensor * ordered_keys = nullptr;
                        if (input.identity_order && sequence_keys <= cached.cached_keys->ne[1]) {
                            input.uses_identity_order = true;
                            ordered_keys = ggml_view_2d(ctx0, cached.cached_keys,
                                    cached.cached_keys->ne[0], sequence_keys, cached.cached_keys->nb[1], 0);
                        } else {
                            auto * ids = ggml_view_2d(ctx0, input.rows, sequence_keys, 1, input.rows->nb[1], 0);
                            ordered_keys = qwen4exp_build_cache_rows(ctx0, cached.cached_keys, ids);
                        }
                        GGML_ASSERT(input.block_pos &&
                                input.block_end && input.block_map);
                        ggml_tensor * block_pos = input.block_pos;
                        block_keys = qwen4exp_build_qsa_pooled_keys(ctx0,
                                ordered_keys, layer.qwen4exp_indexer_k_norm,
                                ratio, complete_blocks, hparams.f_norm_rms_eps);
                        block_keys = ggml_reshape_3d(ctx0, block_keys,
                                hparams.indexer_head_size, 1, complete_blocks);
                        block_keys = qwen4exp_build_qsa_rope(ctx0, block_keys, block_pos, n_rot,
                                n_ctx_orig, freq_base, freq_scale,
                                ext_factor, attn_factor, beta_fast, beta_slow);
                        block_keys = ggml_reshape_2d(ctx0, block_keys,
                                hparams.indexer_head_size, complete_blocks);
                    }

                    ggml_tensor * index_query = nullptr;
                    if (batched_index_query != nullptr) {
                        index_query = ggml_view_3d(ctx0, batched_index_query,
                                hparams.indexer_head_size, hparams.indexer_n_head, sequence_queries,
                                batched_index_query->nb[1], batched_index_query->nb[2],
                                size_t(input.first_query) * batched_index_query->nb[2]);
                    } else {
                        index_query = llm_build_lora_mm(
                                lctx, ctx0, layer.qwen4exp_indexer_q_proj, ggml_view_2d(ctx0, attn_gr.mixed_input,
                                    attn_gr.mixed_input->ne[0], sequence_queries, attn_gr.mixed_input->nb[1],
                                    input.first_query * attn_gr.mixed_input->nb[1]), indexer_precision);
                        cb(index_query, "qwen4exp_indexer_query", il);
                        index_query = ggml_reshape_3d(ctx0, index_query,
                                hparams.indexer_head_size, hparams.indexer_n_head, sequence_queries);
                        index_query = llm_build_norm(ctx0, index_query, hparams,
                                layer.qwen4exp_indexer_q_norm, nullptr, LLM_NORM_RMS, cb, il);
                        ggml_tensor * text_pos = ggml_view_1d(ctx0, inp_pos, sequence_queries, input.first_query * inp_pos->nb[0]);
                        index_query = qwen4exp_build_qsa_rope(ctx0, index_query, text_pos, n_rot,
                                n_ctx_orig, freq_base, freq_scale,
                                ext_factor, attn_factor, beta_fast, beta_slow);
                    }

                    const int64_t selected_blocks = std::min<int64_t>(
                            hparams.indexer_top_k / ratio, complete_blocks);
                    ggml_tensor * top_blocks = nullptr;
                    if (input.use_compact_mask &&
                        (!input.block_mask || input.block_mask->ne[0] != complete_blocks || input.block_mask->ne[1] != sequence_queries)) {
                        top_blocks = qwen4exp_build_qsa_top_blocks_compact(ctx0, gf,
                                index_query, block_keys, input.n_visible_blocks, selected_blocks);
                    } else {
                        ggml_tensor * block_mask = input.block_mask;
                        if (!block_mask || block_mask->ne[0] != complete_blocks || block_mask->ne[1] != sequence_queries) {
                            ggml_tensor * block_ends = input.block_end;
                            ggml_tensor * mask_transposed = ggml_cont(ctx0, ggml_transpose(ctx0, KQ_mask));
                            block_mask = ggml_get_rows(ctx0, mask_transposed, block_ends);
                            block_mask = ggml_cont(ctx0, ggml_transpose(ctx0, block_mask));
                            block_mask = ggml_view_2d(ctx0, block_mask, complete_blocks, sequence_queries,
                                    block_mask->nb[1], 0);
                            if (block_mask->type != GGML_TYPE_F32) {
                                block_mask = ggml_cast(ctx0, block_mask, GGML_TYPE_F32);
                            }
                            input.block_mask = block_mask;
                        }
                        if (block_keys->type != GGML_TYPE_F32) {
                            block_keys = ggml_cast(ctx0, block_keys, GGML_TYPE_F32);
                        }
                        const auto selection = qwen4exp_build_qsa_top_blocks(ctx0,
                                index_query, block_keys, block_mask, selected_blocks);
                        top_blocks = selection.top_blocks;
                    }
                    ggml_tensor * selected_tokens = qwen4exp_build_qsa_block_token_indices(
                            ctx0, top_blocks, input.block_map);
                    if (input.use_compact_mask) {
                        ggml_tensor * all_tokens = ggml_concat(ctx0, selected_tokens, input.tail, 0);
                        const int64_t kv_idx_cols = input.direct_phys_kv_idx && input.phys_kv_idx_cols > 0
                                ? (int64_t) input.phys_kv_idx_cols
                                : GGML_PAD(all_tokens->ne[0], 256);
                        ggml_tensor * kv_idx = nullptr;
                        if (input.direct_phys_kv_idx) {
                            ggml_tensor * phys_rows_1d = ggml_view_1d(ctx0, input.rows, sequence_keys, 0);
                            kv_idx = ggml_indexer_mask_to_index_remap(
                                    ctx0, input.n_visible, all_tokens, phys_rows_1d, (int) kv_idx_cols);
                            input.layer_kv_idx_is_physical[il] = 1;
                        } else {
                            kv_idx = ggml_indexer_mask_to_index(
                                    ctx0, input.n_visible, all_tokens, (int) kv_idx_cols);
                            input.layer_kv_idx_is_physical[il] = 0;
                        }
                        cb(top_blocks, "qwen4exp_qsa_top_blocks", il);
                        ggml_build_forward_expand(gf, kv_idx);
                        input.layer_kv_idx[il] = kv_idx;
                        input.layer_masks[il]  = nullptr;
                        continue;
                    }
                    if (selected_tokens->ne[0] + input.tail->ne[0] <= sequence_keys) {
                        ggml_tensor * all_tokens = ggml_concat(ctx0, selected_tokens, input.tail, 0);
                        ggml_tensor * base_mask = (flash_attn && KQ_mask->type != GGML_TYPE_F16)
                                ? ggml_cast(ctx0, KQ_mask, GGML_TYPE_F16) : KQ_mask;
                        sparse_mask = qwen4exp_build_qsa_sparse_mask(ctx0, base_mask, all_tokens);
                        if (!flash_attn) {
                            sparse_mask = ggml_view_2d(ctx0, sparse_mask,
                                    sequence_keys, sequence_queries, sparse_mask->nb[1], 0);
                        }
                    } else {
                        ggml_tensor * selected_mask = qwen4exp_build_qsa_sparse_mask(
                                ctx0, KQ_mask, selected_tokens);
                        ggml_tensor * tail_mask = qwen4exp_build_qsa_sparse_mask(
                                ctx0, KQ_mask, input.tail);
                        selected_mask = ggml_view_2d(ctx0, selected_mask,
                                sequence_keys, sequence_queries, selected_mask->nb[1], 0);
                        tail_mask = ggml_view_2d(ctx0, tail_mask,
                                sequence_keys, sequence_queries, tail_mask->nb[1], 0);
                        sparse_mask = qwen4exp_build_qsa_mask_union(ctx0,
                                selected_mask, tail_mask, input.tail_enabled);
                        if (flash_attn) {
                            ggml_tensor * fa_base = KQ_mask->type == GGML_TYPE_F16
                                    ? KQ_mask : ggml_cast(ctx0, KQ_mask, GGML_TYPE_F16);
                            sparse_mask = build_deepseek2_dsa_fa_mask(sparse_mask, fa_base);
                        }
                    }
                    cb(top_blocks, "qwen4exp_qsa_top_blocks", il);
                    cb(sparse_mask, "qwen4exp_qsa_sparse_mask", il);
                } else if (!flash_attn && sparse_mask->ne[1] != sequence_queries) {
                    sparse_mask = ggml_view_2d(ctx0, sparse_mask,
                            sequence_keys, sequence_queries, sparse_mask->nb[1], 0);
                }

                if (input.use_compact_mask) {
                    if (input.direct_phys_kv_idx) {
                        input.layer_kv_idx[il] = lctx.inp_qwen4exp_phys_kv_idx != nullptr
                                ? lctx.inp_qwen4exp_phys_kv_idx
                                : input.phys_kv_idx;
                        input.layer_masks[il]  = nullptr;
                        input.layer_kv_idx_is_physical[il] = 1;
                    } else {
                        input.layer_kv_idx[il] = nullptr;
                        input.layer_masks[il]  = input.n_visible;
                        input.layer_kv_idx_is_physical[il] = 0;
                    }
                    continue;
                }
                if (flash_attn && sparse_mask->type != GGML_TYPE_F16) sparse_mask = ggml_cast(ctx0, sparse_mask, GGML_TYPE_F16);
                // Expand sparse_mask before build_std_attention so indexer temporaries are freed
                // before ordered_k/ordered_v cache rows are allocated.
                ggml_build_forward_expand(gf, sparse_mask);
                input.layer_masks[il] = sparse_mask;
            }

            // Persist QSA sparse indices / mask for core layers during gf_prelude so gf_loop_step reuses them read-only!
            if (mhc_is_prelude && il >= mhc_loop_start && il < mhc_loop_end && !lctx.qwen4exp_attention_inputs.empty()) {
                const int32_t core_idx = il - mhc_loop_start;
                const auto & inp0 = lctx.qwen4exp_attention_inputs[0];
                if (core_idx >= 0 && (size_t) core_idx < mhc_scratch->qsa_kv_idx_cols.size()) {
                    if (inp0.use_compact_mask) {
                        mhc_scratch->qsa_mask_active[(size_t) core_idx] = false;
                        ggml_tensor * src_idx = (il < (int) inp0.layer_kv_idx.size()) ? inp0.layer_kv_idx[il] : nullptr;
                        ggml_tensor * dst_base = (size_t) core_idx < mhc_scratch->qsa_kv_idx.size()
                            ? mhc_scratch->qsa_kv_idx[(size_t) core_idx] : nullptr;
                        if (src_idx != nullptr && dst_base != nullptr && src_idx->ne[0] <= dst_base->ne[0] && src_idx->ne[1] == 1) {
                            ggml_tensor * dst_idx = ggml_view_2d(ctx0, dst_base, src_idx->ne[0], 1, dst_base->nb[1], 0);
                            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src_idx, dst_idx));
                            mhc_scratch->qsa_kv_idx_cols[(size_t) core_idx] = src_idx->ne[0];
                        } else {
                            mhc_scratch->qsa_kv_idx_cols[(size_t) core_idx] = 0;
                        }
                    } else {
                        mhc_scratch->qsa_kv_idx_cols[(size_t) core_idx] = 0;
                        ggml_tensor * src_m = (il < (int) inp0.layer_masks.size()) ? inp0.layer_masks[il] : nullptr;
                        const bool is_sparse_custom = src_m != nullptr &&
                            src_m != inp0.causal_mask && src_m->view_src != inp0.causal_mask;
                        if (is_sparse_custom) {
                            ggml_backend_buffer_type_t mbuft = (layer.wq && layer.wq->buffer)
                                ? ggml_backend_buffer_get_type(layer.wq->buffer) : nullptr;
                            ggml_tensor * dst_m = mhc_scratch->ensure_qsa_mask(
                                    core_idx, mbuft, src_m->type, src_m->ne[0], src_m->ne[1]);
                            if (dst_m != nullptr) {
                                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src_m, dst_m));
                                mhc_scratch->qsa_mask_active[(size_t) core_idx] = true;
                            } else {
                                mhc_scratch->qsa_mask_active[(size_t) core_idx] = false;
                            }
                        } else {
                            mhc_scratch->qsa_mask_active[(size_t) core_idx] = false;
                        }
                    }
                }
            }

            const float kq_scale = hparams.f_attention_scale == 0.0f
                ? 1.0f / sqrtf(float(hparams.n_embd_head_k(il)))
                : hparams.f_attention_scale;
            ggml_tensor * text_pos = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
            block_output = build_std_attention(gf, nullptr, attn_gr.mixed_input,
                    text_pos, nullptr, nullptr, KQ_mask, nullptr, nullptr,
                    kq_scale, 0.0f, 0, il, true, false, false, false, false,
                    nullptr, -1, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, mhc_loop_ro_commit);
        }
        cb(block_output, "qwen4exp_attn_output", il);
        hidden = qwen4exp_build_stream_injection(ctx0, attn_gr.hyper_input,
                block_output, attn_gr.injection_weights, hidden_size, stream_count);
        cb(hidden, "qwen4exp_attn_residual", il);

        const auto ffn_gr = qwen4exp_build_gated_residual(ctx0, hidden,
                layer.qwen4exp_hc_ffn_norm, layer.qwen4exp_hc_ffn_down,
                layer.qwen4exp_hc_ffn_up, layer.qwen4exp_hc_ffn_inject,
                hidden_size, stream_count, hparams.f_norm_rms_eps);
        cb(ffn_gr.mixed_input, "qwen4exp_ffn_input", il);
        if (mhc_loop_is_v2 && il >= mhc_loop_start && il < mhc_loop_end) {
            mhc_loop_x_prev[(size_t) il] = ffn_gr.mixed_input;
            if (mhc_is_prelude) {
                const int32_t core_idx = il - mhc_loop_start;
                if (core_idx >= 0 && (size_t) core_idx < mhc_scratch->x_prev.size() &&
                    mhc_scratch->x_prev[(size_t) core_idx] != nullptr) {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ffn_gr.mixed_input, mhc_scratch->x_prev[(size_t) core_idx]));
                }
            }
        }
        const auto [layer_n_expert, layer_n_expert_used] = get_layer_moe_counts(il, layer, is_mtp);
        block_output = llm_build_std_moe_ffn(ctx0, lctx, nullptr, ffn_gr.mixed_input,
                layer.ffn_gate_inp, nullptr,
                layer.ffn_up_exps, nullptr, layer.ffn_gate_exps, nullptr,
                layer.ffn_down_exps, nullptr, nullptr,
                layer.ffn_up_shexp, nullptr, layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr, layer_n_expert, layer_n_expert_used,
                LLM_FFN_SILU, true, false, 0.0f,
                LLM_EXPERT_GATING_FUNC_SOFTMAX, LLM_FFN_SILU,
                cb, il, gf, false, nullptr, nullptr, layer.ffn_gate_inp_shexp);
        cb(block_output, "qwen4exp_ffn_output", il);
        hidden = qwen4exp_build_stream_injection(ctx0, ffn_gr.hyper_input,
                block_output, ffn_gr.injection_weights, hidden_size, stream_count);
        cb(hidden, "qwen4exp_layer_output", il);
        ggml_build_forward_expand(gf, hidden);

        // ESE mHC-LoopMoE: Zero-KV-Growth Latent Refinement Core
        if (mhc_loop_cfg_valid && il == mhc_loop_end - 1) {
            if (mhc_is_prelude) {
                // Graph 1 (`gf_prelude`) ends right after core layer `end_layer - 1`:
                // save h_0 into scratch.h_cur, evaluate HaltHead -> lambda_0, and return!
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, hidden, mhc_scratch->h_cur));
                if (loop_adp != nullptr && loop_adp->has_halt_head()) {
                    ggml_tensor * halt_prob = llama_mhc_loop_build_halt_head(
                            ctx0, *loop_adp, hidden, mhc_loop_h_in_0);
                    cb(halt_prob, "mhc_loop_halt_out", il);
                    ggml_set_output(halt_prob);
                    ggml_build_forward_expand(gf, halt_prob);
                    lctx.mhc_loop.pass.halt_out_tensor = halt_prob;
                }
                return gf;
            }
            if (mhc_loop_is_v2) {
                // Inline v2 fallback (used for n_tokens > 1 with --loop-prefill or when split is disabled).
                ggml_tensor * loop_h_0     = hidden;
                ggml_tensor * loop_h_prev  = loop_h_0;
                ggml_tensor * loop_h_prev2 = mhc_loop_h_in_0;
                ggml_tensor * halt_0       = nullptr;
                const bool v2_inline_auto =
                    lctx.mhc_loop.pass.emit_gate_probe &&
                    loop_cfg.gate_mode == llama_mhc_loop_gate_mode::AUTO &&
                    loop_adp->has_halt_head();
                if (v2_inline_auto) {
                    halt_0 = llama_mhc_loop_build_halt_head(ctx0, *loop_adp, loop_h_0, mhc_loop_h_in_0);
                    cb(halt_0, "mhc_loop_halt_out", il);
                    ggml_set_output(halt_0);
                    ggml_build_forward_expand(gf, halt_0);
                    lctx.mhc_loop.pass.halt_out_tensor = halt_0;
                }
                if (mhc_active_loops > 0 && mhc_loop_h_in_0 != nullptr) {
                    ggml_tensor * selected_h = loop_h_0;
                    ggml_tensor * cum_halt   = halt_0;
                    ggml_tensor * surv       = v2_inline_auto ? ggml_scale_bias(ctx0, halt_0, -1.0f, 1.0f) : nullptr;
                    ggml_tensor * halted     = v2_inline_auto
                        ? ggml_clamp(ctx0, ggml_scale(ctx0, ggml_scale_bias(ctx0, cum_halt, 1.0f, -loop_cfg.halt_threshold), 1.0e6f), 0.0f, 1.0f)
                        : nullptr;
                    for (int32_t r = 0; r < mhc_active_loops; ++r) {
                        hidden = llama_mhc_loop_build_bridge_v2(ctx0, *loop_adp, mhc_loop_h_in_0, loop_h_prev, loop_h_prev2);
                        cb(hidden, "mhc_loop_bridge_v2_out", mhc_loop_start);
                        for (int il_r = mhc_loop_start; il_r < mhc_loop_end; ++il_r) {
                            const auto & lyr = model.layers[il_r];
                            const auto * lw  = loop_adp->layer_weights(il_r);
                            const auto attn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                                    lyr.qwen4exp_hc_attn_norm, lyr.qwen4exp_hc_attn_down,
                                    lyr.qwen4exp_hc_attn_up, lyr.qwen4exp_hc_attn_inject,
                                    hidden_size, stream_count, hparams.f_norm_rms_eps);
                            ggml_tensor * attn_in_r = attn_gr_r.mixed_input;
                            if (lw && lw->attn_embd_v2 != nullptr) {
                                attn_in_r = ggml_add(ctx0, attn_in_r, lw->attn_embd_v2);
                            }
                            ggml_tensor * attn_out_r = nullptr;
                            if (hparams.is_recurrent(il_r)) {
                                if (n_tokens == 1 && delta->batch_shares_one_seq()) {
                                    attn_out_r = delta->build_qwen4exp_attn_linear_readonly(
                                            ctx0, gf, attn_in_r, il_r, cb, mhc_loop_conv_pre[(size_t) il_r]);
                                } else if (mhc_loop_gdn_out_0[(size_t) il_r] != nullptr) {
                                    attn_out_r = mhc_loop_gdn_out_0[(size_t) il_r];
                                } else {
                                    attn_out_r = delta->build_qwen4exp_attn_linear(
                                            ctx0, gf, attn_in_r, nullptr, il_r, cb, nullptr, true);
                                }
                            } else if (lastkv != nullptr && lastkv->is_consumer(il_r)) {
                                attn_out_r = build_lastkv_consumer_attn(il_r, attn_in_r, /*read_only=*/true);
                            } else {
                                const float kq_scale_r = hparams.f_attention_scale == 0.0f
                                    ? 1.0f / sqrtf(float(hparams.n_embd_head_k(il_r)))
                                    : hparams.f_attention_scale;
                                ggml_tensor * text_pos_r = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
                                attn_out_r = build_std_attention(gf, nullptr, attn_in_r,
                                        text_pos_r, nullptr, nullptr, KQ_mask, nullptr, nullptr,
                                        kq_scale_r, 0.0f, 0, il_r, true, false, false, false, false,
                                        nullptr, -1, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, true);
                            }
                            if (lw && lw->attn_wo_lora_a && lw->attn_wo_lora_b) {
                                attn_out_r = llama_mhc_loop_apply_lora(ctx0, attn_out_r, attn_in_r,
                                        lw->attn_wo_lora_a, lw->attn_wo_lora_b, lw->lora_scale);
                            }
                            hidden = qwen4exp_build_stream_injection(ctx0, attn_gr_r.hyper_input,
                                    attn_out_r, attn_gr_r.injection_weights, hidden_size, stream_count);

                            const auto ffn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                                    lyr.qwen4exp_hc_ffn_norm, lyr.qwen4exp_hc_ffn_down,
                                    lyr.qwen4exp_hc_ffn_up, lyr.qwen4exp_hc_ffn_inject,
                                    hidden_size, stream_count, hparams.f_norm_rms_eps);
                            ggml_tensor * ffn_in_r = ffn_gr_r.mixed_input;
                            if (lw && lw->ffn_embd_v2 != nullptr) {
                                ffn_in_r = ggml_add(ctx0, ffn_in_r, lw->ffn_embd_v2);
                            }
                            ggml_tensor * router_delta = llama_mhc_loop_build_router_delta(
                                    ctx0, *loop_adp, il_r, ffn_in_r, mhc_loop_x_prev[(size_t) il_r]);
                            const auto [l_n_exp_r2, l_k_r2] = get_layer_moe_counts(il_r, lyr, false);
                            ggml_tensor * ffn_out_r = llm_build_std_moe_ffn(ctx0, lctx, nullptr, ffn_in_r,
                                    lyr.ffn_gate_inp, router_delta,
                                    lyr.ffn_up_exps, nullptr, lyr.ffn_gate_exps, nullptr,
                                    lyr.ffn_down_exps, nullptr, nullptr,
                                    lyr.ffn_up_shexp, nullptr, lyr.ffn_gate_shexp, nullptr,
                                    lyr.ffn_down_shexp, nullptr, l_n_exp_r2, l_k_r2,
                                    LLM_FFN_SILU, true, false, 0.0f,
                                    LLM_EXPERT_GATING_FUNC_SOFTMAX, LLM_FFN_SILU,
                                    cb, il_r, gf, false, nullptr, nullptr, lyr.ffn_gate_inp_shexp);
                            if (lw && lw->ffn_shexp_down_lora_a && lw->ffn_shexp_down_lora_b) {
                                ffn_out_r = llama_mhc_loop_apply_lora(ctx0, ffn_out_r, ffn_in_r,
                                        lw->ffn_shexp_down_lora_a, lw->ffn_shexp_down_lora_b, lw->lora_scale);
                            }
                            hidden = qwen4exp_build_stream_injection(ctx0, ffn_gr_r.hyper_input,
                                    ffn_out_r, ffn_gr_r.injection_weights, hidden_size, stream_count);
                            ggml_build_forward_expand(gf, hidden);
                            mhc_loop_x_prev[(size_t) il_r] = ffn_in_r;
                        }
                        if (v2_inline_auto) {
                            ggml_tensor * not_halted = ggml_scale_bias(ctx0, halted, -1.0f, 1.0f);
                            selected_h = ggml_add(ctx0, selected_h, ggml_mul(ctx0, ggml_sub(ctx0, hidden, selected_h), not_halted));
                            if (r + 1 < mhc_active_loops) {
                                ggml_tensor * lam_k = llama_mhc_loop_build_halt_head(ctx0, *loop_adp, hidden, loop_h_prev);
                                cum_halt = ggml_add(ctx0, cum_halt, ggml_mul(ctx0, surv, lam_k));
                                surv     = ggml_mul(ctx0, surv, ggml_scale_bias(ctx0, lam_k, -1.0f, 1.0f));
                                halted   = ggml_clamp(ctx0, ggml_scale(ctx0, ggml_scale_bias(ctx0, cum_halt, 1.0f, -loop_cfg.halt_threshold), 1.0e6f), 0.0f, 1.0f);
                            }
                        }
                        loop_h_prev2 = loop_h_prev;
                        loop_h_prev  = hidden;
                    }
                    if (v2_inline_auto) {
                        hidden = selected_h;
                        cb(hidden, "mhc_loop_gated_out", il);
                        ggml_build_forward_expand(gf, hidden);
                    }
                }
            } else {
            ggml_tensor * loop_h_0 = hidden;
            ggml_tensor * gate_prob = nullptr;
            if (lctx.mhc_loop.pass.emit_gate_probe && loop_adp != nullptr && loop_adp->has_gate_head()) {
                gate_prob = llama_mhc_loop_build_benefit_gate(
                        ctx0, loop_h_0, *loop_adp, loop_adp->rms_eps);
                cb(gate_prob, "mhc_loop_gate_out", il);
                ggml_set_output(gate_prob);
                ggml_build_forward_expand(gf, gate_prob);
                lctx.mhc_loop.pass.gate_out_tensor = gate_prob;
            }
            if (mhc_active_loops > 0 && mhc_loop_h_in_0 != nullptr) {
                ggml_tensor * loop_h_prev = loop_h_0;
                const float bridge_eps = loop_adp ? loop_adp->rms_eps : hparams.f_norm_rms_eps;
                for (int32_t r = 0; r < mhc_active_loops; ++r) {
                    const auto * br = loop_adp ? loop_adp->bridge_for_iter(r) : nullptr;
                    hidden = llama_mhc_loop_build_bridge(ctx0, mhc_loop_h_in_0, loop_h_prev,
                            br, loop_cfg.damped_beta, hidden_size, stream_count, bridge_eps);
                    cb(hidden, "mhc_loop_bridge_out", mhc_loop_start);
                    for (int il_r = mhc_loop_start; il_r < mhc_loop_end; ++il_r) {
                        const auto & lyr = model.layers[il_r];
                        const auto * lw  = loop_adp ? loop_adp->layer_weights(il_r) : nullptr;
                        // Skip PLE on r >= 1 (already injected in Loop-0; preserves PLE conv state).
                        const auto attn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                                lyr.qwen4exp_hc_attn_norm, lyr.qwen4exp_hc_attn_down,
                                lyr.qwen4exp_hc_attn_up, lyr.qwen4exp_hc_attn_inject,
                                hidden_size, stream_count, hparams.f_norm_rms_eps);
                        ggml_tensor * attn_in_r = attn_gr_r.mixed_input;
                        if (lw && (size_t) r < lw->attn_embd.size() && lw->attn_embd[(size_t) r] != nullptr) {
                            attn_in_r = ggml_add(ctx0, attn_in_r, lw->attn_embd[(size_t) r]);
                        }
                        ggml_tensor * attn_out_r = nullptr;
                        if (hparams.is_recurrent(il_r)) {
                            if (n_tokens == 1 && delta->batch_shares_one_seq()) {
                                // Pure associative read against Loop-0's committed S_t with exact pre-step conv1d!
                                attn_out_r = delta->build_qwen4exp_attn_linear_readonly(
                                        ctx0, gf, attn_in_r, il_r, cb, mhc_loop_conv_pre[(size_t) il_r]);
                            } else if (mhc_loop_gdn_out_0[(size_t) il_r] != nullptr) {
                                // Prefill / batched loop: preserve Loop-0 causal GDN output (0 future leakage)
                                attn_out_r = mhc_loop_gdn_out_0[(size_t) il_r];
                            } else {
                                attn_out_r = delta->build_qwen4exp_attn_linear(
                                        ctx0, gf, attn_in_r, nullptr, il_r, cb, nullptr, true);
                            }
                        } else if (lastkv != nullptr && lastkv->is_consumer(il_r)) {
                            attn_out_r = build_lastkv_consumer_attn(il_r, attn_in_r, /*read_only=*/true);
                        } else {
                            // Read-only QSA attention over Loop-0's committed KV + cached QSA sparse indices (0 KV writes!)
                            const float kq_scale_r = hparams.f_attention_scale == 0.0f
                                ? 1.0f / sqrtf(float(hparams.n_embd_head_k(il_r)))
                                : hparams.f_attention_scale;
                            ggml_tensor * text_pos_r = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
                            attn_out_r = build_std_attention(gf, nullptr, attn_in_r,
                                    text_pos_r, nullptr, nullptr, KQ_mask, nullptr, nullptr,
                                    kq_scale_r, 0.0f, 0, il_r, true, false, false, false, false,
                                    nullptr, -1, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, true);
                        }
                        if (lw && lw->attn_wo_lora_a && lw->attn_wo_lora_b) {
                            attn_out_r = llama_mhc_loop_apply_lora(ctx0, attn_out_r, attn_in_r,
                                    lw->attn_wo_lora_a, lw->attn_wo_lora_b, lw->lora_scale);
                        }
                        hidden = qwen4exp_build_stream_injection(ctx0, attn_gr_r.hyper_input,
                                attn_out_r, attn_gr_r.injection_weights, hidden_size, stream_count);

                        const auto ffn_gr_r = qwen4exp_build_gated_residual(ctx0, hidden,
                                lyr.qwen4exp_hc_ffn_norm, lyr.qwen4exp_hc_ffn_down,
                                lyr.qwen4exp_hc_ffn_up, lyr.qwen4exp_hc_ffn_inject,
                                hidden_size, stream_count, hparams.f_norm_rms_eps);
                        ggml_tensor * ffn_in_r = ffn_gr_r.mixed_input;
                        if (lw && (size_t) r < lw->ffn_embd.size() && lw->ffn_embd[(size_t) r] != nullptr) {
                            ffn_in_r = ggml_add(ctx0, ffn_in_r, lw->ffn_embd[(size_t) r]);
                        }
                        const auto [l_n_exp_r1, l_k_r1] = get_layer_moe_counts(il_r, lyr, false);
                        ggml_tensor * ffn_out_r = llm_build_std_moe_ffn(ctx0, lctx, nullptr, ffn_in_r,
                                lyr.ffn_gate_inp, nullptr,
                                lyr.ffn_up_exps, nullptr, lyr.ffn_gate_exps, nullptr,
                                lyr.ffn_down_exps, nullptr, nullptr,
                                lyr.ffn_up_shexp, nullptr, lyr.ffn_gate_shexp, nullptr,
                                lyr.ffn_down_shexp, nullptr, l_n_exp_r1, l_k_r1,
                                LLM_FFN_SILU, true, false, 0.0f,
                                LLM_EXPERT_GATING_FUNC_SOFTMAX, LLM_FFN_SILU,
                                cb, il_r, gf, false, nullptr, nullptr, lyr.ffn_gate_inp_shexp);
                        if (lw && lw->ffn_shexp_down_lora_a && lw->ffn_shexp_down_lora_b) {
                            ffn_out_r = llama_mhc_loop_apply_lora(ctx0, ffn_out_r, ffn_in_r,
                                    lw->ffn_shexp_down_lora_a, lw->ffn_shexp_down_lora_b, lw->lora_scale);
                        }
                        hidden = qwen4exp_build_stream_injection(ctx0, ffn_gr_r.hyper_input,
                                ffn_out_r, ffn_gr_r.injection_weights, hidden_size, stream_count);
                        ggml_build_forward_expand(gf, hidden);
                    }
                    loop_h_prev = hidden;
                }
                // In-graph Oracle Benefit-Gate hard selection (AUTO mode):
                // Keeps Loop-0 output bit-exact on easy tokens (gate_prob < thresh) and commits
                // refined Loop-r output on hard pivot tokens (gate_prob >= thresh) in ONE single pass!
                if (loop_cfg.gate_mode == llama_mhc_loop_gate_mode::AUTO && gate_prob != nullptr) {
                    ggml_tensor * g_mask = ggml_clamp(ctx0,
                            ggml_scale(ctx0, ggml_scale_bias(ctx0, gate_prob, 1.0f, -loop_cfg.gate_threshold), 1.0e6f),
                            0.0f, 1.0f); // [1, n_tokens] in {0, 1}
                    ggml_tensor * delta_h = ggml_sub(ctx0, hidden, loop_h_0);
                    hidden = ggml_add(ctx0, loop_h_0, ggml_mul(ctx0, delta_h, g_mask));
                    cb(hidden, "mhc_loop_gated_out", il);
                    ggml_build_forward_expand(gf, hidden);
                }
            }
            }
        }

        if (!is_mtp && il + 1 < il_end &&
            lctx.cparams.cb_eval == nullptr &&
            hidden->type == GGML_TYPE_F32 &&
            layer.qwen4exp_hc_ffn_norm != nullptr &&
            model.layers[il + 1].qwen4exp_hc_attn_norm != nullptr &&
            layer.qwen4exp_hc_ffn_norm->buffer != nullptr &&
            model.layers[il + 1].qwen4exp_hc_attn_norm->buffer != nullptr) {
            const char * explicit_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
            const bool explicit_f32 = explicit_env && std::strcmp(explicit_env, "1") == 0;
            const char * wire_env = std::getenv("ESE_QWEN4EXP_WIRE");
            // Compress inter-GPU hidden activations with Q8_0 for batched multi-token
            // transfers (n_tokens >= 8) to cut PCIe host-bounce traffic ~3.76x (+2.1%..+10.9%
            // on slow-PCIe multi-GPU rigs) while keeping small decode/MTP (n_tokens < 8)
            // bit-exact F32 by default.
            ggml_type wire_type = (!explicit_f32 && n_tokens >= 8) ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
            if (!explicit_f32 && wire_env) {
                if (std::strcmp(wire_env, "off") == 0 || std::strcmp(wire_env, "f32") == 0 || std::strcmp(wire_env, "0") == 0) {
                    wire_type = GGML_TYPE_F32;
                } else if (std::strcmp(wire_env, "q8_0") == 0) {
                    wire_type = GGML_TYPE_Q8_0;
                } else if (std::strcmp(wire_env, "f16") == 0) {
                    wire_type = GGML_TYPE_F16;
                } else if (std::strcmp(wire_env, "bf16") == 0) {
                    wire_type = GGML_TYPE_BF16;
                }
            }
            if (wire_type != GGML_TYPE_F32) {
                const int b_src_idx = ggml_backend_sched_get_backend_idx(lctx.sched, layer.qwen4exp_hc_ffn_norm->buffer);
                const int b_dst_idx = ggml_backend_sched_get_backend_idx(lctx.sched, model.layers[il + 1].qwen4exp_hc_attn_norm->buffer);
                if (b_src_idx >= 0 && b_dst_idx >= 0 && b_src_idx != b_dst_idx) {
                    ggml_backend_t b_src = ggml_backend_sched_get_backend(lctx.sched, b_src_idx);
                    ggml_backend_t b_dst = ggml_backend_sched_get_backend(lctx.sched, b_dst_idx);
                    if (b_src && b_dst && !ggml_backend_is_cpu(b_src) && !ggml_backend_is_cpu(b_dst)) {
                        ggml_tensor * wire = ggml_cast(ctx0, hidden, wire_type);
                        ggml_backend_sched_set_tensor_backend(lctx.sched, wire, b_src);
                        ggml_build_forward_expand(gf, wire);
                        ggml_tensor * unpacked = ggml_cast(ctx0, wire, GGML_TYPE_F32);
                        ggml_backend_sched_set_tensor_backend(lctx.sched, unpacked, b_dst);
                        ggml_build_forward_expand(gf, unpacked);
                        hidden = unpacked;
                    }
                }
            }
        }
    }

    if (lctx.cparams.mtp && hparams.nextn_predict_layers > 0) {
        if (is_mtp) {
            if (lctx.cparams.mtp_op_type == MTP_OP_WARMUP && n_outputs == 0) {
                ggml_build_forward_expand(gf, hidden);
                return gf;
            }
            ggml_tensor * h_nextn = inp_out_ids ? ggml_get_rows(ctx0, hidden, inp_out_ids) : hidden;
            cb(h_nextn, "result_mtp_embd", -1);
            ggml_set_output(h_nextn);
            ggml_build_forward_expand(gf, h_nextn);
            hidden = h_nextn;
            inp_out_ids = nullptr;
        } else {
            // Emit the full pre-final-mixer target hidden states for MTP warmup/drafting
            // even when intermediate prefill ubatches request zero logits (n_outputs == 0).
            cb(hidden, "result_mtp_embd", -1);
            ggml_set_output(hidden);
            ggml_build_forward_expand(gf, hidden);
            if (n_outputs == 0) {
                return gf;
            }
        }
    }

    if (inp_out_ids) {
        hidden = ggml_get_rows(ctx0, hidden, inp_out_ids);
    }

    const auto & head_layer = model.layers[is_mtp ? il_begin : 0];
    ggml_tensor * head_norm = is_mtp ? head_layer.nextn.hc_head_norm : model.qwen4exp_hc_output_norm;
    ggml_tensor * head_down = is_mtp ? head_layer.nextn.hc_head_down : model.qwen4exp_hc_output_down;
    ggml_tensor * head_up   = is_mtp ? head_layer.nextn.hc_head_up   : model.qwen4exp_hc_output_up;
    const auto output_gr = qwen4exp_build_gated_residual(ctx0, hidden,
            head_norm, head_down, head_up, nullptr,
            hidden_size, stream_count, hparams.f_norm_rms_eps);
    ggml_tensor * output = output_gr.mixed_input;
    cb(output, "result_norm", -1);
    if (n_outputs == 0) {
        ggml_build_forward_expand(gf, output);
        return gf;
    }
    ggml_tensor * out_w = model.output;
    const bool use_mtp_argmax = is_mtp && lctx.mtp_argmax_only && n_outputs >= 1 && n_outputs <= 64;
    bool out_w_has_lora = false;
    if (out_w != nullptr) {
        for (auto & it : lctx.lora_adapters) {
            if (it.first != nullptr && it.first->get_weight(out_w) != nullptr) {
                out_w_has_lora = true;
                break;
            }
        }
    }
    if (use_mtp_argmax && out_w != nullptr && out_w->extra == nullptr && !out_w_has_lora && out_w->ne[1] > 65536) {
        static const int64_t draft_vocab = []() -> int64_t {
            const char * e = std::getenv("ESE_MTP_DRAFT_VOCAB");
            if (e && e[0]) {
                const int v = std::atoi(e);
                return v > 0 ? (int64_t) v : 0;
            }
            return 65536; // Lossless top-64K BPE prefix shortlist for MTP argmax (~3.8x faster lm_head!)
        }();
        if (draft_vocab > 0 && draft_vocab < out_w->ne[1]) {
            out_w = ggml_view_2d(ctx0, out_w, out_w->ne[0], draft_vocab, out_w->nb[1], 0);
        }
    }
    output = build_output(lctx, ctx0, output, out_w, nullptr, cb);
    cb(output, "result_output", -1);
    if (use_mtp_argmax && output->type == GGML_TYPE_F32) {
        ggml_tensor * argmax = ggml_argmax_prob(ctx0, output);
        cb(argmax, "result_mtp_argmax", -1);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
        lctx.mtp_argmax_tensor = argmax;
        return gf;
    }
    if (!is_mtp && lctx.target_argmax_only && n_outputs >= 1 && n_outputs <= (int64_t) llama_context::FUTURE_RELAY_MAX_TARGETS && output->type == GGML_TYPE_F32) {
        ggml_tensor * argmax = ggml_argmax(ctx0, output);
        cb(argmax, "result_target_argmax", -1);
        ggml_set_output(argmax);
        ggml_build_forward_expand(gf, argmax);
        lctx.target_argmax_tensor = argmax;
        return gf;
    }
    ggml_build_forward_expand(gf, output);
    return gf;
}
