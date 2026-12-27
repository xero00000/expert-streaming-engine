#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-model.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// Hy4.1-flash (hy_v4_flash):
// - 4-stream iHC hyper-connections (no cross-stream comb)
// - Optional lazy FP8 Engram n-gram lookup tables on selected trunk layers
// - Hybrid Gated Absorbed MLA + Sinks: SWA layers (64 heads, n_swa=512, freq_base_swa=1e4)
//   and Pooled DSA sparse layers (32 heads, kpool=4, top_k=2048, freq_base=1e7)
// - Sandwich RMS norms (post_attention_norm, post_ffw_norm)
// - Leading dense FFN + LatentMoE (routed experts at moe_latent_size=1536, shared expert at n_embd=3072)

static constexpr float   HY_V4_FLASH_ENGRAM_EPS      = 1.1920929e-07f;
static constexpr int64_t HY_V4_FLASH_IDX_SCORE_CHUNK = 256;

static ggml_tensor * hy_v4_flash_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, ggml_row_size(t->type, i0));
}

static ggml_tensor * hy_v4_flash_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], ggml_row_size(t->type, i0));
}

static ggml_tensor * hy_v4_flash_build_engram(
        llm_build_context & llm,
        ggml_tensor * x,          // [n_embd, hc, nt]
        ggml_tensor * rows,       // [key_len, n_cols, nt] F32 from lazy FP8 table
        ggml_tensor * gate_mask,  // [nt] F32: 1 for valid text token, 0 for invalid/embd
        int il) {
    auto & ctx0    = llm.ctx0;
    auto & lctx    = llm.lctx;
    auto & hparams = llm.hparams;
    auto & cb      = llm.cb;
    const auto & layer = llm.model.layers[il];

    const int64_t n_embd   = hparams.n_embd;
    const int64_t hc       = hparams.dsv4_hc_mult;
    const int64_t nt       = x->ne[2];
    const int64_t n_cols   = (int64_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
    const int64_t head_dim = hparams.engram_key_length;

    GGML_ASSERT(rows->ne[0] == head_dim && rows->ne[1] == n_cols && rows->ne[2] == nt);

    ggml_tensor * mask_3d = ggml_reshape_3d(ctx0, gate_mask, 1, 1, nt);

    // Per-head RMSNorm + learned head scale + token validity mask
    ggml_tensor * r = ggml_rms_norm(ctx0, rows, HY_V4_FLASH_ENGRAM_EPS);
    r = ggml_mul(ctx0, r, layer.engram_lookup_norm);
    r = ggml_mul(ctx0, r, mask_3d);
    r = ggml_reshape_2d(ctx0, r, head_dim * n_cols, nt);
    cb(r, "engram_rows_normed", il);

    // Fused key/value projection + bias
    ggml_tensor * kv = llm.llm_build_lora_mm(lctx, ctx0, layer.engram_wkv, r);
    kv = ggml_add(ctx0, ggml_reshape_3d(ctx0, kv, n_embd, hc + 1, nt), layer.engram_kv_b);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, kv->nb[1], kv->nb[2], hc * kv->nb[1]));

    ggml_tensor * egate = ggml_is_quantized(layer.engram_k->type)
        ? ggml_cast(ctx0, layer.engram_k, GGML_TYPE_F32)
        : layer.engram_k;
    ggml_tensor * dot = ggml_mul(ctx0,
            ggml_mul(ctx0,
                ggml_rms_norm(ctx0, x,   HY_V4_FLASH_ENGRAM_EPS),
                ggml_rms_norm(ctx0, key, HY_V4_FLASH_ENGRAM_EPS)),
            egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f / sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    cb(gate, "engram_gate", il);

    ggml_tensor * signal = ggml_mul(ctx0, ggml_rms_norm(ctx0, value, HY_V4_FLASH_ENGRAM_EPS), layer.engram_pre_gamma);
    ggml_tensor * scale  = ggml_add(ctx0, ggml_repeat_4d(ctx0, gate, n_embd, hc, nt, 1), layer.engram_hc_scale);
    cb(scale, "engram_scale", il);

    ggml_tensor * delta = ggml_mul(ctx0, ggml_repeat_4d(ctx0, signal, n_embd, hc, nt, 1), scale);
    delta = ggml_mul(ctx0, delta, mask_3d);
    cb(delta, "engram_delta", il);

    return ggml_add(ctx0, x, delta);
}

static ggml_tensor * hy_v4_flash_build_hc_pre(
        llm_build_context & llm,
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        ggml_tensor ** post_out,
        int il) {
    auto & ctx0    = llm.ctx0;
    auto & hparams = llm.hparams;
    auto & cb      = llm.cb;

    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t nt     = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);

    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }
    ggml_tensor * flat      = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes     = ggml_mul_mat(ctx0, hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = hy_v4_flash_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = hy_v4_flash_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = ggml_cont(ctx0, hy_v4_flash_view_2d(ctx0, mixes, hc, nt, 0));
    pre = ggml_mul(ctx0, pre, scale_pre);
    pre = ggml_add(ctx0, pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = ggml_cont(ctx0, hy_v4_flash_view_2d(ctx0, mixes, hc, nt, hc));
    post = ggml_mul(ctx0, post, scale_post);
    post = ggml_add(ctx0, post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, hparams.hc_magnitude);
    post = ggml_scale_bias(ctx0, post, 1.0f, hparams.dsv4_hc_eps);
    cb(post, "hc_post_gate", il);

    *post_out = post;
    return llm.build_mhc_weighted_sum(x, pre, n_embd, hc);
}

static ggml_tensor * hy_v4_flash_build_hc_post(
        llm_build_context & llm,
        ggml_tensor * x,         // [n_embd, nt]
        ggml_tensor * residual,  // [n_embd, hc, nt]
        ggml_tensor * post) {    // [hc, nt]
    auto & ctx0    = llm.ctx0;
    const int64_t n_embd = llm.hparams.n_embd;
    const int64_t hc     = llm.hparams.dsv4_hc_mult;
    const int64_t nt     = x->ne[1];

    ggml_tensor * x_rep  = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, nt), n_embd, hc, nt, 1);
    ggml_tensor * post_b = ggml_reshape_3d(ctx0, ggml_cont(ctx0, post), 1, hc, nt);
    return ggml_add(ctx0, residual, ggml_mul(ctx0, x_rep, post_b));
}

static ggml_tensor * hy_v4_flash_build_hc_head(
        llm_build_context & llm,
        ggml_tensor * x) {       // [n_embd, hc, n_out]
    auto & ctx0    = llm.ctx0;
    auto & hparams = llm.hparams;
    auto & model   = llm.model;
    auto & cb      = llm.cb;

    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t nt     = x->ne[2];

    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }
    ggml_tensor * flat      = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes     = ggml_mul_mat(ctx0, model.hc_head_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_mul(ctx0, mixes, model.hc_head_scale);
    pre = ggml_add(ctx0, pre, model.hc_head_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return llm.build_mhc_weighted_sum(x, pre, n_embd, hc);
}

// Rotate only the trailing n_rot dims of each indexer head, leaving the front half untouched
static ggml_tensor * hy_v4_flash_indexer_rope(
        llm_build_context & llm,
        ggml_tensor * x,         // [n_idx, n_h, nt]
        ggml_tensor * pos,
        int64_t n_idx,
        float freq_base_l,
        float freq_scale_l,
        int il) {
    auto & ctx0 = llm.ctx0;
    const int64_t n_rot  = llm.hparams.n_rot;
    const int64_t n_nope = n_idx - n_rot;
    GGML_ASSERT(n_nope > 0);

    ggml_tensor * front = ggml_view_3d(ctx0, x, n_nope, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
    ggml_tensor * back  = ggml_view_3d(ctx0, x, n_rot,  x->ne[1], x->ne[2], x->nb[1], x->nb[2],
            ggml_row_size(x->type, n_nope));

    back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), pos, nullptr, n_rot, llm.rope_type, llm.n_ctx_orig,
            freq_base_l, freq_scale_l, llm.ext_factor, llm.attn_factor, llm.beta_fast, llm.beta_slow);
    llm.cb(back, "indexer_rope", il);

    return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
}

// Pooled DSA indexer for hy_v4_flash:
// Always updates kr_l[il] with packed [iv; ig] (2*d wide) so long contexts retain full history.
// Returns top_k cell indices [kpool*n_sel + tail, n_tokens] when n_kv > indexer_top_k, else nullptr (dense exact).
static ggml_tensor * hy_v4_flash_dsa_top_k(
        llm_build_context & llm,
        ggml_cgraph * gf, int il,
        ggml_tensor * cur,
        ggml_tensor * qr,
        ggml_tensor * inp_pos,
        float freq_base_l,
        float freq_scale_l,
        ggml_tensor * pool_cells,
        ggml_tensor * pool_pos,
        ggml_tensor * pool_bias,
        ggml_tensor * tail_cells,
        ggml_tensor * ape_slots) {
    auto & lctx    = llm.lctx;
    auto & ctx0    = llm.ctx0;
    auto & hparams = llm.hparams;
    auto & kv_self = lctx.kv_self;
    auto & cb      = llm.cb;
    const auto & layer = llm.model.layers[il];

    const int64_t d      = hparams.indexer_head_size;   // 128
    const int64_t nh     = hparams.indexer_n_head;      // 16
    const int64_t r      = hparams.indexer_block_size;  // 4
    const int64_t n_kv   = llm.n_kv;
    const int64_t n_tok  = llm.n_tokens;
    const int64_t n_pool = n_kv / r;

    if (!kv_self.kr_l[il] || !layer.indexer_attn_k || !layer.indexer_comp_wkv || !layer.indexer_comp_wgate) {
        return nullptr;
    }

    // 1. Key + value/gate projections, packed into kr_l[il] ([2*d, n_tok])
    ggml_tensor * ik = ggml_mul_mat(ctx0, layer.indexer_attn_k, cur);
    ik = llm_build_context::llm_build_norm(ctx0, ik, hparams, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(ik, "indexer_k", il);

    ggml_tensor * iv = ggml_mul_mat(ctx0, layer.indexer_comp_wkv,   ik);
    ggml_tensor * ig = ggml_mul_mat(ctx0, layer.indexer_comp_wgate, ik);
    cb(ig, "indexer_gate", il);

    ggml_tensor * packed = ggml_reshape_2d(ctx0, ggml_concat(ctx0, iv, ig, 0), 2 * d, n_tok);
    const size_t kr_row = ggml_row_size(kv_self.kr_l[il]->type, 2 * d);
    ggml_tensor * kr_view = ggml_view_2d(ctx0, kv_self.kr_l[il], 2 * d, n_tok, kr_row, kr_row * llm.kv_head);
    ggml_tensor * kr_cpy  = ggml_cpy(ctx0, packed, kr_view);
    if ((size_t) il < lctx.dsa_cache_copies.size()) {
        lctx.dsa_cache_copies[il].cpy  = kr_cpy;
        lctx.dsa_cache_copies[il].step = kv_self.kr_l[il]->nb[1];
    }
    ggml_build_forward_expand(gf, kr_cpy);

    // Below indexer_top_k tokens, every causal token is attended anyway — skip redundant scoring
    if (n_kv <= (int64_t) hparams.indexer_top_k || n_pool == 0 || !pool_cells || !pool_pos) {
        return nullptr;
    }

    const int64_t tail_cnt = (tail_cells && hparams.indexer_kpool_select_tail) ? (r - 1) : 0;
    const int64_t n_sel = std::min<int64_t>({
            n_pool,
            (int64_t) hparams.indexer_top_k / r - (hparams.indexer_kpool_select_tail ? 1 : 0),
            (n_kv - tail_cnt) / r});
    if (n_sel < 1) {
        return nullptr;
    }

    // 2. Pool cached [iv; ig] rows weighted by softmax(ig + ape), then RMSNorm + trailing RoPE at pool_pos
    ggml_tensor * all = ggml_view_2d(ctx0, kv_self.kr_l[il], 2 * d, n_kv, kr_row, 0);
    ggml_tensor * members = ggml_get_rows(ctx0, all, pool_cells); // [2*d, r*n_pool]
    members = ggml_reshape_3d(ctx0, members, 2 * d, r, n_pool);

    ggml_tensor * pv = ggml_cont(ctx0, ggml_view_3d(ctx0, members, d, r, n_pool,
            members->nb[1], members->nb[2], 0));
    ggml_tensor * pg = ggml_cont(ctx0, ggml_view_3d(ctx0, members, d, r, n_pool,
            members->nb[1], members->nb[2], ggml_row_size(members->type, d)));

    pg = ggml_add(ctx0, pg, ggml_get_rows(ctx0, layer.indexer_comp_ape, ape_slots));
    ggml_tensor * logits = ggml_cont(ctx0, ggml_permute(ctx0, pg, 1, 0, 2, 3)); // [r, d, n_pool]
    ggml_tensor * probs  = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, logits, r, d * n_pool));
    probs = ggml_reshape_3d(ctx0, probs, r, d, n_pool);

    pv = ggml_cont(ctx0, ggml_permute(ctx0, pv, 1, 0, 2, 3)); // [r, d, n_pool]
    ggml_tensor * pooled = ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, pv)); // [1, d, n_pool]
    pooled = ggml_reshape_2d(ctx0, pooled, d, n_pool);
    pooled = llm_build_context::llm_build_norm(ctx0, pooled, hparams, layer.indexer_comp_norm, nullptr, LLM_NORM_RMS, cb, il);
    pooled = hy_v4_flash_indexer_rope(llm, ggml_reshape_3d(ctx0, pooled, d, 1, n_pool), pool_pos, d, freq_base_l, freq_scale_l, il);
    pooled = ggml_reshape_2d(ctx0, pooled, d, n_pool);
    cb(pooled, "indexer_pool_k", il);

    // 3. Query + trailing RoPE + head weights
    ggml_tensor * iq = ggml_mul_mat(ctx0, layer.indexer_attn_q_b, qr);
    iq = ggml_reshape_3d(ctx0, iq, d, nh, n_tok);
    iq = hy_v4_flash_indexer_rope(llm, iq, inp_pos, d, freq_base_l, freq_scale_l, il);
    cb(iq, "indexer_q", il);

    ggml_tensor * wts = ggml_mul_mat(ctx0, layer.indexer_proj, cur);
    wts = ggml_scale(ctx0, wts, 1.0f / sqrtf(float(d * nh)));
    wts = ggml_reshape_3d(ctx0, wts, nh, 1, n_tok);
    cb(wts, "indexer_weights", il);

    // 4. Score = sum_h wts_h * relu(pooled . iq_h) + pool_bias, top-k over pools
    const bool chunk_scores = HY_V4_FLASH_IDX_SCORE_CHUNK > 0 && n_tok > HY_V4_FLASH_IDX_SCORE_CHUNK;
    ggml_tensor * sel = nullptr;
    if (!chunk_scores) {
        ggml_tensor * score = ggml_mul_mat(ctx0, pooled, iq);
        score = ggml_relu(ctx0, score);
        score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
        score = ggml_sum_rows(ctx0, ggml_mul(ctx0, score, wts));
        score = ggml_reshape_2d(ctx0, score, n_pool, n_tok);
        score = ggml_add(ctx0, score, pool_bias);
        cb(score, "indexer_score", il);
        sel = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_sel));
    } else {
        for (int64_t c0 = 0; c0 < n_tok; c0 += HY_V4_FLASH_IDX_SCORE_CHUNK) {
            const int64_t tc = std::min<int64_t>(HY_V4_FLASH_IDX_SCORE_CHUNK, n_tok - c0);
            ggml_tensor * q_c   = ggml_cont(ctx0, ggml_view_3d(ctx0, iq, d, nh, tc, iq->nb[1], iq->nb[2], (size_t) c0 * iq->nb[2]));
            ggml_tensor * wts_c = ggml_view_3d(ctx0, wts, nh, 1, tc, wts->nb[1], wts->nb[2], (size_t) c0 * wts->nb[2]);
            ggml_tensor * pb_c  = ggml_cont(ctx0, ggml_view_2d(ctx0, pool_bias, n_pool, tc, pool_bias->nb[1], (size_t) c0 * pool_bias->nb[1]));

            ggml_tensor * sc = ggml_mul_mat(ctx0, pooled, q_c);
            sc = ggml_relu(ctx0, sc);
            sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3));
            sc = ggml_sum_rows(ctx0, ggml_mul(ctx0, sc, wts_c));
            sc = ggml_reshape_2d(ctx0, sc, n_pool, tc);
            sc = ggml_add(ctx0, sc, pb_c);

            ggml_tensor * sel_c = ggml_cont(ctx0, ggml_top_k(ctx0, sc, n_sel));
            sel = sel == nullptr ? sel_c : ggml_concat(ctx0, sel, sel_c, 1);
        }
    }

    // 5. Expand selected pools to member cell indices + append trailing incomplete pool
    ggml_tensor * pools = ggml_reshape_2d(ctx0, pool_cells, r, n_pool);
    ggml_tensor * top_k = ggml_get_rows(ctx0, pools, ggml_reshape_2d(ctx0, sel, n_sel * n_tok, 1));
    top_k = ggml_reshape_2d(ctx0, top_k, r * n_sel, n_tok);
    if (tail_cells && hparams.indexer_kpool_select_tail) {
        top_k = ggml_concat(ctx0, top_k, tail_cells, 0);
    }
    cb(top_k, "dsa_top_k", il);
    return top_k;
}

static ggml_tensor * hy_v4_flash_build_attention(
        llm_build_context & llm,
        ggml_cgraph * gf, int il,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * KQ_mask_full,
        ggml_tensor * KQ_mask_swa,
        ggml_tensor * pool_cells,
        ggml_tensor * pool_pos,
        ggml_tensor * pool_bias,
        ggml_tensor * tail_cells,
        ggml_tensor * ape_slots) {
    auto & lctx    = llm.lctx;
    auto & ctx0    = llm.ctx0;
    auto & hparams = llm.hparams;
    auto & kv_self = lctx.kv_self;
    auto & cb      = llm.cb;
    const auto & layer = llm.model.layers[il];

    const bool is_swa = hparams.swa_layers[il] != 0;
    const int64_t n_head_l            = hparams.n_head(il);
    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v       = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot;
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const int64_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t n_tokens            = llm.n_tokens;

    const float kq_scale     = 1.0f / sqrtf(float(n_embd_head_k));
    const float freq_base_l  = is_swa ? hparams.rope_freq_base_train_swa  : llm.freq_base;
    const float freq_scale_l = is_swa ? hparams.rope_freq_scale_train_swa : llm.freq_scale;

    ggml_tensor * qr = llm.llm_build_lora_mm(lctx, ctx0, layer.wq_a, cur);
    qr = llm_build_context::llm_build_norm(ctx0, qr, hparams, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(qr, "q_resid", il);

    ggml_tensor * q = llm.llm_build_lora_mm(lctx, ctx0, layer.wq_b, qr);
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k),
            ggml_row_size(q->type, n_embd_head_k) * n_head_l, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k),
            ggml_row_size(q->type, n_embd_head_k) * n_head_l,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr_pe = llm.llm_build_lora_mm(lctx, ctx0, layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    q_pe = ggml_rope_ext(ctx0, ggml_cont(ctx0, q_pe), inp_pos, nullptr, n_embd_head_qk_rope, llm.rope_type, llm.n_ctx_orig,
            freq_base_l, freq_scale_l, llm.ext_factor, llm.attn_factor, llm.beta_fast, llm.beta_slow);
    cb(q_pe, "q_pe", il);

    k_pe = ggml_rope_ext(ctx0, ggml_cont(ctx0, k_pe), inp_pos, nullptr, n_embd_head_qk_rope, llm.rope_type, llm.n_ctx_orig,
            freq_base_l, freq_scale_l, llm.ext_factor, llm.attn_factor, llm.beta_fast, llm.beta_slow);
    cb(k_pe, "k_pe", il);

    kv_cmpr = llm_build_context::llm_build_norm(ctx0, kv_cmpr, hparams, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(kv_cmpr, "kv_cmpr", il);

    // Absorbed query: concat(q_pe [64], q_nope_absorbed [512]) -> [576, n_tokens, n_head_l]
    // Placing RoPE first matches DeepSeek2 / fattn-new-mma.cu reusable_cutoff (V is trailing DV=512).
    ggml_tensor * q_nope_perm     = ggml_permute(ctx0, q_nope, 0, 2, 1, 3); // [192, n_tokens, n_head_l]
    ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope_perm); // [512, n_tokens, n_head_l]
    ggml_tensor * q_pe_perm       = ggml_permute(ctx0, q_pe, 0, 2, 1, 3); // [64, n_tokens, n_head_l]
    ggml_tensor * Qcur            = ggml_concat(ctx0, q_pe_perm, q_nope_absorbed, 0); // [576, n_tokens, n_head_l]
    cb(Qcur, "Qcur", il);

    // Compressed key: concat(k_pe [64], kv_cmpr [512]) -> [576, n_tokens]
    ggml_tensor * Kcur = ggml_concat(ctx0, ggml_reshape_2d(ctx0, k_pe, n_embd_head_qk_rope, n_tokens), kv_cmpr, 0);
    const size_t row_size = ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope);
    ggml_tensor * k_cache_view = ggml_view_2d(ctx0, kv_self.k_l[il], kv_lora_rank + n_embd_head_qk_rope, n_tokens,
            row_size, row_size * llm.kv_head);
    lctx.cache_copies[2 * il + 0].cpy  = ggml_cpy(ctx0, Kcur, k_cache_view);
    lctx.cache_copies[2 * il + 0].step = row_size;
    ggml_build_forward_expand(gf, lctx.cache_copies[2 * il + 0].cpy);

    ggml_tensor * K_cache = ggml_view_2d(ctx0, kv_self.k_l[il], kv_lora_rank + n_embd_head_qk_rope, llm.n_kv, row_size, 0);
    ggml_tensor * V_cache = ggml_view_2d(ctx0, kv_self.k_l[il], kv_lora_rank, llm.n_kv, row_size,
            ggml_row_size(kv_self.k_l[il]->type, n_embd_head_qk_rope));
    cb(K_cache, "K_cache", il);
    cb(V_cache, "V_cache", il);

    ggml_tensor * top_k = nullptr;
    ggml_tensor * attn_mask = is_swa ? KQ_mask_swa : KQ_mask_full;
    if (!is_swa && hparams.indexer_is_full[il] && hparams.indexer_block_size > 0) {
        top_k = hy_v4_flash_dsa_top_k(llm, gf, il, cur, qr, inp_pos, freq_base_l, freq_scale_l,
                pool_cells, pool_pos, pool_bias, tail_cells, ape_slots);
        if (top_k) {
            attn_mask = ggml_indexer_mask(ctx0, KQ_mask_full, top_k);
            cb(attn_mask, "dsa_sparse_mask", il);
        }
    }

    ggml_tensor * kqv_cmpr = nullptr;
    if (lctx.cparams.flash_attn) {
        kqv_cmpr = ggml_flash_attn_ext(ctx0, Qcur, K_cache, V_cache, attn_mask,
                kq_scale, hparams.f_max_alibi_bias, 0.f);
        if (layer.attn_sinks) {
            ggml_flash_attn_ext_add_sinks(kqv_cmpr, layer.attn_sinks);
        }
        if (top_k) {
            const int n_selected_padded = GGML_PAD((int) top_k->ne[0], 256);
            if (n_selected_padded < attn_mask->ne[0]) {
                ggml_tensor * selected = ggml_mask_to_index(ctx0, attn_mask, n_selected_padded);
                cb(selected, "mask_to_idx", il);
                kqv_cmpr->src[5] = selected;
            }
        }
        if (K_cache->ne[1] < 256) {
            ggml_flash_attn_ext_set_prec(kqv_cmpr, GGML_PREC_F32);
        }
        cb(kqv_cmpr, "kqv_compressed", il);
        kqv_cmpr = ggml_permute(ctx0, kqv_cmpr, 0, 2, 1, 3); // [kv_lora_rank, n_tokens, n_head_l]
    } else {
        ggml_tensor * V_cache_trans = nullptr;
        if (lctx.cparams.mla_attn == 1 && (size_t) il < kv_self.v_l.size() && kv_self.v_l[il]) {
            ggml_tensor * v_trans_view = ggml_view_2d(ctx0, kv_self.v_l[il], n_tokens, kv_lora_rank,
                    ggml_row_size(kv_self.v_l[il]->type, kv_self.size),
                    ggml_row_size(kv_self.v_l[il]->type, llm.kv_head));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, kv_cmpr), v_trans_view));
            V_cache_trans = ggml_view_2d(ctx0, kv_self.v_l[il], llm.n_kv, kv_lora_rank,
                    ggml_row_size(kv_self.v_l[il]->type, kv_self.size), 0);
        } else {
            V_cache_trans = ggml_cont(ctx0, ggml_transpose(ctx0, V_cache));
        }

        ggml_tensor * kq = ggml_mul_mat(ctx0, K_cache, Qcur);
        if (K_cache->ne[1] < 256) {
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        }
        kq = ggml_soft_max_ext(ctx0, kq, attn_mask, kq_scale, hparams.f_max_alibi_bias);
        if (layer.attn_sinks) {
            ggml_soft_max_add_sinks(kq, layer.attn_sinks);
        }
        kqv_cmpr = ggml_mul_mat(ctx0, V_cache_trans, kq);
        cb(kqv_cmpr, "kqv_compressed", il);
    }

    ggml_tensor * wv_b = layer.wv_b;
    if (wv_b->ne[1] != n_embd_head_v) {
        wv_b = ggml_reshape_3d(ctx0, wv_b, kv_lora_rank, n_embd_head_v, n_head_l);
    }
    ggml_tensor * kqv = ggml_mul_mat(ctx0, wv_b, kqv_cmpr); // [256, n_tokens, n_head_l]
    kqv = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3)),
            n_embd_head_v * n_head_l, n_tokens);
    cb(kqv, "attn_kqv", il);

    // Gated output projection + post_attention_norm
    ggml_tensor * gate = ggml_sigmoid(ctx0, llm.llm_build_lora_mm(lctx, ctx0, layer.wqkv_gate, cur));
    kqv = ggml_mul(ctx0, kqv, gate);
    cb(kqv, "attn_gated", il);

    ggml_tensor * out = llm.llm_build_lora_mm(lctx, ctx0, layer.wo, kqv);
    out = llm_build_context::llm_build_norm(ctx0, out, hparams, layer.attn_post_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(out, "attn_out", il);
    return out;
}

ggml_cgraph * llm_build_context::build_hy_v4_flash() {
    ggml_cgraph * gf = new_graph_custom();

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int     n_main = hparams.n_layer_main ? (int) hparams.n_layer_main
                                                : (int) hparams.n_layer - (int) hparams.nextn_predict_layers;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    ggml_tensor * KQ_mask_swa = build_inp_KQ_mask_swa();
    ggml_tensor * inp_out_ids = (n_outputs != n_tokens) ? build_inp_out_ids() : nullptr;

    // Pooled DSA indexer inputs (shared across all sparse layers)
    ggml_tensor * pool_cells = nullptr;
    ggml_tensor * pool_pos   = nullptr;
    ggml_tensor * pool_bias  = nullptr;
    ggml_tensor * tail_cells = nullptr;
    ggml_tensor * ape_slots  = nullptr;
    if (hparams.indexer_block_size > 0 && n_kv > (int64_t) hparams.indexer_top_k) {
        const int64_t r      = hparams.indexer_block_size;
        const int64_t n_pool = n_kv / r;
        if (n_pool > 0) {
            pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, r * n_pool);
            pool_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            pool_bias  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pool, n_tokens);
            ape_slots  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, r);
            ggml_set_input(pool_cells);
            ggml_set_input(pool_pos);
            ggml_set_input(pool_bias);
            ggml_set_input(ape_slots);
            lctx.inp_kpool_cells     = pool_cells;
            lctx.inp_kpool_pos       = pool_pos;
            lctx.inp_kpool_bias      = pool_bias;
            lctx.inp_kpool_ape_slots = ape_slots;
            if (r > 1 && hparams.indexer_kpool_select_tail) {
                tail_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r - 1, n_tokens);
                ggml_set_input(tail_cells);
                lctx.inp_kpool_tail = tail_cells;
                cb(tail_cells, "inp_kpool_tail", -1);
            }
            cb(pool_cells, "inp_kpool_cells", -1);
            cb(pool_pos,   "inp_kpool_pos",   -1);
            cb(pool_bias,  "inp_kpool_bias",  -1);
            cb(ape_slots,  "inp_kpool_ape",   -1);
        }
    }

    // Token embedding (clears lctx.inp_engram_* — must precede Engram input creation!)
    ggml_tensor * inp = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

    // Lazy FP8 Engram host-side gathers (one per Engram layer, run once at graph entry)
    ggml_tensor * engram_gate_mask = nullptr;
    std::vector<ggml_tensor *> engram_rows(hparams.engram_n_layer, nullptr);
    if (hparams.engram_n_layer > 0 && model.tok_embd_per_layer) {
        const int64_t n_cols   = (int64_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
        const int64_t head_dim = hparams.engram_key_length;

        engram_gate_mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_tokens);
        ggml_set_name(engram_gate_mask, "engram_gate_mask");
        ggml_set_input(engram_gate_mask);
        lctx.inp_engram_gate_mask = engram_gate_mask;

        lctx.inp_engram_rows.resize(hparams.engram_n_layer, nullptr);
        for (int il = 0; il < n_main; ++il) {
            const int eg = hparams.engram_index(il);
            if (eg < 0 || !model.layers[il].engram_embd) {
                continue;
            }
            ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
            ggml_format_name(ids, "engram_rows-%d", il);
            ggml_set_input(ids);
            lctx.inp_engram_rows[eg] = ids;

            ggml_tensor * rows = ggml_get_rows(ctx0, model.layers[il].engram_embd, ids);
            rows = ggml_reshape_3d(ctx0, rows, head_dim, n_cols, n_tokens);
            cb(rows, "engram_rows", il);
            ggml_build_forward_expand(gf, rows);
            engram_rows[eg] = rows;
        }
    }

    // Replicate embedding into hc parallel iHC residual streams: [n_embd, hc, n_tokens]
    ggml_tensor * inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_main; ++il) {
        const auto & layer = model.layers[il];

        // Engram injection before attention pre-mix
        const int eg = hparams.engram_index(il);
        if (eg >= 0 && engram_rows[eg] && engram_gate_mask) {
            inpL = hy_v4_flash_build_engram(*this, inpL, engram_rows[eg], engram_gate_mask, il);
            cb(inpL, "engram_out", il);
        }

        // Attention sublayer with iHC pre/post
        ggml_tensor * residual  = inpL;
        ggml_tensor * post_attn = nullptr;
        ggml_tensor * cur = hy_v4_flash_build_hc_pre(*this, inpL,
                layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post_attn, il);
        cur = llm_build_norm(ctx0, cur, hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        cur = hy_v4_flash_build_attention(*this, gf, il, cur, inp_pos, KQ_mask, KQ_mask_swa,
                pool_cells, pool_pos, pool_bias, tail_cells, ape_slots);

        inpL = hy_v4_flash_build_hc_post(*this, cur, residual, post_attn);
        cb(inpL, "hc_attn_out", il);

        // FFN / LatentMoE sublayer with iHC pre/post
        residual = inpL;
        ggml_tensor * post_ffn = nullptr;
        cur = hy_v4_flash_build_hc_pre(*this, inpL,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post_ffn, il);
        cur = llm_build_norm(ctx0, cur, hparams, layer.ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
        } else {
            // Router scores full-width cur; experts operate at latent width (1536)
            ggml_tensor * logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, cur);
            cb(logits, "ffn_moe_logits", il);

            ggml_tensor * routed_in = layer.ffn_latent_down
                ? llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_down, cur)
                : cur;

            ggml_tensor * moe_out = llm_build_moe_ffn(ctx0, lctx, routed_in,
                    nullptr, nullptr,
                    layer.ffn_up_exps,   nullptr,
                    layer.ffn_gate_exps, nullptr,
                    layer.ffn_down_exps, nullptr,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale != 0.0f, hparams.expert_weights_scale,
                    (llm_expert_gating_func_type) hparams.expert_gating_func,
                    cb, il, gf, false, layer.ffn_up_gate_exps, nullptr, logits, nullptr, nullptr);
            ggml_build_forward_expand(gf, moe_out);
            cb(moe_out, "ffn_moe_out", il);

            if (layer.ffn_latent_up) {
                moe_out = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_up, moe_out);
                cb(moe_out, "ffn_moe_up", il);
            }

            ggml_tensor * shexp = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    layer.ffn_up_shexp,   nullptr, nullptr,
                    layer.ffn_gate_shexp, nullptr, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
            cb(shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, shexp);
            ggml_build_forward_expand(gf, cur);
        }

        cur = llm_build_norm(ctx0, cur, hparams, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_out", il);

        inpL = hy_v4_flash_build_hc_post(*this, cur, residual, post_ffn);
        inpL = lctx.cvec.apply_to(ctx0, inpL, il);
        cb(inpL, "l_out", il);
    }

    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, inpL), n_embd * hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    ggml_tensor * cur = hy_v4_flash_build_hc_head(*this, inpL);
    cb(cur, "hc_head", -1);

    cur = llm_build_norm(ctx0, cur, hparams, model.output_norm, nullptr, LLM_NORM_RMS, cb, -1);
    cb(cur, "result_norm", -1);

    cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
