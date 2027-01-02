#include "llama-build-context.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-moe-cache.h"
#include "llama-delta-net.h"
#include "llama-kv-padding.h"

#include "ggml.h"
#include "ggml-ese.h"
#include "../ggml/src/ggml-qat.h"
#include "../ggml/src/ggml-expert-loader.h"
#include "../ggml/src/ggml-expert-f32.h"
#include "llama-qwen4exp-ops.h"

#include <unordered_set>
#include <algorithm>
#include <cstdlib>
#include <cstring>

uint32_t llm_build_context::llama_kv_qnext_state_slots(const llama_kv_cache & kv_self) {
    uint32_t n_slots = 0;

    for (const ggml_tensor * t : kv_self.s_l) {
        if (t == nullptr) {
            continue;
        }

        const uint32_t layer_slots = (uint32_t) t->ne[1];
        if (n_slots == 0) {
            n_slots = layer_slots;
        } else {
            GGML_ASSERT(n_slots == layer_slots);
        }
    }

    return n_slots;
}

llm_build_context::llm_build_context(
        llama_context  & lctx,
    const llama_batch  & batch,
    const llm_build_cb & cb,
    bool   worst_case,
    bool   warmup,
    int    n_outputs_,
    bool   clear_lctx_inputs,
    std::vector<uint8_t> * buf_compute_meta_override) :
        model            (lctx.model),
        lctx             (lctx),
        hparams          (model.hparams),
        cparams          (lctx.cparams),
        batch            (batch),
        kv_self          (lctx.kv_self),
        n_embd           (hparams.n_embd),
        n_layer          (hparams.n_layer),
        n_rot            (hparams.n_rot),
        n_ctx            (cparams.n_ctx),
        n_head           (hparams.n_head()),
        n_head_kv        (hparams.n_head_kv()),
        n_embd_head_k    (hparams.n_embd_head_k(0)),
        n_embd_k_gqa     (hparams.n_embd_k_gqa()),
        n_embd_head_v    (hparams.n_embd_head_v(0)),
        n_embd_v_gqa     (hparams.n_embd_v_gqa()),
        n_expert         (hparams.n_expert),
        // A hybrid decode graph has a bounded top-k partition and must reserve
        // the same shape it will execute. Likewise, GPU expert streaming manages
        // its own VRAM slots on demand and must not force a 256-expert CPU scan
        // during warmup (which would fault 60+ GiB from disk on over-RAM models).
        n_expert_used    (warmup && cparams.expert_hybrid_gpu_experts == 0 && !lctx.gpu_expert_cache.active
                          ? hparams.n_expert
                          : (cparams.moe_n_expert_used > 0 && cparams.moe_n_expert_used <= (int) hparams.n_expert
                             ? (uint32_t) cparams.moe_n_expert_used : hparams.n_expert_used)),
        freq_base        (cparams.rope_freq_base),
        freq_scale       (cparams.rope_freq_scale),
        ext_factor       (cparams.yarn_ext_factor),
        attn_factor      (cparams.yarn_attn_factor),
        beta_fast        (cparams.yarn_beta_fast),
        beta_slow        (cparams.yarn_beta_slow),
        norm_eps         (hparams.f_norm_eps),
        norm_rms_eps     (hparams.f_norm_rms_eps),
        n_tokens         (batch.n_tokens),
        n_tokens_seg     (batch.n_tokens),
        n_kv             (worst_case ? kv_self.size : kv_self.n),
        n_outputs        (worst_case ? n_outputs_ > 0 ? n_outputs_ : n_tokens : lctx.n_outputs),
        n_outputs_enc    (worst_case ? n_tokens : lctx.embd_enc.size() / hparams.n_embd),
        kv_head          (worst_case ? (kv_self.recurrent ? 0 : kv_self.size - n_tokens) : kv_self.head),
        swa_head         (!kv_self.any_compacted() ? kv_head :
                          worst_case ? (int32_t) (kv_self.size_swa - n_tokens) : (int32_t) kv_self.head_swa),
        n_ctx_orig       (cparams.n_ctx_orig_yarn),
        flash_attn       (cparams.flash_attn),
        mla_attn         (cparams.mla_attn),
        attn_max_batch   (cparams.attn_max_batch),
        fused_moe_up_gate(cparams.fused_moe_up_gate),
        grouped_expert_routing(cparams.grouped_expert_routing),
        fused_up_gate    (cparams.fused_up_gate),
        fused_mmad       (cparams.fused_mmad),
        rope_cache       (cparams.rope_cache),
        k_cache_hadamard (cparams.k_cache_hadamard),
        split_mode_graph_scheduling (cparams.split_mode_graph_scheduling),
        min_experts      (cparams.min_experts),
        thresh_experts   (cparams.thresh_experts),
        pooling_type     (cparams.pooling_type),
        rope_type        (hparams.rope_type),
        clear_lctx_inputs(clear_lctx_inputs),
        worst_case       (worst_case),
        cb               (cb),
        buf_compute_meta (buf_compute_meta_override ? *buf_compute_meta_override : lctx.buf_compute_meta) {
            // all initializations should be done in init()
}

void llm_build_context::init() {
    // a new graph is being built: drop the previous graph's rotated-activation memo
    // (the cached tensors live in the previous graph's context)
    lctx.hadamard_memo.clear();

    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ctx0 = ggml_init(params);

    if (clear_lctx_inputs) {
        lctx.dsv41_row_inputs.clear();
        lctx.inp_tokens      = nullptr;
        lctx.inp_embd        = nullptr;
        lctx.inp_pos         = nullptr;
        lctx.inp_out_ids     = nullptr;
        lctx.inp_KQ_mask     = nullptr;
        lctx.inp_KQ_mask_swa = nullptr;
        lctx.inp_KQ_mask_swa_win = nullptr;
        lctx.inp_KQ_mask_flash_kv_sparse = nullptr;
        lctx.flash_kv_sparse_valid_end = 0;
        lctx.inp_KQ_mask_flash_kv_sparse_host = nullptr;
        lctx.flash_kv_sparse_host_valid_end = 0;
        lctx.flash_kv_sparse_prefix_checked = -1;
        lctx.flash_kv_sparse_mask_initialized = false;
        lctx.flash_kv_sparse_mask_last_valid_end = -1;
        lctx.swa_window_view = {};
        lctx.inp_K_shift     = nullptr;
        lctx.inp_mean        = nullptr;
        lctx.inp_cls         = nullptr;
        lctx.inp_s_copy      = nullptr;
        lctx.inp_s_mask      = nullptr;
        lctx.inp_s_seq       = nullptr;
        lctx.inp_s_seq_qnext = nullptr;
        lctx.inp_delta_net_seq_ids = nullptr;
        lctx.inp_delta_net_runs = nullptr;
        lctx.inp_swarm_slot     = nullptr;
        lctx.inp_swarm_wh       = nullptr;
        lctx.inp_ssm_ids     = nullptr;
        lctx.inp_pos_bucket    = nullptr;
        lctx.inp_rel_pos       = nullptr;
        lctx.inp_rel_pos_swa   = nullptr;
        lctx.inp_pos_f32       = nullptr;
        lctx.inp_embd_enc      = nullptr;
        lctx.inp_KQ_mask_cross = nullptr;
        lctx.inp_dsa_sink      = nullptr;
        lctx.inp_kpool_cells     = nullptr;
        lctx.inp_kpool_pos       = nullptr;
        lctx.inp_kpool_bias      = nullptr;
        lctx.inp_kpool_tail      = nullptr;
        lctx.inp_kpool_ape_slots = nullptr;
        lctx.inp_qwen4exp_ple = nullptr;
        lctx.inp_qwen4exp_prefix_columns = nullptr;
        lctx.inp_qwen4exp_qsa_tail = nullptr;
        lctx.inp_qwen4exp_qsa_tail_enabled = nullptr;
        lctx.inp_qwen4exp_qsa_block_pos = nullptr;
        lctx.inp_qwen4exp_qsa_block_end = nullptr;
        lctx.inp_qwen4exp_qsa_block_map = nullptr;
        lctx.qwen4exp_attention_inputs.clear();
        lctx.inp_qwen4exp_phys_kv_idx = nullptr;
        lctx.inp_lastkv_ring_dst      = nullptr;
        lctx.inp_lastkv_loc_idx       = nullptr;
        lctx.inp_lastkv_don_idx       = nullptr;
        lctx.lastkv_don_cols          = 0;
        lctx.inp_mtp_carry     = nullptr;
        lctx.inp_qsa.clear();
        lctx.dflash.inputs.target_features = nullptr;
        lctx.dflash.inputs.pos_ctx = nullptr;
        lctx.dflash.inputs.kq_mask = nullptr;
        lctx.fusespec.inp_draft_embd = nullptr;
        lctx.fusespec.tap0_tensor = nullptr;
        lctx.fusespec.final_hidden_tensor = nullptr;
        lctx.dsv4.inputs.raw_k_write_src_idxs = nullptr;
        lctx.dsv4.inputs.raw_k_write_idxs = nullptr;
        lctx.dsv4.inputs.raw_k_read_idxs = nullptr;
        lctx.dsv4.inputs.csa = {};
        lctx.dsv4.inputs.hca = {};
        lctx.dsv4.inputs.lid = {};
    }
}

void llm_build_context::free() {
    lctx.cvec.graph = nullptr;
    if (ctx0) {
        ggml_free(ctx0);
        ctx0 = nullptr;
    }
}

bool llm_build_context::supports_op(const ggml_tensor * op) const {
    for (ggml_backend_t backend : lctx.backends) {
        if (ggml_backend_supports_op(backend, op)) {
            return true;
        }
    }
    return false;
}

ggml_cgraph * llm_build_context::build_k_shift() {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    GGML_ASSERT(kv_self.size == n_ctx);

    const auto & rope_type_shift = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
        // @ngxson : this is a workaround
        // for M-RoPE, we want to rotate the whole vector when doing KV shift
        // a normal RoPE should work, we just need to use the correct ordering
        // ref: https://github.com/ggml-org/llama.cpp/pull/13870
        ? LLAMA_ROPE_TYPE_NEOX
        : hparams.rope_type;

    // Cached K already carries the magnitude factor of its first RoPE; a shift must only rotate it.
    // With ext_factor != 0, ggml_rope_ext multiplies by attn_factor * (1 + 0.1 * log(1 / freq_scale)),
    // so cancel that YaRN factor cleanly per layer (upstream ggml-org/llama.cpp#36012).
    const auto calc_shift_attn_factor = [&](float fscale) -> float {
        return ext_factor != 0.0f ? 1.0f / (1.0f + 0.1f * logf(1.0f / fscale)) : 1.0f;
    };

    lctx.inp_K_shift = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx);
    cb(lctx.inp_K_shift, "K_shift", -1);
    ggml_set_input(lctx.inp_K_shift);

    const int n_kv_layers = model.mtp ? hparams.n_layer : hparams.n_layer - hparams.nextn_predict_layers;
    for (int il = 0; il < n_kv_layers; ++il) {
        if (llm_arch_is_hybrid(model.arch) && hparams.is_recurrent(il)) {
            continue;
        }
        if (kv_self.k_l[il] == nullptr) {
            continue;
        }
        // NoPE layer: no K rotation
        if (!hparams.has_rope(il)) {
            continue;
        }
        const int64_t n_head_kv = hparams.n_head_kv(il);
        const int64_t logical_head_k = hparams.n_embd_head_k(il);
        const int64_t cache_head_k = kv_self.k_l[il]->ne[0];
        const int64_t cache_k_gqa = cache_head_k * n_head_kv;
        GGML_ASSERT(cache_head_k >= logical_head_k);
        const int     n_rot_l = hparams.rope_n_rot(il);
        float freq_base_l  = hparams.swa_layers[il] ? hparams.rope_freq_base_train_swa  : freq_base;
        float freq_scale_l = hparams.swa_layers[il] ? hparams.rope_freq_scale_train_swa : freq_scale;
        if (hparams.has_rope_freq_base_per_layer) {
            freq_base_l = hparams.rope_freq_base_per_layer[il];
        }
        struct ggml_tensor * rope_factors = nullptr;
        const uint32_t apply_mask = hparams.rope_scaling_apply_mask;
        if ((hparams.swa_layers[il] && (apply_mask & 0x2)) || (!hparams.swa_layers[il] && (apply_mask & 0x1))) {
            rope_factors = build_rope_factors(il);
        }
        struct ggml_tensor * k =
            ggml_view_3d(ctx0, kv_self.k_l[il],
                    cache_head_k, n_head_kv, n_ctx,
                    ggml_row_size(kv_self.k_l[il]->type, cache_head_k),
                    ggml_row_size(kv_self.k_l[il]->type, cache_k_gqa),
                    0);

        struct ggml_tensor * tmp;
        const int hadamard_size = k_cache_hadamard ? model.hadamard_size_k(il) : 0;
        const float yarn_attn_factor_shift = calc_shift_attn_factor(freq_scale_l);
        if (ggml_is_quantized(k->type) || hadamard_size > 0) {
            // dequantize to f32 -> RoPE -> quantize back
            tmp = ggml_cast(ctx0, k, GGML_TYPE_F32);
            cb(tmp, "K_f32", il);
            for (auto * backend : lctx.backends) {
                // Figure out which backend KV cache belongs to
                if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft)) {
                    ggml_backend_sched_set_tensor_backend(lctx.sched, tmp, backend);
                    break;
                }
            }
            if (hadamard_size > 0) tmp = ggml_hadamard(ctx0, tmp, hadamard_size);
            tmp = ggml_rope_ext_inplace(ctx0, tmp,
                    lctx.inp_K_shift, rope_factors, n_rot_l, rope_type_shift, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, yarn_attn_factor_shift, beta_fast, beta_slow);
            if (hadamard_size > 0) tmp = ggml_hadamard(ctx0, tmp, hadamard_size);
            cb(tmp, "K_shifted_f32", il);
            tmp = ggml_cpy(ctx0, tmp, k);
        } else {
            // we rotate only the first n_rot dimensions
            tmp = ggml_rope_ext_inplace(ctx0, k,
                    lctx.inp_K_shift, rope_factors, n_rot_l, rope_type_shift, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, yarn_attn_factor_shift, beta_fast, beta_slow);
        }
        cb(tmp, "K_shifted", il);
        ggml_build_forward_expand(gf, tmp);
    }

    // DSA lightning-indexer key cache (GLM-5.2 / DeepSeek-V3.2): the persistent indexer keys in
    // kv_self.kr_l[il] are RoPE-position-encoded at write time (build_deepseek2_dsa_indexer rotates
    // the first rope_dim dims with the cell's absolute pos), so a context-shift that re-RoPEs the
    // main K cache MUST apply the identical delta-rotation to the indexer keys, or query/key
    // rotations desync and the indexer top-k silently degrades. We mirror the main K-shift here.
    //
    // Subtlety: the cached key is H * concat(RoPE(k_pe,pos), k_nope), where H is the symmetric
    // orthonormal Walsh-Hadamard rotation applied AFTER RoPE (head-wide, mixing pe+nope dims). So we
    // cannot RoPE the cached key directly. We un-rotate by H (H==H^T, H*H==I), RoPE-delta the pe
    // sub-block, then re-rotate by H. This is exact because (a) for this model ext_factor==0 and
    // attn_factor==1 (no YaRN: GLM-DSA carries no rope-scaling metadata), so NEOX RoPE is a pure
    // rotation and composable: RoPE(x,pos+delta)==RoPE(RoPE(x,pos),delta); and (b) when the Hadamard
    // is disabled (DSA_HADAMARD_DISABLE) the un/re-rotate by H is simply absent (kr_had==false).
    //
    // NOTE (engine gate): build_k_shift only runs after get_can_shift() passes, which currently
    // returns FALSE for ALL MLA models (llama.cpp llama_kv_cache_update_internal -> get_can_shift:
    // is_mla_model() includes GLM_DSA). So on GLM-5.2 a RoPE context-shift is refused by the engine
    // (decode returns 1 == "failed to eval") BEFORE any kr_l graph is built, identically with or
    // without the indexer. This block is therefore correct-and-dormant: it never executes on the
    // current MLA path, but keeps the indexer keys consistent the instant MLA K-shift is ever enabled.
    // It is NOT a way for the indexer to desync — the shift simply does not happen for MLA.
    // MiniMax-M3 caches its indexer keys the same way, without the Hadamard, and is not MLA, so there it runs.
    if ((model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_MINIMAX_M3) &&
            hparams.indexer_head_size > 0 && !kv_self.kr_l.empty()) {
        const int64_t head_size = hparams.indexer_head_size;
        const int64_t rope_dim  = n_rot;              // n_embd_head_qk_rope (indexer pe dims)
        const int64_t nope_dim  = head_size - rope_dim;

        // Hadamard size used by the forward indexer: largest power-of-2 divisor of head_size that
        // spans the full head row (else the forward path skips it). Rebuild the same matrix here so
        // we can un/re-rotate the cached key. Must match build_deepseek2_dsa_indexer exactly.
        bool do_hadamard = false;
        static const bool dsa_had_disable = getenv("DSA_HADAMARD_DISABLE") != nullptr;
        if (model.arch == LLM_ARCH_GLM_DSA && lctx.cparams.dsa_indexer_hadamard && !dsa_had_disable) {
            GGML_ASSERT((head_size & ~(head_size-1)) == head_size);
            do_hadamard = true;
        }

        for (int il = 0; il < n_layer; ++il) {
            if ((size_t) il >= kv_self.kr_l.size() || kv_self.kr_l[il] == nullptr) {
                continue;
            }
            ggml_tensor * kr = kv_self.kr_l[il]; // {head_size, kv_size} F16
            // The indexer forward RoPE (build_deepseek2_dsa_indexer) passes rope_factors==nullptr;
            // mirror that exactly here so the delta-rotation matches the encoding.
            struct ggml_tensor * rope_factors = nullptr;

            // {head_size, kv_size} -> work in F32 for the rotation, write back F16.
            ggml_tensor * kr_f32 = ggml_cast(ctx0, kr, GGML_TYPE_F32);
            for (auto * backend : lctx.backends) {
                if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft)) {
                    ggml_backend_sched_set_tensor_backend(lctx.sched, kr_f32, backend);
                    break;
                }
            }
            cb(kr_f32, "kr_f32", il);

            // un-Hadamard: H * kr  ==  concat(RoPE(k_pe,pos), k_nope)  (H symmetric/orthonormal).
            if (do_hadamard) {
                kr_f32 = ggml_hadamard(ctx0, kr_f32, head_size);
                cb(kr_f32, "kr_unhad", il);
            }

            // view the pe sub-block {rope_dim, 1, kv_size} and the nope sub-block {nope_dim,1,kv_size}.
            ggml_tensor * kr_pe = ggml_view_3d(ctx0, kr_f32, rope_dim, 1, n_ctx,
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, head_size), 0);
            ggml_tensor * kr_nope = ggml_view_3d(ctx0, kr_f32, nope_dim, 1, n_ctx,
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, rope_dim));
            // RoPE the pe block by the per-cell delta (inp_K_shift holds cells[i].delta) into a NEW
            // tensor (non-in-place; ggml_cont copies the view first to avoid aliasing the source).
            // NEOX, identical params to the indexer forward RoPE.
            ggml_tensor * kr_pe_rot = ggml_rope_ext(ctx0, ggml_cont(ctx0, kr_pe),
                    lctx.inp_K_shift, rope_factors, n_rot, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            cb(kr_pe_rot, "kr_pe_shifted", il);

            // reassemble {head_size, 1, kv_size} = concat(rotated pe, untouched nope) along dim0.
            ggml_tensor * kr_cat = ggml_concat(ctx0, kr_pe_rot, ggml_cont(ctx0, kr_nope), 0);
            kr_cat = ggml_reshape_2d(ctx0, kr_cat, head_size, n_ctx);
            cb(kr_cat, "kr_cat_shifted", il);

            // re-Hadamard: H * concat(RoPE(k_pe,pos+delta), k_nope) == the new cached key.
            ggml_tensor * kr_new = kr_cat;
            if (do_hadamard) {
                kr_new = ggml_hadamard(ctx0, kr_cat, head_size);
                cb(kr_new, "kr_rehad", il);
            }
            // write back into the F16 cache.
            ggml_tensor * kr_back = ggml_cpy(ctx0, kr_new, kr);
            cb(kr_back, "kr_shifted", il);
            ggml_build_forward_expand(gf, kr_back);
        }
    }

    return gf;
}

ggml_cgraph * llm_build_context::build_s_copy() {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    const uint32_t qnext_state_slots = llama_kv_qnext_state_slots(kv_self);
    const bool has_qnext_state = qnext_state_slots > 0;
    GGML_ASSERT(kv_self.recurrent || has_qnext_state);

    struct ggml_tensor * state_copy = build_inp_s_copy();

    for (int il = 0; il < n_layer; ++il) {
        if (kv_self.recurrent) {
            struct ggml_tensor * conv_states = ggml_reshape_2d(ctx0, kv_self.k_l[il], hparams.n_embd_k_s(), kv_self.size);
            struct ggml_tensor * ssm_states  = ggml_reshape_2d(ctx0, kv_self.v_l[il], hparams.n_embd_v_s(), kv_self.size);

            conv_states = ggml_get_rows(ctx0, conv_states, state_copy);
            ssm_states  = ggml_get_rows(ctx0,  ssm_states, state_copy);

            // TODO: name the intermediate tensors with cb()

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_states, kv_self.k_l[il]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0,  ssm_states, kv_self.v_l[il]));
        }

        if (kv_self.s_l.size() > (size_t) il && kv_self.s_l[il] != nullptr) {
            // Qwen4Exp rows include layer-specific PLE state in addition to
            // the base delta-net state. Copy the entire stored row.
            struct ggml_tensor * qnext_states_all = ggml_reshape_2d(ctx0, kv_self.s_l[il], kv_self.s_l[il]->ne[0], kv_self.s_l[il]->ne[1]);
            GGML_ASSERT((uint32_t) qnext_states_all->ne[1] == qnext_state_slots);
            struct ggml_tensor * qnext_state_copy = ggml_view_1d(ctx0, state_copy, qnext_state_slots, 0);
            struct ggml_tensor * qnext_states = ggml_get_rows(ctx0, qnext_states_all, qnext_state_copy);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, qnext_states, kv_self.s_l[il]));
        }
        if (kv_self.s_ssm_l.size() > (size_t) il && kv_self.s_ssm_l[il] != nullptr) {
            struct ggml_tensor * ssm_all = ggml_reshape_2d(ctx0, kv_self.s_ssm_l[il], kv_self.s_ssm_l[il]->ne[0], kv_self.s_ssm_l[il]->ne[1]);
            GGML_ASSERT((uint32_t) ssm_all->ne[1] == qnext_state_slots);
            struct ggml_tensor * qnext_state_copy = ggml_view_1d(ctx0, state_copy, qnext_state_slots, 0);
            struct ggml_tensor * ssm_rows = ggml_get_rows(ctx0, ssm_all, qnext_state_copy);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ssm_rows, kv_self.s_ssm_l[il]));
        }
    }

    return gf;
}

ggml_cgraph * llm_build_context::build_defrag(const std::vector<uint32_t> & ids) {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    for (uint32_t i = 0; i < ids.size(); ++i) {
        const uint32_t id = ids[i];

        if (i == id || id == ids.size()) {
            continue;
        }

        uint32_t nm = 1;

        while (i + nm < ids.size() && ids[i + nm] == id + nm) {
            nm++;
        }

        for (int il = 0; il < n_layer; ++il) {
            if (llm_arch_is_hybrid(model.arch) && hparams.is_recurrent(il)) {
                continue;
            }
            if (kv_self.k_l[il] == nullptr || kv_self.is_nvme_streamed(il)) {
                continue;
            }
            const int64_t n_head_kv = hparams.n_head_kv(il);
            const int64_t cache_head_k = kv_self.k_l[il]->ne[0];
            const int64_t cache_k_gqa = cache_head_k * n_head_kv;

            ggml_tensor * view_k_src = ggml_view_2d(ctx0, kv_self.k_l[il],
                    cache_k_gqa, nm,
                    ggml_row_size(kv_self.k_l[il]->type, cache_head_k)*n_head_kv,
                    ggml_row_size(kv_self.k_l[il]->type, cache_head_k)*n_head_kv*i);

            ggml_tensor * view_k_dst = ggml_view_2d(ctx0, kv_self.k_l[il],
                    cache_k_gqa, nm,
                    ggml_row_size(kv_self.k_l[il]->type, cache_head_k)*n_head_kv,
                    ggml_row_size(kv_self.k_l[il]->type, cache_head_k)*n_head_kv*id);

            ggml_tensor * view_v_src = nullptr;
            ggml_tensor * view_v_dst = nullptr;

            if (kv_self.v_l.size() > il && kv_self.v_l[il] != nullptr) {
                // Note: with MLA the V cache may not be present.
                if (!kv_self.v_trans) {
                    // Hybrid caches also use token-major values when Flash
                    // Attention is disabled. Follow the stored layout.
                    const int64_t cache_v_gqa = kv_self.v_l[il]->ne[0] / kv_self.size;
                    view_v_src = ggml_view_2d(ctx0, kv_self.v_l[il],
                            cache_v_gqa, nm,
                            ggml_row_size(kv_self.v_l[il]->type, cache_v_gqa),
                            ggml_row_size(kv_self.v_l[il]->type, cache_v_gqa)*i);

                    view_v_dst = ggml_view_2d(ctx0, kv_self.v_l[il],
                            cache_v_gqa, nm,
                            ggml_row_size(kv_self.v_l[il]->type, cache_v_gqa),
                            ggml_row_size(kv_self.v_l[il]->type, cache_v_gqa)*id);
                } else {
                    const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
                    view_v_src = ggml_view_2d(ctx0, kv_self.v_l[il],
                            nm, n_embd_v_gqa,
                            ggml_row_size(kv_self.v_l[il]->type, kv_self.size),
                            ggml_row_size(kv_self.v_l[il]->type, i));

                    view_v_dst = ggml_view_2d(ctx0, kv_self.v_l[il],
                            nm, n_embd_v_gqa,
                            ggml_row_size(kv_self.v_l[il]->type, kv_self.size),
                            ggml_row_size(kv_self.v_l[il]->type, id));
                }
            }

            // Defrag moves toward lower cache indices, so a source range can
            // overlap its destination. Stage through graph-owned storage: the
            // CPU quantized copy path uses memcpy and cannot safely handle an
            // overlapping in-place copy.
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_dup(ctx0, view_k_src), view_k_dst));
            if (view_v_src && view_v_dst) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_dup(ctx0, view_v_src), view_v_dst));
            }

            // DSA lightning-indexer key cache: move the indexer keys alongside k_l. Each cell's
            // indexer key (kr_l row, one per cache cell) must follow its cell, or after defrag the
            // kr_l rows no longer match the cells the indexer scores by cell index. The indexer key
            // is RoPE-encoded at its (unchanged) absolute pos, and defrag does NOT change pos, so a
            // plain row move is correct (no re-RoPE needed; only seq_add/K-shift change pos).
            if ((size_t) il < kv_self.kr_l.size() && kv_self.kr_l[il] != nullptr) {
                const int64_t head_size = hparams.indexer_head_size;
                ggml_tensor * view_kr_src = ggml_view_2d(ctx0, kv_self.kr_l[il],
                        head_size, nm,
                        ggml_row_size(kv_self.kr_l[il]->type, head_size),
                        ggml_row_size(kv_self.kr_l[il]->type, head_size*i));
                ggml_tensor * view_kr_dst = ggml_view_2d(ctx0, kv_self.kr_l[il],
                        head_size, nm,
                        ggml_row_size(kv_self.kr_l[il]->type, head_size),
                        ggml_row_size(kv_self.kr_l[il]->type, head_size*id));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_dup(ctx0, view_kr_src), view_kr_dst));
            }
        }

        i += nm - 1;
    }

    //LLAMA_LOG_INFO("gf->n_nodes = %d\n", gf->n_nodes);

    return gf;
}

// defined below; declared here for use in the MTP embedding path
static struct ggml_tensor * llm_build_hadamard_rotate(
        struct ggml_context * ctx0,
        struct ggml_tensor * cur,
        const llama_hadamard_transform & t,
        bool inverse, bool fuse_signs);

struct ggml_tensor * llm_build_context::build_inp_embd_mtp(struct ggml_tensor * mtp_tok_embd) {
    struct ggml_tensor * cur = nullptr;

    lctx.inp_engram_gate_mask = nullptr;
    lctx.inp_engram_rows.clear();
    lctx.inp_engram_gate_ids.clear();
    if (batch.token) {
        if (lctx.inp_tokens == nullptr) {
            lctx.inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, batch.n_tokens);

            cb(lctx.inp_tokens, "inp_tokens", -1);
            ggml_set_input(lctx.inp_tokens);
        }

        cur = ggml_get_rows(ctx0, mtp_tok_embd, lctx.inp_tokens);

        // undo the Hadamard rotation of the embedding table (latent token embedding);
        // without this the draft head consumes embeddings in the rotated basis
        if (auto rot = lctx.model.hadamard_rotation(mtp_tok_embd); rot != nullptr) {
            cur = llm_build_hadamard_rotate(ctx0, cur, *rot, true, false);
        }
    } else {
        if (lctx.inp_embd == nullptr) {
            lctx.inp_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, batch.n_tokens);
            ggml_set_input(lctx.inp_embd);
        }
        cur = lctx.inp_embd;
    }

    cb(cur, "inp_embd", -1);

    return cur;
}

struct ggml_tensor * llm_build_context::build_inp_mtp_states(int64_t n_hidden) {
    struct ggml_tensor * hidden_state = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_hidden, n_tokens);
    cb(hidden_state, "inp_mtp_states", -1);
    ggml_set_input(hidden_state);
    lctx.inp_mtp_states = hidden_state;
    return hidden_state;
}

struct ggml_tensor * llm_build_context::build_mtp_input(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * hidden_state,
        struct ggml_tensor * token_embd,
        int il,
    const char * output_name) {
    GGML_ASSERT(hidden_state->ne[0] == n_embd);
    GGML_ASSERT(ggml_are_same_shape(hidden_state, token_embd));

    struct ggml_tensor * hidden_state_norm = llm_build_norm(ctx0, hidden_state, hparams,
            mtp_layer.nextn.hnorm, nullptr, LLM_NORM_RMS, cb, il);
    struct ggml_tensor * token_emb_norm = llm_build_norm(ctx0, token_embd, hparams,
            mtp_layer.nextn.enorm, nullptr, LLM_NORM_RMS, cb, il);
    struct ggml_tensor * result;
    if (mtp_layer.nextn.eh_proj != nullptr) {
        struct ggml_tensor * combined = ggml_concat(ctx0, token_emb_norm, hidden_state_norm, 0);
        cb(combined, "mtp_concat", il);
        result = llm_build_lora_mm(lctx, ctx0, mtp_layer.nextn.eh_proj, combined);
    } else {
        result = ggml_add(ctx0, token_emb_norm, hidden_state_norm);
    }
    if (output_name != nullptr) {
        cb(result, output_name, il);
    }
    return result;
}

ggml_tensor * llm_build_context::build_inp_pos() {
    int n_pos_per_embd = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE ? 4 : 1;
    lctx.inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, int64_t(n_tokens)*n_pos_per_embd);
    cb(lctx.inp_pos, "inp_pos", -1);
    ggml_set_input(lctx.inp_pos);
    return lctx.inp_pos;
}

ggml_tensor * llm_build_context::build_input_scale(int n_tokens) {
    int n_pos_per_token = 1;
    lctx.inp_scale = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens*n_pos_per_token);
    cb(lctx.inp_scale, "inp_scale", -1);
    ggml_set_input(lctx.inp_scale);
    return lctx.inp_scale;
}

ggml_tensor * llm_build_context::build_rope_factors(int il) {
    // choose long/short freq factors based on the context size
    const auto n_ctx_pre_seq = cparams.n_ctx / cparams.n_seq_max;

    if (model.layers[il].rope_freqs != nullptr) {
        return model.layers[il].rope_freqs;
    }

    if (n_ctx_pre_seq > hparams.n_ctx_orig_yarn) {
        return model.layers[il].rope_long;
    }

    return model.layers[il].rope_short;
}

ggml_tensor * llm_build_context::build_inp_out_ids() {
    lctx.inp_out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    cb(lctx.inp_out_ids, "inp_out_ids", -1);
    ggml_set_input(lctx.inp_out_ids);
    return lctx.inp_out_ids;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask(bool causal) {
    if (causal && flash_attn) {
        if (lctx.implicit_causal_mask_eligible(kv_self, &batch, n_kv, causal, worst_case)) {
            lctx.inp_KQ_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
            cb(lctx.inp_KQ_mask, "KQ_mask", -1);
            ggml_set_input(lctx.inp_KQ_mask);
            return lctx.inp_KQ_mask;
        }
        lctx.inp_KQ_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask, "KQ_mask", -1);
        ggml_set_input(lctx.inp_KQ_mask);
        return lctx.inp_KQ_mask;
    }
    lctx.inp_KQ_mask = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv,     GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask, "KQ_mask", -1);
    ggml_set_input(lctx.inp_KQ_mask);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask, GGML_TYPE_F16) : lctx.inp_KQ_mask;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask_swa(bool causal) {
    GGML_ASSERT(hparams.n_swa > 0);
    if (causal && flash_attn) {
        lctx.inp_KQ_mask_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask_swa, "KQ_mask_swa", -1);
        ggml_set_input(lctx.inp_KQ_mask_swa);
        return lctx.inp_KQ_mask_swa;
    }

    lctx.inp_KQ_mask_swa = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv,     GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask_swa, "KQ_mask_swa", -1);
    ggml_set_input(lctx.inp_KQ_mask_swa);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask_swa, GGML_TYPE_F16) : lctx.inp_KQ_mask_swa;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask_swa_win(int64_t n_kv_win, bool causal) {
    GGML_ASSERT(hparams.n_swa > 0);
    GGML_ASSERT(n_kv_win > 0);
    if (causal && flash_attn) {
        lctx.inp_KQ_mask_swa_win = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv_win, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask_swa_win, "KQ_mask_swa_win", -1);
        ggml_set_input(lctx.inp_KQ_mask_swa_win);
        return lctx.inp_KQ_mask_swa_win;
    }

    lctx.inp_KQ_mask_swa_win = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_win,  GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask_swa_win, "KQ_mask_swa_win", -1);
    ggml_set_input(lctx.inp_KQ_mask_swa_win);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask_swa_win, GGML_TYPE_F16) : lctx.inp_KQ_mask_swa_win;
}

ggml_tensor * llm_build_context::build_swa_mask_for_graph(uint32_t window, bool compacted, bool * windowed,
        const llama_kv_cache * kv) {
    if (windowed) *windowed = false;
    lctx.swa_window_view = {};

    if (window == 0) {
        return nullptr;
    }

    // non-causal image decode: full mask, unless the arch handles the non-causal
    // span inside the window view (swa_full_non_causal, e.g. DSV4 vision)
    if (!cparams.causal_attn && !hparams.swa_full_non_causal) {
        return build_inp_KQ_mask_swa();
    }

    const llama_kv_cache & cache = kv ? *kv : kv_self;
    const int32_t cache_n_kv = kv ? (int32_t) kv->n : n_kv;

    const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
    const int64_t live = !compacted ? 0 : kv ? (int64_t) kv->live_swa()
        : (int64_t) swa_head - (int64_t) kv_self.sink_rows + n_tokens;
    const llama_swa_window_view view = compacted
        ? llama_swa_calc_window_view_compact(live, cache.sink_rows, n_tokens, window, pad)
        : llama_swa_calc_window_view(cache_n_kv, n_tokens, window, pad);

    if (!view.engaged) {
        return build_inp_KQ_mask_swa();
    }

    lctx.swa_window_view = {
        true,
        compacted,
        cache_n_kv,
        n_tokens,
        window,
        pad,
        view.w_view,
        view.win_off,
    };
    if (windowed) *windowed = true;
    return build_inp_KQ_mask_swa_win(view.w_view);
}

//build_mhc_post: x = 4096 x 4096 x 1 x 1, post = 4 x 4096 x 1 x 1, residual = 4096 x 4 x 4096 x 1, comb = 4 x 4 x 4096 x 1
//build_mhc_post: x = 4096 x 1 x 1 x 1,    post = 4 x 1 x 1 x 1,    residual = 4096 x 4 x 1 x 1,    comb = 4 x 4 x 1 x 1
// x        = n_embd x n_tokens           <--- y in Pangu
// post     = 4 x n_tokens                <--- h_post in Pangu
// residual = n_embd x 4 x n_tokens       <--- Rin in Pangu
// comb     = 4 x 4 x n_tokens

ggml_tensor * llm_build_context::build_mhc_post(
        ggml_tensor * x,
        ggml_tensor * post,
        ggml_tensor * residual,
        ggml_tensor * comb,
        int64_t n_embd,
        int64_t n_stream,
        bool comb_output_dim0) {
    GGML_UNUSED(n_embd);
    GGML_UNUSED(n_stream);
    GGML_UNUSED(comb_output_dim0);
    return ggml_hc_post(ctx0, x, post, residual, comb);
}

ggml_tensor * llm_build_context::build_mhc_weighted_sum(
        ggml_tensor * x,
        ggml_tensor * weights,
        int64_t n_embd,
        int64_t n_stream) {
    const int64_t n_tokens = x->ne[2];
    ggml_tensor * out = nullptr;

    if (weights->ne[3] == 1 && x->ne[3] == 1) {
        auto w = ggml_reshape_4d(ctx0, weights, 1, weights->ne[0], weights->ne[1], weights->ne[2]);
        return ggml_mul_multi_add(ctx0, x, w);
    }
    for (int64_t stream = 0; stream < n_stream; ++stream) {
        ggml_tensor * x_stream = ggml_cont(ctx0,
                ggml_view_2d(ctx0, x, n_embd, n_tokens,
                        x->nb[2], stream*x->nb[1]));
        ggml_tensor * weight = ggml_cont(ctx0,
                ggml_view_2d(ctx0, weights, 1, n_tokens,
                        weights->nb[1], stream*weights->nb[0]));
        ggml_tensor * cur = ggml_mul(ctx0, x_stream, weight);
        out = out ? ggml_add(ctx0, out, cur) : cur;
    }

    return out;
}

ggml_tensor * llm_build_context::build_mhc_pre_projection(
        ggml_tensor * x,
        ggml_tensor * fn,
        ggml_tensor * gamma,
        int64_t n_embd,
        int64_t n_stream,
        float norm_rms_eps,
        bool force_contiguous) {
    if (force_contiguous && !ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, n_embd*n_stream, x->ne[2]);
    ggml_tensor * normed = gamma ? ggml_fused_rms_norm(ctx0, flat, gamma, hparams.f_norm_rms_eps) :
                                   ggml_rms_norm(ctx0, flat, norm_rms_eps);

    return ggml_mul_mat(ctx0, fn, normed);
}

ggml_tensor * llm_build_context::build_per_layer_inputs(
        ggml_tensor * inputs_embeds,
        ggml_tensor * inp_per_layer,
        int64_t n_embd_per_layer,
        int64_t n_layer,
        float eps_scale) {
    const int64_t n_tokens = inputs_embeds->ne[1];

    ggml_tensor * proj = ggml_mul_mat(ctx0, model.per_layer_model_proj, inputs_embeds);
    cb(proj, "per_layer_proj", -1);
    proj = ggml_reshape_3d(ctx0, proj, n_embd_per_layer, n_layer, n_tokens);
    proj = llm_build_norm(ctx0, proj, hparams, model.per_layer_proj_norm, nullptr,
            LLM_NORM_RMS, cb, -1, eps_scale);
    cb(proj, "per_layer_proj_normed", -1);

    ggml_tensor * out = ggml_add(ctx0, proj, inp_per_layer);
    out = ggml_scale(ctx0, out, 1.0f/sqrtf(2.0f));
    cb(out, "inp_per_layer", -1);

    // [n_embd_per_layer, n_tokens, n_layer] strided view
    return ggml_permute(ctx0, out, 0, 2, 1, 3);
}

ggml_tensor * llm_build_context::build_inp_mean() {
    lctx.inp_mean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_tokens);
    cb(lctx.inp_mean, "inp_mean", -1);
    ggml_set_input(lctx.inp_mean);
    return lctx.inp_mean;
}

ggml_tensor * llm_build_context::build_inp_cls() {
    lctx.inp_cls = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    cb(lctx.inp_cls, "inp_cls", -1);
    ggml_set_input(lctx.inp_cls);
    return lctx.inp_cls;
}

ggml_tensor * llm_build_context::build_inp_s_copy() {
    lctx.inp_s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kv_self.size);
    cb(lctx.inp_s_copy, "inp_s_copy", -1);
    ggml_set_input(lctx.inp_s_copy);
    return lctx.inp_s_copy;
}

ggml_tensor * llm_build_context::build_inp_s_mask() {
    lctx.inp_s_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_kv);
    cb(lctx.inp_s_mask, "inp_s_mask", -1);
    ggml_set_input(lctx.inp_s_mask);
    return lctx.inp_s_mask;
}

ggml_tensor * llm_build_context::build_inp_s_seq() {
    lctx.inp_s_seq = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    cb(lctx.inp_s_seq, "inp_s_seq", -1);
    ggml_set_input(lctx.inp_s_seq);
    return lctx.inp_s_seq;
}

ggml_cgraph * llm_build_context::append_pooling(struct ggml_cgraph * gf) {
    // find result_norm tensor for input
    struct ggml_tensor * inp = nullptr;
    if (lctx.cparams.mtp) {
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            if (strcmp(gf->nodes[i]->name, "result_mtp_embd") == 0) {
                inp = gf->nodes[i];
                break;
            }
        }
    }
    if (!inp) {
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            inp = gf->nodes[i];

            if (strcmp(inp->name, "result_norm") == 0 ||
                strcmp(inp->name, "result_embd") == 0 ||
                strcmp(inp->name, "output_normed") == 0) {
                break;
            }
            inp = nullptr;
        }
    }
    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");
    const bool is_mtp_hidden = strcmp(inp->name, "result_mtp_embd") == 0;

    struct ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_MEAN:
            {
                struct ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                struct ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    if (!is_mtp_hidden || pooling_type != LLAMA_POOLING_TYPE_NONE) {
        cb(cur, "result_embd_pooled", -1);
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}

ggml_tensor * llm_build_context::llm_build_pos_bucket(bool causal) {
    if (causal) {
        lctx.inp_pos_bucket = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv,     n_tokens);
    } else {
        lctx.inp_pos_bucket = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    }

    ggml_set_input(lctx.inp_pos_bucket);
    cb(lctx.inp_pos_bucket, "pos_bucket", -1);

    return lctx.inp_pos_bucket;
}

ggml_tensor * llm_build_context::llm_build_pos_bias(struct ggml_tensor * pos_bucket, struct ggml_tensor * attn_rel_b) {
    struct ggml_tensor * pos_bucket_1d = ggml_view_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1], 0);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    struct ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_view_3d(ctx0, pos_bias, pos_bias->ne[0], lctx.inp_pos_bucket->ne[0], lctx.inp_pos_bucket->ne[1], ggml_element_size(pos_bias) * pos_bias->ne[0], ggml_element_size(pos_bias) * pos_bias->ne[0] * lctx.inp_pos_bucket->ne[0],  0);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_permute(ctx0, pos_bias, 2, 0, 1, 3);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_cont(ctx0, pos_bias);
    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

// Prism ternary Hadamard transform (forward: H(Dx), inverse: D(Hz))
static struct ggml_tensor * llm_build_hadamard_rotate(
        struct ggml_context * ctx0,
        struct ggml_tensor * cur,
        const llama_hadamard_transform & t,
        bool inverse, bool fuse_signs) {
    if (t.block_size == 0) {
        return cur;
    }
    struct ggml_tensor * res = cur;
    if (res->type != GGML_TYPE_F32) {
        res = ggml_cast(ctx0, res, GGML_TYPE_F32);
    }
    if (!inverse && t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order (GDN v-grouped)
        struct ggml_tensor * x = ggml_is_contiguous(res) ? res : ggml_cont(ctx0, res);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        res = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    const bool signs_first = !inverse;
    if (t.signs && fuse_signs && ggml_is_contiguous(res) && ggml_is_contiguous(t.signs) && ggml_nrows(t.signs) == 1 &&
        res->ne[0] == t.signs->ne[0] && res->type == GGML_TYPE_F32 && t.signs->type == GGML_TYPE_F32) {
        return ggml_signed_hadamard(ctx0, res, t.signs, t.block_size, signs_first);
    }
    if (signs_first && t.signs) {
        res = ggml_mul(ctx0, res, t.signs);
    }
    const int64_t n = t.block_size;
    GGML_ASSERT(n > 0 && ggml_nelements(res) % n == 0);
    struct ggml_tensor * rot;
    if (!ggml_is_contiguous(res)) {
        rot = ggml_cont_2d(ctx0, res, n, ggml_nelements(res)/n);
    } else {
        rot = ggml_reshape_2d(ctx0, res, n, ggml_nelements(res)/n);
    }
    rot = ggml_hadamard(ctx0, rot, (int) n);
    struct ggml_tensor * out = ggml_reshape_4d(ctx0, rot, res->ne[0], res->ne[1], res->ne[2], res->ne[3]);
    if (!signs_first && t.signs) {
        out = ggml_mul(ctx0, out, t.signs);
    }
    return out;
}

ggml_tensor * llm_build_context::llm_build_inp_embd(
        struct ggml_context * ctx,
       struct llama_context & lctx,
        const llama_hparams & hparams,
          const llama_batch & batch,
         struct ggml_tensor * tok_embd,
         const llm_build_cb & cb) {
    const int64_t n_embd = hparams.n_embd;

    struct ggml_tensor * inpL;

    lctx.inp_engram_gate_mask = nullptr;
    lctx.inp_engram_rows.clear();
    lctx.inp_engram_gate_ids.clear();
    if (batch.token) {
        const bool fs_mixed_embd = lctx.fusespec.pass.active && lctx.fusespec.pass.draft_embd != nullptr;
        if (fs_mixed_embd) {
            const int32_t n_verify = std::clamp(lctx.fusespec.pass.n_verify, 0, (int32_t) batch.n_tokens);
            const int32_t n_draft  = (int32_t) batch.n_tokens - n_verify;
            if (n_draft > 0) {
                lctx.fusespec.inp_draft_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_draft);
                cb(lctx.fusespec.inp_draft_embd, "inp_fusespec_draft_embd", -1);
                ggml_set_input(lctx.fusespec.inp_draft_embd);
                if (n_verify > 0) {
                    lctx.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_verify);
                    cb(lctx.inp_tokens, "inp_tokens", -1);
                    ggml_set_input(lctx.inp_tokens);
                    ggml_tensor * verify_embd = ggml_get_rows(ctx, tok_embd, lctx.inp_tokens);
                    if (auto rot = lctx.model.hadamard_rotation(tok_embd); rot != nullptr) {
                        verify_embd = llm_build_hadamard_rotate(ctx, verify_embd, *rot, true, false);
                    }
                    inpL = ggml_concat(ctx, verify_embd, lctx.fusespec.inp_draft_embd, 1);
                } else {
                    inpL = lctx.fusespec.inp_draft_embd;
                }
                cb(inpL, "inp_embd", -1);
            } else {
                lctx.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch.n_tokens);
                cb(lctx.inp_tokens, "inp_tokens", -1);
                ggml_set_input(lctx.inp_tokens);
                inpL = ggml_get_rows(ctx, tok_embd, lctx.inp_tokens);
                cb(inpL, "inp_embd", -1);
                if (auto rot = lctx.model.hadamard_rotation(tok_embd); rot != nullptr) {
                    inpL = llm_build_hadamard_rotate(ctx, inpL, *rot, true, false);
                }
            }
        } else {
            lctx.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch.n_tokens);
            cb(lctx.inp_tokens, "inp_tokens", -1);
            ggml_set_input(lctx.inp_tokens);

            inpL = ggml_get_rows(ctx, tok_embd, lctx.inp_tokens);
            cb(inpL, "inp_embd", -1);

            // undo the Hadamard rotation of the embedding table
            if (auto rot = lctx.model.hadamard_rotation(tok_embd); rot != nullptr) {
                inpL = llm_build_hadamard_rotate(ctx, inpL, *rot, true, false);
            }
        }
    } else {
       lctx.inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, batch.n_tokens);
        inpL = lctx.inp_embd;
        ggml_set_input(lctx.inp_embd);
    }

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx, inpL, hparams.f_embedding_scale);
    }

    cb(inpL, "inp_embd", -1);

    return inpL;
}

void llm_build_context::llm_build_kv_store(
       struct llama_context & lctx,
        struct ggml_context * ctx,
        const llama_hparams & hparams,
        const llama_cparams & cparams,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * k_cur,
         struct ggml_tensor * v_cur,
                    int32_t   n_tokens,
                    int32_t   kv_head,
         const llm_build_cb & cb,
                    int64_t   il,
         struct ggml_tensor * k_dst_override,
         struct ggml_tensor * v_dst_override,
                    int64_t   v_cap_rows_override) {
    const int64_t n_ctx = cparams.n_ctx;
    const int32_t n_cache_rows = kv.rows(il);

    //const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_v_gqa  = hparams.n_embd_v_gqa(il);
    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);

    GGML_ASSERT(kv.size == n_ctx);

    //struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, kv.k_l[il], n_tokens*n_embd_k_gqa,
    //        (ggml_row_size(kv.k_l[il]->type, n_embd_k_gqa))*kv_head);
    //cb(k_cache_view, "k_cache_view", il);

    ggml_tensor * k_dst = k_dst_override != nullptr ? k_dst_override : kv.active_k((int) il);
    ggml_tensor * v_dst = v_dst_override != nullptr ? v_dst_override : kv.active_v((int) il);
    const int64_t v_cap_rows = v_cap_rows_override > 0 ? v_cap_rows_override : (int64_t) n_cache_rows;

    if (k_cur) {
        GGML_ASSERT(2*il+1 < (int)lctx.cache_copies.size());
        const int64_t cache_head_k = k_dst->ne[0];
        GGML_ASSERT(cache_head_k >= n_embd_head_k);
        if (cache_head_k > n_embd_head_k) {
            // k_cur is commonly flattened as [head_dim * heads, tokens].
            // Reshape first so padding is applied independently to every head
            // instead of once at the end of the flattened GQA row.
            k_cur = ggml_reshape_3d(ctx, k_cur, n_embd_head_k, n_head_kv, n_tokens);
            k_cur = ggml_pad(ctx, k_cur, cache_head_k - n_embd_head_k, 0, 0, 0);
        }
        k_cur = ggml_reshape_2d(ctx, k_cur, cache_head_k, n_tokens*n_head_kv);
        const size_t k_row_size = ggml_row_size(k_dst->type, cache_head_k);
        ggml_tensor * k_cache_view = ggml_view_2d(ctx, k_dst, cache_head_k, n_tokens*n_head_kv,
                k_row_size, k_row_size*n_head_kv*kv_head);

        lctx.cache_copies[2*il+0].cpy  = ggml_cpy(ctx, k_cur, k_cache_view);
        lctx.cache_copies[2*il+0].step = k_row_size*n_head_kv;

        // note: storing RoPE-ed version of K in the KV cache
        ggml_build_forward_expand(graph, lctx.cache_copies[2*il+0].cpy);
    }

    if (v_cur) {
        ggml_tensor * v_cache_view = nullptr;
        if (!kv.v_trans) {
            const int64_t logical_head_v = hparams.n_embd_head_v(il);
            const int64_t cache_v_gqa = v_dst->ne[0] / v_cap_rows;
            const int64_t cache_head_v = cache_v_gqa / n_head_kv;
            GGML_ASSERT(cache_v_gqa % n_head_kv == 0 && cache_head_v >= logical_head_v);
            if (cache_head_v > logical_head_v) {
                v_cur = ggml_reshape_3d(ctx, v_cur, logical_head_v, n_head_kv, n_tokens);
                v_cur = ggml_pad(ctx, v_cur, cache_head_v - logical_head_v, 0, 0, 0);
            }
            v_cur = ggml_reshape_2d(ctx, v_cur, cache_head_v, n_tokens*n_head_kv);
            const size_t v_row_size = ggml_row_size(v_dst->type, cache_head_v);
            v_cache_view = ggml_view_2d(ctx, v_dst, cache_head_v, n_tokens*n_head_kv,
                    v_row_size, kv_head*v_row_size*n_head_kv);
            lctx.cache_copies[2*il+1].step = ggml_row_size(v_dst->type, cache_v_gqa);
        } else {
            // note: the V cache is transposed for legacy non-FA layouts
            v_cache_view = ggml_view_2d(ctx, v_dst, n_tokens, n_embd_v_gqa,
                    (n_cache_rows)*ggml_element_size(v_dst),
                    (kv_head)*ggml_element_size(v_dst));
            lctx.cache_copies[2*il+1].step = ggml_element_size(v_dst);

            if (ggml_is_contiguous(v_cur)) {
                // V may arrive as {head_dim, n_head_kv, n_tokens} (e.g. Gemma-4)
                v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_v_gqa, n_tokens);
            }
            v_cur = ggml_transpose(ctx, v_cur);
        }
        cb(v_cache_view, "v_cache_view", il);

        lctx.cache_copies[2*il+1].cpy  = ggml_cpy(ctx, v_cur, v_cache_view);
        ggml_build_forward_expand(graph, lctx.cache_copies[2*il+1].cpy);
    }
}

static bool qwen4exp_explicit_arithmetic(const llama_context & lctx) {
    const char * value = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
    return lctx.model.arch == LLM_ARCH_QWEN4EXP && value && std::strcmp(value, "1") == 0;
}

bool llm_build_context::llm_lora_touches_any(
        const llama_context & lctx,
        std::initializer_list<const ggml_tensor *> tensors) {
    if (lctx.lora_adapters.empty()) {
        return false;
    }
    for (const auto & it : lctx.lora_adapters) {
        if (it.first == nullptr || it.second == 0.0f) {
            continue;
        }
        for (const ggml_tensor * t : tensors) {
            if (t != nullptr && it.first->get_weight(const_cast<ggml_tensor *>(t)) != nullptr) {
                return true;
            }
        }
    }
    return false;
}

ggml_tensor * llm_build_context::llm_build_lora_mm(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,
          struct ggml_tensor * cur, enum ggml_prec precision) {
    struct ggml_tensor * cur_mm = cur;
    if (auto rot = lctx.model.hadamard_rotation(w); rot != nullptr) {
        // several folded weights consume the same input activation; rotate it once per graph.
        // Key by content (signs tensor + transform params), not by the per-weight transform pointer
        const auto memo_key = std::make_tuple((const struct ggml_tensor *) cur, (const struct ggml_tensor *) rot->signs,
                                              rot->block_size, rot->perm_hd, rot->perm_nk, rot->perm_rep);
        const auto memo_it  = lctx.hadamard_memo.find(memo_key);
        if (memo_it != lctx.hadamard_memo.end()) {
            cur_mm = memo_it->second;
        } else {
            cur_mm = llm_build_hadamard_rotate(ctx0, cur, *rot, false, true); //false);
            lctx.hadamard_memo[memo_key] = cur_mm;
        }
    }
    struct ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);
    ggml_mul_mat_set_prec(res, precision);
    for (auto & it : lctx.lora_adapters) {
        struct llama_lora_weight * lora = it.first->get_weight(w);
        if (lora == nullptr) {
            continue;
        }
        const float alpha = it.first->alpha;
        const float rank  = (float) lora->b->ne[0];
        const float scale = alpha ? it.second * alpha / rank : it.second;

        // FuseSpec row-gated LoRA (Eq. 3-4):
        //  - Outside a FuseSpec pass (e.g., prompt prefill / fallback decode), a FuseSpec
        //    draft adapter is strictly bypassed (0 FLOPs, bit-exact base model).
        //  - Inside a FuseSpec pass, verification prefix rows [0..n_verify-1] have h_t = 0
        //    (strictly bypassed), while drafting suffix rows [n_verify..n_tok-1] have h_t = 1.
        const bool is_fusespec_draft =
            it.first->is_fusespec_draft ||
            (lctx.fusespec.pass.active &&
             lctx.fusespec.pass.draft_adapter != nullptr &&
             it.first == lctx.fusespec.pass.draft_adapter);
        if (is_fusespec_draft) {
            if (!lctx.fusespec.pass.active) {
                continue;
            }
            if (cur->ne[2] == 1 && cur->ne[3] == 1) {
                const int32_t n_tok    = (int32_t) cur->ne[1];
                const int32_t n_verify = std::clamp(lctx.fusespec.pass.n_verify, 0, n_tok);
                const int32_t n_draft  = n_tok - n_verify;
                if (n_draft <= 0) {
                    continue;
                }
                if (n_verify > 0) {
                    struct ggml_tensor * cur_draft = ggml_view_2d(
                            ctx0, cur, cur->ne[0], n_draft, cur->nb[1], (size_t) n_verify * cur->nb[1]);
                    struct ggml_tensor * a_cur = ggml_mul_mat(ctx0, lora->a, cur_draft);
                    ggml_mul_mat_set_prec(a_cur, precision);
                    struct ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lora->b, a_cur);
                    ggml_mul_mat_set_prec(ab_cur, precision);
                    ab_cur = ggml_scale(ctx0, ab_cur, scale);
                    struct ggml_tensor * res_verify = ggml_view_2d(ctx0, res, res->ne[0], n_verify, res->nb[1], 0);
                    struct ggml_tensor * res_draft  = ggml_view_2d(
                            ctx0, res, res->ne[0], n_draft, res->nb[1], (size_t) n_verify * res->nb[1]);
                    struct ggml_tensor * res_draft_add = ggml_add(ctx0, res_draft, ab_cur);
                    res = ggml_concat(ctx0, res_verify, res_draft_add, 1);
                    continue;
                }
            }
        }

        struct ggml_tensor * a_cur = ggml_mul_mat(ctx0, lora->a, cur);
        ggml_mul_mat_set_prec(a_cur, precision);
        struct ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lora->b, a_cur);
        ggml_mul_mat_set_prec(ab_cur, precision);
        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }
    return res;
}

ggml_tensor * llm_build_context::build_mla_expanded_pp(const mla_pp_params & p) {
    GGML_ASSERT(p.q && p.cache && p.wkv_b);
    GGML_ASSERT(p.n_head > 0 && p.n_embd_head_k > 0 && p.n_embd_head_v > 0 && p.kv_lora_rank > 0);

    const int64_t n_tokens = this->n_tokens;
    const int64_t n_kv = this->n_kv;
    const int64_t n_extra = p.n_extra;
    const int64_t nope = p.n_embd_head_k - n_extra;
    const int64_t n_per_head = p.wkv_b->ne[1] / p.n_head;
    GGML_ASSERT(n_per_head == nope + p.n_embd_head_v);

    auto kv_cache_nope = ggml_view_2d(ctx0, p.cache, p.kv_lora_rank, n_kv,
            p.cache->nb[1], ggml_row_size(p.cache->type, n_extra));
    cb(kv_cache_nope, "kv_cache_nope", p.il);

    const int64_t kv_f32_size = p.wkv_b->ne[1] * n_kv * sizeof(float) / (1024 * 1024);
    int n_max_head = p.n_head;
    if (lctx.cparams.attn_max_batch > 0 && kv_f32_size > lctx.cparams.attn_max_batch) {
        n_max_head = 1;
        for (int niter = 2; niter < p.n_head; ++niter) {
            if (p.n_head % niter == 0 && kv_f32_size / niter <= lctx.cparams.attn_max_batch) {
                n_max_head = p.n_head / niter;
                break;
            }
        }
    }
    GGML_ASSERT(p.n_head % n_max_head == 0);

    auto kv_cache_rope = ggml_view_3d(ctx0, p.cache, n_extra, n_kv, 1,
            p.cache->nb[1], p.cache->nb[2], 0);
    cb(kv_cache_rope, "kv_cache_rope", p.il);

    auto kv_type = lctx.backends.size() == 1 && lctx.backends.front() == lctx.backend_cpu
        ? p.cache->type : GGML_TYPE_F16;

    ggml_tensor repeater = {};
    repeater.ne[0] = n_extra; repeater.ne[1] = n_kv; repeater.ne[2] = n_max_head; repeater.ne[3] = 1;
    ggml_tensor * k_rope;
    if (kv_cache_rope->type == kv_type) {
        k_rope = ggml_repeat(ctx0, kv_cache_rope, &repeater);
    } else {
        k_rope = ggml_repeat(ctx0, ggml_cast(ctx0, kv_cache_rope, GGML_TYPE_F16), &repeater);
    }
    cb(k_rope, "k_rope", p.il);

    ggml_tensor * cur = nullptr;
    for (int iter = 0; iter < p.n_head / n_max_head; ++iter) {
        auto wkv_b = ggml_view_2d(ctx0, p.wkv_b, p.wkv_b->ne[0], n_per_head * n_max_head,
                p.wkv_b->nb[1], p.wkv_b->nb[1] * n_per_head * n_max_head * iter);

        auto kv_f32 = ggml_mul_mat(ctx0, wkv_b, kv_cache_nope);
        cb(kv_f32, "kv_f32", p.il);

        auto v_f32 = ggml_view_3d(ctx0, kv_f32, p.n_embd_head_v, n_kv, n_max_head,
                ggml_row_size(kv_f32->type, n_max_head * n_per_head),
                ggml_row_size(kv_f32->type, n_per_head),
                ggml_row_size(kv_f32->type, nope));
        cb(v_f32, "v_f32", p.il);

        auto k_nope_f32 = ggml_view_3d(ctx0, kv_f32, nope, n_kv, n_max_head,
                ggml_row_size(kv_f32->type, n_max_head * n_per_head),
                ggml_row_size(kv_f32->type, n_per_head), 0);
        cb(k_nope_f32, "k_nope_f32", p.il);

        auto v = ggml_cast(ctx0, v_f32, kv_type);
        auto k_nope = ggml_cast(ctx0, k_nope_f32, kv_type);
        cb(v, "v", p.il);
        cb(k_nope, "k_nope", p.il);

        auto k = ggml_concat(ctx0, k_rope, k_nope, 0);
        cb(k, "k", p.il);
        if (p.gf) {
            ggml_build_forward_expand(p.gf, k);
        }

        auto q_iter = ggml_view_3d(ctx0, p.q, p.q->ne[0], p.q->ne[1], n_max_head,
                p.q->nb[1], p.q->nb[2], p.q->nb[2] * n_max_head * iter);

        auto kqv = ggml_flash_attn_ext(ctx0, q_iter, k, v, p.mask, p.kq_scale,
                hparams.f_max_alibi_bias, 0.f);
        if (p.force_flash_f32 || p.q->ne[1] <= 8) {
            ggml_flash_attn_ext_set_prec(kqv, GGML_PREC_F32);
        }
        if (p.dsa_last_full_sorted) {
            kqv->src[5] = p.dsa_last_full_sorted;
        }
        cb(kqv, "kqv", p.il);

        auto kqv_2d = ggml_reshape_2d(ctx0, kqv, p.n_embd_head_v * n_max_head, n_tokens);
        cur = cur ? ggml_concat(ctx0, cur, kqv_2d, 0) : kqv_2d;
        cb(cur, "kqv_expanded", p.il);
        if (p.gf) {
            ggml_build_forward_expand(p.gf, cur);
        }
    }
    return cur;
}

ggml_tensor * llm_build_context::build_mla_output_gate(
        llama_context & lctx,
        ggml_context * ctx0,
        ggml_tensor * output,
        ggml_tensor * input,
        ggml_tensor * gate_w,
        int64_t head_dim,
        int64_t n_head,
        int il,
        const llm_build_cb & cb) {
    auto gate = llm_build_lora_mm(lctx, ctx0, gate_w, input);
    gate = ggml_reshape_3d(ctx0, gate, 1, n_head, output->ne[1]);
    cb(gate, "attn_gate", il);

    output = ggml_reshape_3d(ctx0, output, head_dim, n_head, output->ne[1]);
    output = ggml_fused_mul_unary(ctx0, gate, output, GGML_UNARY_OP_SIGMOID);
    output = ggml_reshape_2d(ctx0, output, head_dim * n_head, output->ne[2]);
    cb(output, "attn_gated", il);
    return output;
}

ggml_tensor * llm_build_context::llm_build_lora_mm_id(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,   // struct ggml_tensor * as
          struct ggml_tensor * cur, // struct ggml_tensor * b
          struct ggml_tensor * ids,
          struct ggml_tensor * cache_w,
          struct ggml_tensor * cache_ids,
          bool fuse_signs) {
    struct ggml_tensor * cur_mm = cur;
    if (auto rot = lctx.model.hadamard_rotation(w); rot != nullptr) {
        // several folded weights consume the same input activation; rotate it once per graph.
        // Key by content (signs tensor + transform params), not by the per-weight transform pointer
        const auto memo_key = std::make_tuple((const struct ggml_tensor *) cur, (const struct ggml_tensor *) rot->signs,
                                              rot->block_size, rot->perm_hd, rot->perm_nk, rot->perm_rep);
        const auto memo_it  = lctx.hadamard_memo.find(memo_key);
        if (memo_it != lctx.hadamard_memo.end()) {
            cur_mm = memo_it->second;
        } else {
            cur_mm = llm_build_hadamard_rotate(ctx0, cur, *rot, false, fuse_signs);
            lctx.hadamard_memo[memo_key] = cur_mm;
        }
    }
    struct ggml_tensor * res = ggml_mul_mat_id(ctx0, cache_w ? cache_w : w, cur_mm, cache_ids ? cache_ids : ids);
    for (auto & it : lctx.lora_adapters) {
        struct llama_lora_weight * lora = it.first->get_weight(w);
        if (lora == nullptr) {
            continue;
        }
        const float alpha = it.first->alpha;
        const float rank  = (float) lora->b->ne[0];
        const float scale = alpha ? it.second * alpha / rank : it.second;
        struct ggml_tensor * ab_cur = ggml_mul_mat_id(
            ctx0, lora->b,
            ggml_mul_mat_id(ctx0, lora->a, cur, ids),
            ids
        );
        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }
    return res;
}

ggml_tensor * llm_build_context::llm_build_norm(
        ggml_context * ctx,
         ggml_tensor * cur,
        const llama_hparams & hparams,
         ggml_tensor * mw,
         ggml_tensor * mb,
              llm_norm_type   type,
         const llm_build_cb & cb, int il, float scale_eps) {

    if (type == LLM_NORM_RMS && mw) {
        cur = ggml_fused_rms_norm(ctx, cur, mw, scale_eps * hparams.f_norm_rms_eps);
        if (mb) {
            cb(cur, "fused_norm", il);
            cur = ggml_add(ctx, cur, mb);
        }
        return cur;
    }

    switch (type) {
        case LLM_NORM:     cur = ggml_norm    (ctx, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS: cur = ggml_rms_norm(ctx, cur, scale_eps * hparams.f_norm_rms_eps); break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx, cur, mb);
    }

    return cur;
}

ggml_tensor * llm_build_context::get_input_tensor_sm_graph(ggml_context * ctx, ggml_tensor * input, int id) {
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

ggml_tensor * llm_build_context::do_split_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * the_norm, const llama_hparams & hparams,
        const llm_build_cb & cb, int id, int il_cb, bool is_norm) {
    if (the_norm && the_norm->extra) {
        auto norm = (ggml_split_tensor_t *)the_norm->extra;
        GGML_ASSERT(norm->splits[id]);
        if (is_norm) {
            cur = ggml_fused_norm(ctx, cur, norm->splits[id], hparams.f_norm_eps);
        } else {
            cur = llm_build_context::llm_build_norm(ctx, cur, hparams, norm->splits[id], NULL, LLM_NORM_RMS, cb, il_cb);
        }
        cb(cur, "inp_normed", il_cb);
    }
    if (cur->type != GGML_TYPE_F32) {
        cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
    }
    return cur;
}

static ggml_tensor * llm_do_split_post_norm(ggml_context * ctx, ggml_tensor * cur, post_norm_data * pnd, int id, int n_device, const char * tag, int il_cb, const llm_build_cb & cb) {
    auto pn_extra = (ggml_split_tensor_t *)pnd->norm->extra;
    GGML_ASSERT(pn_extra && pn_extra->splits[id]);
    GGML_ASSERT((int)pnd->next_input.size() == n_device);
    cur = ggml_fused_rms_norm(ctx, cur, pn_extra->splits[id], pnd->f_rms_eps);
    cb(cur, tag, il_cb);
    auto add = pnd->next_input[id];
    if (!add) {
        for (int j = 0; j < n_device; ++j) {
            if (pnd->next_input[j]) {
                add = pnd->next_input[j];
                break;
            }
        }
        GGML_ASSERT(add);
    }
    cur = ggml_add(ctx, cur, add);
    cb(cur, "inp_added", il_cb);
    pnd->next_input[id] = cur;
    return cur;
}

ggml_tensor * llm_build_context::llm_build_ffn(
        ggml_context * ctx,
       llama_context & lctx,
         ggml_tensor * ffn_norm,
         ggml_tensor * input,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
            llm_ffn_op_type   type_op,
          llm_ffn_gate_type   type_gate,
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         bool is_norm, ggml_tensor * add_extra,
         ggml_tensor * post_norm, float post_norm_eps,
         post_norm_data * pnd) {

    auto can_fuse_up_gate = [type_op] (const ggml_tensor * u, const ggml_tensor * g) {
        if (u->type == GGML_TYPE_F8_E4M3_KS || u->type == GGML_TYPE_F8_E4M3_B128) return false;
        if (type_op != LLM_FFN_SWIGLU_OAI && type_op != LLM_FFN_SITU) return true;
        return ggml_is_quantized(u->type) && u->type == g->type;
    };

    const char * explicit_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
    const bool explicit_shared = lctx.model.arch == LLM_ARCH_QWEN4EXP &&
            explicit_env && std::strcmp(explicit_env, "1") == 0;
    const ggml_prec shared_precision = explicit_shared ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
    if (explicit_shared) {
        GGML_ASSERT(up && gate && down && !up->extra && !gate->extra && !down->extra);
        GGML_ASSERT(!up_b && !up_s && !gate_b && !gate_s && !down_b && !down_s);
        GGML_ASSERT(type_op == LLM_FFN_SILU && type_gate == LLM_FFN_PAR && lctx.lora_adapters.empty());
    }

    if (!up_b && !up_s && !gate_b && !gate_s && !down_b && !down_s &&
        // gateless FFNs (relu^2(up)) have no gate tensor; this used to dereference it
        up->extra && gate && gate->extra && down->extra && type_gate == LLM_FFN_PAR &&
        !llm_lora_touches_any(lctx, {up, gate}) &&
        (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || type_op == LLM_FFN_SWIGLU_OAI || (type_op == LLM_FFN_SITU && lctx.model.n_gpu_layers == 0) || (type_op == LLM_FFN_GELU && !act_scales))) {
        auto unary_op = type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                        type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU :
                        type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                        type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI;
        auto u = (ggml_split_tensor_t *)up->extra;
        auto g = (ggml_split_tensor_t *)gate->extra;
        auto d = (ggml_split_tensor_t *)down->extra;
        GGML_ASSERT(u->n_device == g->n_device && u->n_device == d->n_device);
        std::vector<ggml_tensor *> ffn(u->n_device, nullptr);
        int id_last = -1;
        for (int id = 0; id < u->n_device; ++id) {
            int il_cb = 1000*(id+1) + il;
            auto split_u = u->splits[id];
            auto split_g = g->splits[id];
            auto split_d = d->splits[id];
            GGML_ASSERT((!split_u && !split_g && !split_d) || (split_u && split_g && split_d));
            if (!split_u) continue;
            auto cur = get_input_tensor_sm_graph(ctx, input, id);
            if (pnd) {
                cur = llm_do_split_post_norm(ctx, cur, pnd, id, u->n_device, "attn_post_norm", il_cb, cb);
            }
            cur = do_split_norm(ctx, cur, ffn_norm, lctx.model.hparams, cb, id, il_cb, is_norm);
            if (input->op != GGML_OP_REDUCE) {
                cur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
            }
            if (lctx.cparams.fused_up_gate &&
                !llm_lora_touches_any(lctx, {up, gate, split_u, split_g}) &&
                can_fuse_up_gate(split_u, split_g)) {
                cur = ggml_fused_up_gate(ctx, split_u, split_g, cur, unary_op);
                cb(cur, "ffn_up_gate", il_cb);
                *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, lctx.model.arch == LLM_ARCH_BAILINGMOE3);
                *(float *)(cur->op_params + 2) = lctx.model.hparams.situ_beta;
                *(float *)(cur->op_params + 3) = lctx.model.hparams.situ_linear_beta;
            } else {
                auto up_cur   = llm_build_lora_mm(lctx, ctx, split_u, cur);
                auto gate_cur = llm_build_lora_mm(lctx, ctx, split_g, cur);
                switch (type_op) {
                    case LLM_FFN_SILU:
                    case LLM_FFN_RELU:
                    case LLM_FFN_GELU: {
                        cur = ggml_fused_mul_unary(ctx, gate_cur, up_cur,
                                type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                                type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU : GGML_UNARY_OP_GELU);
                        *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, lctx.model.arch == LLM_ARCH_BAILINGMOE3);
                        cb(cur, type_op == LLM_FFN_SILU ? "ffn_silu" :
                                type_op == LLM_FFN_RELU ? "ffn_relu" : "ffn_gelu", il_cb);
                    } break;
                    case LLM_FFN_SITU: {
                        const auto & hp = lctx.model.hparams;
                        auto situ_gate = [&](ggml_tensor * x, float beta) {
                            return ggml_mul(ctx, ggml_softcap(ctx, x, 1.0f/beta, beta), ggml_sigmoid(ctx, x));
                        };
                        auto situ_up = [&](ggml_tensor * x, float beta) {
                            return beta > 0.0f ? ggml_softcap(ctx, x, 1.0f/beta, beta) : x;
                        };
                        cur = ggml_mul(ctx, situ_gate(gate_cur, hp.situ_beta), situ_up(up_cur, hp.situ_linear_beta));
                        cb(cur, "ffn_situ", il_cb);
                    } break;
                    case LLM_FFN_SWIGLU_OAI: {
                        cur = ggml_swiglu_oai(ctx, gate_cur, up_cur, 1.702f, 7.0f);
                        cb(cur, "ffn_swiglu_oai", il_cb);
                    } break;
                    default:
                        GGML_ABORT("unsupported split-tensor FFN op");
                }
            }
            cur = llm_build_lora_mm(lctx, ctx, split_d, cur);
            cb(cur, "ffn_down", il_cb);
            if (lctx.model.arch == LLM_ARCH_GLM4 || lctx.model.arch == LLM_ARCH_GLM4_MOE) {
                // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
                ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            }
            if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                cur = ggml_cast(ctx, cur, lctx.cparams.reduce_type);
            }
            if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1 && add_extra->src[id]) {
                // When the reduce op is turned off via op_params[3] == 1, we need to add each src
                // rtaher than add the reduced add_extra result to the ffn reduced ffn result.
                cur = ggml_add(ctx, cur, add_extra->src[id]);
                cb(cur, "ffn_with_extra", il_cb);
            }
            if (graph) {
                ggml_build_forward_expand(graph, cur);
            }
            ffn[id] = cur;
            id_last = id;
        }
        GGML_ASSERT(id_last >= 0);
        if (add_input) {
            ffn[id_last] = ggml_add(ctx, ffn[id_last], input);
            cb(ffn[id_last], "ffn_with_inp", il);
        }
        if (add_extra && !(add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1)) {
            ffn[id_last] = ggml_add(ctx, ffn[id_last], add_extra);
            cb(ffn[id_last], "ffn_with_inp", il);
        }
        auto cur = ggml_reduce(ctx, ffn.data(), u->n_device, GGML_OP_ADD);
        cb(cur, "ffn_combined", il);
        if (graph) {
            ggml_build_forward_expand(graph, cur);
        }
        return cur;
    }

    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
        add_extra->op_params[3] = 0;
    }
    auto cur = input;
    //if (input->op == GGML_OP_REDUCE) {
    //    if (input->src[lctx.model.main_gpu]) cur = input->src[lctx.model.main_gpu];
    //}
    if (ffn_norm) {
        auto the_ffn_norm = ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[lctx.model.main_gpu] : ffn_norm;
        cur = llm_build_norm(ctx, cur, lctx.model.hparams, the_ffn_norm, NULL, is_norm ? LLM_NORM : LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);
    }
    if (cur->type != GGML_TYPE_F32) {
        cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
    }

    // the fused up/gate op consumes the activation as-is; Hadamard-folded (Prism) weights need
    // their activation transform applied once before the fused op (and GPU PQ2_0 supports fused up+gate).
    const bool pq2_gpu_fusable = up && gate && up->type == GGML_TYPE_PQ2_0 && gate->type == GGML_TYPE_PQ2_0 &&
        up->buffer && gate->buffer && !ggml_backend_buffer_is_host(up->buffer) && !ggml_backend_buffer_is_host(gate->buffer);
    if (!explicit_shared && lctx.cparams.fused_up_gate &&
        up && gate && !llm_lora_touches_any(lctx, {up, gate}) &&
        can_fuse_up_gate(up, gate) && ((up->type != GGML_TYPE_PQ2_0) || pq2_gpu_fusable) && up->type != GGML_TYPE_PQ2_0_R8 &&
        up->type != GGML_TYPE_PTQ1_0 && up->type != GGML_TYPE_PTQ1_0_R8 &&
        !up_b && !up_s && !gate_b && !gate_s && type_gate == LLM_FFN_PAR &&
        (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || type_op == LLM_FFN_SWIGLU_OAI || (type_op == LLM_FFN_SITU && lctx.model.n_gpu_layers == 0) || (type_op == LLM_FFN_GELU && !act_scales))) {

        auto hadamard_u = lctx.model.hadamard_rotation(up);
        auto hadamard_g = lctx.model.hadamard_rotation(gate);
        if ((!hadamard_u && !hadamard_g) || (hadamard_u == hadamard_g) || (hadamard_u && hadamard_g && *hadamard_u == *hadamard_g)) {
            if (hadamard_u) {
                const auto memo_key = std::make_tuple((const struct ggml_tensor *) cur, (const struct ggml_tensor *) hadamard_u->signs,
                        hadamard_u->block_size, hadamard_u->perm_hd, hadamard_u->perm_nk, hadamard_u->perm_rep);
                const auto memo_it = lctx.hadamard_memo.find(memo_key);
                if (memo_it != lctx.hadamard_memo.end()) {
                    cur = memo_it->second;
                } else {
                    cur = llm_build_hadamard_rotate(ctx, cur, *hadamard_u, false, true);
                    lctx.hadamard_memo[memo_key] = cur;
                }
            }
            auto unary_op = type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                            type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU :
                            type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                            type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI;
            cur = ggml_fused_up_gate(ctx, up, gate, cur, unary_op);
            cb(cur, "ffn_up_gate", il);
            *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, true);
            *(float *)(cur->op_params + 2) = lctx.model.hparams.situ_beta;
            *(float *)(cur->op_params + 3) = lctx.model.hparams.situ_linear_beta;
            if (down) {
                // Note: llm_build_lora_mm already applies lctx.model.hadamard_rotation(down) once.
                cur = llm_build_lora_mm(lctx, ctx, down, cur);
                cb(cur, "ffn_down", il);
                if (lctx.model.arch == LLM_ARCH_GLM4 || lctx.model.arch == LLM_ARCH_GLM4_MOE) {
                    // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
                    ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
                }
            }
            if (down_b) {
                cur = ggml_add(ctx, cur, down_b);
                cb(cur, "ffn_down_b", il);
            }
            if (down_s) {
                cur = ggml_mul(ctx, cur, down_s);
                cb(cur, "ffn_down_s", il);
            }
            if (post_norm) {
                if (post_norm_eps > 0.0f) {
                    cur = ggml_fused_rms_norm(ctx, cur, post_norm, post_norm_eps);
                } else {
                    cur = llm_build_norm(ctx, cur, lctx.model.hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
                }
                cb(cur, "ffn_post_normed", il);
            }
            if (add_input) {
                cur = ggml_add(ctx, cur, input);
                cb(cur, "ffn_out_with_inp", il);
            }
            if (add_extra) {
                cur = ggml_add(ctx, cur, add_extra);
                cb(cur, "ffn_out_with_inp", il);
            }
            return cur;
        }
    }

    struct ggml_tensor * tmp = up ? llm_build_lora_mm(lctx, ctx, up, cur, shared_precision) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = llm_build_lora_mm(lctx, ctx, gate, tmp, shared_precision);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = llm_build_lora_mm(lctx, ctx, gate, cur, shared_precision);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    // Only fold the parallel gate when a gate weight is actually present.
    // Gateless FFNs (e.g. Nemotron-H relu^2(up)) arrive here with `cur` already
    // equal to `tmp`; folding unconditionally would compute op(up)*up instead of op(up).
    if (gate && type_gate == LLM_FFN_PAR &&
       (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || (type_op == LLM_FFN_GELU && !act_scales))) {
        cur = ggml_fused_mul_unary(ctx, cur, tmp, type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                                                  type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU : GGML_UNARY_OP_GELU);
        *((float *)(cur->op_params + 1)) = lctx.model.swiglu_limit(il, true);
    }
    else {

    switch (type_op) {
        case LLM_FFN_SITU:
            {
                const auto & hp = lctx.model.hparams;
                auto situ_gate = [&](ggml_tensor * x, float beta) {
                    return ggml_mul(ctx, ggml_softcap(ctx, x, 1.0f/beta, beta), ggml_sigmoid(ctx, x));
                };
                auto situ_up = [&](ggml_tensor * x, float beta) {
                    return beta > 0.0f ? ggml_softcap(ctx, x, 1.0f/beta, beta) : x;
                };
                cur = ggml_mul(ctx, situ_gate(cur, hp.situ_beta), situ_up(tmp, hp.situ_linear_beta));
                type_gate = LLM_FFN_SEQ;
                cb(cur, "ffn_situ", il);
            } break;
        case LLM_FFN_SILU:
            {
                if (lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_BAILINGMOE3) {
                    cur = ggml_fused_mul_unary(ctx, cur, tmp, GGML_UNARY_OP_SILU);
                    *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, true);
                    type_gate = LLM_FFN_SEQ;
                    break;
                }
                cur = ggml_silu(ctx, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            {
                cur = ggml_gelu(ctx, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            {
                cur = ggml_relu(ctx, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                if (lctx.model.hparams.relu_clamp > 0.0f) {
                    const float lim = lctx.model.hparams.relu_clamp;
                    cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / lim)), lim);
                }
                // relu(x)*x == relu(x)^2, in one pass: upstream has a dedicated fused kernel for
                // exactly this, and two passes cost 2x the bandwidth on prefill
                cur = ggml_fused_mul_unary(ctx, cur, cur, GGML_UNARY_OP_RELU);
                cb(cur, "ffn_relu_sqr", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI:
            {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }
    }

    if (down) {
        cur = llm_build_lora_mm(lctx, ctx, down, cur, shared_precision);
        if (lctx.model.arch == LLM_ARCH_GLM4 || lctx.model.arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    if (post_norm) {
        if (post_norm_eps > 0.0f) {
            cur = ggml_fused_rms_norm(ctx, cur, post_norm, post_norm_eps);
        } else {
            cur = llm_build_norm(ctx, cur, lctx.model.hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
        }
        cb(cur, "ffn_post_normed", il);
    }

    if (add_input) {
        cur = ggml_add(ctx, cur, input);
        cb(cur, "ffn_out_with_inp", il);
    }
    if (add_extra) {
        cur = ggml_add(ctx, cur, add_extra);
        cb(cur, "ffn_out_with_inp", il);
    }

    return cur;
}

ggml_tensor * llm_build_context::llm_build_moe_ffn(
        ggml_context * ctx,
       llama_context & lctx,
         ggml_tensor * cur,
         ggml_tensor * gate_inp,   ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,    ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,  ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,  ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
llm_expert_gating_func_type   gating_op,
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         ggml_tensor * up_gate_exps, ggml_tensor * up_gate_exps_b,
         ggml_tensor * input_logits, ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts,
         ggml_tensor * overlap_tensor) {

    GGML_ASSERT(gate_inp || input_logits);

    auto input = cur;

    int64_t n_embd = cur->ne[0];
    int64_t n_tokens = cur->ne[1];
    bool weight_before_ffn = lctx.model.arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    const char * expert_f32_env = std::getenv("ESE_QWEN4EXP_EXPERT_F32");
    const bool expert_f32 = lctx.model.arch == LLM_ARCH_QWEN4EXP &&
            expert_f32_env && std::strcmp(expert_f32_env, "1") == 0;
    ggml_tensor * logits = gate_inp ? llm_build_lora_mm(lctx, ctx, gate_inp, cur) : input_logits; // [n_expert, n_tokens]
    // BF16 output rounding can turn distinct cutoff scores into a tie and
    // change the routed expert set. Preserve F32 activations/results under
    // the same explicit arithmetic policy used for expert projections.
    if (expert_f32 && gate_inp) ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    cb(logits, "ffn_moe_logits", il);

    if (gate_inp_b) {
        logits = ggml_add(ctx, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    if (gating_op == LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    }

    //ggml_tensor * probs = ggml_soft_max(ctx, logits); // [n_expert, n_tokens]
    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLM_EXPERT_GATING_FUNC_SOFTMAX:
            {
                probs = ggml_soft_max(ctx, logits); // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_SIGMOID:
            {
                probs = ggml_sigmoid(ctx, logits); // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                //probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); // [n_expert, n_tokens]
                probs = ggml_sqrt_softplus(ctx, logits); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx, lctx.model.hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // Swarm-Orthogonal Walsh-Hadamard Expert Routing (ESE_SWARM_EXPERT_DIV > 0):
    // Slot 0 stays 100% unperturbed (row 0 == 0); Slots >= 1 add zero-mean orthogonal +/-delta
    // Walsh-Hadamard offsets ONLY for top-k selection on layers >= min_layer (default 12),
    // while keeping true unperturbed `probs` for expert combination weights!
    if (lctx.inp_swarm_slot != nullptr && lctx.inp_swarm_wh != nullptr &&
        il < (int) lctx.model.hparams.n_layer && lctx.inp_swarm_wh->ne[0] >= n_expert) {
        static const int swarm_min_layer = []() {
            const char * e = std::getenv("ESE_SWARM_MIN_LAYER");
            return (e && *e) ? std::max(0, std::atoi(e)) : 12;
        }();
        if (il >= swarm_min_layer) {
            const size_t phase_off = (size_t) (il & 7) * 64 * lctx.inp_swarm_wh->nb[1];
            ggml_tensor * wh_phase = ggml_view_2d(ctx, lctx.inp_swarm_wh, n_expert, 64, lctx.inp_swarm_wh->nb[1], phase_off);
            ggml_tensor * wh_bias  = ggml_get_rows(ctx, wh_phase, lctx.inp_swarm_slot); // [n_expert, n_tokens]
            ggml_tensor * base_sel = (exp_probs_b != nullptr && lctx.model.hparams.router_bias_on_logits) ? selection_probs : logits;
            selection_probs = ggml_add(ctx, base_sel, wh_bias);
            cb(selection_probs, "ffn_moe_swarm_wh_logits", il);
        }
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (lctx.model.arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    // select experts
    if (selected_experts == nullptr) {
        const bool grouped_routing = lctx.cparams.grouped_expert_routing &&
                (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3);
        if (grouped_routing && n_tokens > 0) {
            auto& hparams = lctx.model.hparams;
            selected_experts = ggml_grouped_topk(ctx, selection_probs, hparams.n_expert_groups, hparams.n_group_used, 2, n_expert_used);
        } else if (lctx.cparams.min_experts > 0 && lctx.cparams.thresh_experts > 0.0f) {
            selected_experts = ggml_top_k_thresh(ctx, selection_probs, n_expert_used,
                    lctx.cparams.min_experts, lctx.cparams.thresh_experts); // [n_expert_used, n_tokens]
        } else {
            selected_experts = ggml_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        }
    }

    cb(selected_experts, "ffn_moe_topk", il);
    n_expert_used = selected_experts->ne[0];
    ggml_tensor * weights = ggml_get_rows(ctx,
            ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    if (gating_op == LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max_inplace(ctx, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);

        const int64_t k_train = (int64_t) lctx.model.hparams.n_expert_used;
        ggml_tensor * weights_for_sum = weights;
        if (lctx.cparams.moe_topk_alpha && k_train > 0 && n_expert_used > k_train) {
            // Eq. 4 alpha rescaling: (p_i / sum_k) * (sum_k / sum_k_train) == p_i / sum_k_train.
            // Preserves exact k_train weights on top-k_train experts while adding extra experts
            // (k_train+1..k) with undistorted relative probabilities (sum(w) = alpha >= 1).
            weights_for_sum = ggml_cont(ctx, ggml_view_2d(ctx, weights, k_train, n_tokens, weights->nb[1], 0));
        }
        ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights_for_sum); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (lctx.model.arch == LLM_ARCH_LAGUNA) {
            weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5f, INFINITY);
            cb(weights_sum, "ffn_moe_weights_sum_clamped", il);
        } else if (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3 ||
                   lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_DEEPSEEK41 ||
                   lctx.model.arch == LLM_ARCH_INKLING2_LOOP) {
            weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0, 1e-20);
            cb(weights_sum, "ffn_moe_weights_sum_biased", il);
        }

        weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
    }
    if (scale_w && std::abs(w_scale-1) > 1e-5f) {
        weights = ggml_scale(ctx, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }
    if (std::abs(lctx.cparams.moe_weight_scale - 1.0f) > 1e-5f) {
        weights = ggml_scale(ctx, weights, lctx.cparams.moe_weight_scale);
        cb(weights, "ffn_moe_weights_user_scaled", il);
    }

    if (graph) {
        ggml_build_forward_expand(graph, weights);
    }

    if (expert_f32) {
        // Experimental placement-independent expert arithmetic. Refuse an
        // unsupported requested contract rather than substitute legacy math.
        GGML_ASSERT(type_op == LLM_FFN_SILU && lctx.lora_adapters.empty());
        GGML_ASSERT(!up_gate_exps_b && !up_exps_b && !gate_exps_b && !down_exps_b);
        GGML_ASSERT(down_exps && ggml_expert_f32_type(down_exps->type));
        GGML_ASSERT(up_gate_exps ? ggml_expert_f32_type(up_gate_exps->type) :
                up_exps && gate_exps && up_exps->type == gate_exps->type && ggml_expert_f32_type(up_exps->type));
    }

    bool preserve_expert_routes = false;
    auto build_expert_branch = [&](ggml_tensor * branch_ids, bool branch_add_input,
            ggml_tensor * branch_input = nullptr, ggml_tensor * route_weights = nullptr,
            const llama_context::gpu_expert_layer_tensors * ge_layer = nullptr,
            bool ge_prefill_stream = false,
            bool ge_static_resident = false) {
        ggml_tensor * branch_cur = ggml_reshape_3d(ctx, branch_input ? branch_input : cur, n_embd, 1, n_tokens);
        ggml_tensor * branch_weights = route_weights ? route_weights : weights;

        const bool use_gpu_expert = (ge_layer != nullptr);
        const bool use_gpu_decode = (use_gpu_expert && !ge_prefill_stream && !ge_static_resident);
        ggml_tensor * ge_ids = nullptr;
        ggml_tensor * ge_route_prod = nullptr;
        if (use_gpu_expert && !ge_static_resident) {
            const bool strided_i32_ok =
                branch_ids->type == GGML_TYPE_I32 &&
                branch_ids->nb[0] == sizeof(int32_t) &&
                (branch_ids->nb[1] % sizeof(int32_t)) == 0;
            ge_ids = strided_i32_ok ? branch_ids : ggml_cont(ctx, branch_ids);
            ge_route_prod = ge_ids;
            while (ge_route_prod != nullptr && ggml_is_noop(ge_route_prod) && ge_route_prod->src[0] != nullptr) {
                ge_route_prod = ge_route_prod->src[0];
            }
            if (ge_route_prod != nullptr && ge_route_prod->buffer == nullptr && ge_layer->backend != nullptr &&
                ggml_backend_supports_op(ge_layer->backend, ge_route_prod)) {
                ggml_backend_sched_set_tensor_backend(lctx.sched, ge_route_prod, ge_layer->backend);
            }
            // Keep routed IDs alive in ggml_gallocr across attention / overlap / split boundaries
            // because first_moe_node consumes vram_remap_ids instead of ge_ids directly.
            ggml_set_output(ge_ids);
            if (ge_route_prod != nullptr && ge_route_prod != ge_ids) {
                ggml_set_output(ge_route_prod);
            }
            if (graph) {
                ggml_build_forward_expand(graph, ge_ids);
                if (use_gpu_decode && overlap_tensor != nullptr) {
                    ggml_build_forward_expand(graph, overlap_tensor);
                }
            }
        }
        ggml_tensor * w_up_gate = use_gpu_expert ? ge_layer->vram_up_gate : up_gate_exps;
        ggml_tensor * w_up      = use_gpu_expert ? ge_layer->vram_up      : up_exps;
        ggml_tensor * w_gate    = use_gpu_expert ? ge_layer->vram_gate    : gate_exps;
        ggml_tensor * w_down    = use_gpu_expert ? ge_layer->vram_down    : down_exps;
        ggml_tensor * w_down_s  = (use_gpu_expert && ge_layer->vram_down_s != nullptr && ge_layer->orig_down_s == down_exps_s)
                ? ge_layer->vram_down_s : down_exps_s;
        ggml_tensor * w_ids     = branch_ids;
        if (use_gpu_decode) {
            w_ids = (ge_layer->vram_remap_ids->ne[1] == n_tokens)
                ? ge_layer->vram_remap_ids
                : ggml_view_2d(ctx, ge_layer->vram_remap_ids,
                        n_expert_used, n_tokens, ge_layer->vram_remap_ids->nb[1], 0);
        } else if (ge_prefill_stream) {
            w_ids = ge_ids;
        }

        auto emit_gpu_expert_step = [&](ggml_tensor * first_node) {
            if (!use_gpu_decode || !first_node) return;
            if (graph) {
                ggml_build_forward_expand(graph, first_node);
            }
            ggml_gpu_expert_step step = {};
            step.cache                = lctx.gpu_expert_cache.handle;
            step.layer_idx            = il;
            step.device               = ge_layer->device;
            step.n_expert_used        = (uint32_t) n_expert_used;
            step.n_tokens             = (uint32_t) n_tokens;
            step.ids_row_stride_elems = (uint32_t) (ge_ids->nb[1] / sizeof(int32_t));
            step.mode                 = GGML_GPU_EXPERT_STEP_DECODE;
            step.first_moe_node       = first_node;
            step.ids_tensor           = ge_ids;
            step.remap_ids_tensor     = ge_layer->vram_remap_ids;
            step.route_ready_node     = ge_route_prod;
            lctx.gpu_expert_steps.push_back(step);
        };

        if (lctx.model.arch == LLM_ARCH_DEEPSEEK41) {
            // The released Expert applies the routing weight inside the FFN,
            // before rounding and quantizing the down projection's input.
            // Fused generic MoE operations weight the projected output instead.
            GGML_ASSERT(type_op == LLM_FFN_SILU && w_up && w_gate && w_down);
            GGML_ASSERT(!w_up_gate && !up_gate_exps_b && !up_exps_b && !gate_exps_b &&
                        !down_exps_b && !down_exps_s);
            const auto bf16 = [&](ggml_tensor * x) {
                return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_BF16), GGML_TYPE_F32);
            };
            const float dsv41_limit = (il >= 0 && il < (int) lctx.model.hparams.swiglu_limits.size() &&
                    lctx.model.hparams.swiglu_limits[il] >= 1e-6f)
                    ? lctx.model.hparams.swiglu_limits[il]
                    : 10.0f;
            branch_cur = ggml_qat(ctx, ggml_cont(ctx, branch_cur), GGML_QAT_FP8_E8M0);
            ggml_tensor * ge_weights = ggml_is_contiguous(branch_weights)
                    ? branch_weights
                    : ggml_cont(ctx, branch_weights);

            ggml_tensor * experts = nullptr;
            if (ge_prefill_stream) {
                if (graph) {
                    ggml_build_forward_expand(graph, ge_weights);
                }
                ggml_tensor * par = ggml_moe_up_gate(ctx, w_up, w_gate, branch_cur, w_ids, GGML_UNARY_OP_SILU);
                *(float *)(par->op_params + 1) = dsv41_limit;
                cb(par, "ffn_moe_gate_par", il);
                experts = llm_build_lora_mm_id(lctx, ctx, w_down, par, w_ids);
                if (graph) {
                    ggml_build_forward_expand(graph, par);
                    ggml_build_forward_expand(graph, experts);
                }
                ggml_gpu_expert_step step = {};
                step.cache                = lctx.gpu_expert_cache.handle;
                step.layer_idx            = il;
                step.device               = ge_layer->device;
                step.n_expert_used        = (uint32_t) n_expert_used;
                step.n_tokens             = (uint32_t) n_tokens;
                step.ids_row_stride_elems = (uint32_t) (ge_ids->nb[1] / sizeof(int32_t));
                step.mode                 = (lctx.n_outputs > 0)
                    ? GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED
                    : GGML_GPU_EXPERT_STEP_PREFILL_STREAM;
                step.first_moe_node       = par;
                step.second_moe_node      = experts;
                step.ids_tensor           = ge_ids;
                step.remap_ids_tensor     = ge_layer->vram_remap_ids;
                step.route_ready_node     = ge_route_prod;
                step.weights_tensor       = ge_weights;
                step.flags                = GGML_GPU_EXPERT_STEP_FLAG_DSV41_QAT;
                lctx.gpu_expert_steps.push_back(step);
            } else {
                auto up = llm_build_lora_mm_id(lctx, ctx, w_up, branch_cur, w_ids);
                auto gate = llm_build_lora_mm_id(lctx, ctx, w_gate, branch_cur, w_ids);
                if (graph) {
                    ggml_build_forward_expand(graph, up);
                    ggml_build_forward_expand(graph, gate);
                }
                emit_gpu_expert_step(up);
                cb(up, "ffn_moe_up", il);
                cb(gate, "ffn_moe_gate", il);
                ggml_tensor * hidden = nullptr;
                if (gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
                    ge_weights->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
                    (gate->ne[0] % 32) == 0 &&
                    ggml_nelements(ge_weights) == ggml_nelements(gate) / gate->ne[0]) {
                    hidden = ggml_dsv41_swiglu_qat(ctx, gate, up, ge_weights, dsv41_limit);
                } else {
                    up = ggml_clamp(ctx, bf16(up), -dsv41_limit, dsv41_limit);
                    gate = ggml_clamp(ctx, bf16(gate), -INFINITY, dsv41_limit);
                    hidden = ggml_mul(ctx, ggml_silu(ctx, gate), up);
                    hidden = ggml_mul(ctx, hidden, branch_weights);
                    hidden = ggml_qat(ctx, ggml_cont(ctx, bf16(hidden)), GGML_QAT_FP8_E8M0);
                }
                cb(hidden, "ffn_moe_gate_par", il);
                experts = llm_build_lora_mm_id(lctx, ctx, w_down, hidden, w_ids);
            }
            cb(experts, "ffn_moe_down", il);
            experts = bf16(experts);
            auto result = ggml_multi_add(ctx,
                    ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0), n_expert_used);
            if (branch_add_input) {
                result = ggml_add(ctx, result, input);
                cb(result, "ffn_out_with_inp", il);
            }
            return result;
        }

        if (weight_before_ffn) {
            // TODO: this is a workaround as we don't yet have a repeat op that takes custom dim (ggml_repeat_4d)
            ggml_tensor * repeated = ggml_new_tensor_3d(ctx, branch_cur->type, n_embd, n_expert_used, n_tokens);
            repeated = ggml_repeat(ctx, branch_cur, repeated); // [n_embd, n_expert_used, n_tokens]
            branch_cur = ggml_mul(ctx, repeated, branch_weights);
            cb(branch_cur, "ffn_moe_weighted", il);
        }

        // Helper for Hadamard-folded MoE weights consumed by fused ggml_moe_up_gate ops:
        // matches llm_build_lora_mm_id's memoized activation rotation.
        auto rotate_moe_cur = [&](ggml_tensor * x, const llama_hadamard_transform * rot) -> ggml_tensor * {
            if (!rot) return x;
            const auto memo_key = std::make_tuple((const struct ggml_tensor *) x, (const struct ggml_tensor *) rot->signs,
                    rot->block_size, rot->perm_hd, rot->perm_nk, rot->perm_rep);
            const auto memo_it = lctx.hadamard_memo.find(memo_key);
            if (memo_it != lctx.hadamard_memo.end()) {
                return memo_it->second;
            }
            ggml_tensor * rotated = llm_build_hadamard_rotate(ctx, x, *rot, false, true);
            lctx.hadamard_memo[memo_key] = rotated;
            return rotated;
        };

        // For now we don't modify the fused up/gate op to include biases.
        // Hence, if we have biases, we cannot use fmoe.
        //
        //bool can_use_fmoe = !up_exps_b && !gate_exps_b && (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU);
        bool can_use_fmoe = (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU || type_op == LLM_FFN_SWIGLU_OAI);

        ggml_tensor * par;
        if (can_use_fmoe && w_up_gate) {
            ggml_tensor * fmoe_cur = rotate_moe_cur(branch_cur, lctx.model.hadamard_rotation(up_gate_exps));
            if (up_gate_exps_b || type_op == LLM_FFN_SWIGLU_OAI) {
                par = ggml_moe_up_gate_ext(ctx, w_up_gate, nullptr, fmoe_cur, w_ids, up_gate_exps_b, nullptr,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                        type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI);
            } else {
                GGML_ASSERT(type_op != LLM_FFN_SWIGLU_OAI);
                par = ggml_moe_up_gate(ctx, w_up_gate, nullptr, fmoe_cur, w_ids,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
            }
            if (lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_DEEPSEEK4 || lctx.model.arch == LLM_ARCH_HY_V4_FLASH) {
                *((float *)(par->op_params + 1)) = lctx.model.hparams.swiglu_limits[il];
            }
            emit_gpu_expert_step(par);
        } else {
            GGML_ASSERT(!w_up_gate && !up_gate_exps_b);

            // Compact cache operations remap only their own weight IDs. Keep
            // expert bias gathers on the original routing IDs; fusing them
            // would index the logical bias table with physical cache slots.
            ggml_backend_sched_expert_cache_policy cache_policy = {};
            const bool cache_bias_lookup =
                    (use_gpu_expert && !ge_static_resident && (up_exps_b || gate_exps_b)) ||
                    (lctx.active_expert_decode && (up_exps_b || gate_exps_b) &&
                    ggml_backend_sched_expert_cache_get_policy(lctx.sched, &cache_policy) && cache_policy.slots > 0 &&
                    ((up_exps->buffer && ggml_backend_buffer_is_host(up_exps->buffer)) ||
                     (gate_exps->buffer && ggml_backend_buffer_is_host(gate_exps->buffer))));
            const auto * hadamard_u = lctx.model.hadamard_rotation(up_exps);
            const auto * hadamard_g = lctx.model.hadamard_rotation(gate_exps);
            const bool hadamard_fusable = (!hadamard_u && !hadamard_g) ||
                    (hadamard_u == hadamard_g) || (hadamard_u && hadamard_g && *hadamard_u == *hadamard_g);
            if (can_use_fmoe && w_gate && hadamard_fusable && (lctx.cparams.fused_moe_up_gate || expert_f32 || ge_prefill_stream) && !cache_bias_lookup && w_up->type == w_gate->type) {
                ggml_tensor * fmoe_cur = rotate_moe_cur(branch_cur, hadamard_u);
                if (up_exps_b || gate_exps_b || type_op == LLM_FFN_SWIGLU_OAI) {
                    par = ggml_moe_up_gate_ext(ctx, w_up, w_gate, fmoe_cur, w_ids, up_exps_b, gate_exps_b,
                            type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                            type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI);
                } else {
                    GGML_ASSERT(type_op != LLM_FFN_SWIGLU_OAI);
                    par = ggml_moe_up_gate(ctx, w_up, w_gate, fmoe_cur, w_ids,
                            type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
                }
                if (lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_DEEPSEEK4 || lctx.model.arch == LLM_ARCH_HY_V4_FLASH) {
                    *(float *)(par->op_params + 1) = lctx.model.hparams.swiglu_limits[il];
                }
                emit_gpu_expert_step(par);
            } else if (!w_gate && type_op == LLM_FFN_RELU_SQR && !up_exps_b && !expert_f32 &&
                       (ge_prefill_stream || use_gpu_expert ||
                        (n_tokens <= 8 && w_up->buffer != nullptr && !ggml_backend_buffer_is_host(w_up->buffer)))) {
                par = ggml_moe_up_gate(ctx, w_up, nullptr, branch_cur, w_ids, GGML_UNARY_OP_RELU);
                *(float *)(par->op_params + 1) = lctx.model.hparams.relu_clamp;
                emit_gpu_expert_step(par);
            } else if (!w_gate) {
                ggml_tensor * up = llm_build_lora_mm_id(lctx, ctx, up_exps, branch_cur, w_ids, use_gpu_expert ? w_up : nullptr); // [n_ff, n_expert_used, n_tokens]
                if (graph) {
                    ggml_build_forward_expand(graph, up);
                }
                emit_gpu_expert_step(up);
                cb(up, "ffn_moe_up", il);

                if (up_exps_b) {
                    up = ggml_add_id(ctx, up, up_exps_b, branch_ids);
                    cb(up, "ffn_moe_up_biased", il);
                }

                if (type_op == LLM_FFN_RELU_SQR) {
                    if (lctx.model.hparams.relu_clamp > 0.0f) {
                        const float lim = lctx.model.hparams.relu_clamp;
                        up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lim)), lim);
                    }
                    par = ggml_fused_mul_unary(ctx, up, up, GGML_UNARY_OP_RELU);
                } else if (type_op == LLM_FFN_RELU) {
                    par = ggml_relu(ctx, up);
                } else if (type_op == LLM_FFN_SILU) {
                    par = ggml_silu(ctx, up);
                } else if (type_op == LLM_FFN_GELU) {
                    par = ggml_gelu(ctx, up);
                } else {
                    GGML_ABORT("fatal error");
                }
            } else {
                ggml_tensor * up = llm_build_lora_mm_id(lctx, ctx, up_exps, branch_cur, w_ids, use_gpu_expert ? w_up : nullptr); // [n_ff, n_expert_used, n_tokens]
                cb(up, "ffn_moe_up", il);

                ggml_tensor * gate = llm_build_lora_mm_id(lctx, ctx, gate_exps, branch_cur, w_ids, use_gpu_expert ? w_gate : nullptr); // [n_ff, n_expert_used, n_tokens]
                cb(gate, "ffn_moe_gate", il);

                if (graph) {
                    // So we can potentially fuse the up and gate mul_mat_id
                    ggml_build_forward_expand(graph, up);
                    ggml_build_forward_expand(graph, gate);
                }
                emit_gpu_expert_step(up);

                if (up_exps_b) {
                    up = ggml_add_id(ctx, up, up_exps_b, branch_ids);
                    cb(up, "ffn_moe_up_biased", il);
                }

                if (gate_exps_b) {
                    gate = ggml_add_id(ctx, gate, gate_exps_b, branch_ids);
                    cb(gate, "ffn_moe_gate_biased", il);
                }

                if (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU) {
                    par = ggml_fused_mul_unary(ctx, gate, up, type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
                    if (lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_DEEPSEEK4 || lctx.model.arch == LLM_ARCH_HY_V4_FLASH) {
                        *((float *)(par->op_params + 1)) = lctx.model.hparams.swiglu_limits[il];
                    }
                } else if (type_op == LLM_FFN_SWIGLU_OAI) {
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    par = ggml_swiglu_oai(ctx, gate, up, alpha, limit);
                }
                else {
                    GGML_ABORT("fatal error");
                }

            }
        }
        if (expert_f32) {
            ggml_mul_mat_set_prec(par, GGML_PREC_F32);
            GGML_ASSERT(ggml_expert_f32_supported(par));
        }
        cb(par, "ffn_moe_gate_par", il);

        ggml_tensor * experts = llm_build_lora_mm_id(lctx, ctx, down_exps, par, w_ids, use_gpu_expert ? w_down : nullptr); // [n_embd, n_expert_used, n_tokens]
        if (use_gpu_decode && !expert_f32 && !weight_before_ffn &&
            !up_gate_exps_b && !up_exps_b && !gate_exps_b && !down_exps_b &&
            lctx.model.hadamard_rotation(up_exps) == nullptr &&
            lctx.model.hadamard_rotation(gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(down_exps) == nullptr &&
            !lctx.gpu_expert_steps.empty() &&
            lctx.gpu_expert_steps.back().mode == GGML_GPU_EXPERT_STEP_DECODE &&
            lctx.gpu_expert_steps.back().layer_idx == il) {
            lctx.gpu_expert_steps.back().second_moe_node = experts;
        }
        if (ge_prefill_stream) {
            if (graph) {
                ggml_build_forward_expand(graph, par);
                ggml_build_forward_expand(graph, experts);
            }
            ggml_gpu_expert_step step = {};
            step.cache                = lctx.gpu_expert_cache.handle;
            step.layer_idx            = il;
            step.device               = ge_layer->device;
            step.n_expert_used        = (uint32_t) n_expert_used;
            step.n_tokens             = (uint32_t) n_tokens;
            step.ids_row_stride_elems = (uint32_t) (ge_ids->nb[1] / sizeof(int32_t));
            step.mode                 = (lctx.n_outputs > 0)
                ? GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED
                : GGML_GPU_EXPERT_STEP_PREFILL_STREAM;
            step.first_moe_node       = par;
            step.second_moe_node      = experts;
            step.ids_tensor           = ge_ids;
            step.remap_ids_tensor     = ge_layer->vram_remap_ids;
            step.route_ready_node     = ge_route_prod;
            lctx.gpu_expert_steps.push_back(step);
        }
        if (expert_f32) {
            ggml_mul_mat_set_prec(experts, GGML_PREC_F32);
            GGML_ASSERT(ggml_expert_f32_supported(experts));
        }
        cb(experts, "ffn_moe_down", il);

        if (down_exps_b) {
            experts = ggml_add_id(ctx, experts, down_exps_b, branch_ids);
            cb(experts, "ffn_moe_down_biased", il);
        }

        if (w_down_s && (!lctx.cparams.fused_mmad || expert_f32)) {
            GGML_ASSERT(!weight_before_ffn);
            auto s = ggml_reshape_3d(ctx, w_down_s, 1, n_expert, 1);
            s = ggml_repeat_4d(ctx, s, 1, n_expert, n_tokens, 1);
            s = ggml_get_rows(ctx, s, branch_ids);
            auto w_reshaped = ggml_reshape_2d(ctx, branch_weights, n_expert_used, n_tokens);
            auto s_reshaped = ggml_reshape_2d(ctx, s, n_expert_used, n_tokens);
            w_reshaped = ggml_mul(ctx, w_reshaped, s_reshaped);
            branch_weights = ggml_reshape_3d(ctx, w_reshaped, 1, n_expert_used, n_tokens);
        }

        if (!weight_before_ffn) {
            if (lctx.cparams.fused_mmad && !expert_f32) {
                experts = ggml_mul_multi_add(ctx, experts, branch_weights);
                cb(experts, "ffn_moe_weighted", il);
                if (w_down_s) {
                    experts->src[2] = w_down_s;
                    experts->src[3] = branch_ids;
                }
                if (branch_add_input) {
                    experts = ggml_add(ctx, experts, input);
                    cb(experts, "ffn_out_with_inp", il);
                }
                return experts;
            }
            experts = ggml_mul(ctx, experts, branch_weights);
            cb(experts, "ffn_moe_weighted", il);
        }
        // Retain router-position outputs for the common arithmetic policy.
        // Reducing each CPU/GPU subset first changes the F32 addition order.
        if (preserve_expert_routes) return experts;

        ggml_tensor * result;
        if (n_expert_used == 1) {
            result = ggml_cont(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0));
        } else if (n_expert_used == 2) {
            result = ggml_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0),
                                 ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], experts->nb[1]));
        } else {
            result = ggml_multi_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0), n_expert_used);
        }
        if (branch_add_input) {
            cb(result, "ffn_out", il);
            result = ggml_add(ctx, result, input);
        }
        return result;
    };

    ggml_tensor * cache_ids = nullptr;
    ggml_tensor * cached_up_gate = nullptr;
    ggml_tensor * cached_up = nullptr;
    ggml_tensor * cached_gate = nullptr;
    ggml_tensor * cached_down = nullptr;
    llama_moe_cache::cpu_share_maps share_maps;
    ggml_tensor * share_gpu_ids = nullptr;
    ggml_tensor * share_cpu_ids = nullptr;
    ggml_tensor * share_gpu_bias_ids = nullptr;
    ggml_tensor * share_cpu_bias_ids = nullptr;
    bool share_ids_ready = false;
    if (lctx.moe_cache && lctx.lora_adapters.empty()) {
        cached_up_gate = lctx.moe_cache->get_experts(up_gate_exps);
        cached_up = lctx.moe_cache->get_experts(up_exps);
        cached_gate = lctx.moe_cache->get_experts(gate_exps);
        cached_down = lctx.moe_cache->get_experts(down_exps);
        const bool complete = (up_gate_exps ? cached_up_gate != nullptr :
                (up_exps ? cached_up != nullptr : true) && (gate_exps ? cached_gate != nullptr : true)) &&
                (down_exps ? cached_down != nullptr : true);
        const ggml_backend_t cache_backend = lctx.moe_cache->backend(il);
        share_maps = lctx.moe_cache->get_cpu_share_maps(il, n_tokens, selected_experts->ne[0]);
        if (complete && cache_backend && share_maps.gpu && share_maps.cpu &&
                share_maps.gpu_bias && share_maps.cpu_bias) {
            auto lookup = [&](ggml_tensor * map, ggml_backend_t backend) {
                ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                        ggml_cont(ctx, selected_experts);
                if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
                ggml_tensor * ids = ggml_get_rows(ctx, map, lookup_ids);
                cb(ids, "lru_ids", il);
                const bool supported = ggml_backend_supports_op(backend, ids);
                if (supported) {
                    if (map == share_maps.cpu) {
                        llm_moe_cache_detail::mark_share_lookup_boundary(ids);
                    }
                    ggml_backend_sched_set_tensor_backend(lctx.sched, ids, backend);
                    return ggml_reshape_2d(ctx, ids, n_expert_used, n_tokens);
                }
                return (ggml_tensor *) nullptr;
            };
            ggml_backend_t cpu_backend = lctx.backend_cpu;
            if (cpu_backend) {
                share_gpu_ids = lookup(share_maps.gpu, cache_backend);
                // Keep map lookups on the cache backend so CPU work waits for planning.
                share_cpu_ids = lookup(share_maps.cpu, cache_backend);
                share_gpu_bias_ids = lookup(share_maps.gpu_bias, cache_backend);
                share_cpu_bias_ids = lookup(share_maps.cpu_bias, cache_backend);
                share_ids_ready = share_gpu_ids && share_cpu_ids && share_gpu_bias_ids && share_cpu_bias_ids;
            }
        }
        ggml_tensor * slot_map = lctx.moe_cache->get_slot_map(il, n_tokens, n_expert_used);
        if (slot_map && complete) {
            ggml_tensor * cache_slot_ids = nullptr;
            if (lctx.moe_cache->requires_token_geometry_maps()) {
                ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                        ggml_cont(ctx, selected_experts);
                if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
                cache_slot_ids = ggml_get_rows(ctx, slot_map, lookup_ids);
                cb(cache_slot_ids, "lru_cache_slot_ids", il);
            } else {
                ggml_tensor * cache_lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                        ggml_cont(ctx, selected_experts);
                cache_lookup_ids = ggml_reshape_1d(ctx, cache_lookup_ids, ggml_nelements(cache_lookup_ids));
                cache_slot_ids = ggml_get_rows(ctx, slot_map, cache_lookup_ids);
                cb(cache_slot_ids, "lru_cache_slot_ids", il);
            }
            if (cache_slot_ids && ggml_backend_supports_op(cache_backend, cache_slot_ids)) {
                ggml_backend_sched_set_tensor_backend(lctx.sched, cache_slot_ids, cache_backend);
                cache_ids = ggml_reshape_2d(ctx, cache_slot_ids, n_expert_used, n_tokens);
            }
        }
        if (!share_ids_ready && !cache_ids) {
            cached_up_gate = cached_up = cached_gate = cached_down = nullptr;
        }
    }

    cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // TODO: this is a workaround as we don't yet have a repeat op that takes custom dim (ggml_repeat_4d)
        ggml_tensor * repeated = ggml_new_tensor_3d(ctx, cur->type, n_embd, n_expert_used, n_tokens);
        repeated = ggml_repeat(ctx, cur, repeated); // [n_embd, n_expert_used, n_tokens]
        cur = ggml_mul(ctx, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // For now we don't modify the fused up/gate op to include biases.
    // Hence, if we have biases, we cannot use fmoe.
    //
    //bool can_use_fmoe = !up_exps_b && !gate_exps_b && (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU);
    bool can_use_fmoe = (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU ||
                         type_op == LLM_FFN_SWIGLU_OAI ||
                         (type_op == LLM_FFN_SITU && lctx.model.n_gpu_layers == 0));

    bool share_offload_eligible = false;
    if (share_ids_ready && n_tokens <= 32) {
        ggml_backend_t gpu_backend = lctx.moe_cache->backend(il);
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        ggml_tensor * probe_input = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        const bool have_bias = up_gate_exps_b || up_exps_b || gate_exps_b;
        const bool use_fused = can_use_fmoe && !have_bias && (up_gate_exps ||
                (lctx.cparams.fused_moe_up_gate && up_exps->type == gate_exps->type));
        std::vector<ggml_tensor *> host_ops, cached_ops;
        auto host_matmul = [&](ggml_tensor * weight, ggml_tensor * input) {
            if (weight) host_ops.push_back(ggml_mul_mat_id(ctx, weight, input, selected_experts));
        };
        auto cached_matmul = [&](ggml_tensor * weight, ggml_tensor * input) {
            if (weight) cached_ops.push_back(ggml_mul_mat_id(ctx, weight, input, share_gpu_ids));
        };
        if (up_gate_exps) {
            host_matmul(up_gate_exps, probe_input);
        } else {
            host_matmul(up_exps, probe_input);
            host_matmul(gate_exps, probe_input);
        }
        ggml_tensor * down_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
        host_matmul(down_exps, down_input);

        if (use_fused && up_gate_exps) {
            cached_ops.push_back(ggml_moe_up_gate_ext(ctx, cached_up_gate, nullptr, probe_input,
                    share_gpu_ids, nullptr, nullptr,
                    type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                    type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI));
            if (lctx.cparams.force_experts_offload_device) {
                cached_ops.back()->op_params[11] = lctx.model.default_layer_device[il]+1;
            }
        } else if (use_fused) {
            cached_ops.push_back(ggml_moe_up_gate_ext(ctx, cached_up, cached_gate, probe_input,
                    share_gpu_ids, nullptr, nullptr,
                    type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                    type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI));
            if (lctx.cparams.force_experts_offload_device) {
                cached_ops.back()->op_params[11] = lctx.model.default_layer_device[il]+1;
            }
        } else if (up_gate_exps) {
            cached_matmul(cached_up_gate, probe_input);
        } else {
            cached_matmul(cached_up, probe_input);
            cached_matmul(cached_gate, probe_input);
        }
        cached_matmul(cached_down, down_input);
        share_offload_eligible = llm_moe_cache_detail::share_ops_eligible(
                gpu_backend, cpu_backend, host_ops, cached_ops);
    }

    if (share_ids_ready && share_offload_eligible && can_use_fmoe && !weight_before_ffn && n_tokens <= 32 && lctx.model.hadamard_rotation(up_exps) == nullptr &&
            lctx.model.hadamard_rotation(gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(down_exps) == nullptr &&
            type_op != LLM_FFN_SITU) {
        ggml_backend_t gpu_backend = lctx.moe_cache->backend(il);
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        ggml_tensor * share_cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        ggml_tensor * share_weights = weights;
        std::vector<ggml_tensor *> gpu_ops, cpu_ops;
        auto force_op = [&](ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops) {
            if (!op) return false;
            if (op->op != GGML_OP_NONE) {
                ggml_backend_sched_set_tensor_backend(lctx.sched, op, backend);
                ops.push_back(op);
            }
            return ggml_backend_supports_op(backend, op);
        };
        auto padded_bias = [&](ggml_tensor * bias) {
            if (!bias) return (ggml_tensor *) nullptr;
            ggml_tensor * padded = ggml_pad(ctx, bias, 0, 1, 0, 0);
            ggml_backend_sched_set_tensor_backend(lctx.sched, padded, cpu_backend);
            cpu_ops.push_back(padded);
            return padded;
        };
        auto activate = [&](ggml_tensor * gate, ggml_tensor * up, std::vector<ggml_tensor *> & ops) {
            ggml_tensor * value = nullptr;
            if (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU) {
                value = ggml_fused_mul_unary(ctx, gate, up,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
                *((float *)(value->op_params + 1)) = lctx.model.swiglu_limit(il, false);
            } else if (type_op == LLM_FFN_SWIGLU_OAI) {
                value = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
            }
            if (value) ops.push_back(value);
            return value;
        };
        auto build_par = [&](bool gpu, std::vector<ggml_tensor *> & ops) {
            ggml_tensor * ids_w = gpu ? share_gpu_ids : share_cpu_ids;
            ggml_tensor * ids_b = gpu ? share_gpu_bias_ids : share_cpu_bias_ids;
            ggml_tensor * w_up_gate = gpu ? cached_up_gate : up_gate_exps;
            ggml_tensor * w_up = gpu ? cached_up : up_exps;
            ggml_tensor * w_gate = gpu ? cached_gate : gate_exps;
            const bool have_bias = up_gate_exps_b || up_exps_b || gate_exps_b;
            const bool use_fused = gpu && can_use_fmoe && !have_bias && (up_gate_exps ||
                    (lctx.cparams.fused_moe_up_gate && up_exps->type == gate_exps->type));
            if (use_fused) {
                ggml_tensor * value;
                if (up_gate_exps) {
                    value = ggml_moe_up_gate_ext(ctx, w_up_gate, nullptr, share_cur, ids_w, nullptr, nullptr,
                            type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                            type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI);
                } else {
                    value = ggml_moe_up_gate_ext(ctx, w_up, w_gate, share_cur, ids_w, nullptr, nullptr,
                            type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                            type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SWIGLU_OAI);
                }
                *((float *)(value->op_params + 1)) = lctx.model.swiglu_limit(il, false);
                *((float *)(value->op_params + 2)) = lctx.model.hparams.situ_beta;
                *((float *)(value->op_params + 3)) = lctx.model.hparams.situ_linear_beta;
                if (lctx.cparams.force_experts_offload_device) {
                    value->op_params[11] = lctx.model.default_layer_device[il]+1;
                }
                ops.push_back(value);
                return value;
            }

            ggml_tensor * gate = nullptr;
            ggml_tensor * up = nullptr;
            if (up_gate_exps) {
                ggml_tensor * gate_up = llm_build_lora_mm_id(lctx, ctx, up_gate_exps, share_cur,
                        selected_experts, gpu ? cached_up_gate : nullptr, ids_w, true);
                force_op(gpu ? gpu_backend : cpu_backend, gate_up, ops);
                if (up_gate_exps_b) {
                    ggml_tensor * bias = padded_bias(up_gate_exps_b);
                    gate_up = ggml_add_id(ctx, gate_up, bias, ids_b);
                    force_op(gpu ? gpu_backend : cpu_backend, gate_up, ops);
                }
                const int64_t n_ff = gate_up->ne[0] / 2;
                gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                        gate_up->nb[1], gate_up->nb[2], 0);
                up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                        gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                if (!ggml_is_contiguous(gate)) {
                    gate = ggml_cont(ctx, gate);
                    force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                    ops.push_back(gate);
                }
                if (!ggml_is_contiguous(up)) {
                    up = ggml_cont(ctx, up);
                    force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                    ops.push_back(up);
                }
                if (!up_gate_exps_b && (up_exps_b || gate_exps_b)) {
                    if (gate_exps_b) gate = ggml_add_id(ctx, gate, padded_bias(gate_exps_b), ids_b);
                    if (up_exps_b) up = ggml_add_id(ctx, up, padded_bias(up_exps_b), ids_b);
                    if (gate_exps_b) force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                    if (up_exps_b) force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                }
            } else {
                up = llm_build_lora_mm_id(lctx, ctx, up_exps, share_cur, selected_experts,
                        gpu ? cached_up : nullptr, ids_w);
                gate = llm_build_lora_mm_id(lctx, ctx, gate_exps, share_cur, selected_experts,
                        gpu ? cached_gate : nullptr, ids_w);
                force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                if (up_exps_b) {
                    up = ggml_add_id(ctx, up, padded_bias(up_exps_b), ids_b);
                    force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                }
                if (gate_exps_b) {
                    gate = ggml_add_id(ctx, gate, padded_bias(gate_exps_b), ids_b);
                    force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                }
            }
            return activate(gate, up, ops);
        };

        ggml_tensor * gpu_par = build_par(true, gpu_ops);
        ggml_tensor * cpu_par = build_par(false, cpu_ops);
        force_op(gpu_backend, gpu_par, gpu_ops);
        force_op(cpu_backend, cpu_par, cpu_ops);
        ggml_tensor * gpu_down = llm_build_lora_mm_id(lctx, ctx, down_exps, gpu_par,
                selected_experts, cached_down, share_gpu_ids);
        ggml_tensor * cpu_down = llm_build_lora_mm_id(lctx, ctx, down_exps, cpu_par,
                selected_experts, nullptr, share_cpu_ids);
        bool supported = force_op(gpu_backend, gpu_down, gpu_ops) && force_op(cpu_backend, cpu_down, cpu_ops);
        if (down_exps_b) {
            ggml_tensor * bias = padded_bias(down_exps_b);
            gpu_down = ggml_add_id(ctx, gpu_down, bias, share_gpu_bias_ids);
            cpu_down = ggml_add_id(ctx, cpu_down, bias, share_cpu_bias_ids);
            supported &= force_op(gpu_backend, gpu_down, gpu_ops);
            supported &= force_op(cpu_backend, cpu_down, cpu_ops);
        }
        // Visit CPU first so planning precedes GPU consumption of the paired map.
        ggml_tensor * experts = ggml_add(ctx, cpu_down, gpu_down);
        supported &= force_op(gpu_backend, experts, gpu_ops);

        if (down_exps_s && !lctx.cparams.fused_mmad) {
            GGML_ASSERT(!weight_before_ffn);
            auto scale = ggml_reshape_3d(ctx, down_exps_s, 1, n_expert, 1);
            scale = ggml_repeat_4d(ctx, scale, 1, n_expert, n_tokens, 1);
            supported &= force_op(gpu_backend, scale, gpu_ops);
            scale = ggml_get_rows(ctx, scale, selected_experts);
            cb(scale, "lru_scale", il);
            supported &= force_op(gpu_backend, scale, gpu_ops);
            auto w_reshaped = ggml_reshape_2d(ctx, share_weights, n_expert_used, n_tokens);
            auto s_reshaped = ggml_reshape_2d(ctx, scale, n_expert_used, n_tokens);
            w_reshaped = ggml_mul(ctx, w_reshaped, s_reshaped);
            supported &= force_op(gpu_backend, w_reshaped, gpu_ops);
            share_weights = ggml_reshape_3d(ctx, w_reshaped, 1, n_expert_used, n_tokens);
        }

        ggml_tensor * result = nullptr;
        if (lctx.cparams.fused_mmad) {
            result = ggml_mul_multi_add(ctx, experts, share_weights);
            if (down_exps_s) {
                result->src[2] = down_exps_s;
                result->src[3] = selected_experts;
            }
            if (add_input) result = ggml_add(ctx, result, input);
        } else {
            experts = ggml_mul(ctx, experts, share_weights);
            result = ggml_multi_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0), n_expert_used);
            if (add_input) result = ggml_add(ctx, result, input);
        }
        supported &= force_op(gpu_backend, result, gpu_ops);
        for (ggml_tensor * op : gpu_ops) supported &= ggml_backend_supports_op(gpu_backend, op);
        for (ggml_tensor * op : cpu_ops) supported &= ggml_backend_supports_op(cpu_backend, op);
        if (supported) {
            cb(gpu_par, "ffn_moe_gate_par_gpu", il);
            cb(cpu_par, "ffn_moe_gate_par_cpu", il);
            cb(gpu_down, "ffn_moe_down_gpu", il);
            cb(cpu_down, "ffn_moe_down_cpu", il);
            cb(experts, "ffn_moe_down_merged", il);
            cb(result, "ffn_moe_cpu_share_out", il);
            return result;
        }
        if (!cache_ids) cached_up_gate = cached_up = cached_gate = cached_down = nullptr;
    }

    const int64_t hybrid_gpu_experts = std::min<int64_t>(
            lctx.cparams.expert_hybrid_gpu_experts, n_expert_used);
    const int64_t graph_tokens = lctx.inp_tokens ? lctx.inp_tokens->ne[0] :
            lctx.inp_embd ? lctx.inp_embd->ne[1] : n_tokens;
    const bool use_hybrid = lctx.active_expert_decode && graph_tokens == 1 && n_tokens == 1 && hybrid_gpu_experts > 0 &&
            hybrid_gpu_experts < n_expert_used && lctx.cparams.expert_vram_cache_bytes > 0 &&
            ggml_backend_sched_get_expert_hybrid_guard_status(lctx.sched) ==
                    GGML_BACKEND_EXPERT_HYBRID_GUARD_MONITORING;
    if (!use_hybrid) {
        const llama_context::gpu_expert_layer_tensors * ge_layer = nullptr;
        const llama_context::gpu_expert_layer_tensors * ge_prefill_cand = nullptr;
        bool use_gpu_prefill_stream = false;
        bool use_gpu_static_resident = false;
        if (lctx.gpu_expert_cache.active && graph != nullptr && !lctx.cparams.warmup &&
            !llm_lora_touches_any(lctx, {up_gate_exps, up_exps, gate_exps, down_exps}) && !lctx.moe_cache &&
            il >= 0 && (size_t) il < lctx.gpu_expert_cache.layers.size()) {
            const auto & cand = lctx.gpu_expert_cache.layers[(size_t) il];
            const bool weights_match =
                cand.device >= 0 && cand.vram_down != nullptr && cand.vram_remap_ids != nullptr &&
                cand.n_expert_used == (uint32_t) n_expert_used &&
                cand.orig_down == down_exps &&
                (up_gate_exps != nullptr
                    ? (cand.orig_up_gate == up_gate_exps && cand.vram_up_gate != nullptr && up_gate_exps_b == nullptr)
                    : (gate_exps == nullptr
                        ? (cand.orig_up == up_exps && cand.orig_gate == nullptr &&
                           cand.vram_up != nullptr && cand.vram_gate == nullptr)
                        : (cand.orig_up == up_exps && cand.orig_gate == gate_exps &&
                           cand.vram_up != nullptr && cand.vram_gate != nullptr)));
            if (weights_match) {
                const bool is_static_full_resident =
                    cand.base_n_slots >= (uint32_t) n_expert &&
                    cand.n_slots >= (uint32_t) n_expert &&
                    cand.vram_down->ne[2] >= n_expert &&
                    (up_gate_exps != nullptr
                        ? (cand.vram_up_gate != nullptr && cand.vram_up_gate->ne[2] >= n_expert)
                        : (cand.vram_up != nullptr && cand.vram_up->ne[2] >= n_expert &&
                           (gate_exps == nullptr || (cand.vram_gate != nullptr && cand.vram_gate->ne[2] >= n_expert))));
                if (is_static_full_resident) {
                    // 100%-resident layers preload experts [0..n_expert-1] at identity slot indices in
                    // VRAM and never evict, so route directly into static VRAM weights at any batch size
                    // (no GGML_GPU_EXPERT_MAX_BATCH clamp, no remap kernel, no PREFILL_STREAM_SEED fallback).
                    ge_layer = &cand;
                    use_gpu_static_resident = true;
                } else {
                    const bool can_micro_pass =
                        n_tokens > 1 && n_tokens <= 8 &&
                        cand.n_slots >= (uint32_t) n_expert_used &&
                        (int64_t) n_tokens * n_expert_used <= GGML_GPU_EXPERT_MAX_TOPK &&
                        !expert_f32 && !weight_before_ffn &&
                        !up_gate_exps_b && !up_exps_b && !gate_exps_b && !down_exps_b &&
                        (up_gate_exps != nullptr || gate_exps != nullptr ||
                         (up_exps != nullptr && type_op == LLM_FFN_RELU_SQR)) &&
                        lctx.model.arch != LLM_ARCH_DEEPSEEK41 &&
                        lctx.model.hadamard_rotation(up_exps) == nullptr &&
                        lctx.model.hadamard_rotation(gate_exps) == nullptr &&
                        lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
                        lctx.model.hadamard_rotation(down_exps) == nullptr;
                    static const bool enable_transient_split = []() {
                        const char * e = std::getenv("ESE_EXPERT_TRANSIENT_SPLIT");
                        return e == nullptr || std::strcmp(e, "0") != 0;
                    }();
                    const ggml_tensor * ts_first_w = up_gate_exps ? up_gate_exps : (gate_exps ? gate_exps : up_exps);
                    const bool can_transient_split =
                        enable_transient_split &&
                        n_tokens > 8 && n_tokens <= GGML_GPU_EXPERT_MAX_BATCH &&
                        cand.n_slots >= 20u &&
                        (int64_t) n_tokens * n_expert_used <= GGML_GPU_EXPERT_MAX_TOPK &&
                        ts_first_w != nullptr && down_exps != nullptr &&
                        ggml_is_quantized(ts_first_w->type) &&
                        ggml_is_quantized(down_exps->type) &&
                        (!up_exps || !gate_exps || up_exps->type == gate_exps->type) &&
                        !expert_f32 && !weight_before_ffn &&
                        !up_gate_exps_b && !up_exps_b && !gate_exps_b && !down_exps_b &&
                        (up_gate_exps != nullptr || gate_exps != nullptr ||
                         (up_exps != nullptr && type_op == LLM_FFN_RELU_SQR)) &&
                        lctx.model.arch != LLM_ARCH_DEEPSEEK41 &&
                        lctx.model.hadamard_rotation(up_exps) == nullptr &&
                        lctx.model.hadamard_rotation(gate_exps) == nullptr &&
                        lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
                        lctx.model.hadamard_rotation(down_exps) == nullptr;
                    const bool can_gpu_decode =
                        n_tokens >= 1 &&
                        n_tokens <= GGML_GPU_EXPERT_MAX_BATCH &&
                        (int64_t) n_tokens * n_expert_used <= GGML_GPU_EXPERT_MAX_TOPK &&
                        (cand.n_slots >= (uint32_t) n_expert ||
                         (int64_t) n_tokens * n_expert_used <= (int64_t) cand.n_slots ||
                         can_micro_pass ||
                         can_transient_split);
                    if (can_gpu_decode) {
                        ge_layer = &cand;
                    } else if (n_tokens > 1) {
#ifdef GGML_USE_CUDA
                        const bool prefill_graph_ok =
                            cand.n_slots >= 2u &&
                            (up_gate_exps != nullptr || gate_exps != nullptr ||
                             (up_exps != nullptr && type_op == LLM_FFN_RELU_SQR)) &&
                            !expert_f32 &&
                            !weight_before_ffn &&
                            (lctx.model.arch != LLM_ARCH_DEEPSEEK41 ||
                             (up_exps != nullptr && gate_exps != nullptr && up_gate_exps == nullptr &&
                              up_exps->type == gate_exps->type && ggml_is_quantized(up_exps->type) &&
                              !down_exps_b && !down_exps_s && type_op == LLM_FFN_SILU &&
                              (up_exps->ne[1] % 32) == 0)) &&
                            (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU || type_op == LLM_FFN_SWIGLU_OAI ||
                             (type_op == LLM_FFN_RELU_SQR && up_gate_exps == nullptr && gate_exps == nullptr && up_exps != nullptr)) &&
                            !up_gate_exps_b && !up_exps_b && !gate_exps_b &&
                            lctx.model.hadamard_rotation(up_exps) == nullptr &&
                            lctx.model.hadamard_rotation(gate_exps) == nullptr &&
                            lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
                            lctx.model.hadamard_rotation(down_exps) == nullptr &&
                            ggml_backend_cuda_gpu_expert_prefill_supported(
                                    cand.device,
                                    up_gate_exps ? up_gate_exps->type : up_exps->type,
                                    up_gate_exps ? GGML_TYPE_COUNT : (gate_exps ? gate_exps->type : GGML_TYPE_COUNT),
                                    down_exps->type,
                                    n_tokens);
                        if (prefill_graph_ok) {
                            ge_layer = &cand;
                            use_gpu_prefill_stream = true;
                        } else
#endif
                        {
                            ge_prefill_cand = &cand;
                        }
                    }
                }
            }
        }
        if (ge_prefill_cand != nullptr) {
            static const bool disable_prefill_seed = []() {
                const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_SEED");
                return e != nullptr && std::strcmp(e, "1") == 0;
            }();
            if (!disable_prefill_seed &&
                selected_experts != nullptr &&
                selected_experts->type == GGML_TYPE_I32 &&
                selected_experts->nb[0] == sizeof(int32_t) &&
                (selected_experts->nb[1] % sizeof(int32_t)) == 0 &&
                ge_prefill_cand->backend != nullptr &&
                (!gate_inp || (gate_inp->buffer != nullptr && !ggml_backend_buffer_is_host(gate_inp->buffer)))) {
                ggml_tensor * route_prod = selected_experts;
                while (route_prod != nullptr && ggml_is_noop(route_prod) && route_prod->src[0] != nullptr) {
                    route_prod = route_prod->src[0];
                }
                if (route_prod != nullptr && ggml_backend_supports_op(ge_prefill_cand->backend, route_prod)) {
                    if (route_prod->buffer == nullptr) {
                        ggml_backend_sched_set_tensor_backend(lctx.sched, route_prod, ge_prefill_cand->backend);
                    }
                    ggml_build_forward_expand(graph, selected_experts);
                    ggml_gpu_expert_step step = {};
                    step.cache                = lctx.gpu_expert_cache.handle;
                    step.layer_idx            = il;
                    step.device               = ge_prefill_cand->device;
                    step.n_expert_used        = (uint32_t) n_expert_used;
                    step.n_tokens             = (uint32_t) n_tokens;
                    step.ids_row_stride_elems = (uint32_t) (selected_experts->nb[1] / sizeof(int32_t));
                    step.mode                 = (lctx.n_outputs > 0)
                        ? GGML_GPU_EXPERT_STEP_PREFILL_SEED
                        : GGML_GPU_EXPERT_STEP_PREFILL_OBSERVE;
                    step.first_moe_node       = nullptr;
                    step.ids_tensor           = selected_experts;
                    step.remap_ids_tensor     = ge_prefill_cand->vram_remap_ids;
                    step.route_ready_node     = route_prod;
                    lctx.gpu_expert_steps.push_back(step);
                }
            }
        }
        return build_expert_branch(selected_experts, add_input, nullptr, nullptr, ge_layer, use_gpu_prefill_stream, use_gpu_static_resident);
    }

    const char * residency = std::getenv("ESE_EXPERT_RESIDENT_PARTITION");
    ggml_tensor * choice = residency && std::strcmp(residency, "1") == 0 ?
            ggml_backend_sched_expert_route_choice(ctx, lctx.sched, selected_experts, il,
                    int(hybrid_gpu_experts), up_gate_exps ? up_gate_exps : up_exps,
                    up_gate_exps ? nullptr : gate_exps, down_exps) : nullptr;
    ggml_tensor * gpu_ids = choice ? ggml_ese_route_partition_masked(ctx, selected_experts, choice, GGML_ESE_ROUTE_GPU) :
            ggml_ese_route_partition(ctx, selected_experts, 0, int(hybrid_gpu_experts));
    ggml_tensor * cpu_ids = choice ? ggml_ese_route_partition_masked(ctx, selected_experts, choice, GGML_ESE_ROUTE_CPU) :
            ggml_ese_route_partition(ctx, selected_experts, int(hybrid_gpu_experts), int(n_expert_used - hybrid_gpu_experts));
    cb(gpu_ids, "ffn_moe_topk_gpu", il);
    cb(cpu_ids, "ffn_moe_topk_cpu", il);
    ggml_tensor * cpu_input = nullptr;
    ggml_tensor * cpu_weights = nullptr;
    const char * precopy = std::getenv("ESE_EXPERT_HYBRID_PRECOPY");
    if (graph && precopy && std::strcmp(precopy, "1") == 0) {
        // Move the CPU inputs before queuing the GPU expert branch. Otherwise
        // its late input copy synchronizes that GPU stream, waiting for the
        // very work intended to overlap with CPU expert computation.
        cpu_input = ggml_cont(ctx, cur);
        cpu_weights = ggml_cont(ctx, weights);
        ggml_backend_sched_set_tensor_backend(lctx.sched, cpu_input, lctx.backend_cpu);
        ggml_backend_sched_set_tensor_backend(lctx.sched, cpu_weights, lctx.backend_cpu);
        cb(cpu_input, "ffn_moe_hybrid_cpu_input", il);
        cb(cpu_weights, "ffn_moe_hybrid_cpu_weights", il);
        ggml_build_forward_expand(graph, cpu_input);
        ggml_build_forward_expand(graph, cpu_weights);
    }
    preserve_expert_routes = expert_f32;
    ggml_tensor * branches[] = {
        build_expert_branch(gpu_ids, false),
        build_expert_branch(cpu_ids, false, cpu_input, cpu_weights),
    };
    // Keep each heterogeneous branch attributable after the scheduler has
    // split the graph.  The live hybrid guard times CPU branch completion by
    // layer; unnamed branch outputs otherwise make that measurement vanish
    // even though hybrid execution is active.
    cb(branches[0], "ffn_moe_hybrid_gpu", il);
    cb(branches[1], "ffn_moe_hybrid_cpu", il);
    ggml_ese_tensor_set_role(branches[0], GGML_ESE_ROUTE_GPU);
    ggml_ese_tensor_set_role(branches[1], GGML_ESE_ROUTE_CPU);
    if (choice) ggml_backend_sched_expert_route_bind_gpu_output(choice, branches[0]);
    ggml_tensor * result = ggml_ese_reduce_to(ctx, branches, 2, GGML_OP_ADD, 0);
    if (preserve_expert_routes) {
        // Weight products were rounded to F32 separately in each branch.
        // Merge exclusive route positions, then add in original router order.
        result = ggml_multi_add(ctx,
                ggml_view_2d(ctx, result, n_embd, n_tokens, result->nb[2], 0), n_expert_used);
    }
    cb(result, "ffn_moe_hybrid", il);
    if (add_input) {
        result = ggml_add(ctx, result, input);
        cb(result, "ffn_out_with_inp", il);
    }
    return result;

}

ggml_tensor * llm_build_context::llm_build_std_moe_ffn(ggml_context * ctx, llama_context & lctx,
         ggml_tensor * ffn_norm,
         ggml_tensor * input,
         ggml_tensor * gate_inp,   ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,    ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,  ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,  ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
         ggml_tensor * up_shexp,   ggml_tensor * up_b_shexp,
         ggml_tensor * gate_shexp, ggml_tensor * gate_b_shexp,
         ggml_tensor * down_shexp, ggml_tensor * down_b_shexp,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
llm_expert_gating_func_type   gating_op,
            llm_ffn_op_type   type_op_shexp,
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         ggml_tensor * up_gate_exps, ggml_tensor * up_gate_exps_b,
         ggml_tensor * shexp_gate,
         ggml_tensor * add_extra) {

    // Opt-in MoE active-expert top-K reduction with EMNLP 2026 ("Watch Your Norms" Eq. 4)
    // norm-preserving compensation (e.g. ESE_MOE_TOP_K=6 cuts routed expert traffic by 25%).
    static const int64_t env_moe_top_k = []() -> int64_t {
        const char * e = std::getenv("ESE_MOE_TOP_K");
        if (!e || !*e) return 0;
        char * end = nullptr;
        long v = std::strtol(e, &end, 10);
        return (end != e && *end == '\0' && v >= 1) ? int64_t(v) : 0;
    }();
    if (env_moe_top_k > 0 && env_moe_top_k < n_expert_used && n_expert_used <= n_expert) {
        const float norm_alpha = std::sqrt(float(n_expert_used) / float(env_moe_top_k));
        if (!norm_w) {
            w_scale = scale_w ? (w_scale * norm_alpha) : norm_alpha;
            scale_w = true;
        }
        n_expert_used = env_moe_top_k;
    }

    auto split_up_exps    = up_exps ? (ggml_split_tensor_t *)up_exps->extra : nullptr;
    auto split_gate_exps  = gate_exps ? (ggml_split_tensor_t *)gate_exps->extra : nullptr;
    auto split_down_exps  = (ggml_split_tensor_t *)down_exps->extra;
    auto split_up_shexp   = up_shexp   ? (ggml_split_tensor_t *)up_shexp->extra   : nullptr;
    auto split_gate_shexp = gate_shexp ? (ggml_split_tensor_t *)gate_shexp->extra : nullptr;
    auto split_down_shexp = down_shexp ? (ggml_split_tensor_t *)down_shexp->extra : nullptr;
    auto split_up_b_shexp   = up_b_shexp   ? (ggml_split_tensor_t *)up_b_shexp   : nullptr;
    auto split_gate_b_shexp = gate_b_shexp ? (ggml_split_tensor_t *)gate_b_shexp : nullptr;
    auto split_down_b_shexp = down_b_shexp ? (ggml_split_tensor_t *)down_b_shexp : nullptr;
    auto split_up_gate_exps = up_gate_exps ? (ggml_split_tensor_t *)up_gate_exps->extra : nullptr;
    if (!split_up_exps && !split_gate_exps && !split_up_gate_exps && !split_down_exps) {
        auto cur = input;
        if (ffn_norm) {
            auto the_ffn_norm = ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[lctx.model.main_gpu] : ffn_norm;
            GGML_ASSERT(the_ffn_norm);
            cur = llm_build_norm(ctx, cur, lctx.model.hparams, the_ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
            cb(cur, "ffn_inp_normed", il);
        }
        if (cur->type != GGML_TYPE_F32) {
            cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
        }
        auto the_gate_inp = gate_inp->extra ? ((ggml_split_tensor_t *)gate_inp->extra)->splits[lctx.model.main_gpu] : gate_inp;
        auto the_gate_inp_b = gate_inp_b ? gate_inp_b->extra ? ((ggml_split_tensor_t *)gate_inp_b->extra)->splits[lctx.model.main_gpu] : gate_inp_b : nullptr;
        auto the_exp_probs_b = exp_probs_b ? exp_probs_b->extra ? ((ggml_split_tensor_t *)exp_probs_b->extra)->splits[lctx.model.main_gpu] : exp_probs_b : nullptr;
        // Expand shared_expert_gate immediately before ffn_moe_logits when both share the same
        // activation `cur` on a single device so CUDA can fuse both F32/BF16 GEMVs into one launch.
        ggml_tensor * pre_shared_gate = nullptr;
        if (!split_up_shexp && up_shexp && gate_shexp && down_shexp && shexp_gate) {
            pre_shared_gate = llm_build_lora_mm(lctx, ctx, shexp_gate, cur,
                    qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
            cb(pre_shared_gate, "shared_expert_gate", il);
            ggml_build_forward_expand(graph, pre_shared_gate);
        }
        // ESE v0.9.0: Universal Shared-FFN overlap for GPU-resident expert streaming.
        // Build `shared_out` without expanding it yet and pass it as `overlap_tensor` into
        // `llm_build_moe_ffn` so the MoE router runs FIRST (preserving pre_shared_gate GEMV
        // fusion), forks any residual expert miss gather onto GGML_CUDA_GPU_EXPERT_STREAM,
        // and executes the entire Shared Expert FFN concurrently inside 1 single CUDA Graph!
        ggml_tensor * pre_shared_out = nullptr;
        if (!split_up_shexp && up_shexp && gate_shexp && down_shexp &&
            lctx.gpu_expert_cache.active && !lctx.cparams.warmup &&
            !llm_lora_touches_any(lctx, {up_gate_exps, up_exps, gate_exps, down_exps}) && !lctx.moe_cache &&
            il >= 0 && (size_t) il < lctx.gpu_expert_cache.layers.size() &&
            lctx.gpu_expert_cache.layers[(size_t) il].device >= 0 &&
            cur->ne[1] <= GGML_GPU_EXPERT_MAX_BATCH &&
            cur->ne[1] * n_expert_used <= (int64_t) lctx.gpu_expert_cache.layers[(size_t) il].n_slots &&
            cur->ne[1] * n_expert_used <= GGML_GPU_EXPERT_MAX_TOPK &&
            lctx.gpu_expert_cache.layers[(size_t) il].n_slots < (uint32_t) n_expert) {
            static const bool disable_shared_overlap = []() {
                const char * e = std::getenv("ESE_EXPERT_GPU_CACHE_NO_SHARED_OVERLAP");
                return e != nullptr && std::strcmp(e, "1") == 0;
            }();
            if (!disable_shared_overlap) {
                pre_shared_out = llm_build_ffn(ctx, lctx, nullptr, cur,
                        up_shexp,   up_b_shexp,   nullptr,
                        gate_shexp, gate_b_shexp, nullptr,
                        down_shexp, down_b_shexp, nullptr,
                        nullptr, type_op_shexp, LLM_FFN_PAR, cb, il, nullptr);
                cb(pre_shared_out, "ffn_shexp_out", il);
                if (shexp_gate) {
                    auto shared_gate = pre_shared_gate
                        ? pre_shared_gate
                        : llm_build_lora_mm(lctx, ctx, shexp_gate, cur,
                                qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
                    if (!pre_shared_gate) {
                        cb(shared_gate, "shared_expert_gate", il);
                    }
                    if (shared_gate->ne[0] == 1 &&
                        shared_gate->ne[1] == pre_shared_out->ne[1] &&
                        shared_gate->ne[2] == pre_shared_out->ne[2] &&
                        shared_gate->ne[3] == pre_shared_out->ne[3] &&
                        shared_gate->type == GGML_TYPE_F32 &&
                        pre_shared_out->type == GGML_TYPE_F32) {
                        pre_shared_out = ggml_fused_mul_unary(ctx, shared_gate, pre_shared_out, GGML_UNARY_OP_SIGMOID);
                    } else {
                        shared_gate = ggml_sigmoid(ctx, shared_gate);
                        cb(shared_gate, "shared_expert_gate_sigmoid", il);
                        pre_shared_out = ggml_mul(ctx, pre_shared_out, shared_gate);
                    }
                    cb(pre_shared_out, "ffn_shexp_gated", il);
                }
            }
        }
        //int n_before = graph->n_nodes;
        auto routed_out = llm_build_moe_ffn(ctx, lctx, cur,
                    the_gate_inp, the_gate_inp_b,
                    up_exps,   up_exps_b,
                    gate_exps, gate_exps_b,
                    down_exps, down_exps_b,
                    the_exp_probs_b,
                    n_expert, n_expert_used,
                    type_op, norm_w, scale_w, w_scale,
                    gating_op, cb, il, graph, false, up_gate_exps, up_gate_exps_b,
                    nullptr, nullptr, nullptr, pre_shared_out);
        cb(routed_out, "routed_out", il);
        if (add_input) {
            routed_out = ggml_add(ctx, routed_out, input);
            cb(routed_out, "routed_out_with_inp", il);
        }
        ggml_build_forward_expand(graph, routed_out);

        bool handled_add_extra = false;
        if (up_shexp && gate_shexp && down_shexp) {
            if (split_up_shexp) {
                std::vector<ggml_tensor *> results(split_up_shexp->n_device, nullptr);
                GGML_ASSERT(!split_up_b_shexp   || split_up_b_shexp->n_device   == split_up_shexp->n_device);
                GGML_ASSERT(!split_gate_b_shexp || split_gate_b_shexp->n_device == split_up_shexp->n_device);
                GGML_ASSERT(!split_down_b_shexp || split_down_b_shexp->n_device == split_up_shexp->n_device);
                bool down_bias_added = false;
                int id_add_routed = -1;
                if (split_up_shexp->splits[lctx.model.main_gpu]) {
                    id_add_routed = lctx.model.main_gpu;
                } else {
                    for (int id = 0; id < split_up_shexp->n_device; ++id) {
                        if (split_up_shexp->splits[id]) {
                            id_add_routed = id;
                            break;
                        }
                    }
                }
                GGML_ASSERT(id_add_routed >= 0);
                for (int id = 0; id < split_up_shexp->n_device; ++id) {
                    int il_cb = 1000*id + il;
                    GGML_ASSERT((split_up_shexp->splits[id] && split_gate_shexp->splits[id] && split_down_shexp->splits[id]) ||
                                (!split_up_shexp->splits[id] && !split_gate_shexp->splits[id] && !split_down_shexp->splits[id]));
                    if (!split_up_shexp->splits[id]) continue;
                    auto the_ffn_norm = ffn_norm ? ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[id] : ffn_norm : nullptr;
                    auto this_input = input;
                    if (the_ffn_norm) {
                        this_input = llm_build_norm(ctx, input, lctx.model.hparams, the_ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
                    }
                    auto shared_out = llm_build_ffn(ctx, lctx, nullptr, this_input,
                            split_up_shexp->splits[id],   split_up_b_shexp   ? split_up_b_shexp->splits[id]   : nullptr, nullptr,
                            split_gate_shexp->splits[id], split_gate_b_shexp ? split_gate_b_shexp->splits[id] : nullptr, nullptr,
                            split_down_shexp->splits[id], !down_bias_added && split_down_b_shexp ? split_down_b_shexp->splits[id] : nullptr, nullptr,
                            nullptr, type_op_shexp, LLM_FFN_PAR, cb, il, graph, false, false, nullptr);
                    cb(shared_out, "ffn_shexp_out", il_cb);
                    if (shexp_gate) {
                        auto split_shexp_gate = (ggml_split_tensor_t *)shexp_gate->extra;
                        GGML_ASSERT(split_shexp_gate && split_shexp_gate->splits[id]);
                        auto gate = llm_build_lora_mm(lctx, ctx, split_shexp_gate->splits[id], this_input,
                            qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
                        if (gate->ne[1] == 1) {
                            shared_out = ggml_fused_mul_unary(ctx, gate, shared_out, GGML_UNARY_OP_SIGMOID);
                        } else {
                            gate = ggml_sigmoid(ctx, gate);
                            shared_out = ggml_mul(ctx, shared_out, gate);
                        }
                        cb(shared_out, "ffn_shexp_gated", il_cb);
                    }
                    if (id == id_add_routed) {
                        shared_out = ggml_add(ctx, shared_out, routed_out);
                        cb(shared_out, "ffn_shared_routed_added", il);
                    }
                    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
                        GGML_ASSERT(add_extra->src[id]); // TODO: fix this! It can be null if the splits of the attention and ffn tensors are different
                        shared_out = ggml_add(ctx, shared_out, add_extra->src[id]);
                        cb(shared_out, "ffn_shared_with_extra", il_cb);
                        handled_add_extra = true;
                    }
                    if (shared_out->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                        shared_out = ggml_cast(ctx, shared_out, lctx.cparams.reduce_type);
                    }
                    ggml_build_forward_expand(graph, shared_out);
                    down_bias_added = true;
                    results[id] = shared_out;
                }
                GGML_ASSERT(!results.empty());
                cur = ggml_reduce(ctx, results.data(), split_up_shexp->n_device, GGML_OP_ADD);
                cb(cur, "ffn_out", il);
            } else if (pre_shared_out != nullptr) {
                cur = ggml_add(ctx, routed_out, pre_shared_out);
                cb(cur, "ffn_out", il);
            } else {
                auto shared_out = llm_build_ffn(ctx, lctx, nullptr, cur,
                        up_shexp,   up_b_shexp,   nullptr,
                        gate_shexp, gate_b_shexp, nullptr,
                        down_shexp, down_b_shexp, nullptr,
                        nullptr, type_op_shexp, LLM_FFN_PAR, cb, il, graph);
                cb(shared_out, "ffn_shexp_out", il);
                if (shexp_gate) {
                    auto shared_gate = pre_shared_gate
                        ? pre_shared_gate
                        : llm_build_lora_mm(lctx, ctx, shexp_gate, cur,
                                qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
                    if (!pre_shared_gate) {
                        cb(shared_gate, "shared_expert_gate", il);
                    }
                    if (shared_gate->ne[0] == 1 &&
                        shared_gate->ne[1] == shared_out->ne[1] &&
                        shared_gate->ne[2] == shared_out->ne[2] &&
                        shared_gate->ne[3] == shared_out->ne[3] &&
                        shared_gate->type == GGML_TYPE_F32 &&
                        shared_out->type == GGML_TYPE_F32) {
                        shared_out = ggml_fused_mul_unary(ctx, shared_gate, shared_out, GGML_UNARY_OP_SIGMOID);
                    } else {
                        shared_gate = ggml_sigmoid(ctx, shared_gate);
                        cb(shared_gate, "shared_expert_gate_sigmoid", il);
                        shared_out = ggml_mul(ctx, shared_out, shared_gate);
                    }
                    cb(shared_out, "ffn_shexp_gated", il);
                }
                cur = ggml_add(ctx, routed_out, shared_out);
                cb(cur, "ffn_out", il);
            }
        } else {
            cur = routed_out;
        }
        if (add_extra && !handled_add_extra) {
            if (add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
                add_extra->op_params[3] = 0;
            }
            cur = ggml_add(ctx, cur, add_extra);
            cb(cur, "ffn_with_extra", il);
        }
        if (cur != routed_out) {
            ggml_build_forward_expand(graph, cur);
        }
        return cur;
    }
    GGML_ASSERT(((split_up_exps && split_gate_exps) || split_up_gate_exps) && split_down_exps);
    int n_device = split_down_exps->n_device;
    if (split_up_gate_exps) {
        GGML_ASSERT(split_up_gate_exps->n_device == n_device);
    } else {
        GGML_ASSERT(split_up_exps->n_device == n_device && split_gate_exps->n_device == n_device);
    }
    std::vector<ggml_tensor *> results(n_device, nullptr);
    GGML_ASSERT((!split_up_shexp && !split_gate_shexp && !split_down_shexp) ||
                ( split_up_shexp &&  split_gate_shexp &&  split_down_shexp));
    auto split_gate_inp = (ggml_split_tensor_t *)gate_inp->extra;
    GGML_ASSERT(split_gate_inp && split_gate_inp->n_device == n_device);
    auto split_exp_probs_b = exp_probs_b ? (ggml_split_tensor_t *)exp_probs_b->extra : nullptr;
    GGML_ASSERT(!split_exp_probs_b || split_exp_probs_b->n_device == n_device);

    auto split_gate_inp_b  = gate_inp_b  ? (ggml_split_tensor_t *)gate_inp_b->extra  : nullptr;
    auto split_exps_down_b = down_exps_b ? (ggml_split_tensor_t *)down_exps_b->extra : nullptr;
    auto split_exps_gate_b = gate_exps_b ? (ggml_split_tensor_t *)gate_exps_b->extra : nullptr;
    auto split_exps_up_b   = up_exps_b   ? (ggml_split_tensor_t *)up_exps_b->extra   : nullptr;
    auto split_exps_up_gate_b = up_gate_exps_b ? (ggml_split_tensor_t *)up_gate_exps_b->extra : nullptr;
    int last_id = -1;
    bool down_bias_added = false;
    for (int id = 0; id < n_device; ++id) {
        bool has_up_gate = split_up_gate_exps ? split_up_gate_exps->splits[id] != nullptr : split_up_exps->splits[id] != nullptr && split_gate_exps->splits[id]!= nullptr ;
        GGML_ASSERT((has_up_gate && split_down_exps->splits[id]) ||
                    (!has_up_gate && !split_down_exps->splits[id]));
        if (!has_up_gate) continue;
        int il_cb = 1000*(id + 1) + il;
        auto cur = get_input_tensor_sm_graph(ctx, input, id);
        cur = do_split_norm(ctx, cur, ffn_norm, lctx.model.hparams, cb, id, il_cb, false);
        if (cur->op != GGML_OP_REDUCE) {
            cur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        GGML_ASSERT(!split_gate_inp_b  || split_gate_inp_b->splits[id]);
        GGML_ASSERT(!split_exps_down_b || split_exps_down_b->splits[id]);
        GGML_ASSERT(!split_exps_gate_b || split_exps_gate_b->splits[id]);
        GGML_ASSERT(!split_exps_up_b   || split_exps_up_b->splits[id]);
        auto routed_out = llm_build_moe_ffn(ctx, lctx, cur,
                    split_gate_inp->splits[id],  split_gate_inp_b ? split_gate_inp_b->splits[id] : gate_inp_b,
                    split_up_exps ? split_up_exps->splits[id] : nullptr, split_exps_up_b  ? split_exps_up_b->splits[id]  : nullptr,
                    split_gate_exps ? split_gate_exps->splits[id] : nullptr, split_exps_gate_b ? split_exps_gate_b->splits[id] : nullptr,
                    split_down_exps->splits[id], !down_bias_added && split_exps_down_b ? split_exps_down_b->splits[id] : nullptr,
                    split_exp_probs_b ? split_exp_probs_b->splits[id] : nullptr,
                    n_expert, n_expert_used,
                    type_op, norm_w, scale_w, w_scale,
                    gating_op, cb, il, graph, false,
                    split_up_gate_exps ? split_up_gate_exps->splits[id] : nullptr,
                    split_exps_up_gate_b ? split_exps_up_gate_b->splits[id] : nullptr);
        cb(routed_out, "routed_out", il_cb);

        if (split_up_shexp) {
            GGML_ASSERT(!split_up_b_shexp   || split_up_b_shexp->n_device   == n_device);
            GGML_ASSERT(!split_gate_b_shexp || split_gate_b_shexp->n_device == n_device);
            GGML_ASSERT(!split_down_b_shexp || split_down_b_shexp->n_device == n_device);
            auto shared_out = llm_build_ffn(ctx, lctx, nullptr, cur,
                    split_up_shexp->splits[id],   split_up_b_shexp   ? split_up_b_shexp->splits[id]   : nullptr, nullptr,
                    split_gate_shexp->splits[id], split_gate_b_shexp ? split_gate_b_shexp->splits[id] : nullptr, nullptr,
                    split_down_shexp->splits[id], !down_bias_added && split_down_b_shexp ? split_down_b_shexp->splits[id] : nullptr, nullptr,
                    nullptr, type_op_shexp, LLM_FFN_PAR, cb, il);
            cb(shared_out, "ffn_shexp_out", il_cb);
            if (shexp_gate) {
                auto split_shexp_gate = (ggml_split_tensor_t *)shexp_gate->extra;
                GGML_ASSERT(split_shexp_gate && split_shexp_gate->splits[id]);
                auto gate = llm_build_lora_mm(lctx, ctx, split_shexp_gate->splits[id], cur,
                            qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
                if (gate->ne[1] == 1) {
                    shared_out = ggml_fused_mul_unary(ctx, gate, shared_out, GGML_UNARY_OP_SIGMOID);
                } else {
                    gate = ggml_sigmoid(ctx, gate);
                    shared_out = ggml_mul(ctx, shared_out, gate);
                }
                cb(shared_out, "ffn_shexp_gated", il_cb);
            }

            cur = ggml_add(ctx, routed_out, shared_out);
            cb(cur, "ffn_out", il_cb);
        } else {
            cur = routed_out;
        }
        if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1 && add_extra->src[id]) {
            cur = ggml_add(ctx, cur, add_extra->src[id]);
            cb(cur, "ffn_with_extra", il_cb);
        }
        if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
            cur = ggml_cast(ctx, cur, lctx.cparams.reduce_type);
            cb(cur, "ffn_out_f16", il_cb);
        }
        ggml_build_forward_expand(graph, cur);
        results[id] = cur;
        last_id = id;
        down_bias_added = true;
    }
    GGML_ASSERT(last_id >= 0);
    if (add_input) {
        results[last_id] = ggml_add(ctx, results[last_id], input);
        cb(results[last_id], "ffn_inp_added", il);
    }
    if (add_extra && !(add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1)) {
        results[last_id] = ggml_add(ctx, results[last_id], add_extra);
        cb(results[last_id], "ffn_with_inp", il);
    }
    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
        for (int id = 0; id < n_device; ++id) {
            if (!results[id]) results[id] = add_extra->src[id];
        }
    }

    auto cur = ggml_reduce(ctx, results.data(), n_device, GGML_OP_ADD);
    cb(cur, "moe_ffn_combined", il);
    ggml_build_forward_expand(graph, cur);

    return cur;
}

static ggml_tensor * llm_build_kqv(
        struct ggml_context * ctx,
       struct llama_context & lctx,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * wo,
         struct ggml_tensor * wo_b,
         struct ggml_tensor * q_cur,
         struct ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb,
                    int       il,
                ggml_tensor * sinks = nullptr, int n_swa = 0, int kv_il = -1,
                ggml_tensor ** k_cache_view = nullptr, ggml_tensor ** v_cache_view = nullptr,
                    int32_t kv_view_offset = 0, ggml_tensor * kv_idx = nullptr,
                ggml_tensor ** out_last_kv_node = nullptr,
                ggml_tensor * k_cache_override = nullptr,
                ggml_tensor * v_cache_override = nullptr,
                    int64_t v_cap_rows_override = 0) {
    const llama_model   & model   = lctx.model;
    const llama_hparams & hparams = lctx.model.hparams;
    const llama_cparams & cparams = lctx.cparams;

    const int     kv_layer      = kv_il >= 0 ? kv_il : il;
    const int     resolved_kv_l = kv_il >= 0 ? kv_layer
                                : lctx.model.hparams.has_kv(il) ? il
                                : lctx.model.hparams.swa_layers[il] ? (int) hparams.n_layer_kv_from_start - 2
                                : (int) hparams.n_layer_kv_from_start - 1;
    const int64_t n_ctx         = kv.size;
    const int32_t n_cache_rows  = kv.rows(kv_layer);
    const int64_t v_cap_rows    = v_cap_rows_override > 0 ? v_cap_rows_override : (int64_t) kv.rows(resolved_kv_l);
    const int64_t n_head        = hparams.n_head(il);
    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    //const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_v = hparams.n_embd_head_v(il);
    const int64_t n_embd_v_gqa  = hparams.n_embd_v_gqa(il);

    struct ggml_tensor * q = ggml_permute(ctx, q_cur, 0, 2, 1, 3);
    cb(q, "q", il);

    auto k_cache = k_cache_override != nullptr ? k_cache_override : kv.active_k(resolved_kv_l);
    auto v_cache = v_cache_override != nullptr ? v_cache_override : kv.active_v(resolved_kv_l);

    GGML_ASSERT(k_cache != nullptr && "k_cache is null in llm_build_kqv");
    GGML_ASSERT(v_cache != nullptr && "v_cache is null in llm_build_kqv");

    if (model.arch == LLM_ARCH_QWEN4EXP && !k_cache_view && !k_cache_override && !lctx.qwen4exp_attention_inputs.empty()) {
        ggml_tensor * result = nullptr;
        const int64_t key_width = k_cache->ne[0];
        const int64_t value_width = v_cache->ne[0] / v_cap_rows / n_head_kv;
        auto * physical_k = ggml_view_3d(ctx, k_cache, key_width, n_kv, n_head_kv,
                ggml_row_size(k_cache->type, key_width) * n_head_kv,
                ggml_row_size(k_cache->type, key_width), 0);
        ggml_tensor * physical_v;
        if (kv.v_trans) {
            physical_v = ggml_view_3d(ctx, v_cache, n_kv, n_embd_head_v, n_head_kv,
                    ggml_element_size(v_cache) * n_ctx,
                    ggml_element_size(v_cache) * n_ctx * n_embd_head_v, 0);
            physical_v = ggml_cont(ctx, ggml_transpose(ctx, physical_v));
        } else {
            physical_v = ggml_view_3d(ctx, v_cache, value_width, n_kv, n_head_kv,
                    ggml_row_size(v_cache->type, value_width) * n_head_kv,
                    ggml_row_size(v_cache->type, value_width), 0);
        }
        ggml_tensor * last_seq_kv_node = nullptr;
        bool all_direct_phys = cparams.flash_attn && !kv.v_trans && !lctx.qwen4exp_attention_inputs.empty();
        bool all_batched_phys = all_direct_phys && lctx.inp_qwen4exp_phys_kv_idx != nullptr;
        for (const auto & input : lctx.qwen4exp_attention_inputs) {
            if (!input.direct_phys_kv_idx ||
                il >= (int) input.layer_kv_idx_is_physical.size() || !input.layer_kv_idx_is_physical[il] ||
                il >= (int) input.layer_kv_idx.size() || input.layer_kv_idx[il] == nullptr ||
                input.layer_masks.at(il) != nullptr) {
                all_direct_phys = false;
                all_batched_phys = false;
                break;
            }
            if (input.layer_kv_idx[il] != lctx.inp_qwen4exp_phys_kv_idx) {
                all_batched_phys = false;
            }
        }
        if (all_direct_phys) {
            ggml_tensor * batched_kv_idx = nullptr;
            if (all_batched_phys) {
                batched_kv_idx = lctx.inp_qwen4exp_phys_kv_idx;
            } else if (lctx.qwen4exp_attention_inputs.size() == 1) {
                batched_kv_idx = lctx.qwen4exp_attention_inputs[0].layer_kv_idx[il];
            } else {
                std::vector<ggml_tensor *> idx_parts;
                idx_parts.reserve(lctx.qwen4exp_attention_inputs.size());
                for (const auto & input : lctx.qwen4exp_attention_inputs) {
                    ggml_tensor * kvi = input.layer_kv_idx[il];
                    if (kvi->ne[1] != input.query_count) {
                        kvi = ggml_view_2d(ctx, kvi, kvi->ne[0], input.query_count, kvi->nb[1], 0);
                    }
                    idx_parts.push_back(kvi);
                }
                while (idx_parts.size() > 1) {
                    std::vector<ggml_tensor *> next;
                    next.reserve((idx_parts.size() + 1) / 2);
                    for (size_t p = 0; p < idx_parts.size(); p += 2) {
                        if (p + 1 < idx_parts.size()) {
                            next.push_back(ggml_concat(ctx, idx_parts[p], idx_parts[p + 1], 1));
                        } else {
                            next.push_back(idx_parts[p]);
                        }
                    }
                    idx_parts = std::move(next);
                }
                batched_kv_idx = idx_parts.front();
            }
            result = llm_build_kqv(ctx, lctx, kv, graph, nullptr, nullptr, q_cur,
                    nullptr, n_tokens, n_kv, kq_scale, cb, il,
                    sinks, n_swa, kv_il, &physical_k, &physical_v, 0, batched_kv_idx, &last_seq_kv_node);
        } else {
        for (auto & input : lctx.qwen4exp_attention_inputs) {
            ggml_tensor * ordered_k = nullptr;
            ggml_tensor * ordered_v = nullptr;
            if (input.identity_order && input.key_count <= n_kv) {
                input.uses_identity_order = true;
                ordered_k = ggml_view_3d(ctx, physical_k, key_width, input.key_count, n_head_kv,
                        physical_k->nb[1], physical_k->nb[2], 0);
                ordered_v = ggml_view_3d(ctx, physical_v, value_width, input.key_count, n_head_kv,
                        physical_v->nb[1], physical_v->nb[2], 0);
            } else {
                auto * ids = ggml_view_2d(ctx, input.rows, input.key_count, n_head_kv, input.rows->nb[1], 0);
                ordered_k = qwen4exp_build_cache_rows(ctx, physical_k, ids);
                ordered_v = qwen4exp_build_cache_rows(ctx, physical_v, ids);
                // Packed/BF16 KV rows dequantize to F32 during multi-slot gather, which CUDA MMA FA
                // (with QSA kv_idx) and CPU iqk_flash_attn both reject. Cast gathered rows to F16 so
                // flash attention stays 100% on GPU Tensor Cores and halves transient gather memory.
                if (cparams.flash_attn) {
                    if (ordered_k->type == GGML_TYPE_F32) ordered_k = ggml_cast(ctx, ordered_k, GGML_TYPE_F16);
                    if (ordered_v->type == GGML_TYPE_F32) ordered_v = ggml_cast(ctx, ordered_v, GGML_TYPE_F16);
                }
            }
            if (!cparams.flash_attn) ordered_v = ggml_cont(ctx, ggml_transpose(ctx, ordered_v));
            auto * queries = ggml_view_3d(ctx, q_cur, q_cur->ne[0], q_cur->ne[1], input.query_count,
                    q_cur->nb[1], q_cur->nb[2], input.first_query * q_cur->nb[2]);
            ggml_tensor * seq_kv_node = nullptr;
            ggml_tensor * seq_kv_idx = il < (int) input.layer_kv_idx.size() ? input.layer_kv_idx[il] : nullptr;
            auto * sequence_output = llm_build_kqv(ctx, lctx, kv, graph, nullptr, nullptr, queries,
                    input.layer_masks.at(il), input.query_count, input.key_count, kq_scale, cb, il,
                    sinks, n_swa, kv_il, &ordered_k, &ordered_v, 0, seq_kv_idx, &seq_kv_node);
            if (seq_kv_node) {
                last_seq_kv_node = seq_kv_node;
            }
            result = result ? ggml_concat(ctx, result, sequence_output, 1) : sequence_output;
        }
        }
        GGML_ASSERT(result && result->ne[1] == n_tokens);
        ggml_build_forward_expand(graph, result);
        if (out_last_kv_node) {
            *out_last_kv_node = last_seq_kv_node ? last_seq_kv_node : result;
        }
        if (wo) result = llm_build_context::llm_build_lora_mm(lctx, ctx, wo, result);
        if (wo_b) result = ggml_add(ctx, result, wo_b);
        return result;
    }

    struct ggml_tensor * k = k_cache_view ? *k_cache_view : nullptr;
    if (!k) {
        const int64_t cache_head_k = k_cache->ne[0];
        GGML_ASSERT(cache_head_k >= n_embd_head_k);
        k = ggml_view_3d(ctx, k_cache,
                    cache_head_k, n_kv, n_head_kv,
                    ggml_row_size(k_cache->type, cache_head_k)*n_head_kv,
                    ggml_row_size(k_cache->type, cache_head_k),
                    (size_t) kv_view_offset * ggml_row_size(k_cache->type, cache_head_k) * n_head_kv);
        if (k_cache_view) {
            *k_cache_view = k;
        }
        cb(k, "k", il);
    }

#ifdef GGML_USE_VULKAN
    constexpr bool use_f32_precision = true;
#else
    constexpr bool use_f32_precision = false;
#endif

    bool should_use_f32_precision = use_f32_precision
                                  || model.arch == LLM_ARCH_PHI2
                                  || model.arch == LLM_ARCH_PHI3
                                  || model.arch == LLM_ARCH_GPTNEOX
                                  || model.arch == LLM_ARCH_QWEN2
                                  || model.arch == LLM_ARCH_COHERE2
                                  || model.arch == LLM_ARCH_COHERE2_MOE
                                  || model.arch == LLM_ARCH_COMMAND_R
                                  || model.arch == LLM_ARCH_GLM4
                                  || model.arch == LLM_ARCH_GLM4_MOE
                                  || model.arch == LLM_ARCH_LAGUNA
                                  || model.arch == LLM_ARCH_MIMO2
                                  || qwen4exp_explicit_arithmetic(lctx);
                               // || (model.arch == LLM_ARCH_DEEPSEEK2 && q->ne[1] <= 8);

    struct ggml_tensor * cur;

    if (cparams.flash_attn) {
        GGML_UNUSED(model);
        GGML_UNUSED(n_ctx);

        // split cached v into n_head heads (not transposed)
        struct ggml_tensor * v = v_cache_view ? *v_cache_view : nullptr;
        if (!v) {
            const int64_t cache_v_gqa = v_cache->ne[0] / v_cap_rows;
            const int64_t cache_head_v = cache_v_gqa / n_head_kv;
            GGML_ASSERT(cache_v_gqa % n_head_kv == 0 && cache_head_v >= n_embd_head_v);
            v = ggml_view_3d(ctx, v_cache,
                        cache_head_v, n_kv, n_head_kv,
                        ggml_row_size(v_cache->type, cache_v_gqa),
                        ggml_row_size(v_cache->type, cache_head_v),
                        (size_t) kv_view_offset * ggml_row_size(v_cache->type, cache_v_gqa));
            if (v_cache_view) {
                *v_cache_view = v;
            }
            cb(v, "v", il);
        }

        const int64_t logical_head_k = q->ne[0];
        GGML_ASSERT(logical_head_k <= k->ne[0]);
        if (logical_head_k < k->ne[0]) {
            q = ggml_pad(ctx, q, k->ne[0] - logical_head_k, 0, 0, 0);
        }

        cur = ggml_flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        cb(cur, "fa", il);
        if (out_last_kv_node) {
            *out_last_kv_node = cur;
        }
        ggml_flash_attn_ext_add_sinks(cur, sinks);
        if (n_swa > 0 && !kv.cells_disordered && cparams.n_seq_max == 1) {
            ((int32_t *)cur->op_params)[4] = n_swa;
        }
        if (kv_idx) {
            cur->src[5] = kv_idx;
        }

        // Some models produced NaNs/gibberish when FA is computed with f16 precision on CUDA
        // For DeepSeek-2, it is perfectly fine with fp16 for PP, but I get gibberish when uding fp16 for TG.
        // Not sure if it is really a matter of insufficient precision, or I have made a mistake in the fattn-vec-f16 kernel.
        if (should_use_f32_precision) {
            ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        }
        //ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);

        GGML_ASSERT(cur->ne[0] >= n_embd_head_v);
        if (cur->ne[0] > n_embd_head_v) {
            cur = ggml_view_4d(ctx, cur,
                    n_embd_head_v, cur->ne[1], cur->ne[2], cur->ne[3],
                    cur->nb[1], cur->nb[2], cur->nb[3], 0);
            cur = ggml_cont(ctx, cur);
        }

        if (cparams.v_cache_hadamard) {
            if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                cur = ggml_hadamard(ctx, cur, block_size);
                cb(cur, "fa_h", il);
            }
        }
        cur = ggml_reshape_2d(ctx, cur, n_embd_head_v*n_head, n_tokens);
    } else {

            // split cached v into n_head heads
        struct ggml_tensor * v = v_cache_view ? *v_cache_view : nullptr;
        if (!v) {
            if (kv.v_trans) {
                v = ggml_view_3d(ctx, v_cache,
                        n_kv, n_embd_head_v, n_head_kv,
                        ggml_element_size(v_cache)*n_cache_rows,
                        ggml_element_size(v_cache)*n_cache_rows*n_embd_head_v,
                        (size_t) kv_view_offset*ggml_element_size(v_cache));
            } else {
                v = ggml_view_3d(ctx, v_cache,
                        n_embd_head_v, n_kv, n_head_kv,
                        ggml_row_size(v_cache->type, n_embd_v_gqa),
                        ggml_row_size(v_cache->type, n_embd_head_v),
                        (size_t) kv_view_offset * ggml_row_size(v_cache->type, n_embd_v_gqa));
                v = ggml_cont(ctx, ggml_transpose(ctx, v));
            }
            if (v_cache_view) {
                *v_cache_view = v;
            }
            cb(v, "v", il);
        }

        auto kq_size = k->ne[1]*q->ne[1]*q->ne[2]*sizeof(float)/(1024*1024);
        if (cparams.attn_max_batch == 0 || cparams.attn_max_batch >= kq_size || k->ne[2] != q->ne[2] || v->ne[2] != q->ne[2] || sinks) {
            struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
            cb(kq, "kq", il);

            //ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

            if (should_use_f32_precision) {
                // for this arch, we need to perform the KQ multiplication with F32 precision, otherwise we get NaNs
                // ref: https://github.com/ggerganov/llama.cpp/pull/4490#issuecomment-1859055847
                ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
            }

            if (model.arch == LLM_ARCH_GROK) {
                // need to do the following:
                // multiply by attn_output_multiplier
                // and then :
                // kq = 30 * tanh(kq / 30)
                // before the softmax below

                //try from phi2
                //ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

                //kq = ggml_tanh(ctx, ggml_scale(ctx, kq, 0.08838834764831845f/30.0f));
                //kq = ggml_scale(ctx, kq, 30);

                kq = ggml_softcap(ctx, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
            }

            if (hparams.attn_soft_cap) {
                //kq = ggml_softcap(ctx, kq, 1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                kq = ggml_softcap_max(ctx, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                        1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
            } else {
                kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
                ggml_soft_max_add_sinks(kq, sinks);
            }
            cb(kq, "kq_soft_max_ext", il);

            GGML_ASSERT(kv.size == n_ctx);

            struct ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);
            if (qwen4exp_explicit_arithmetic(lctx)) {
                // Keep value aggregation independent of the query batch size.
                ggml_mul_mat_set_prec(kqv, GGML_PREC_F32);
            }
            cb(kqv, "kqv", il);
            if (out_last_kv_node) {
                *out_last_kv_node = kqv;
            }

            struct ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cb(kqv_merged, "kqv_merged", il);

            cur = ggml_cont_2d(ctx, kqv_merged, n_embd_head_v*n_head, n_tokens);
            cb(cur, "kqv_merged_cont", il);
        }
        else {
            // For now we will not support this option if k->ne[2] != q->ne[2] || v->ne[2] != q->ne[2];
            GGML_ASSERT(k->ne[2] == v->ne[2] && k->ne[2] == q->ne[2]);
            int n_step = (kq_size + cparams.attn_max_batch - 1)/cparams.attn_max_batch;
            n_step = std::min(n_step, int(k->ne[2]));
            int n_per_step = (q->ne[2] + n_step - 1)/n_step;
            auto r2k = q->ne[2] / k->ne[2];
            auto r2v = q->ne[2] / v->ne[2];
            n_step = q->ne[2];
            n_per_step = 1;
            ggml_tensor * kqv = nullptr;
            for (int i12 = 0; i12 < q->ne[2]; i12 += n_per_step) {
                int this_ne12 = i12 + n_per_step <= q->ne[2] ? n_per_step : q->ne[2] - i12;
                int i02 = i12/r2k;
                auto k_i = ggml_view_3d(ctx, k, k->ne[0], k->ne[1], this_ne12, k->nb[1], k->nb[2], k->nb[2]*i02);
                auto q_i = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], this_ne12, q->nb[1], q->nb[2], q->nb[2]*i12);
                auto kq_i = ggml_mul_mat(ctx, k_i, q_i);
                if (model.arch == LLM_ARCH_PHI2 || model.arch == LLM_ARCH_PHI3 || model.arch == LLM_ARCH_GPTNEOX || model.arch == LLM_ARCH_QWEN2 ||
                    model.arch == LLM_ARCH_COHERE2 || model.arch == LLM_ARCH_COHERE2_MOE || model.arch == LLM_ARCH_COMMAND_R || model.arch == LLM_ARCH_GLM4 || model.arch == LLM_ARCH_GLM4_MOE) {
                    ggml_mul_mat_set_prec(kq_i, GGML_PREC_F32);
                }
                if (model.arch == LLM_ARCH_GROK) {
                    kq_i = ggml_softcap(ctx, kq_i, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                }
                if (hparams.attn_soft_cap) {
                    kq_i = ggml_softcap_max(ctx, kq_i, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                            1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                } else {
                    kq_i = ggml_soft_max_ext(ctx, kq_i, kq_mask, kq_scale, hparams.f_max_alibi_bias);
                }
                i02 = i12 / r2v;
                auto v_i = ggml_view_3d(ctx, v, v->ne[0], v->ne[1], this_ne12, v->nb[1], v->nb[2], v->nb[2]*i02);
                auto kqv_i = ggml_mul_mat(ctx, v_i, kq_i);
                if (i12 == 0) {
                    kqv = kqv_i;
                } else {
                    kqv = ggml_concat(ctx, kqv, kqv_i, 2);
                }
            }
            ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            if (out_last_kv_node) {
                *out_last_kv_node = kqv;
            }
            cb(kqv_merged, "kqv_merged", il);
            cur = ggml_cont_2d(ctx, kqv_merged, n_embd_head_v*n_head, n_tokens);
            cb(cur, "kqv_merged_cont", il);
        }
    }

    ggml_build_forward_expand(graph, cur);

    if (wo) {
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, wo, cur);
        if (lctx.model.arch == LLM_ARCH_GLM4 || lctx.model.arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (wo_b) {
        cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_build_context::llm_build_kv(
        ggml_context * ctx,
       llama_context & lctx,
       const llama_kv_cache & kv,
         ggml_cgraph * graph,
         ggml_tensor * wo,
         ggml_tensor * wo_b,
         ggml_tensor * k_cur,
         ggml_tensor * v_cur,
         ggml_tensor * q_cur,
         ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   kv_head,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb, int il, ggml_tensor * sinks, int n_swa, int kv_il,
         ggml_tensor ** k_cache_view, ggml_tensor ** v_cache_view,
                    int32_t   swa_head, ggml_tensor * kv_idx) {
    const llama_hparams & hparams = lctx.model.hparams;
    const llama_cparams & cparams = lctx.cparams;

    if (cparams.k_cache_hadamard) {
        if (int block_size = lctx.model.hadamard_size_k(il); block_size > 0) {
            q_cur = ggml_hadamard(ctx, q_cur, block_size);
            if (k_cur) {
                k_cur = ggml_hadamard(ctx, k_cur, block_size);
                cb(k_cur, "Kcur_hadamard", il);
            }
            cb(q_cur, "Qcur_hadamard", il);
        }
    }
    if (cparams.v_cache_hadamard && v_cur) {
        if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
            v_cur = ggml_hadamard(ctx, v_cur, block_size);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(graph, q_cur);
    if (k_cur) {
        ggml_build_forward_expand(graph, k_cur);
    }
    if (v_cur) {
        ggml_build_forward_expand(graph, v_cur);
    }

    const bool compacted = kv.is_compacted(kv_il >= 0 ? kv_il : il);
    const bool use_swa_window = compacted && lctx.swa_window_view.active;
    const int32_t store_head = compacted ? swa_head : kv_head;
    const int32_t n_kv_view = use_swa_window ? (int32_t) lctx.swa_window_view.w_view : n_kv;
    const int32_t kv_view_offset = use_swa_window ? (int32_t) lctx.swa_window_view.win_off : 0;

    const bool using_external_views =
            (k_cache_view != nullptr && *k_cache_view != nullptr) ||
            (v_cache_view != nullptr && *v_cache_view != nullptr);
    const int resolved_kv_l = kv_il >= 0 ? kv_il
            : hparams.has_kv(il) ? il
            : (hparams.swa_layers[il] ? (int) hparams.n_layer_kv_from_start - 2
                                      : (int) hparams.n_layer_kv_from_start - 1);

    if (2*il+1 < (int) lctx.cache_copies.size()) {
        lctx.cache_copies[2*il+0].cpy = nullptr;
        lctx.cache_copies[2*il+1].cpy = nullptr;
    }

    // Phase 5B / Phase 6: Check if opt-in sparse Top-K page streaming activates for this decode layer
    // (works for both pinned-RAM Phase 6/5B layers and NVMe-streamed Phase 5B layers).
    const bool sparse_indexed = kv.is_streamed(resolved_kv_l) && !using_external_views && !compacted &&
            kv.stream.sparse != nullptr && kv.stream.sparse->has_layer(resolved_kv_l);
    bool use_sparse_decode = false;
    ggml_tensor * sparse_q_node = nullptr;
    int32_t eff_store_head = store_head;
    int32_t eff_n_kv_view  = n_kv_view;
    ggml_tensor * eff_kq_mask = kq_mask;
    uint32_t sparse_total_pages  = 0;
    uint32_t sparse_top_k_pages  = 0;
    uint32_t sparse_sink_pages   = 0;
    uint32_t sparse_recent_pages = 0;

    const bool layer_has_gpu_sparse = kv.has_gpu_sparse(resolved_kv_l);
    const int32_t sparse_max_tokens = layer_has_gpu_sparse
        ? ((cparams.n_seq_max > 1u && lctx.model.arch != LLM_ARCH_QWEN4EXP) ? GGML_GPU_EXPERT_MAX_BATCH : 8)
        : 1;
    if (sparse_indexed && n_tokens >= 1 && n_tokens <= sparse_max_tokens && n_swa == 0 && hparams.f_max_alibi_bias == 0.0f &&
        (lctx.model.arch != LLM_ARCH_QWEN4EXP || lctx.qwen4exp_attention_inputs.empty()) &&
        k_cur != nullptr && v_cur != nullptr && store_head >= 0 &&
        store_head + n_tokens <= (int32_t) kv.cells.size()) {
        const uint32_t ptoks = kv.stream.sparse->page_tokens();
        const uint32_t topk  = kv.stream.sparse->default_top_k_pages();
        const uint32_t poolk = layer_has_gpu_sparse && kv.stream.sparse_pool_pages >= topk
            ? kv.stream.sparse_pool_pages : topk;
        const bool multi_seq_resident_cand = (cparams.n_seq_max > 1u && layer_has_gpu_sparse);
        if (multi_seq_resident_cand || n_tokens == 1 || ((store_head % (int32_t) ptoks) + n_tokens <= (int32_t) ptoks)) {
        ggml_tensor * qn = q_cur;
        while (qn != nullptr &&
               (qn->op == GGML_OP_RESHAPE || qn->op == GGML_OP_PERMUTE || qn->op == GGML_OP_TRANSPOSE) &&
               qn->src[0] != nullptr) {
            qn = qn->src[0];
        }
        const int64_t expected_d = (int64_t) hparams.n_embd_head_k(resolved_kv_l);
        const int64_t expected_h = (int64_t) hparams.n_head(resolved_kv_l);
        const bool q_ok = qn != nullptr && qn->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(qn) && qn->ne[0] == expected_d &&
                (qn->ne[1] * qn->ne[2] == expected_h * n_tokens) && qn->ne[3] == 1;

        const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
        const int32_t compact_n_kv = std::min<int32_t>(
                (int32_t) kv.rows(resolved_kv_l),
                (int32_t) GGML_PAD((int64_t) poolk * ptoks, pad));
        if (multi_seq_resident_cand) {
            const uint32_t max_occ_rows = std::max<uint32_t>((uint32_t) n_kv_view, (uint32_t) (store_head + n_tokens));
            const uint32_t max_tpages   = (max_occ_rows + ptoks - 1u) / ptoks;
            if (q_ok && topk >= 3u && max_tpages >= 1u && max_tpages <= poolk &&
                n_kv_view > 0 && n_kv_view <= compact_n_kv &&
                store_head + n_tokens <= compact_n_kv && kq_mask != nullptr) {
                use_sparse_decode   = true;
                sparse_q_node       = qn;
                eff_store_head      = store_head;
                eff_n_kv_view       = n_kv_view;
                eff_kq_mask         = kq_mask;
                sparse_total_pages  = max_tpages;
                sparse_top_k_pages  = poolk;
                llama_flash_kv::sparse_page_index::compute_page_partition(
                        topk, sparse_sink_pages, sparse_recent_pages);
            }
        } else {
        const uint32_t tpages = (uint32_t) (store_head / (int32_t) ptoks) + 1u;
        const bool resident_pool_mode = (layer_has_gpu_sparse && tpages >= 1u && tpages <= poolk);

        if (q_ok && topk >= 3u && (tpages > poolk || resident_pool_mode)) {
            if (lctx.flash_kv_sparse_prefix_checked < 0) {
                bool prefix_ok = false;
                if (kv.qwen4exp_identity_len > 0 && kv.qwen4exp_identity_len == kv.used &&
                    (uint32_t) store_head < kv.qwen4exp_identity_len) {
                    prefix_ok = true;
                } else {
                    prefix_ok = !kv.cells[store_head].is_empty() && kv.cells[store_head].seq_id.size() == 1;
                    if (prefix_ok) {
                        const llama_seq_id seq0 = *kv.cells[store_head].seq_id.begin();
                        const llama_pos q_pos = kv.cells[store_head].pos;
                        for (int32_t r = 0; r < store_head; ++r) {
                            const auto & c = kv.cells[r];
                            if (c.is_empty() || c.pos < 0 || c.pos > q_pos || !c.has_seq_id(seq0)) {
                                prefix_ok = false;
                                break;
                            }
                        }
                    }
                }
                lctx.flash_kv_sparse_prefix_checked = prefix_ok ? 1 : 0;
            }
            if (lctx.flash_kv_sparse_prefix_checked == 1) {
                const int32_t compact_store = resident_pool_mode
                    ? store_head
                    : ((int32_t) ((poolk - 1u) * ptoks) + (store_head % (int32_t) ptoks));
                if (compact_store + n_tokens - 1 < compact_n_kv && (resident_pool_mode || compact_n_kv < n_kv_view)) {
                    ggml_tensor * chosen_mask = nullptr;
                    if (lctx.inp_KQ_mask_flash_kv_sparse == nullptr) {
                        lctx.inp_KQ_mask_flash_kv_sparse = ggml_new_tensor_2d(
                                ctx,
                                cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                compact_n_kv,
                                GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
                        cb(lctx.inp_KQ_mask_flash_kv_sparse, "KQ_mask_flash_kv_sparse", -1);
                        ggml_set_input(lctx.inp_KQ_mask_flash_kv_sparse);
                        lctx.flash_kv_sparse_valid_end = compact_store + n_tokens;
                        lctx.flash_kv_sparse_mask_initialized = false;
                        lctx.flash_kv_sparse_mask_last_valid_end = -1;
                        chosen_mask = lctx.inp_KQ_mask_flash_kv_sparse;
                    } else if (lctx.inp_KQ_mask_flash_kv_sparse->ne[0] == compact_n_kv) {
                        chosen_mask = lctx.inp_KQ_mask_flash_kv_sparse;
                    } else {
                        if (lctx.inp_KQ_mask_flash_kv_sparse_host == nullptr) {
                            lctx.inp_KQ_mask_flash_kv_sparse_host = ggml_new_tensor_2d(
                                    ctx,
                                    cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                    compact_n_kv,
                                    GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
                            cb(lctx.inp_KQ_mask_flash_kv_sparse_host, "KQ_mask_flash_kv_sparse_host", -1);
                            ggml_set_input(lctx.inp_KQ_mask_flash_kv_sparse_host);
                            lctx.flash_kv_sparse_host_valid_end = compact_store + n_tokens;
                        }
                        if (lctx.inp_KQ_mask_flash_kv_sparse_host->ne[0] == compact_n_kv) {
                            chosen_mask = lctx.inp_KQ_mask_flash_kv_sparse_host;
                        }
                    }
                    if (chosen_mask != nullptr) {
                        use_sparse_decode   = true;
                        sparse_q_node       = qn;
                        eff_store_head      = compact_store;
                        eff_n_kv_view       = compact_n_kv;
                        eff_kq_mask         = chosen_mask;
                        sparse_total_pages  = tpages;
                        sparse_top_k_pages  = poolk;
                        llama_flash_kv::sparse_page_index::compute_page_partition(
                                topk, sparse_sink_pages, sparse_recent_pages);
                    }
                }
            }
        }
        }
        }
    }

    const bool use_gpu_sparse_decode = use_sparse_decode && kv.has_gpu_sparse(resolved_kv_l);
    ggml_tensor * k_dst_ov   = use_gpu_sparse_decode ? kv.sparse_k(resolved_kv_l) : nullptr;
    ggml_tensor * v_dst_ov   = use_gpu_sparse_decode ? kv.sparse_v(resolved_kv_l) : nullptr;
    const int64_t v_rows_ov  = use_gpu_sparse_decode ? (int64_t) kv.stream.sparse_rows : 0;

    if (k_cur || v_cur) {
        llm_build_kv_store(lctx, ctx, hparams, cparams, kv, graph, k_cur, v_cur, n_tokens, eff_store_head, cb, il,
                k_dst_ov, v_dst_ov, v_rows_ov);
    }

    ggml_tensor * last_kv_node = nullptr;
    auto cur = llm_build_kqv(ctx, lctx, kv, graph, wo, wo_b, q_cur, eff_kq_mask, n_tokens, eff_n_kv_view, kq_scale, cb, il, sinks, n_swa, kv_il,
            k_cache_view, v_cache_view, kv_view_offset, kv_idx, &last_kv_node,
            k_dst_ov, v_dst_ov, v_rows_ov);
    cb(cur, "kqv_out", il);

    if (kv.is_streamed(resolved_kv_l) && !using_external_views && last_kv_node != nullptr && !compacted) {
        ggml_tensor * hk = kv.k_l[resolved_kv_l];
        ggml_tensor * sk = use_gpu_sparse_decode ? kv.sparse_k(resolved_kv_l) : kv.stream.k_l[resolved_kv_l];
        ggml_tensor * hv = (size_t) resolved_kv_l < kv.v_l.size() ? kv.v_l[resolved_kv_l] : nullptr;
        ggml_tensor * sv = use_gpu_sparse_decode
            ? kv.sparse_v(resolved_kv_l)
            : ((size_t) resolved_kv_l < kv.stream.v_l.size() ? kv.stream.v_l[resolved_kv_l] : nullptr);

        const int64_t n_head_kv = hparams.n_head_kv(resolved_kv_l);
        const size_t k_tok_bytes = hk ? ggml_row_size(hk->type, hk->ne[0]) * (size_t) n_head_kv : 0;
        const int64_t host_v_rows = kv.rows(resolved_kv_l);
        const int64_t cache_v_gqa = (hv && host_v_rows > 0) ? (hv->ne[0] / host_v_rows) : 0;
        const size_t v_tok_bytes = hv ? ggml_row_size(hv->type, cache_v_gqa) : 0;

        const int32_t layer_rows = (int32_t) kv.rows(resolved_kv_l);
        const int32_t max_rows   = std::min<int32_t>(std::max<int32_t>(0, eff_n_kv_view), layer_rows);
        int32_t prior_start = 0;
        int32_t prior_end   = 0;
        if (!use_sparse_decode && !kv.cells.empty()) {
            const int32_t scan_limit = std::min<int32_t>(max_rows, (int32_t) kv.cells.size());
            for (int32_t r = scan_limit - 1; r >= 0; --r) {
                if ((k_cur || v_cur) && r >= store_head && r < store_head + n_tokens) {
                    continue;
                }
                if (!kv.cells[r].is_empty()) {
                    prior_end = r + 1;
                    break;
                }
            }
            // SWA-windowed H2D optimization: for sliding-window layers, skip uploading
            // leading rows guaranteed strictly older than the SWA window (KQ_mask == -inf);
            // copy_stream zeros [0 .. h2d_off) in VRAM so FlashAttention remains bit-exact
            // while cutting PCIe H2D traffic by 5x-10x+ at long contexts.
            if (n_swa > 0 && !hparams.n_attn_chunk && prior_end > 0 &&
                (k_cur || v_cur) && store_head >= 0 && store_head + n_tokens <= (int32_t) kv.cells.size()) {
                llama_pos min_q_pos = INT32_MAX;
                bool valid_q_pos = false;
                for (int32_t r = store_head; r < store_head + n_tokens; ++r) {
                    if (!kv.cells[r].is_empty() && kv.cells[r].pos >= 0) {
                        min_q_pos = std::min(min_q_pos, kv.cells[r].pos);
                        valid_q_pos = true;
                    }
                }
                if (valid_q_pos && min_q_pos > (llama_pos) n_swa + 2) {
                    const llama_pos keep_floor = min_q_pos - (llama_pos) n_swa - 2;
                    while (prior_start < prior_end) {
                        const auto & cell = kv.cells[prior_start];
                        if (!cell.is_empty() && cell.pos >= keep_floor) {
                            break;
                        }
                        ++prior_start;
                    }
                }
            }
        }

        const size_t hk_nbytes = hk ? ggml_nbytes(hk) : 0;
        const size_t hv_nbytes = hv ? ggml_nbytes(hv) : 0;
        const size_t wr_k_off   = (k_cur && store_head >= 0) ? (size_t) store_head * k_tok_bytes : 0;
        const size_t wr_k_bytes = (k_cur && store_head >= 0 && n_tokens > 0) ? (size_t) n_tokens * k_tok_bytes : 0;
        const size_t wr_v_off   = (v_cur && store_head >= 0) ? (size_t) store_head * v_tok_bytes : 0;
        const size_t wr_v_bytes = (v_cur && store_head >= 0 && n_tokens > 0) ? (size_t) n_tokens * v_tok_bytes : 0;
        const size_t h2d_k_off_b = std::min(hk_nbytes, (size_t) prior_start * k_tok_bytes);
        const size_t h2d_v_off_b = std::min(hv_nbytes, (size_t) prior_start * v_tok_bytes);
        const size_t h2d_k_end_b = std::min(hk_nbytes, (size_t) prior_end   * k_tok_bytes);
        const size_t h2d_v_end_b = std::min(hv_nbytes, (size_t) prior_end   * v_tok_bytes);

        ggml_flash_kv_layer_step step = {};
        step.layer_idx     = resolved_kv_l;
        step.device        = kv.stream.layer_device[resolved_kv_l];
        step.slot          = kv.stream.layer_slot[resolved_kv_l];
        step.k_cpy_node    = (k_cur && 2*il+0 < (int) lctx.cache_copies.size()) ? lctx.cache_copies[2*il+0].cpy : nullptr;
        step.v_cpy_node    = (v_cur && 2*il+1 < (int) lctx.cache_copies.size()) ? lctx.cache_copies[2*il+1].cpy : nullptr;
        step.last_node     = last_kv_node;
        step.host_k        = hk ? hk->data : nullptr;
        step.stage_k       = sk ? sk->data : nullptr;
        step.host_v        = hv ? hv->data : nullptr;
        step.stage_v       = sv ? sv->data : nullptr;
        step.h2d_k_off     = h2d_k_off_b;
        step.h2d_k_bytes   = (h2d_k_end_b > h2d_k_off_b) ? (h2d_k_end_b - h2d_k_off_b) : 0;
        step.h2d_v_off     = h2d_v_off_b;
        step.h2d_v_bytes   = (h2d_v_end_b > h2d_v_off_b) ? (h2d_v_end_b - h2d_v_off_b) : 0;
        step.clear_k_end   = use_sparse_decode
            ? std::min(hk_nbytes, (size_t) max_rows * k_tok_bytes)
            : std::min(hk_nbytes, std::max((size_t) max_rows * k_tok_bytes, wr_k_off + wr_k_bytes));
        step.clear_v_end   = use_sparse_decode
            ? std::min(hv_nbytes, (size_t) max_rows * v_tok_bytes)
            : std::min(hv_nbytes, std::max((size_t) max_rows * v_tok_bytes, wr_v_off + wr_v_bytes));
        step.write_k_off   = wr_k_off;
        step.write_k_bytes = (wr_k_off + wr_k_bytes <= hk_nbytes) ? wr_k_bytes : 0;
        step.write_v_off   = wr_v_off;
        step.write_v_bytes = (wr_v_off + wr_v_bytes <= hv_nbytes) ? wr_v_bytes : 0;

        if (sparse_indexed) {
            if (kv.has_gpu_sparse(resolved_kv_l)) {
                // Phase 6 GPU-resident sparse page cache: descriptors and miss-gather execute
                // natively on GPU with zero CPU synchronization or host callbacks.
                step.gpu_sparse_cache     = kv.stream.gpu_sparse;
                step.gpu_sparse_layer_idx = resolved_kv_l;
                step.gpu_sparse_write_row = (k_cur && store_head >= 0) ? (uint32_t) store_head : 0u;
                step.gpu_sparse_n_tokens  = (k_cur && store_head >= 0 && n_tokens > 0) ? (uint32_t) n_tokens : 0u;
                if (use_gpu_sparse_decode) {
                    step.sparse_q_node             = sparse_q_node;
                    step.gpu_sparse_total_pages    = sparse_total_pages;
                    step.gpu_sparse_top_k_pages    = sparse_top_k_pages;
                    step.gpu_sparse_select_k_pages = kv.stream.sparse->default_top_k_pages();
                    step.gpu_sparse_sink_pages     = sparse_sink_pages;
                    step.gpu_sparse_recent_pages   = sparse_recent_pages;
                    step.gpu_sparse_n_tokens       = (uint32_t) n_tokens;
                    step.gpu_sparse_compact_store  = (uint32_t) eff_store_head;
                    step.gpu_sparse_decode_active  = 1u;
                } else if (cparams.n_seq_max == 1u && lctx.n_outputs > 0 && n_swa == 0 && hparams.f_max_alibi_bias == 0.0f &&
                           k_cur != nullptr && v_cur != nullptr && store_head >= 0 && n_tokens > 0 &&
                           store_head + n_tokens <= (int32_t) kv.cells.size()) {
                    // Final prefill ubatch: warm-seed the per-layer VRAM sparse page cache directly
                    // from stage_k/stage_v via VRAM->VRAM D2D copy at HBM bandwidth (~35 us/layer)
                    // so decode token 0 starts 100% warm with zero cold PCIe stall!
                    ggml_tensor * qn = q_cur;
                    while (qn != nullptr &&
                           (qn->op == GGML_OP_RESHAPE || qn->op == GGML_OP_PERMUTE || qn->op == GGML_OP_TRANSPOSE) &&
                           qn->src[0] != nullptr) {
                        qn = qn->src[0];
                    }
                    const int64_t expected_d = (int64_t) hparams.n_embd_head_k(resolved_kv_l);
                    const int64_t expected_h = (int64_t) hparams.n_head(resolved_kv_l);
                    const bool q_seed_ok = qn != nullptr && qn->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(qn) && qn->ne[0] == expected_d &&
                            qn->ne[1] == expected_h && qn->ne[2] == n_tokens && qn->ne[3] == 1;
                    const uint32_t ptoks   = kv.stream.sparse->page_tokens();
                    const uint32_t topk    = kv.stream.sparse->default_top_k_pages();
                    const uint32_t poolk   = kv.stream.sparse_pool_pages >= topk ? kv.stream.sparse_pool_pages : topk;
                    const uint32_t end_row = (uint32_t) (store_head + n_tokens);
                    const uint32_t tpages  = (end_row / ptoks) + 1u;
                    if (q_seed_ok && topk >= 3u && tpages >= 1u) {
                        if (lctx.flash_kv_sparse_prefix_checked < 0) {
                            bool prefix_ok = end_row > 0u && !kv.cells[end_row - 1u].is_empty() &&
                                             kv.cells[end_row - 1u].seq_id.size() == 1;
                            if (prefix_ok) {
                                const llama_seq_id seq0 = *kv.cells[end_row - 1u].seq_id.begin();
                                const llama_pos q_pos = kv.cells[end_row - 1u].pos;
                                for (uint32_t r = 0; r + 1u < end_row; ++r) {
                                    const auto & c = kv.cells[r];
                                    if (c.is_empty() || c.pos < 0 || c.pos > q_pos || !c.has_seq_id(seq0)) {
                                        prefix_ok = false;
                                        break;
                                    }
                                }
                            }
                            lctx.flash_kv_sparse_prefix_checked = prefix_ok ? 1 : 0;
                        }
                        if (lctx.flash_kv_sparse_prefix_checked == 1) {
                            uint32_t seed_sink = 0, seed_recent = 0;
                            llama_flash_kv::sparse_page_index::compute_page_partition(topk, seed_sink, seed_recent);
                            step.sparse_q_node             = qn;
                            step.gpu_sparse_total_pages    = tpages;
                            step.gpu_sparse_top_k_pages    = poolk;
                            step.gpu_sparse_select_k_pages = topk;
                            step.gpu_sparse_sink_pages     = seed_sink;
                            step.gpu_sparse_recent_pages   = seed_recent;
                            step.gpu_sparse_decode_active  = 2u;
                        }
                    }
                }
            } else if (kv.is_nvme_streamed(resolved_kv_l)) {
                // Phase 5B NVMe Sparse Top-K: nvme_live_streamer owns both select_sparse and on_d2h_done.
                // Carry row & page metadata on step (gpu_sparse_cache stays NULL so ggml-cuda uses Phase 5B).
                step.gpu_sparse_write_row = (k_cur && store_head >= 0) ? (uint32_t) store_head : 0u;
                step.gpu_sparse_n_tokens  = (k_cur && store_head >= 0 && n_tokens > 0) ? (uint32_t) n_tokens : 0u;
                if (use_sparse_decode) {
                    step.sparse_q_node           = sparse_q_node;
                    step.sparse_stage_k_off      = (size_t) eff_store_head * k_tok_bytes;
                    step.sparse_stage_v_off      = (size_t) eff_store_head * v_tok_bytes;
                    step.sparse_compact_k_end    = (size_t) (eff_store_head + 1) * k_tok_bytes;
                    step.sparse_compact_v_end    = (size_t) (eff_store_head + 1) * v_tok_bytes;
                    step.gpu_sparse_total_pages  = sparse_total_pages;
                    step.gpu_sparse_top_k_pages  = sparse_top_k_pages;
                    step.gpu_sparse_sink_pages   = sparse_sink_pages;
                    step.gpu_sparse_recent_pages = sparse_recent_pages;
                }
            } else {
                const int32_t sidx = (int32_t) lctx.flash_kv_sparse_steps.size();
                llama_flash_kv::sparse_step_plan sp;
                sp.layer_idx    = resolved_kv_l;
                sp.host_k       = step.host_k;
                sp.host_v       = step.host_v;
                sp.write_row    = (k_cur && store_head >= 0) ? (uint32_t) store_head : 0u;
                sp.write_n_rows = (k_cur && store_head >= 0 && n_tokens > 0) ? (uint32_t) n_tokens : 0u;
                sp.use_sparse   = use_sparse_decode;
                sp.total_pages  = sparse_total_pages;
                sp.top_k_pages  = sparse_top_k_pages;
                sp.sink_pages   = sparse_sink_pages;
                sp.recent_pages = sparse_recent_pages;
                lctx.flash_kv_sparse_steps.push_back(sp);

                step.io_user_data = kv.stream.sparse.get();
                step.io_step_idx  = sidx;
                if (sp.write_n_rows > 0 && step.host_k != nullptr) {
                    step.on_d2h_done = llama_flash_kv::sparse_page_index::c_on_d2h_done;
                }
                if (use_sparse_decode) {
                    step.sparse_q_node        = sparse_q_node;
                    step.sparse_stage_k_off   = (size_t) eff_store_head * k_tok_bytes;
                    step.sparse_stage_v_off   = (size_t) eff_store_head * v_tok_bytes;
                    step.sparse_compact_k_end = (size_t) (eff_store_head + 1) * k_tok_bytes;
                    step.sparse_compact_v_end = (size_t) (eff_store_head + 1) * v_tok_bytes;
                    step.select_sparse        = llama_flash_kv::sparse_page_index::c_select_sparse;
                }
            }
        }

        lctx.flash_kv_stream_steps.push_back(step);
    }

    return cur;
}

ggml_tensor * llm_build_context::llm_build_inp_embd_enc() {
    const int64_t n_embd = hparams.n_embd;
    lctx.inp_embd_enc = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_outputs_enc);
    ggml_set_input(lctx.inp_embd_enc);
    cb(lctx.inp_embd_enc, "embd_enc", -1);
    return lctx.inp_embd_enc;
}

ggml_tensor * llm_build_context::llm_build_inp_KQ_mask_cross() {
    lctx.inp_KQ_mask_cross = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_outputs_enc, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    ggml_set_input(lctx.inp_KQ_mask_cross);
    cb(lctx.inp_KQ_mask_cross, "KQ_mask_cross", -1);
    return lctx.inp_KQ_mask_cross;
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            float attention_scale, int il, bool add_graph_split, ggml_tensor * v_cur) const {
    auto Qcur = llm_build_lora_mm(lctx, ctx0, wq, cur);
    cb(Qcur, "Qcur", il);
    if (add_graph_split) {
        Qcur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
    }
    auto Kcur = llm_build_lora_mm(lctx, ctx0, wk, cur);
    cb(Kcur, "Kcur", il);
    auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, v_cur ? v_cur : cur);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    if (attention_scale != 0) {
        Qcur = ggml_scale(ctx0, Qcur, attention_scale);
        cb(Qcur, "Qcur", il);
    }
    if (bq) {
        Qcur = ggml_add(ctx0, Qcur, bq);
        cb(Qcur, "Qcur", il);
        ggml_build_forward_expand(gf, Qcur);
    }
    if (bk) {
        Kcur = ggml_add(ctx0, Kcur, bk);
        cb(Kcur, "Kcur", il);
        ggml_build_forward_expand(gf, Kcur);
    }
    if (bv) {
        Vcur = ggml_add(ctx0, Vcur, bv);
        cb(Vcur, "Vcur", il);
        ggml_build_forward_expand(gf, Vcur);
    }
    return {Qcur, Kcur, Vcur};
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv_gated(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * q_norm, ggml_tensor * k_norm, int il) const {
    const auto precision = qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
    auto Qaux = llm_build_lora_mm(lctx, ctx0, wq, cur, precision);
    cb(Qaux, "Qaux", il);
    auto Kcur = llm_build_lora_mm(lctx, ctx0, wk, cur, precision);
    cb(Kcur, "Kcur", il);
    auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, cur, precision);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Qaux);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);
    auto row_size = ggml_row_size(Qaux->type, n_embd_head_k);
    // TODO: check why CUDA performance suffers so much if we don't make these two tensors contiguous
    auto Qcur = ggml_cont(ctx0, ggml_view_3d(ctx0, Qaux, n_embd_head_k, Qaux->ne[0]/(2*n_embd_head_k), n_tokens, 2*row_size, Qaux->nb[1], 0));
    cb(Qcur, "Qcur_cont", il);
    auto gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Qaux, n_embd_head_k, Qaux->ne[0]/(2*n_embd_head_k), n_tokens, 2*row_size, Qaux->nb[1], row_size), Qaux->ne[0]/2, n_tokens);
    cb(gate, "gate_cont", il);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, Kcur->ne[0]/n_embd_head_k, n_tokens);
    if (q_norm) {
        Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(Qcur, "Qcur_normed", il);
        ggml_build_forward_expand(gf, Qcur);
    }
    if (k_norm) {
        Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(Kcur, "Kcur_normed", il);
        ggml_build_forward_expand(gf, Kcur);
    }
    //gate = ggml_sigmoid(ctx0, gate);
    //gate = ggml_reshape_2d(ctx0, gate, gate->ne[0]*gate->ne[1], gate->ne[2]);
    //cb(gate, "gate", il);
    return {Qcur, Kcur, Vcur, gate};
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wqkv, ggml_tensor * bqkv,
            ggml_tensor * wqk, ggml_tensor * bqk,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            ggml_tensor * q_norm, ggml_tensor * k_norm, float attention_scale, int il, bool add_graph_split,
            ggml_tensor * v_cur) const {
    int n_head    = hparams.n_head(il);
    int n_head_kv = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
    if (wqkv) {
        auto qkv = llm_build_lora_mm(lctx, ctx0, wqkv, cur);
        if (add_graph_split) {
            qkv->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        cb(qkv, "qkv", il);
        if (bqkv) {
            qkv = ggml_add(ctx0, qkv, bqkv);
            cb(qkv, "qkv_b", il);
        }
        auto Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head,    n_tokens, n_embd_head_k*sizeof(float), qkv->nb[1], 0*sizeof(float)*(n_embd));
        auto Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_kv, n_tokens, n_embd_head_k*sizeof(float), qkv->nb[1], 1*sizeof(float)*Qcur->ne[0]*Qcur->ne[1]);
        auto Vcur = ggml_view_2d(ctx0, qkv, n_embd_gqa, n_tokens, qkv->nb[1], 1*sizeof(float)*(Qcur->ne[0]*Qcur->ne[1] + Kcur->ne[0]*Kcur->ne[1]));
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        if (q_norm) {
            Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);
            ggml_build_forward_expand(gf, Qcur);
        }
        if (k_norm) {
            Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);
            ggml_build_forward_expand(gf, Kcur);
        }

        return {Qcur, Kcur, Vcur};

        //ggml_build_forward_expand(gf, Qcur);
        //ggml_build_forward_expand(gf, Kcur);
        //ggml_build_forward_expand(gf, Vcur);
    }

    if (wqk) {
        auto qk = llm_build_lora_mm(lctx, ctx0, wqk, cur);
        if (add_graph_split) {
            qk->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        cb(qk, "qkv", il);
        if (bqk) {
            qk = ggml_add(ctx0, qk, bqk);
            cb(qk, "qkv_b", il);
        }
        auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, cur);
        cb(Vcur, "Vcur", il);
        if (bv) {
            Vcur = ggml_add(ctx0, Vcur, bv);
            cb(Vcur, "Vcur", il);
        }
        ggml_build_forward_expand(gf, qk);
        ggml_build_forward_expand(gf, Vcur);
        auto Qcur = ggml_view_3d(ctx0, qk, n_embd_head_k, n_head,    n_tokens, n_embd_head_k*sizeof(float), qk->nb[1], 0*sizeof(float)*(n_embd));
        auto Kcur = ggml_view_3d(ctx0, qk, n_embd_head_k, n_head_kv, n_tokens, n_embd_head_k*sizeof(float), qk->nb[1], 1*sizeof(float)*Qcur->ne[0]*Qcur->ne[1]);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        if (q_norm) {
            Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);
            ggml_build_forward_expand(gf, Qcur);
        }
        if (k_norm) {
            Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);
            ggml_build_forward_expand(gf, Kcur);
        }

        return {Qcur, Kcur, Vcur};

    }

    auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur, wq, bq, wk, bk, wv, bv, attention_scale, il, add_graph_split, v_cur);
    auto Qcur = ggml_reshape_3d(ctx0, Q, n_embd_head_k, Q->ne[0]/n_embd_head_k, n_tokens);
    // Command-R/R+ uses LayerNorm (not RMSNorm) for per-head Q/K normalization
    const auto qk_norm_type = (model.arch == LLM_ARCH_COMMAND_R) ? LLM_NORM : LLM_NORM_RMS;
    if (q_norm) {
        Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, qk_norm_type, cb, il);
        cb(Qcur, "Qcur_normed", il);
    }

    auto Kcur = ggml_reshape_3d(ctx0, K, n_embd_head_k, K->ne[0]/n_embd_head_k, n_tokens);
    if (k_norm) {
        Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, qk_norm_type, cb, il);
        cb(Kcur, "Kcur_normed", il);
    }
    auto Vcur = V;
    return {Qcur, Kcur, Vcur};
}

ggml_tensor * llm_build_context::build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur,
        ggml_tensor * output, const llm_build_cb & cb) {
    // lm_head
    if (qwen4exp_explicit_arithmetic(lctx)) {
        GGML_ASSERT(!output->extra && output->type == GGML_TYPE_Q6_K && lctx.lora_adapters.empty());
        return llm_build_context::llm_build_lora_mm(lctx, ctx, output, cur, GGML_PREC_F32);
    }
    if (output->extra) {
        auto split_output = (ggml_split_tensor_t *)output->extra;
        std::vector<ggml_tensor *> o;
        o.reserve(split_output->n_device);
        for (int id = 0; id < split_output->n_device; ++id) {
            auto split = split_output->splits[id];
            if (!split) continue;
            o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur));
            cb(o.back(), "output", id);
        }
        GGML_ASSERT(!o.empty());
        if (o.size() == 1) {
            cur = o.front();
        } else {
            cur = ggml_concat(ctx, o[0], o[1], 0);
            for (int id = 2; id < int(o.size()); ++id) {
                cur = ggml_concat(ctx, cur, o[id], 0);
            }
        }
    } else {
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, output, cur);
    }
    return cur;
}

ggml_tensor * llm_build_context::build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur,
        ggml_tensor * output, ggml_tensor * output_norm, const llm_build_cb & cb, bool add_normed_name) {
    // lm_head
    const bool explicit_head = qwen4exp_explicit_arithmetic(lctx);
    if (explicit_head) GGML_ASSERT(!output->extra &&
            (output->type == GGML_TYPE_Q6_K || output->type == GGML_TYPE_IQ4_XS) &&
            lctx.lora_adapters.empty());
    if (output->extra) {
        auto split_output = (ggml_split_tensor_t *)output->extra;
        auto split_output_norm = output_norm && output_norm->extra ? (ggml_split_tensor_t *)output_norm->extra : nullptr;
        std::vector<ggml_tensor *> o;
        o.reserve(split_output->n_device);
        ggml_tensor * last_norm = nullptr;
        for (int id = 0; id < split_output->n_device; ++id) {
            auto split = split_output->splits[id];
            if (!split) continue;
            if (output_norm) {
                auto the_norm = split_output_norm ? split_output_norm->splits[id] : output_norm;
                auto cur_normed = llm_build_context::llm_build_norm(ctx, cur, lctx.model.hparams, the_norm, NULL, LLM_NORM_RMS, cb, -1);
                last_norm = cur_normed;
                cb(cur_normed, "result_norm", 1000*(id+1));
                o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur_normed));
            } else {
                o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur));
            }
            cb(o.back(), "output", id);
            if (add_normed_name && last_norm) {
                cb(last_norm, "result_norm", -1);
            }
        }
        GGML_ASSERT(!o.empty());
        if (o.size() == 1) {
            cur = o.front();
        }
        else {
            cur = ggml_concat(ctx, o[0], o[1], 0);
            for (int id = 2; id < int(o.size()); ++id) {
                cur = ggml_concat(ctx, cur, o[id], 0);
            }
        }
    } else {
        int idx = lctx.model.default_layer_device[lctx.model.hparams.n_layer];
        int idx_out = ggml_backend_sched_get_backend_idx(lctx.sched, lctx.model.output->buffer);
        if (idx_out >= 0) idx = idx_out;
        const bool is_qwen_mtp = (lctx.model.arch == LLM_ARCH_QWEN35 ||
                                  lctx.model.arch == LLM_ARCH_QWEN35MOE ||
                                  lctx.model.arch == LLM_ARCH_GLM4 ||
                                  lctx.model.arch == LLM_ARCH_GLM4_MOE) && lctx.cparams.mtp;
        if (cur->op == GGML_OP_REDUCE && cur->src[idx] && !is_qwen_mtp) {
            // avoid copy to main GPU
            cur->view_src = cur->src[idx];
        }
        if (output_norm) {
            cur = llm_build_context::llm_build_norm(ctx, cur, lctx.model.hparams, output_norm, NULL, LLM_NORM_RMS, cb, -1);
            if (add_normed_name) {
                cb(cur, "result_norm", -1);
            }
        }
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, output, cur,
                explicit_head ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
    }
    return cur;
}

ggml_cgraph * llm_build_context::llama_build_graph_defrag(llama_context & lctx, const std::vector<uint32_t> & ids) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_defrag(ids);

    llm.free();

    return result;
}

ggml_cgraph * llm_build_context::llama_build_graph_k_shift(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_k_shift();

    llm.free();

    return result;
}

struct ggml_cgraph * llm_build_context::llama_build_graph_s_copy(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_s_copy();

    llm.free();

    return result;
}

struct ggml_cgraph * llm_build_context::llama_build_graph_dflash_kv_cache(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            int j = 0;
            for (; j < GGML_MAX_NAME - 1; ++j) {
                cur->name[j] = name[j];
                if (!name[j]) {
                    break;
                }
            }
            if (j < GGML_MAX_NAME - 3) {
                cur->name[j++] = '-';
                auto sil = std::to_string(il);
                for (int k = 0; k < (int) sil.size() && j < GGML_MAX_NAME - 1; ++k) {
                    cur->name[j++] = sil[k];
                }
            }
            cur->name[j] = 0;
        } else {
            ggml_set_name(cur, name);
        }
    };

    struct llm_build_context llm(lctx, dummy, cb, false, false, 0, false, &lctx.dflash.kv.cache_compute_meta);

    llm.init();

    struct ggml_cgraph * result = llm.build_dflash_kv_cache();

    llm.free();

    return result;
}

ggml_cgraph * llm_build_context::llama_build_graph(
         llama_context & lctx,
     const llama_batch & batch,
                  bool   worst_case,
                  int    n_outputs) {
    const auto & model = lctx.model;

#if IK_PRINT_TIMING
    auto tim1 = ggml_time_us();
#endif

    // this callback allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
    llm_build_cb cb = [&](struct ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            int j = 0;
            for (; j < GGML_MAX_NAME - 1; ++j) {
                cur->name[j] = name[j];
                if (!name[j]) break;
            }
            if (j < GGML_MAX_NAME - 3) {
                cur->name[j++] = '-';
                auto sil = std::to_string(il);
                for (int k = 0; k < (int)sil.size() && j < GGML_MAX_NAME - 1; ++k) {
                    cur->name[j++] = sil[k];
                }
            }
            cur->name[j] = 0;
            //ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        if (!lctx.cparams.offload_kqv) {
            if (strcmp(name, "kqv_merged_cont") == 0) {
                // all nodes between the KV store and the attention output are run on the CPU
                ggml_backend_sched_set_tensor_backend(lctx.sched, cur, lctx.backend_cpu);
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = lctx.model.n_gpu_layers > (int)lctx.model.hparams.n_layer;
        if (batch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                for (auto * backend : lctx.backends) {
                    if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft) &&
                        (ggml_backend_supports_op(backend, cur) || ggml_backend_offload_op(backend, cur))) {
                        ggml_backend_sched_set_tensor_backend(lctx.sched, cur, backend);
                        break;
                    }
                }
            }
        }
    };

    struct ggml_cgraph * result = NULL;

    lctx.flash_kv_stream_steps.clear();
    lctx.flash_kv_sparse_steps.clear();
    lctx.flash_kv_stream_graph = nullptr;
    lctx.gpu_expert_steps.clear();
    lctx.gpu_expert_graph = nullptr;

    struct llm_build_context llm(lctx, batch, cb, worst_case, lctx.cparams.warmup, n_outputs);

    llm.init();

    lctx.cvec.graph = nullptr; // set by new_graph_custom; builders using their own graph get the plain add
    lctx.mtp_argmax_tensor = nullptr;
    lctx.target_argmax_tensor = nullptr;

    switch (model.arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
            {
                result = llm.build_llama();
            } break;
        case LLM_ARCH_MUSE_GLIMMER:
            {
                result = llm.build_muse_glimmer();
            } break;
        case LLM_ARCH_RICURSIVE:
            {
                result = llm.build_ricursive();
            } break;
        case LLM_ARCH_DECI:
            {
                result = llm.build_deci();
            } break;
        case LLM_ARCH_BAICHUAN:
            {
                result = llm.build_baichuan();
            } break;
        case LLM_ARCH_FALCON:
            {
                result = llm.build_falcon();
            } break;
        case LLM_ARCH_GROK:
            {
                result = llm.build_grok();
            } break;
        case LLM_ARCH_STARCODER:
            {
                result = llm.build_starcoder();
            } break;
        case LLM_ARCH_REFACT:
            {
                result = llm.build_refact();
            } break;
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_NOMIC_BERT:
            {
                result = llm.build_bert();
            } break;
        case LLM_ARCH_BLOOM:
            {
                result = llm.build_bloom();
            } break;
        case LLM_ARCH_MPT:
            {
                result = llm.build_mpt();
            } break;
         case LLM_ARCH_STABLELM:
            {
                result = llm.build_stablelm();
            } break;
        case LLM_ARCH_QWEN:
            {
                result = llm.build_qwen();
            } break;
        case LLM_ARCH_QWEN2:
            {
                result = llm.build_qwen2();
            } break;
        case LLM_ARCH_QWEN2VL:
            {
                result = llm.build_qwen2vl();
            } break;
        case LLM_ARCH_QWEN2MOE:
            {
                result = llm.build_qwen2moe();
            } break;
        case LLM_ARCH_QWEN3:
            {
                result = llm.build_qwen3();
            } break;
        case LLM_ARCH_QWEN3MOE:
            {
                result = llm.build_qwen3moe();
            } break;
        case LLM_ARCH_FLINT:
            {
                result = llm.build_flint();
            } break;
        case LLM_ARCH_MELLUM:
            {
                result = llm.build_mellum();
            } break;
        case LLM_ARCH_MAPLE:
            {
                result = llm.build_maple();
            } break;
        case LLM_ARCH_QWEN3NEXT:
            {
                result = llm.build_qwen3next();
            } break;
        case LLM_ARCH_QWEN4EXP:
            {
                result = llm.build_qwen4exp();
            } break;
        case LLM_ARCH_QWEN35MOE:
            {
                result = llm.build_qwen35moe();
            } break;
        case LLM_ARCH_QWEN35:
            {
                result = llm.build_qwen35();
            } break;
        case LLM_ARCH_KIMI_LINEAR:
            {
                result = llm.build_kimi_linear();
            } break;
        case LLM_ARCH_QWEN3VL:
            {
                result = llm.build_qwen3vl();
            } break;
        case LLM_ARCH_QWEN3VLMOE:
            {
                result = llm.build_qwen3vlmoe();
            } break;
        case LLM_ARCH_PHI2:
            {
                result = llm.build_phi2();
            } break;
        case LLM_ARCH_PHI3:
            {
                result = llm.build_phi3();
            } break;
        case LLM_ARCH_PLAMO:
            {
                result = llm.build_plamo();
            } break;
        case LLM_ARCH_GPT2:
            {
                result = llm.build_gpt2();
            } break;
        case LLM_ARCH_CODESHELL:
            {
                result = llm.build_codeshell();
            } break;
        case LLM_ARCH_ORION:
            {
                result = llm.build_orion();
            } break;
        case LLM_ARCH_INTERNLM2:
            {
                result = llm.build_internlm2();
            } break;
        case LLM_ARCH_MINICPM:
            {
                result = llm.build_minicpm();
            } break;
        case LLM_ARCH_GEMMA:
            {
                result = llm.build_gemma();
            } break;
        case LLM_ARCH_GEMMA2:
            {
                result = llm.build_gemma2();
            } break;
        case LLM_ARCH_GEMMA3:
            {
                result = llm.build_gemma3();
            } break;
        case LLM_ARCH_GEMMA4:
            {
                result = llm.build_gemma4();
            } break;
        case LLM_ARCH_GEMMA4_MTP:
        case LLM_ARCH_GEMMA4_ASSISTANT:
            {
                result = llm.build_gemma4_mtp();
            } break;
        case LLM_ARCH_DFLASH:
        case LLM_ARCH_DFLASH2:
        case LLM_ARCH_DFLASH_DRAFT:
            {
                result = llm.build_dflash();
            } break;
        case LLM_ARCH_STARCODER2:
            {
                result = llm.build_starcoder2();
            } break;
        case LLM_ARCH_MAMBA:
            {
                result = llm.build_mamba();
            } break;
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
            {
                result = llm.build_nemotron_h();
            } break;
        case LLM_ARCH_NEMOCHONK:
            {
                result = llm.build_nemochonk();
            } break;
        case LLM_ARCH_FALCON_H1:
            {
                result = llm.build_falcon_h1();
            } break;
        case LLM_ARCH_INKLING2_LOOP:
            {
                result = llm.build_inkling2_loop();
            } break;
        case LLM_ARCH_XVERSE:
            {
                result = llm.build_xverse();
            } break;
        case LLM_ARCH_COMMAND_R:
            {
                result = llm.build_command_r();
            } break;
        case LLM_ARCH_DBRX:
            {
                result = llm.build_dbrx();
            } break;
        case LLM_ARCH_OLMO:
            {
                result = llm.build_olmo();
            } break;
        case LLM_ARCH_OPENELM:
            {
                result = llm.build_openelm();
            } break;
        case LLM_ARCH_GPTNEOX:
            {
                result = llm.build_gptneox();
            } break;
        case LLM_ARCH_ARCTIC:
            {
                result = llm.build_arctic();
            } break;
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_MISTRAL4:
            {
                result = llm.build_deepseek2();
            } break;
        case LLM_ARCH_DEEPSEEK4:
            {
                result = llm.build_deepseek4();
            } break;
        case LLM_ARCH_DEEPSEEK41:
            {
                if (lctx.dsv41_runtime || !model.dsv41_tensors.empty()) {
                    result = llm.build_deepseek41_runtime();
                } else {
                    static const bool v41_separate = llama_hparams::is_v41_separate();
                    result = v41_separate ? llm.build_deepseek41() : llm.build_deepseek4();
                }
            } break;
        case LLM_ARCH_OPENPANGU:
            {
                result = llm.build_openpangu();
            } break;
        case LLM_ARCH_CHATGLM:
            {
                result = llm.build_chatglm();
            } break;
        case LLM_ARCH_GLM4:
            {
                result = (llm.cparams.mtp || llm.cparams.mtp_op_type != MTP_OP_NONE) ? llm.build_glm4_with_mtp() : llm.build_glm4();
            } break;
        case LLM_ARCH_GLM4_MOE:
            {
                result = llm.build_glm4_moe();
            } break;
        case LLM_ARCH_BITNET:
            {
                result = llm.build_bitnet();
            } break;
        case LLM_ARCH_BITNET_B158:
        case LLM_ARCH_BITNET_25:
            {
                result = llm.build_bitnet_158();
            } break;
        case LLM_ARCH_COHERE2:
            {
                result = llm.build_cohere2();
            } break;
        case LLM_ARCH_COHERE2_MOE:
            {
                result = llm.build_cohere2_moe();
            } break;
        case LLM_ARCH_T5:
            {
                if (lctx.is_encoding) {
                    result = llm.build_t5_encoder();
                } else {
                    result = llm.build_t5_decoder();
                }
            } break;
        case LLM_ARCH_T5ENCODER:
            {
                result = llm.build_t5_encoder();
            } break;
        case LLM_ARCH_JAIS:
            {
                result = llm.build_jais();
            } break;
        case LLM_ARCH_DOTS1:
            {
                result = llm.build_dots1();
            } break;
        case LLM_ARCH_ERNIE4_5:
        {
            result = llm.build_ernie4_5();
        } break;
        case LLM_ARCH_ERNIE4_5_MOE:
        {
            result = llm.build_ernie4_5_moe();
        } break;
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
            {
                result = llm.build_hunyuan_moe();
            } break;
        case LLM_ARCH_OPENAI_MOE:
            {
                result = llm.build_openai_moe();
            } break;
        case LLM_ARCH_BAILINGMOE2:
            {
                result = llm.build_bailingmoe2();
            } break;
        case LLM_ARCH_BAILINGMOE3:
            {
                result = llm.build_bailingmoe3();
            } break;
        case LLM_ARCH_GLM5NEXT:
            {
                result = llm.build_glm5next();
            } break;
        case LLM_ARCH_HY_V4_FLASH:
            {
                result = llm.build_hy_v4_flash();
            } break;
        case LLM_ARCH_RAON1:
            {
                result = llm.build_raon1();
            } break;
        case LLM_ARCH_RAON1_NANO:
            {
                result = llm.build_raon1nano();
            } break;
        case LLM_ARCH_XING4_0:
            {
                result = llm.build_xing4();
            } break;
        case LLM_ARCH_MINIMAX_M2:
            {
                result = llm.build_minimaxm2();
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                result = llm.build_minimaxm3();
            } break;
        case LLM_ARCH_SMOLLM3:
            {
                result = llm.build_smollm3();
            } break;
        case LLM_ARCH_SPARK2_5:
            {
                result = llm.build_spark2_5();
            } break;
        case LLM_ARCH_MISTRAL3:
            {
                result = llm.build_mistral3();
            } break;
        case LLM_ARCH_MIMO2:
            {
                result = llm.build_mimo2();
            } break;
        case LLM_ARCH_SEED_OSS:
            {
                result = llm.build_seedoss();
            } break;
        case LLM_ARCH_STEP5:
            {
                result = llm.build_step5();
            } break;
        case LLM_ARCH_STEP35:
            {
                result = llm.build_step35();
            } break;
        case LLM_ARCH_LAGUNA:
            {
                result = llm.build_laguna();
            } break;
        case LLM_ARCH_K2_HORIZON:
            {
                result = llm.build_k2horizon();
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (result == nullptr) {
        lctx.flash_kv_stream_steps.clear();
        lctx.flash_kv_sparse_steps.clear();
        lctx.flash_kv_stream_graph = nullptr;
        lctx.gpu_expert_steps.clear();
        lctx.gpu_expert_graph = nullptr;
        llm.free();
        return nullptr;
    }

    result->n_batch = llm.n_tokens;

    // add on pooling layer (skip on mHC-LoopMoE v2 partial subgraphs PRELUDE/LOOP_STEP which terminate before output norm)
    const bool mhc_partial_graph =
        lctx.mhc_loop.pass.stage == llama_mhc_loop_graph_stage::PRELUDE ||
        lctx.mhc_loop.pass.stage == llama_mhc_loop_graph_stage::LOOP_STEP;
    if (!mhc_partial_graph && lctx.cparams.mtp_op_type == MTP_OP_NONE && (lctx.cparams.embeddings ||
        (lctx.model.hparams.nextn_predict_layers > 0 || lctx.model.mtp))) {
        result = llm.append_pooling(result);
    }

    // Universal GPU greedy argmax: attach ggml_argmax to result_output for any
    // architecture when the caller requested argmax-only output (avoids copying
    // 1-3 MB FP32 logits D2H over PCIe on every greedy decode / MTP step).
    if (!worst_case && !lctx.cparams.embeddings &&
        lctx.cparams.mtp_op_type != MTP_OP_WARMUP &&
        (lctx.mtp_argmax_only || lctx.target_argmax_only) &&
        result->n_nodes > 0) {
        static const bool disable_univ_argmax = []() {
            const char * e = std::getenv("ESE_CUDA_DISABLE_UNIV_ARGMAX");
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        if (!disable_univ_argmax) {
            ggml_tensor * out = nullptr;
            for (int i = result->n_nodes - 1; i >= 0; --i) {
                if (std::strcmp(result->nodes[i]->name, "result_output") == 0) {
                    out = result->nodes[i];
                    break;
                }
            }
            const bool valid_out = out != nullptr &&
                out->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(out) &&
                out->ne[0] == (int64_t) model.hparams.n_vocab &&
                out->ne[2] == 1 && out->ne[3] == 1;
            if (valid_out) {
                if (lctx.cparams.mtp_op_type != MTP_OP_NONE &&
                    lctx.mtp_argmax_only &&
                    lctx.mtp_argmax_tensor == nullptr &&
                    llm.n_outputs == 1 &&
                    out->ne[1] == 1) {
                    ggml_tensor * argmax = ggml_argmax_prob(llm.ctx0, out);
                    cb(argmax, "result_mtp_argmax", -1);
                    ggml_set_output(argmax);
                    ggml_build_forward_expand(result, argmax);
                    lctx.mtp_argmax_tensor = argmax;
                } else if (lctx.cparams.mtp_op_type == MTP_OP_NONE &&
                           lctx.target_argmax_only &&
                           lctx.target_argmax_tensor == nullptr &&
                           llm.n_outputs >= 1 && llm.n_outputs <= (int64_t) llama_context::FUTURE_RELAY_MAX_TARGETS &&
                           out->ne[1] == llm.n_outputs) {
                    ggml_tensor * argmax = ggml_argmax(llm.ctx0, out);
                    cb(argmax, "result_target_argmax", -1);
                    ggml_set_output(argmax);
                    ggml_build_forward_expand(result, argmax);
                    lctx.target_argmax_tensor = argmax;
                }
            }
        }
    }

    if (!worst_case && lctx.fusespec.pass.active && lctx.fusespec.pass.capture_taps && result->n_nodes > 0) {
        const int32_t tap_layer = std::max(0, lctx.fusespec.pass.tap_layer);
        char tap_std_name[64];
        char tap_q4_name[64];
        std::snprintf(tap_std_name, sizeof(tap_std_name), "l_out-%d", tap_layer);
        std::snprintf(tap_q4_name,  sizeof(tap_q4_name),  "qwen4exp_layer_output-%d", tap_layer);

        ggml_tensor * tap0 = nullptr;
        ggml_tensor * final_h = nullptr;
        for (int i = result->n_nodes - 1; i >= 0; --i) {
            ggml_tensor * node = result->nodes[i];
            if (!final_h && (std::strcmp(node->name, "result_norm") == 0 ||
                             std::strcmp(node->name, "result_embd_pooled") == 0 ||
                             std::strcmp(node->name, "result_embd") == 0)) {
                final_h = node;
            }
            if (!tap0 && (std::strcmp(node->name, tap_std_name) == 0 || std::strcmp(node->name, tap_q4_name) == 0)) {
                tap0 = node;
            }
            if (tap0 && final_h) {
                break;
            }
        }
        if (tap0 != nullptr) {
            const int64_t n_embd_tap = model.hparams.n_embd;
            if (tap0->ne[0] > n_embd_tap && n_embd_tap > 0 && (tap0->ne[0] % n_embd_tap) == 0) {
                const int32_t hc_streams = (int32_t) (tap0->ne[0] / n_embd_tap);
                ggml_tensor * tap0_3d = ggml_reshape_3d(llm.ctx0, tap0, n_embd_tap, hc_streams, tap0->ne[1]);
                tap0 = llama_dflash_hc_mean_for_capture(llm.ctx0, tap0_3d, hc_streams);
            }
            if (!ggml_is_contiguous(tap0) || tap0->type != GGML_TYPE_F32) {
                tap0 = ggml_cast(llm.ctx0, tap0, GGML_TYPE_F32);
            }
            ggml_set_name(tap0, "result_fusespec_tap0");
            ggml_set_output(tap0);
            ggml_build_forward_expand(result, tap0);
            lctx.fusespec.tap0_tensor = tap0;
        }
        if (final_h != nullptr) {
            if (!ggml_is_contiguous(final_h) || final_h->type != GGML_TYPE_F32) {
                final_h = ggml_cast(llm.ctx0, final_h, GGML_TYPE_F32);
            }
            ggml_set_output(final_h);
            ggml_build_forward_expand(result, final_h);
            lctx.fusespec.final_hidden_tensor = final_h;
        }
    }

    if (!worst_case && result != nullptr && !lctx.flash_kv_stream_steps.empty()) {
        lctx.flash_kv_stream_graph = result;
    } else {
        lctx.flash_kv_stream_steps.clear();
        lctx.flash_kv_sparse_steps.clear();
        lctx.flash_kv_stream_graph = nullptr;
    }

    if (!worst_case && result != nullptr && !lctx.gpu_expert_steps.empty()) {
        lctx.gpu_expert_graph = result;
    } else {
        lctx.gpu_expert_steps.clear();
        lctx.gpu_expert_graph = nullptr;
    }

    llm.free();

#if IK_PRINT_TIMING
    auto tim2 = ggml_time_us();
    printf("%s(...): %d us\n", __func__, int(tim2-tim1));
#endif

    return result;
}

ggml_tensor * llm_build_context::build_std_attention(ggml_cgraph * gf, ggml_tensor * the_attn_norm,
        ggml_tensor * input, ggml_tensor * inp_pos, ggml_tensor * inp_out_ids, ggml_tensor * rope_factors_in,
        ggml_tensor * KQ_mask, ggml_tensor * sinks, ggml_tensor * inp_attn_scale, float KQ_scale, float f_attn_scale,
        int n_swa, int il, bool do_rope, bool add_graph_split, bool add_input, bool is_norm, bool is_multi,
        ggml_tensor * post_norm, int kv_il, float post_norm_eps, post_norm_data * pnd,
        ggml_tensor ** k_view, ggml_tensor ** v_view, ggml_tensor * kv_idx, ggml_tensor * v_res, bool kv_read_only) {

    float freq_base_l  = n_swa > 0 ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
    float freq_scale_l = n_swa > 0 ? hparams.rope_freq_scale_train_swa : hparams.rope_freq_scale_train;
    if (hparams.has_rope_freq_base_per_layer) {
        freq_base_l = hparams.rope_freq_base_per_layer[il];
    }
    int n_rot_l         = lctx.model.hparams.rope_n_rot(il);
    float ext_factor_l  = ext_factor;
    float attn_factor_l = attn_factor;
    float beta_fast_l   = beta_fast;
    float beta_slow_l   = beta_slow;
    if (model.arch == LLM_ARCH_LAGUNA && n_swa > 0) {
        ext_factor_l  = 0.0f;
        attn_factor_l = 1.0f;
        beta_fast_l   = 32.0f;
        beta_slow_l   = 1.0f;
    }
#ifdef GGML_USE_VULKAN
    constexpr bool use_f32_precision = true;
#else
    constexpr bool use_f32_precision = false;
#endif

    bool should_use_f32_precision = use_f32_precision
                                  ||  model.arch == LLM_ARCH_PHI2
                                  || model.arch == LLM_ARCH_PHI3
                                  || model.arch == LLM_ARCH_GPTNEOX
                                  || model.arch == LLM_ARCH_QWEN2
                                  || model.arch == LLM_ARCH_COHERE2
                                  || model.arch == LLM_ARCH_COHERE2_MOE
                                  || model.arch == LLM_ARCH_COMMAND_R
                                  || model.arch == LLM_ARCH_GLM4
                               //   || model.arch == LLM_ARCH_GLM4_MOE
                                  || model.arch == LLM_ARCH_MIMO2
                                  || model.arch == LLM_ARCH_K2_HORIZON;
                               // || (model.arch == LLM_ARCH_DEEPSEEK2 && q->ne[1] <= 8);

    if (!model.layers[il].wqkv && !model.layers[il].wqk && cparams.flash_attn &&
         model.layers[il].wq->extra && model.layers[il].wk->extra && model.layers[il].wv->extra && model.layers[il].wo->extra) {
        if (kv_self.k_l[il]->extra && kv_self.v_l[il]->extra) {

            auto wq = (ggml_split_tensor_t *)model.layers[il].wq->extra;
            auto wk = (ggml_split_tensor_t *)model.layers[il].wk->extra;
            auto wv = (ggml_split_tensor_t *)model.layers[il].wv->extra;
            auto wo = (ggml_split_tensor_t *)model.layers[il].wo->extra;
            GGML_ASSERT(wq->n_device == wk->n_device && wq->n_device == wv->n_device && wq->n_device == wo->n_device);
            auto kl = (ggml_split_tensor_t *)kv_self.k_l[il]->extra;
            auto vl = (ggml_split_tensor_t *)kv_self.v_l[il]->extra;
            GGML_ASSERT(wq->n_device == kl->n_device && wq->n_device == vl->n_device);
            ggml_split_tensor_t *bq = nullptr, *bo = nullptr, *bk = nullptr, *bv = nullptr;
            if (model.layers[il].bq && model.layers[il].bq->extra) {
                bq = (ggml_split_tensor_t *)model.layers[il].bq->extra;
                GGML_ASSERT(bq->n_device == wq->n_device);
            }
            if (model.layers[il].bo && model.layers[il].bo->extra) {
                bo = (ggml_split_tensor_t *)model.layers[il].bo->extra;
                GGML_ASSERT(bo->n_device == wq->n_device);
            }
            if (model.layers[il].bk && model.layers[il].bk->extra) {
                bk = (ggml_split_tensor_t *)model.layers[il].bk->extra;
                GGML_ASSERT(bk->n_device == wq->n_device);
            }
            if (model.layers[il].bv && model.layers[il].bv->extra) {
                bv = (ggml_split_tensor_t *)model.layers[il].bv->extra;
                GGML_ASSERT(bv->n_device == wq->n_device);
            }
            std::vector<ggml_tensor*> attn(wq->n_device, nullptr);
            bool output_bias_added = false;
            int last_id = -1;
            for (int id = 0; id < wq->n_device; ++id) {
                int il_cb = 1000*(id+1) + il;
                auto split_wq = wq->splits[id];
                auto split_wk = wk->splits[id];
                auto split_wv = wv->splits[id];
                auto split_wo = wo->splits[id];
                auto split_kl = kl->splits[id];
                auto split_vl = vl->splits[id];
                GGML_ASSERT((!split_wq && !split_wk && !split_wv && !split_wo && !split_kl && !split_vl) ||
                        (split_wq && split_wk && split_wv && split_wo && split_kl && split_vl));
                if (!split_wq) continue;
                auto cur = get_input_tensor_sm_graph(ctx0, input, id);
                if (pnd) {
                    cur = llm_do_split_post_norm(ctx0, cur, pnd, id, wq->n_device, "ffn_post_norm", il_cb, cb);
                }
                cur = do_split_norm(ctx0, cur, the_attn_norm, lctx.model.hparams, cb, id, il_cb, is_norm);
                auto input_normed = cur;
                auto the_q_norm = model.layers[il].attn_q_norm ? model.layers[il].attn_q_norm->extra ?
                    ((ggml_split_tensor_t *)model.layers[il].attn_q_norm->extra)->splits[id] : model.layers[il].attn_q_norm : nullptr;
                auto the_k_norm = model.layers[il].attn_k_norm ? model.layers[il].attn_k_norm->extra ?
                    ((ggml_split_tensor_t *)model.layers[il].attn_k_norm->extra)->splits[id] : model.layers[il].attn_k_norm : nullptr;
                ggml_tensor *Qcur, *Kcur, *Vcur, *gate = nullptr;
                if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 ||
                        model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
                    auto [Q, K, V, G] = llm_build_mul_mat_qkv_gated(gf, cur, split_wq, split_wk, split_wv,
                            the_q_norm, the_k_norm, il);
                    Qcur = Q; Kcur = K; Vcur = V; gate = G;
                } else {
                    auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur, nullptr, nullptr, nullptr, nullptr,
                            split_wq, bq ? bq->splits[id] : nullptr,
                            split_wk, bk ? bk->splits[id] : nullptr,
                            split_wv, bv ? bv->splits[id] : nullptr,
                            the_q_norm, the_k_norm, f_attn_scale, il, add_graph_split);
                    Qcur = Q; Kcur = K; Vcur = V;
                    if (model.arch == LLM_ARCH_MIMO2 && std::abs(model.hparams.f_attn_v_scale - 1) > 1e-4f) {
                        Vcur = ggml_scale(ctx0, Vcur, model.hparams.f_attn_v_scale);
                        cb(Vcur, "Vcur_scales", il_cb);
                    }
                }
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                auto rope_factors = rope_factors_in;
                if (rope_factors) {
                    GGML_ASSERT(rope_factors->extra);
                    rope_factors = ((ggml_split_tensor_t *)rope_factors->extra)->splits[id];
                    GGML_ASSERT(rope_factors);
                }
                else if (model.layers[il].rope_freqs && model.layers[il].rope_freqs->extra) {
                    auto extra = (ggml_split_tensor_t *)model.layers[il].rope_freqs->extra;
                    rope_factors = extra->splits[id];
                }
                // Maple full-attention layers use n_rot=0 (no position encoding). CUDA rope
                // rejects n_dims==0 ("invalid argument"), so skip the op entirely.
                if (do_rope && n_rot_l > 0) {
                    if (is_multi) {
                        int sections[4];
                        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
                        Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, rope_factors,
                                n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, rope_factors,
                                n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                    } else {
                        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        ggml_build_forward_expand(gf, Qcur);
                        ggml_build_forward_expand(gf, Kcur);
                    }
                }
                cb(Qcur, "Qcur", il_cb);
                cb(Kcur, "Kcur", il_cb);
                if (inp_attn_scale) {
                    Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
                    cb(Qcur, "Qcur_temp_scaled", il_cb);
                }
                if (cparams.k_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_k(il); block_size > 0) {
                        Qcur = ggml_hadamard(ctx0, Qcur, block_size);
                        Kcur = ggml_hadamard(ctx0, Kcur, block_size);
                        cb(Qcur, "Qcur_hadamard", il_cb);
                        cb(Kcur, "Kcur_hadamard", il_cb);
                    }
                }
                if (cparams.v_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                        Vcur = ggml_hadamard(ctx0, Vcur, block_size);
                        cb(Vcur, "Vcur_hadamard", il_cb);
                    }
                }
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, Vcur);

                const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
                const int64_t n_head_kv     = split_wk->ne[1] / n_embd_head_k;
                const int64_t cache_head_k  = split_kl->ne[0];
                const int64_t cache_v_gqa   = split_vl->ne[0] / kv_self.size;
                const int64_t cache_head_v  = cache_v_gqa / n_head_kv;
                GGML_ASSERT(cache_head_k >= n_embd_head_k);
                GGML_ASSERT(cache_v_gqa % n_head_kv == 0 && cache_head_v >= n_embd_head_v);

                GGML_ASSERT(kv_self.size == cparams.n_ctx);

                auto idx = 2*wq->n_device*il + 2*id;
                GGML_ASSERT(idx+1 < (int)lctx.cache_copies.size());
                if (cache_head_k > n_embd_head_k) {
                    Kcur = ggml_pad(ctx0, Kcur, cache_head_k - n_embd_head_k, 0, 0, 0);
                }
                Kcur = ggml_reshape_2d(ctx0, Kcur, cache_head_k, n_tokens*n_head_kv);
                const size_t k_row_size = ggml_row_size(split_kl->type, cache_head_k);
                ggml_tensor * k_cache_view = ggml_view_2d(ctx0, split_kl, cache_head_k, n_tokens*n_head_kv,
                        k_row_size, k_row_size*n_head_kv*kv_head);

                lctx.cache_copies[idx+0].cpy  = ggml_cpy(ctx0, Kcur, k_cache_view);
                lctx.cache_copies[idx+0].step = k_row_size*n_head_kv;

                // note: storing RoPE-ed version of K in the KV cache
                ggml_build_forward_expand(gf, lctx.cache_copies[idx+0].cpy);

                struct ggml_tensor * v_cache_view = nullptr;

                if (cparams.flash_attn) {
                    if (cache_head_v > n_embd_head_v) {
                        Vcur = ggml_pad(ctx0, Vcur, cache_head_v - n_embd_head_v, 0, 0, 0);
                    }
                    Vcur = ggml_reshape_2d(ctx0, Vcur, cache_head_v, n_tokens*n_head_kv);
                    const size_t v_row_size = ggml_row_size(split_vl->type, cache_head_v);
                    v_cache_view = ggml_view_2d(ctx0, split_vl, cache_head_v, n_tokens*n_head_kv,
                            v_row_size, kv_head*v_row_size*n_head_kv);
                    lctx.cache_copies[idx+1].step = ggml_row_size(split_vl->type, cache_v_gqa);
                } else {
                    // note: the V cache is transposed when not using flash attention
                    v_cache_view = ggml_view_2d(ctx0, split_vl, n_tokens, split_wv->ne[1],
                            (  n_ctx)*ggml_element_size(split_vl),
                            (kv_head)*ggml_element_size(split_vl));
                    lctx.cache_copies[idx+1].step = ggml_element_size(split_vl);

                    Vcur = ggml_transpose(ctx0, Vcur);
                }
                cb(v_cache_view, "v_cache_view", il_cb);

                lctx.cache_copies[idx+1].cpy  = ggml_cpy(ctx0, Vcur, v_cache_view);
                ggml_build_forward_expand(gf, lctx.cache_copies[idx+1].cpy);

                auto q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
                cb(q, "q", il_cb);

                auto k = ggml_view_3d(ctx0, split_kl, cache_head_k, n_kv, n_head_kv,
                             ggml_row_size(split_kl->type, cache_head_k)*n_head_kv,
                             ggml_row_size(split_kl->type, cache_head_k), 0);
                cb(k, "k", il_cb);

                auto v = ggml_view_3d(ctx0, split_vl, cache_head_v, n_kv, n_head_kv,
                             ggml_row_size(split_vl->type, cache_v_gqa),
                             ggml_row_size(split_vl->type, cache_head_v), 0);
                cb(v, "v", il_cb);

                GGML_ASSERT(q->ne[0] <= cache_head_k);
                if (q->ne[0] < cache_head_k) {
                    q = ggml_pad(ctx0, q, cache_head_k - q->ne[0], 0, 0, 0);
                }

                cur = ggml_flash_attn_ext(ctx0, q, k, v, KQ_mask, KQ_scale, hparams.f_max_alibi_bias,
                        hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
                cb(cur, "flash_attn", il_cb);
                if (model.layers[il].attn_sinks && model.layers[il].attn_sinks->extra) {
                    auto split = (ggml_split_tensor_t *)model.layers[il].attn_sinks->extra;
                    GGML_ASSERT(split->n_device == wq->n_device);
                    GGML_ASSERT(split->splits[id]);
                    ggml_flash_attn_ext_add_sinks(cur, split->splits[id]);
                } else {
                    ggml_flash_attn_ext_add_sinks(cur, sinks);
                }
                if (n_swa > 0 && !lctx.kv_self.cells_disordered && cparams.n_seq_max == 1) {
                    ((int32_t *)cur->op_params)[4] = n_swa;
                }
                // Some models produced NaNs/gibberish when FA is computed with f16 precision on CUDA
                if (should_use_f32_precision) {
                    ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
                }

                GGML_ASSERT(cur->ne[0] >= n_embd_head_v);
                if (cur->ne[0] > n_embd_head_v) {
                    cur = ggml_view_4d(ctx0, cur,
                            n_embd_head_v, cur->ne[1], cur->ne[2], cur->ne[3],
                            cur->nb[1], cur->nb[2], cur->nb[3], 0);
                    cur = ggml_cont(ctx0, cur);
                }

                if (cparams.v_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                        cur = ggml_hadamard(ctx0, cur, block_size);
                        cb(cur, "flash_attn_h", il_cb);
                    }
                }

                if (model.layers[il].wqkv_gate) {
                    auto wqkv_gate = (ggml_split_tensor_t *)model.layers[il].wqkv_gate->extra;
                    GGML_ASSERT(wqkv_gate && wqkv_gate->splits[id]);
                    auto gate = llm_build_lora_mm(lctx, ctx0, wqkv_gate->splits[id], input_normed);
                    if (model.arch == LLM_ARCH_LAGUNA) {
                        gate = ggml_softplus(ctx0, gate);
                    }
                    cb(gate, "attn_gate", il_cb);
                    int nh = split_wo->ne[0]/n_embd_head_v;
                    auto attn_3d = ggml_reshape_3d(ctx0, cur, n_embd_head_v, nh, n_tokens);
                    if (model.arch == LLM_ARCH_LAGUNA) {
                        // Laguna uses a softplus gate. XS.2 stores one gate per head,
                        // while M.1 stores one gate per attention output element.
                        if (gate->ne[0] == nh) {
                            auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, nh, n_tokens);
                            cur = ggml_mul(ctx0, attn_3d, gate_3d);
                        } else {
                            GGML_ASSERT(gate->ne[0] == split_wo->ne[0]);
                            cur = ggml_reshape_2d(ctx0, cur, split_wo->ne[0], n_tokens);
                            cur = ggml_mul(ctx0, cur, gate);
                        }
                    } else {
                        if (gate->ne[0] == n_embd_head_v * nh) {
                            gate = ggml_sigmoid(ctx0, gate);
                            cb(gate, "gate", il_cb);
                            cur = ggml_reshape_2d(ctx0, cur, gate->ne[0], gate->ne[1]);
                            //gate = ggml_reshape_3d(ctx0, gate, cur->ne[0], cur->ne[1], cur->ne[2]);
                            cur = ggml_mul(ctx0, cur, gate);
                        } else {
                            auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, nh, n_tokens);
                            cur = ggml_fused_mul_unary(ctx0, gate_3d, attn_3d, GGML_UNARY_OP_SIGMOID);
                        }
                    }
                    cb(cur, "attn_gated_3d", il_cb);
                }

                cur = ggml_reshape_2d(ctx0, cur, split_wo->ne[0], n_tokens);
                cb(cur, "flash_attn_reshaped", il_cb);
                if (gate) {
                    if (false && cur->ne[1] == 1) { // we need to add GGML_UNARY_OP_SIGMOID to the ops supported by ggml_fused_mul_unary
                        cur = ggml_fused_mul_unary(ctx0, cur, gate, GGML_UNARY_OP_SIGMOID);
                    } else {
                        gate = ggml_sigmoid(ctx0, gate);
                        cb(gate, "gate", il_cb);
                        cur = ggml_mul(ctx0, cur, gate);
                    }
                    cb(cur, "qkv_gated", il_cb);
                }

                if (inp_out_ids) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                    cb(cur, "fa_get_rows", il_cb);
                    if (pnd) {
                        pnd->next_input[id] = ggml_get_rows(ctx0, pnd->next_input[id], inp_out_ids);
                    }
                }

                cur = llm_build_lora_mm(lctx, ctx0, split_wo, cur);
                if (lctx.model.arch == LLM_ARCH_GLM4 || lctx.model.arch == LLM_ARCH_GLM4_MOE) {
                    // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
                    ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
                }
                cb(cur, "kqv_wo", il_cb);
                if (!output_bias_added && bo) {
                    cur = ggml_add(ctx0, cur, bo->splits[id]);
                    cb(cur, "kqv_wo_biased", il_cb);
                    output_bias_added = true;
                }

                if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                    cur = ggml_cast(ctx0, cur, lctx.cparams.reduce_type);
                }
                ggml_build_forward_expand(gf, cur);
                attn[id] = cur;
                last_id = id;
            }
            GGML_ASSERT(last_id >= 0);
            if (add_input) {
                if (inp_out_ids) {
                    input = ggml_get_rows(ctx0, input, inp_out_ids);
                    cb(input, "sainp_get_rows", il);
                }
                attn[last_id] = ggml_add(ctx0, attn[last_id], input);
                cb(attn[last_id], "attn_out_with_input", il);
            }

            auto cur = ggml_reduce(ctx0, attn.data(), wq->n_device, GGML_OP_ADD);
            ggml_build_forward_expand(gf, cur);
            cb(cur, "attn_combined", il);
            return cur;
        }
    }

    auto cur = input;
    if (the_attn_norm) {
        cur = llm_build_norm(ctx0, cur, hparams, the_attn_norm, NULL, is_norm ? LLM_NORM : LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);
    }
    auto input_normed = cur;

    ggml_tensor * v_cur = nullptr;
    if (v_res) {
        auto blend = ggml_sigmoid(ctx0, model.layers[il].attn_vres_lambda);
        v_cur = ggml_add(ctx0, v_res, ggml_mul(ctx0, ggml_sub(ctx0, cur, v_res), blend));
        cb(v_cur, "v_input", il);
    }

    ggml_tensor *Qcur, *Kcur, *Vcur, *gate = nullptr;
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 ||
            model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
        auto [Q, K, V, G] = llm_build_mul_mat_qkv_gated(gf, cur, model.layers[il].wq, model.layers[il].wk, model.layers[il].wv,
                model.layers[il].attn_q_norm, model.layers[il].attn_k_norm, il);
        Qcur = Q; Kcur = K; Vcur = V; gate = G;
    } else {
        auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur,
                model.layers[il].wqkv, model.layers[il].bqkv,
                model.layers[il].wqk,  model.layers[il].bqk,
                model.layers[il].wq,   model.layers[il].bq, model.layers[il].wk, model.layers[il].bk, model.layers[il].wv, model.layers[il].bv,
                model.layers[il].attn_q_norm, model.layers[il].attn_k_norm, f_attn_scale, il, false, v_cur);
        Qcur = Q; Kcur = K; Vcur = V;
        if (model.arch == LLM_ARCH_MIMO2 && std::abs(model.hparams.f_attn_v_scale - 1) > 1e-4f) {
            Vcur = ggml_scale(ctx0, Vcur, model.hparams.f_attn_v_scale);
            cb(Vcur, "Vcur_scales", il);
        }
        if (model.arch == LLM_ARCH_GEMMA4) {
            Vcur = ggml_reshape_3d(ctx0, Vcur, model.hparams.n_embd_head_v(il), model.hparams.n_head_kv(il), n_tokens);
            Vcur = ggml_rms_norm(ctx0, Vcur, model.hparams.f_norm_rms_eps);
        }
    }

    // Skip rope when n_rot_l==0 (Maple GA layers). CUDA ggml_rope rejects zero dims.
    if (do_rope && n_rot_l > 0) {
        if (is_multi) {
            int sections[4];
            std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, rope_factors_in,
                    n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, rope_factors_in,
                    n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        } else {
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors_in, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            Kcur = ggml_rope_ext( ctx0, Kcur, inp_pos, rope_factors_in, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        }
    }
    cb(Qcur, "Qcur_roped", il);
    cb(Kcur, "Kcur_roped", il);

    if (inp_attn_scale) {
        Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
        cb(Qcur, "Qcur_temp_scaled", il);
    }

    if (auto wqkv_gate = model.layers[il].wqkv_gate; wqkv_gate != nullptr) {
        cur = llm_build_kv(ctx0, lctx, kv_self, gf,
                nullptr, nullptr,
                kv_read_only ? nullptr : Kcur, kv_read_only ? nullptr : Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                k_view, v_view, swa_head);
        cb(cur, "wqkv", il);
        auto gate = llm_build_lora_mm(lctx, ctx0, wqkv_gate, input_normed);
        if (model.arch == LLM_ARCH_LAGUNA) {
            gate = ggml_softplus(ctx0, gate);
        }
        cb(gate, "attn_gate", il);
        int n_head_l = hparams.n_head(il);
        auto attn_3d = ggml_reshape_3d(ctx0, cur, n_embd_head_v, n_head_l, n_tokens);
        if (model.arch == LLM_ARCH_LAGUNA) {
            // Laguna uses a softplus gate. XS.2 stores one gate per head,
            // while M.1 stores one gate per attention output element.
            if (gate->ne[0] == n_head_l) {
                auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, n_head_l, n_tokens);
                cur = ggml_mul(ctx0, attn_3d, gate_3d);
            } else {
                GGML_ASSERT(gate->ne[0] == n_embd_head_v * n_head_l);
                cur = ggml_mul(ctx0, cur, gate);
            }
        } else {
            if (gate->ne[0] == n_head_l) {
                auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, n_head_l, n_tokens);
                cur = ggml_fused_mul_unary(ctx0, gate_3d, attn_3d, GGML_UNARY_OP_SIGMOID);
            } else {
                GGML_ASSERT(gate->ne[0] == n_embd_head_v * n_head_l);
                gate = ggml_sigmoid(ctx0, gate);
                cur  = ggml_mul(ctx0, cur, gate);
                //cur = ggml_fused_mul_unary(ctx0, gate, cur, GGML_UNARY_OP_SIGMOID);
            }
        }
        cb(cur, "attn_gated_3d", il);
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head_v * n_head_l, n_tokens);
        cb(cur, "attn_gated", il);
        cur = llm_build_lora_mm(lctx, ctx0, model.layers[il].wo, cur);
        if (model.layers[il].bo) {
            cur = ggml_add(ctx0, cur, model.layers[il].bo);
        }
        cb(cur, "attn_out", il);
    } else {
        if (gate) {
            cur = llm_build_kv(ctx0, lctx, kv_self, gf, nullptr, nullptr,
                    kv_read_only ? nullptr : Kcur, kv_read_only ? nullptr : Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                    k_view, v_view, swa_head);
            cur = ggml_fused_mul_unary(ctx0, gate, cur, GGML_UNARY_OP_SIGMOID);
            cb(cur, "qkv_gated", il);
            cur = llm_build_lora_mm(lctx, ctx0, model.layers[il].wo, cur,
                    qwen4exp_explicit_arithmetic(lctx) ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
            if (model.layers[il].bo) {
                cur = ggml_add(ctx0, cur, model.layers[il].bo);
            }
            cb(cur, "attn_out", il);
        } else {
            cur = llm_build_kv(ctx0, lctx, kv_self, gf,
                    model.layers[il].wo, model.layers[il].bo,
                    kv_read_only ? nullptr : Kcur, kv_read_only ? nullptr : Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                    k_view, v_view, swa_head, kv_idx);
        }
    }

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        cb(cur, "sa_get_rows", il);
        if (add_input) {
            input = ggml_get_rows(ctx0, input, inp_out_ids);
            cb(input, "sainp_get_rows", il);
        }
    }

    if (post_norm) {
        if (post_norm_eps > 0) {
            cur = ggml_fused_rms_norm(ctx0, cur, post_norm, post_norm_eps);
        } else {
            cur = llm_build_norm(ctx0, cur, hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
        }
        cb(cur, "sa_normed", il);
    }

    if (add_input) {
        cb(cur, "attn_out", il);
        cur = ggml_add(ctx0, cur, input);
    }

    return cur;
}

int32_t llama_model_n_nextn_layer(const llama_model * model) {
    return model ? model->hparams.nextn_predict_layers : 0;
}

ggml_cgraph * llm_build_context::new_graph_custom() {
    int max_nodes = lctx.max_nodes(n_tokens, n_kv);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, max_nodes, false);
    lctx.cvec.graph = gf;
    return gf;
}

// Split mode graph: add this device's copy of the direction (shared one as fallback),
// for builders that rebuild the residual per device.
ggml_tensor * llama_control_vector::apply_to_device(ggml_context * ctx, ggml_tensor * cur, int il, int id) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir == nullptr) {
        return cur;
    }
    if ((size_t) il < dev_tensors.size() && id >= 0 && id < (int) dev_tensors[il].size() && dev_tensors[il][id]) {
        layer_dir = dev_tensors[il][id];
    }
    return ggml_add(ctx, cur, layer_dir);
}

// Reduce is a sum: adding the direction to one device's partial before it
// steers every device's result, avoiding a post-reduce cross-device copy.
ggml_tensor * llama_control_vector::apply_to_reduce(ggml_context * ctx, ggml_tensor * cur, int il) const {
    if (!graph || cur->op != GGML_OP_REDUCE || cur->op_params[3] == 1 || (size_t) il >= dev_tensors.size() ||
        graph->n_nodes == 0 || graph->nodes[graph->n_nodes - 1] != cur) {
        return nullptr;
    }
    const int n = cur->op_params[1];
    for (int k = 0; k < n; ++k) {
        ggml_tensor * src = cur->src[k];
        // skip the reduce's own storage, and devices that only receive a copy of the result
        if (!src || src == cur->view_src || (cur->op_params[4] & (1u << k)) ||
            k >= (int) dev_tensors[il].size() || !dev_tensors[il][k]) {
            continue;
        }
        if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) {
            return nullptr; // reduce type without CUDA add support for an f32 direction
        }
        ggml_tensor * steered = ggml_add(ctx, src, dev_tensors[il][k]);
        // the reduce is already the last graph node: put the add in front of it
        graph->n_nodes--;
        ggml_build_forward_expand(graph, steered);
        graph->nodes[graph->n_nodes++] = cur;
        cur->src[k] = steered;
        return cur;
    }
    return nullptr;
}

ggml_cgraph * llm_build_context::build_deepseek41_runtime() {
    if (!lctx.dsv41_runtime || n_tokens < 1 || n_tokens > deepseek_v41::attention_forward_state::max_batch || batch.embd) {
        throw std::runtime_error("DeepSeek V4.1 requires initialized assets and a bounded text microbatch");
    }
    auto graph = ggml_new_graph_custom(ctx0, model.max_nodes(1), false);
    lctx.inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    lctx.inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(lctx.inp_tokens); ggml_set_input(lctx.inp_pos);
    ggml_set_name(lctx.inp_tokens, "inp_tokens"); ggml_set_name(lctx.inp_pos, "inp_pos");
    for (auto layer : model.dsv41_config.engram_layers) {
        auto rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 6144, n_tokens);
        ggml_set_input(rows); ggml_format_name(rows, "engram_rows-%u", layer);
        lctx.dsv41_row_inputs[layer] = rows;
    }
    build_inp_out_ids();
    lctx.dsv41_runtime->forward().build_chunk(ctx0, lctx, model.dsv41_tensors,
            lctx.inp_tokens, lctx.inp_pos, lctx.dsv41_row_inputs, graph,
            lctx.dsv41_runtime->active() ? UINT32_MAX : cparams.n_ctx - n_tokens, lctx.inp_out_ids);
    return graph;
}

