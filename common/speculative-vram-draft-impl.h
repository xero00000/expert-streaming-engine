#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// CacheSpec-MoE (--spec-type vram-draft):
// Zero-extra-VRAM self-speculative decoding for partial-VRAM MoE models running
// on ESE's GPU Expert Cache.
//
// During each speculative round:
//   1. Toggle zero-copy mapped-host `vram_draft_only = true` (CUDA Graph safe,
//      zero graph re-capture, zero PCIe/NVMe gather, zero cache eviction/stats mutation).
//   2. Autoregressively draft K tokens using ONLY experts already resident in L1 VRAM
//      (misses remap to -1 and evaluate to 0 in mmvq/iqk_mmvq), stopping early on EOG
//      or when draft max-token confidence falls below `p_min`.
//   3. Restore `vram_draft_only = false` via RAII guard and roll back KV (+ recurrent
//      SSM/KDA state on hybrid models) to exact `draft_base_pos`.
//   4. Return the drafted tokens so the caller (`llama-cli`, `llama-server`, `spec-bench`)
//      runs 1 batched exact lossless target verification pass and rejection sampling!
struct common_speculative_state_vram_draft : public common_speculative_state {
    llama_context * ctx_tgt = nullptr;
    bool ready = false;
    bool warned_no_cache = false;

    uint64_t rounds_attempted = 0;
    uint64_t draft_steps_run  = 0;
    uint64_t early_stops_pmin = 0;
    uint64_t early_stops_eog  = 0;
    double   prof_draft_ms    = 0.0;
    double   prof_rollback_ms = 0.0;

    explicit common_speculative_state_vram_draft(llama_context * ctx_tgt)
        : common_speculative_state(COMMON_SPECULATIVE_TYPE_VRAM_DRAFT)
        , ctx_tgt(ctx_tgt)
    {
        if (!ctx_tgt) {
            LOG_ERR("%s: vram-draft requires a valid target context\n", __func__);
            return;
        }
        ready = true;
    }

    ~common_speculative_state_vram_draft() override {
        if (ctx_tgt) {
            llama_set_vram_draft_mode(ctx_tgt, false);
        }
        if (rounds_attempted > 0 && std::getenv("ESE_VRAM_DRAFT_PROFILE")) {
            const double inv = 1.0 / (double) rounds_attempted;
            LOG_INF("vram_draft_profile: rounds=%llu avg_steps=%.2f early_pmin=%llu early_eog=%llu "
                    "avg_draft=%.2f ms avg_rollback=%.2f ms\n",
                    (unsigned long long) rounds_attempted,
                    (double) draft_steps_run * inv,
                    (unsigned long long) early_stops_pmin,
                    (unsigned long long) early_stops_eog,
                    prof_draft_ms * inv,
                    prof_rollback_ms * inv);
        }
    }

    void begin(const llama_tokens &) override {}

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & out_draft) override {
        draft(params, prompt_tgt, id_last, -1, 0, out_draft);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos draft_base_pos,
            llama_seq_id draft_seq_id,
            llama_tokens & out_draft) override {
        GGML_UNUSED(prompt_tgt);
        out_draft.clear();

        if (!ready || !ctx_tgt || id_last == LLAMA_TOKEN_NULL) {
            return;
        }

        if (!llama_has_gpu_expert_cache(ctx_tgt)) {
            if (!warned_no_cache) {
                LOG_WRN("%s: GPU expert cache is inactive (all experts resident or CPU-only); "
                        "vram-draft is inactive and falling back to standard decode\n", __func__);
                warned_no_cache = true;
            }
            return;
        }

        const llama_model * model = llama_get_model(ctx_tgt);
        if (!model) {
            return;
        }

        const int32_t n_vocab = llama_n_vocab(model);
        const int32_t n_ctx   = (int32_t) llama_n_ctx(ctx_tgt);
        const int32_t n_batch = (int32_t) llama_n_batch(ctx_tgt);
        if (n_vocab <= 0 || n_batch < 2) {
            return;
        }

        llama_pos base_pos = draft_base_pos;
        if (base_pos < 0) {
            const llama_pos pmax = llama_kv_cache_seq_pos_max(ctx_tgt, draft_seq_id);
            base_pos = pmax >= 0 ? (pmax + 1) : 0;
        }

        // Default params.n_max in llama.cpp is 16 (sized for cheap n-gram/external drafts);
        // for zero-miss self-speculative MoE drafting, cap untouched default 16 to 4 unless
        // overridden via ESE_VRAM_DRAFT_MAX or explicit --spec-type vram-draft:n_max=K.
        static const int32_t env_max_cap = []() -> int32_t {
            const char * e = std::getenv("ESE_VRAM_DRAFT_MAX");
            if (e && e[0] != '\0') {
                const int v = std::atoi(e);
                if (v >= 1 && v <= 16) return (int32_t) v;
            }
            return 0;
        }();
        int32_t n_draft_max = params.n_max;
        if (env_max_cap > 0) {
            n_draft_max = std::min<int32_t>(n_draft_max, env_max_cap);
        } else if (!params.n_max_user_set && n_draft_max == 16) {
            n_draft_max = 4;
        }
        n_draft_max = std::min<int32_t>(n_draft_max, std::max<int32_t>(0, n_ctx - (int32_t) base_pos - 2));
        n_draft_max = std::min<int32_t>(n_draft_max, n_batch - 1);
        if (n_draft_max <= 0) {
            return;
        }

        const bool need_recurrent_ckpt = common_speculative_needs_checkpoint(model);
        int saved_ckpt_mode = LLAMA_SPEC_CKPT_NONE;
        if (need_recurrent_ckpt) {
            // Snapshot exact pre-draft recurrent/SSM state (prefer fast VRAM GPU_FALLBACK,
            // falling back to CPU serialization if VRAM checkpointing is unavailable).
            // Size checkpoint capacity to cover multi-slot sessions (`n_seq_max` / `draft_seq_id + 1`).
            const int32_t ckpt_slots = std::max<int32_t>(
                    1,
                    std::max<int32_t>((int32_t) llama_n_seq_max(ctx_tgt), (int32_t) draft_seq_id + 1));
            int mode = llama_spec_ckpt_init(ctx_tgt, LLAMA_SPEC_CKPT_GPU_FALLBACK, ckpt_slots);
            if (mode == LLAMA_SPEC_CKPT_NONE) {
                mode = llama_spec_ckpt_init(ctx_tgt, LLAMA_SPEC_CKPT_CPU, ckpt_slots);
            }
            if (mode == LLAMA_SPEC_CKPT_NONE || !llama_spec_ckpt_save_ex(ctx_tgt, draft_seq_id, false)) {
                llama_spec_ckpt_discard_seq(ctx_tgt, draft_seq_id);
                return;
            }
            saved_ckpt_mode = mode;
        }

        struct vram_draft_scope_guard {
            llama_context * ctx;
            explicit vram_draft_scope_guard(llama_context * c) : ctx(c) {
                llama_set_vram_draft_mode(ctx, true);
            }
            ~vram_draft_scope_guard() {
                llama_set_vram_draft_mode(ctx, false);
            }
        };

        const auto t_draft_0 = std::chrono::steady_clock::now();
        llama_batch draft_batch = llama_batch_init(1, 0, 1);
        llama_token cur_tok = id_last;
        const float p_min = params.p_min;
        bool decode_ok = true;
        int32_t steps_done = 0;

        {
            vram_draft_scope_guard guard(ctx_tgt);
            out_draft.reserve((size_t) n_draft_max);

            for (int32_t step = 0; step < n_draft_max; ++step) {
                common_batch_clear(draft_batch);
                common_batch_add(draft_batch, cur_tok, base_pos + (llama_pos) step, { draft_seq_id }, true);

                if (llama_decode(ctx_tgt, draft_batch) != 0) {
                    decode_ok = false;
                    break;
                }
                steps_done++;

                const float * logits = llama_get_logits_ith(ctx_tgt, 0);
                if (!logits) {
                    decode_ok = false;
                    break;
                }

                // Single-pass argmax + optional exact softmax peak probability for p_min gating.
                int32_t best_id = 0;
                float best_logit = logits[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    const float lv = logits[v];
                    if (lv > best_logit) {
                        best_logit = lv;
                        best_id = v;
                    }
                }
                if (!std::isfinite(best_logit)) {
                    decode_ok = false;
                    break;
                }

                if (p_min > 0.0f) {
                    double sum_exp = 0.0;
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        const float diff = logits[v] - best_logit;
                        if (diff > -20.0f) {
                            sum_exp += std::exp((double) diff);
                        }
                    }
                    const float p_max = sum_exp > 0.0 ? (float) (1.0 / sum_exp) : 0.0f;
                    if (p_max < p_min) {
                        early_stops_pmin++;
                        break;
                    }
                }

                const llama_token next_tok = (llama_token) best_id;
                out_draft.push_back(next_tok);
                cur_tok = next_tok;

                if (llama_token_is_eog(model, next_tok)) {
                    early_stops_eog++;
                    break;
                }
            }
        }
        const auto t_draft_1 = std::chrono::steady_clock::now();

        llama_batch_free(draft_batch);

        // Roll back ALL ephemeral draft KV/recurrent writes back to exact `base_pos`.
        if (saved_ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
            const auto r = llama_spec_ckpt_restore_ex(ctx_tgt, draft_seq_id, base_pos, -1);
            llama_spec_ckpt_discard_seq(ctx_tgt, draft_seq_id);
            if (r == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
                LOG_ERR("%s: failed to restore recurrent checkpoint after vram-draft rollback\n", __func__);
                out_draft.clear();
                return;
            }
        }
        // Always ensure any KV rows written at [base_pos, +inf) during drafting are removed.
        (void) llama_kv_cache_seq_rm(ctx_tgt, draft_seq_id, base_pos, -1);

        const auto t_rb_1 = std::chrono::steady_clock::now();
        rounds_attempted++;
        draft_steps_run  += (uint64_t) steps_done;
        prof_draft_ms    += std::chrono::duration<double, std::milli>(t_draft_1 - t_draft_0).count();
        prof_rollback_ms += std::chrono::duration<double, std::milli>(t_rb_1 - t_draft_1).count();

        if (!decode_ok) {
            out_draft.clear();
        }
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};
