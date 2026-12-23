#pragma once

#include "llama-fusespec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

// FuseSpec (arXiv:2612.37709) runtime state and single-pass fused verify+draft controller.
struct common_speculative_state_fusespec : public common_speculative_state {
    llama_context * ctx_tgt = nullptr;
    llama_fusespec_adapter * adapter = nullptr;
    bool ready = false;
    bool lora_attached = false;

    int32_t block_size   = 16;
    int32_t max_branches = 5;
    int32_t hidden_size  = 0;

    // Pending proposal prepared by the previous fused pass (for the next round)
    bool has_pending = false;
    bool pending_is_reused_tail = false;
    llama_token pending_root_token = LLAMA_TOKEN_NULL;
    llama_pos   pending_root_pos   = -1;
    std::vector<llama_token> pending_draft_tokens;              // x^2 .. x^{B_valid} (length B_valid - 1)
    std::vector<llama_fusespec_top_k_row> pending_top_k;        // length B_valid (index 0 = root slot, 1.. = draft slots)
    std::vector<float> pending_fused_hidden;                    // [B_valid * H]
    std::vector<float> pending_mv_probs;                        // length B_valid (index 0 = 1.0)
    std::vector<float> pending_draft_probs;                     // length B_valid (index 0 = 1.0)

    // Verified context ring buffer (up to mv_ctx_window = 32 rows) for the Micro-Verifier
    std::vector<float> ctx_fused_hidden;
    std::vector<float> ctx_tok_embd;
    int32_t ctx_rows = 0;

    // Online marginal fused-round latency calibrator (Appendix D.1)
    llama_fusespec_latency_calibrator latency_cal;

    // Telemetry
    uint64_t fused_rounds = 0;
    uint64_t full_successor_hits = 0;
    uint64_t reused_tail_hits = 0;
    uint64_t fallback_resets = 0;
    double   prof_soft_ms   = 0.0;
    double   prof_ckpt_ms   = 0.0;
    double   prof_decode_ms = 0.0;
    double   prof_sample_ms = 0.0;
    double   prof_post_ms   = 0.0;
    double   prof_commit_ms = 0.0;
    uint64_t prof_tot_batch = 0;
    uint64_t prof_tot_ver   = 0;
    uint64_t prof_tot_acc   = 0;

    common_speculative_state_fusespec(
            llama_context * ctx_tgt,
            const std::string & adapter_path,
            int32_t configured_max_branches)
        : common_speculative_state(COMMON_SPECULATIVE_TYPE_FUSESPEC)
        , ctx_tgt(ctx_tgt)
    {
        if (!ctx_tgt || adapter_path.empty()) {
            LOG_ERR("%s: FuseSpec requires a valid target context and --fusespec-adapter path\n", __func__);
            return;
        }
        llama_model * model = const_cast<llama_model *>(llama_get_model(ctx_tgt));
        adapter = llama_fusespec_adapter_init(model, adapter_path.c_str());
        if (!adapter) {
            LOG_ERR("%s: failed to load FuseSpec adapter '%s'\n", __func__, adapter_path.c_str());
            return;
        }
        if (llama_lora_adapter_set(ctx_tgt, llama_fusespec_adapter_get_lora(adapter), 1.0f) != 0) {
            LOG_ERR("%s: failed to attach FuseSpec row-gated LoRA adapter\n", __func__);
            llama_fusespec_adapter_free(adapter);
            adapter = nullptr;
            return;
        }
        lora_attached = true;
        block_size   = std::max(2, adapter->hparams.block_size);
        hidden_size  = adapter->hparams.hidden_size;
        max_branches = configured_max_branches > 0
            ? std::clamp(configured_max_branches, 1, LLAMA_FUSESPEC_MAX_BRANCHES)
            : std::clamp(adapter->hparams.max_branches, 1, LLAMA_FUSESPEC_MAX_BRANCHES);
        ready = true;
    }

    ~common_speculative_state_fusespec() override {
        if (fused_rounds > 0 && std::getenv("LLAMA_FUSESPEC_PROFILE")) {
            const double inv = 1.0 / (double) fused_rounds;
            LOG_INF("fusespec_profile: rounds=%llu avg_batch=%.1f avg_verify=%.2f avg_kstar=%.2f hits(full=%llu,reused=%llu,reset=%llu) | "
                    "ms/round: soft=%.2f ckpt=%.2f decode=%.2f sample=%.2f post=%.2f commit=%.2f\n",
                    (unsigned long long) fused_rounds,
                    (double) prof_tot_batch * inv,
                    (double) prof_tot_ver * inv,
                    (double) prof_tot_acc * inv,
                    (unsigned long long) full_successor_hits,
                    (unsigned long long) reused_tail_hits,
                    (unsigned long long) fallback_resets,
                    prof_soft_ms * inv,
                    prof_ckpt_ms * inv,
                    prof_decode_ms * inv,
                    prof_sample_ms * inv,
                    prof_post_ms * inv,
                    prof_commit_ms * inv);
        }
        if (ctx_tgt) {
            llama_set_fusespec_pass(ctx_tgt, nullptr);
            if (lora_attached && adapter) {
                llama_lora_adapter_remove(ctx_tgt, llama_fusespec_adapter_get_lora(adapter));
            }
        }
        if (adapter) {
            llama_fusespec_adapter_free(adapter);
            adapter = nullptr;
        }
    }

    void reset_sequence() {
        has_pending = false;
        pending_is_reused_tail = false;
        pending_root_token = LLAMA_TOKEN_NULL;
        pending_root_pos = -1;
        pending_draft_tokens.clear();
        pending_top_k.clear();
        pending_fused_hidden.clear();
        pending_mv_probs.clear();
        pending_draft_probs.clear();
        ctx_fused_hidden.clear();
        ctx_tok_embd.clear();
        ctx_rows = 0;
        latency_cal.reset();
    }

    void begin(const llama_tokens &) override {
        reset_sequence();
    }

    void draft(
            const common_params_speculative &,
            const llama_tokens &,
            llama_token,
            llama_tokens & out_draft) override {
        // FuseSpec runs directly inside common_speculative_run_round_fusespec (single fused pass).
        out_draft.clear();
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }

    void push_verified_ctx_rows(
            const float * h_final,
            const float * h_tap0,
            const llama_token * tokens,
            int32_t count) {
        if (!adapter || count <= 0 || !h_final || !tokens) return;
        const int32_t H = hidden_size;
        const int32_t max_w = std::max(0, adapter->hparams.mv_ctx_window);
        if (max_w == 0) return;

        std::vector<float> fused((size_t) H);
        std::vector<float> emb((size_t) H);
        for (int32_t i = 0; i < count; ++i) {
            const float * hf = h_final + (size_t) i * (size_t) H;
            const float * ht = h_tap0 ? (h_tap0 + (size_t) i * (size_t) H) : nullptr;
            llama_fusespec_fuse_tap(adapter->mv, hf, ht, H, fused.data());
            if (!llama_fusespec_get_cached_token_embd(*adapter, tokens[i], emb.data())) {
                std::fill(emb.begin(), emb.end(), 0.0f);
            }
            ctx_fused_hidden.insert(ctx_fused_hidden.end(), fused.begin(), fused.end());
            ctx_tok_embd.insert(ctx_tok_embd.end(), emb.begin(), emb.end());
            ctx_rows++;
        }
        if (ctx_rows > max_w) {
            const int32_t drop = ctx_rows - max_w;
            ctx_fused_hidden.erase(ctx_fused_hidden.begin(), ctx_fused_hidden.begin() + (size_t) drop * (size_t) H);
            ctx_tok_embd.erase(ctx_tok_embd.begin(), ctx_tok_embd.begin() + (size_t) drop * (size_t) H);
            ctx_rows = max_w;
        }
    }

    // Build next pending proposal from a slice of draft positions [0 .. len - 1]
    // where index 0 corresponds to authoritative token `root_token` at `root_pos`.
    void prepare_pending_from_branch(
            llama_token root_token,
            llama_pos root_pos,
            const std::vector<llama_fusespec_top_k_row> & slice_top_k,
            const float * slice_h_final,
            const float * slice_h_tap0,
            bool is_reused_tail) {
        const int32_t B_len = (int32_t) slice_top_k.size();
        const int32_t H = hidden_size;
        if (B_len < 2 || !slice_h_final) {
            has_pending = false;
            return;
        }

        pending_root_token = root_token;
        pending_root_pos   = root_pos;
        pending_is_reused_tail = is_reused_tail;
        pending_top_k = slice_top_k;
        pending_draft_tokens.resize((size_t) (B_len - 1));
        pending_fused_hidden.resize((size_t) B_len * (size_t) H);
        pending_draft_probs.assign((size_t) B_len, 1.0f);

        std::vector<float> draft_tok_embds((size_t) B_len * (size_t) H, 0.0f);
        std::vector<float> prev_emb((size_t) H, 0.0f);
        std::vector<float> scores, probs;

        // Position 0 is authoritative root_token
        llama_fusespec_fuse_tap(adapter->mv, slice_h_final, slice_h_tap0, H, pending_fused_hidden.data());
        if (llama_fusespec_get_cached_token_embd(*adapter, root_token, prev_emb.data())) {
            std::memcpy(draft_tok_embds.data(), prev_emb.data(), (size_t) H * sizeof(float));
        }

        // Sequential left-to-right Bigram Correction Head (Eq. 10) for positions 1 .. B_len - 1
        llama_token prev_tok = root_token;
        for (int32_t j = 1; j < B_len; ++j) {
            const float * hf = slice_h_final + (size_t) j * (size_t) H;
            const float * ht = slice_h_tap0 ? (slice_h_tap0 + (size_t) j * (size_t) H) : nullptr;
            llama_fusespec_fuse_tap(adapter->mv, hf, ht, H, pending_fused_hidden.data() + (size_t) j * (size_t) H);

            llama_fusespec_bigram_score_row(*adapter, hf, prev_emb.data(), slice_top_k[(size_t) j], scores, probs);
            int32_t best_idx = 0;
            float best_p = -1.0f;
            for (int32_t c = 0; c < (int32_t) probs.size(); ++c) {
                if (probs[(size_t) c] > best_p) {
                    best_p = probs[(size_t) c];
                    best_idx = c;
                }
            }
            const llama_token chosen = slice_top_k[(size_t) j].ids[(size_t) best_idx];
            pending_draft_tokens[(size_t) (j - 1)] = chosen;
            pending_draft_probs[(size_t) j] = std::max(1e-6f, best_p);
            prev_tok = chosen;
            if (!llama_fusespec_get_cached_token_embd(*adapter, prev_tok, prev_emb.data())) {
                std::fill(prev_emb.begin(), prev_emb.end(), 0.0f);
            }
            std::memcpy(draft_tok_embds.data() + (size_t) j * (size_t) H, prev_emb.data(), (size_t) H * sizeof(float));
        }

        // Run 4-layer Micro-Verifier (Eq. 11) on [ctx_rows | B_len draft rows]
        llama_fusespec_micro_verify(
                *adapter,
                ctx_rows > 0 ? ctx_fused_hidden.data() : nullptr,
                ctx_rows > 0 ? ctx_tok_embd.data() : nullptr,
                ctx_rows,
                pending_fused_hidden.data(),
                draft_tok_embds.data(),
                B_len,
                pending_mv_probs);
        if (!pending_mv_probs.empty()) {
            pending_mv_probs[0] = 1.0f; // authoritative root token always accepted (S_1 = 1)
        }
        has_pending = true;
    }
};

static common_speculative_round_result common_speculative_run_round_fusespec(
        common_speculative * spec,
        common_speculative_state_fusespec * fs,
        llama_model * model,
        llama_context * ctx,
        common_sampler * sampler,
        llama_context * ctx_guidance,
        const common_params_speculative & params,
        const common_params_sampling & sparams,
        llama_seq_id seq_id,
        llama_pos n_past,
        int n_predict_budget,
        bool have_carry,
        llama_token carry_token) {
    common_speculative_round_result result;
    if (!fs || !fs->ready || !fs->adapter || n_predict_budget == 1) {
        return result;
    }

    const int32_t n_ctx   = (int32_t) llama_n_ctx(ctx);
    const int32_t n_batch = (int32_t) llama_n_batch(ctx);
    const int32_t n_vocab = llama_n_vocab(model);
    const int32_t H       = fs->hidden_size;
    const int32_t B       = std::min<int32_t>(fs->block_size, std::max<int32_t>(2, params.n_max));

    int32_t max_usable_verify = std::min<int32_t>(B, n_ctx - (int32_t) n_past - 2);
    if (n_predict_budget >= 0) {
        max_usable_verify = std::min<int32_t>(max_usable_verify, n_predict_budget - 1);
    }
    if (max_usable_verify < 1 || n_batch < B + 1) {
        return result;
    }

    result.attempted = true;
    result.sampled_before_from_carry = have_carry;
    if (have_carry) {
        result.sampled_before = carry_token;
    } else {
        result.sampled_before = common_sampler_sample_legacy(sampler, ctx, ctx_guidance);
        common_sampler_accept(sampler, ctx, result.sampled_before, true);
    }
    result.sampled_before_ready = true;

    // Validate whether pending proposal matches current authoritative token and position
    const bool use_pending =
        fs->has_pending &&
        fs->pending_root_token == result.sampled_before &&
        fs->pending_root_pos == n_past &&
        !fs->pending_draft_tokens.empty();

    std::vector<llama_token> verify_tokens;
    std::vector<int32_t> selected_k;
    int32_t n_verify = 1;

    if (!use_pending) {
        // Cold-start round: verify 1 authoritative token + prepare 1 fresh B-token draft rooted at k_hat=1.
        verify_tokens = { result.sampled_before };
        selected_k = { 1 };
        n_verify = 1;
    } else {
        const int32_t B_valid = std::min<int32_t>(max_usable_verify, (int32_t) fs->pending_draft_tokens.size() + 1);
        const int32_t max_m_by_batch = std::max<int32_t>(1, (n_batch - B_valid) / B);
        const int32_t m_cap = std::min<int32_t>(fs->max_branches, max_m_by_batch);

        std::vector<float> mv_slice(fs->pending_mv_probs.begin(), fs->pending_mv_probs.begin() + B_valid);
        std::vector<float> dp_slice(fs->pending_draft_probs.begin(), fs->pending_draft_probs.begin() + B_valid);
        const float gamma_t = fs->latency_cal.gamma(B_valid);
        const float moe_lat_ratio = (llama_n_expert(model) >= 32) ? 0.22f : 0.0f;
        const auto policy = llama_fusespec_select_prefixes_dp(
                mv_slice, dp_slice, m_cap, gamma_t, fs->pending_is_reused_tail,
                moe_lat_ratio, B);

        selected_k = policy.selected_k;
        if (selected_k.empty()) {
            selected_k = { 1 };
        }
        // Cap verification horizon at k_hat_M (Algorithm 1 line 8 & Appendix D.1)
        n_verify = std::clamp<int32_t>(selected_k.back(), 1, B_valid);
        verify_tokens.reserve((size_t) n_verify);
        verify_tokens.push_back(result.sampled_before);
        for (int32_t i = 0; i < n_verify - 1; ++i) {
            verify_tokens.push_back(fs->pending_draft_tokens[(size_t) i]);
        }
    }

    const int32_t M = (int32_t) selected_k.size();
    const int32_t n_draft_rows = M * B;
    const int32_t total_tokens = n_verify + n_draft_rows;
    if (total_tokens > n_batch || n_past + n_verify + B >= n_ctx) {
        fs->has_pending = false;
        return result;
    }

    const auto tp0 = std::chrono::steady_clock::now();
    // Build draft query embeddings [M * B * H]:
    // Overlapping positions k_hat_b < j <= B_valid reuse soft top-64 draft embeddings (Eq. 16);
    // fresh positions j > B_valid use the learned [MASK] embedding.
    std::vector<float> draft_embd((size_t) n_draft_rows * (size_t) H, 0.0f);
    const int32_t top_m = fs->adapter->hparams.soft_embd_top_k;
    for (int32_t b = 0; b < M; ++b) {
        const int32_t k_hat = selected_k[(size_t) b];
        for (int32_t r = 0; r < B; ++r) {
            float * dst_row = draft_embd.data() + ((size_t) b * (size_t) B + (size_t) r) * (size_t) H;
            const int32_t rel_j = k_hat + r; // 0-indexed relative to root_pos (pending_top_k[rel_j])
            if (use_pending && rel_j < (int32_t) fs->pending_top_k.size()) {
                llama_fusespec_build_soft_embd(*fs->adapter, fs->pending_top_k[(size_t) rel_j], top_m, dst_row);
            } else if ((int32_t) fs->adapter->mask_embd.size() == H) {
                std::memcpy(dst_row, fs->adapter->mask_embd.data(), (size_t) H * sizeof(float));
            }
        }
    }
    const auto tp1 = std::chrono::steady_clock::now();

    // Snapshot recurrent/hybrid checkpoint before fused pass when needed
    if (common_speculative_needs_checkpoint(model)) {
        if (!common_speculative_before_draft(
                spec, model, ctx, sampler, sparams, seq_id, n_past,
                result.sampled_before, n_verify, params.spec_ckpt_mode)) {
            fs->has_pending = false;
            return result;
        }
    }
    const auto tp2 = std::chrono::steady_clock::now();

    // Construct packed fused batch: [verify_tokens (0..n_verify-1) | M branches x B draft queries]
    llama_batch fused_batch = llama_batch_init(total_tokens, 0, 1);
    std::vector<int> verify_indices;
    verify_indices.reserve((size_t) n_verify);
    for (int32_t i = 0; i < n_verify; ++i) {
        common_batch_add(fused_batch, verify_tokens[(size_t) i], n_past + (llama_pos) i, { seq_id }, true);
        verify_indices.push_back(i);
    }
    const llama_token placeholder_tok = llama_token_bos(model) >= 0 ? llama_token_bos(model) : 0;
    for (int32_t b = 0; b < M; ++b) {
        const int32_t k_hat = selected_k[(size_t) b];
        for (int32_t r = 0; r < B; ++r) {
            common_batch_add(fused_batch, placeholder_tok, n_past + (llama_pos) (k_hat + r), { seq_id }, true);
        }
    }

    // Arm FuseSpec pass state (row-gated LoRA + structured mask + GDN/PLE branching + tap capture)
    llama_fusespec_pass pass = {};
    pass.active        = true;
    pass.n_verify      = n_verify;
    pass.block_size    = B;
    pass.n_branches    = M;
    for (int32_t b = 0; b < M; ++b) {
        pass.branch_k[b] = selected_k[(size_t) b];
    }
    pass.draft_adapter = llama_fusespec_adapter_get_lora(fs->adapter);
    pass.draft_embd    = draft_embd.data();
    pass.capture_taps  = true;
    pass.tap_layer     = fs->adapter->hparams.tap_layer;
    llama_set_fusespec_pass(ctx, &pass);

    const auto t0 = std::chrono::steady_clock::now();
    const int dec_rc = llama_decode(ctx, fused_batch);
    const auto t1 = std::chrono::steady_clock::now();
    llama_set_fusespec_pass(ctx, nullptr);

    if (dec_rc != 0) {
        if (spec != nullptr) spec->checkpoint.clear();
        llama_batch_free(fused_batch);
        fs->has_pending = false;
        result.failed = true;
        result.error = "FuseSpec fused decode failed";
        return result;
    }

    const float round_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    fs->latency_cal.observe(M, round_ms);
    fs->fused_rounds++;
    fs->prof_soft_ms   += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    fs->prof_ckpt_ms   += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    fs->prof_decode_ms += (double) round_ms;
    fs->prof_tot_batch += (uint64_t) total_tokens;
    fs->prof_tot_ver   += (uint64_t) n_verify;

    // Exact target verification over verify_tokens[1 .. n_verify - 1]
    std::vector<llama_token> draft_to_verify;
    if (n_verify > 1) {
        draft_to_verify.assign(verify_tokens.begin() + 1, verify_tokens.end());
    }
    std::vector<llama_token> ids;
    try {
        ids = common_sampler_sample_and_accept_n(sampler, ctx, verify_indices, draft_to_verify);
    } catch (const std::exception & e) {
        if (spec != nullptr) spec->checkpoint.clear();
        llama_batch_free(fused_batch);
        fs->has_pending = false;
        result.failed = true;
        result.error = e.what();
        return result;
    }

    const int32_t k_star = (int32_t) ids.size(); // 1 <= k_star <= n_verify
    const auto tp3 = std::chrono::steady_clock::now();
    fs->prof_sample_ms += std::chrono::duration<double, std::milli>(tp3 - t1).count();
    fs->prof_tot_acc   += (uint64_t) k_star;

    // Extract captured tap0 h^(0) and final hidden h^(L) BEFORE cleanup/next decode
    int32_t tap0_rows = 0, tap0_d = 0;
    int32_t fh_rows = 0, fh_d = 0;
    const float * tap0_ptr = llama_fusespec_get_tap0(ctx, &tap0_rows, &tap0_d);
    const float * fh_ptr   = llama_fusespec_get_final_hidden(ctx, &fh_rows, &fh_d);

    // Update Micro-Verifier verified-context window with accepted verification tokens [0..k_star-1]
    if (fh_ptr && fh_rows >= k_star && fh_d == H) {
        fs->push_verified_ctx_rows(
                fh_ptr,
                (tap0_ptr && tap0_rows >= k_star && tap0_d == H) ? tap0_ptr : nullptr,
                verify_tokens.data(),
                k_star);
    }

    // Continuation selection (Algorithm 1 lines 10-11): find longest compatible prepared branch k_dagger <= k_star
    int32_t best_branch = -1;
    int32_t k_dagger = 0;
    for (int32_t b = 0; b < M; ++b) {
        if (selected_k[(size_t) b] <= k_star && selected_k[(size_t) b] > k_dagger) {
            k_dagger = selected_k[(size_t) b];
            best_branch = b;
        }
    }

    const llama_token next_root_tok = ids.back();
    const llama_pos   next_root_pos = n_past + (llama_pos) k_star;

    if (best_branch >= 0 && fh_ptr && fh_rows >= total_tokens && fh_d == H) {
        const int32_t shift = k_star - k_dagger; // 0 => full successor; >0 => corrected reused tail
        const int32_t remain = B - shift;
        const int32_t min_reused = std::min<int32_t>(B, std::max<int32_t>(2, fs->max_branches));
        if (shift == 0 || remain >= min_reused) {
            const int32_t branch_off = n_verify + best_branch * B + shift;
            std::vector<llama_fusespec_top_k_row> slice_tk;
            slice_tk.reserve((size_t) remain);
            const int32_t top_k = fs->adapter->hparams.bigram_top_k;
            for (int32_t j = 0; j < remain; ++j) {
                const float * row_logits = llama_get_logits_ith(ctx, branch_off + j);
                slice_tk.push_back(llama_fusespec_extract_top_k(row_logits, n_vocab, top_k));
            }
            const float * slice_fh = fh_ptr + (size_t) branch_off * (size_t) H;
            const float * slice_t0 = (tap0_ptr && tap0_rows >= total_tokens && tap0_d == H)
                ? (tap0_ptr + (size_t) branch_off * (size_t) H) : nullptr;
            fs->prepare_pending_from_branch(next_root_tok, next_root_pos, slice_tk, slice_fh, slice_t0, shift > 0);
            if (shift == 0) fs->full_successor_hits++;
            else fs->reused_tail_hits++;
        } else {
            fs->has_pending = false;
            fs->fallback_resets++;
        }
    } else {
        fs->has_pending = false;
        fs->fallback_resets++;
    }

    const auto tp4 = std::chrono::steady_clock::now();
    fs->prof_post_ms += std::chrono::duration<double, std::milli>(tp4 - tp3).count();

    // Remove ALL ephemeral drafting KV cells and any rejected verify cells [k_star..n_verify-1]
    llama_fusespec_kv_cleanup(ctx, seq_id, k_star);

    // Commit speculative checkpoint / recurrent rollback cleanly
    std::vector<int32_t> accepted_output_indices(verify_indices.begin(), verify_indices.begin() + k_star);
    if (!common_speculative_commit(
            spec, ctx, sampler, seq_id, result.sampled_before, ids,
            n_verify - 1, n_past + 1, accepted_output_indices)) {
        llama_batch_free(fused_batch);
        result.failed = true;
        result.error = "FuseSpec speculative commit failed";
        return result;
    }
    const auto tp5 = std::chrono::steady_clock::now();
    fs->prof_commit_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();

    // Record metrics on the FuseSpec stage
    fs->n_call_draft++;
    fs->n_call_accept++;
    fs->n_gen_drafts++;
    fs->n_gen_tokens += (uint64_t) std::max(0, n_verify - 1);
    fs->n_acc_tokens += (uint64_t) std::max(0, k_star - 1);
    if (k_star > 1) fs->n_acc_drafts++;

    llama_batch_free(fused_batch);
    result.ids = std::move(ids);
    result.used_speculative = true;
    return result;
}
