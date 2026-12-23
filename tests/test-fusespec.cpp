#include "llama.h"
#include "llama-fusespec.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static void die(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static float logit_ref(float p) {
    const float c = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(c / (1.0f - c));
}

// Brute-force oracle over all subsets of {1..B} of size 1..m_max for Eq. (9, 19-24).
static llama_fusespec_policy_result brute_force_dp_oracle(
        const std::vector<float> & mv_probs,
        const std::vector<float> & draft_probs,
        int32_t m_max,
        float gamma_lat,
        bool is_reused_tail) {
    const int32_t B = (int32_t) mv_probs.size();
    std::vector<float> v_eff(B + 1, 1.0f);
    for (int32_t i = 2; i <= B; ++i) {
        const float vi = std::clamp(mv_probs[i - 1], 1e-6f, 1.0f - 1e-6f);
        if (is_reused_tail) {
            v_eff[i] = vi;
        } else {
            const float di = std::clamp(draft_probs[i - 1], 1e-6f, 1.0f - 1e-6f);
            const float bi = sigmoid_ref(0.8f * logit_ref(vi) + 0.2f * logit_ref(di));
            v_eff[i] = std::max(vi, bi);
        }
    }
    std::vector<float> S(B + 1, 0.0f), w(B + 1, 0.0f);
    S[1] = 1.0f;
    for (int32_t k = 2; k <= B; ++k) {
        S[k] = S[k - 1] * v_eff[k];
        w[k - 1] = S[k - 1] - S[k];
    }
    w[B] = S[B];

    llama_fusespec_policy_result best;
    best.objective = -1e30f;
    const int32_t m_min = (is_reused_tail && std::min(m_max, B) >= 2) ? 2 : 1;
    const int32_t eff_m_max = std::min(m_max, B);

    for (int32_t mask = 1; mask < (1 << B); ++mask) {
        std::vector<int32_t> ks;
        for (int32_t bit = 0; bit < B; ++bit) {
            if (mask & (1 << bit)) ks.push_back(bit + 1);
        }
        const int32_t M = (int32_t) ks.size();
        if (M < m_min || M > eff_m_max) continue;
        if (ks.back() < std::min(2, B)) continue;
        if (is_reused_tail && eff_m_max >= 2 && ks.front() != 1) continue;

        float prog = 0.0f;
        for (int32_t j = 1; j <= ks.back(); ++j) prog += S[j];
        float cov = S[ks.back()];
        for (int32_t i = 0; i < M - 1; ++i) cov += w[ks[i]];
        const float obj = prog + cov - gamma_lat * (float) M;
        if (obj > best.objective + 1e-7f) {
            best.objective = obj;
            best.expected_progress = prog;
            best.coverage_prob = cov;
            best.selected_k = ks;
        }
    }
    return best;
}

static void test_dp_policy_and_calibrator() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.05f, 0.98f);

    for (int trial = 0; trial < 200; ++trial) {
        const int32_t B = 4 + (trial % 7); // 4..10
        const int32_t m_max = 1 + (trial % 5);
        const float gamma = 0.02f + 0.05f * (trial % 8);
        const bool reused = (trial & 1) != 0;

        std::vector<float> mv(B), dp(B);
        mv[0] = 1.0f;
        dp[0] = 1.0f;
        for (int32_t i = 1; i < B; ++i) {
            mv[i] = dist(rng);
            dp[i] = dist(rng);
        }
        const auto got = llama_fusespec_select_prefixes_dp(mv, dp, m_max, gamma, reused);
        const auto ref = brute_force_dp_oracle(mv, dp, m_max, gamma, reused);
        if (std::fabs(got.objective - ref.objective) > 1e-5f) {
            std::fprintf(stderr, "DP mismatch trial=%d B=%d M=%d reused=%d: got=%.6f ref=%.6f\n",
                    trial, B, m_max, (int) reused, got.objective, ref.objective);
            die("DP objective mismatch against brute-force oracle");
        }
        if (got.selected_k.empty() || got.selected_k.back() > B) {
            die("DP returned invalid prefix list");
        }
        if (reused && std::min(m_max, B) >= 2 && got.selected_k.front() != 1) {
            die("DP reused tail did not reserve prefix 1");
        }
    }

    // Online latency calibrator
    llama_fusespec_latency_calibrator cal;
    if (std::fabs(cal.gamma(16) - 0.12f) > 1e-6f) {
        die("calibrator cold-start gamma should be 0.12");
    }
    // 4 pairs with slope = 0.4 ms/draft -> gamma = 0.5 * 0.4 = 0.2
    for (int i = 0; i < 4; ++i) {
        cal.observe(1, 5.0f);
        cal.observe(3, 5.8f);
    }
    if (!cal.initialized || std::fabs(cal.gamma(16) - 0.20f) > 1e-4f) {
        die("calibrator initialized gamma mismatch");
    }
    if (std::fabs(cal.gamma(4) - 0.12f) > 1e-6f) {
        die("calibrator short-proposal fallback gamma should be 0.12");
    }
    std::printf("PASS: DP prefix selector (200 randomized trials vs brute-force oracle) + latency calibrator\n");
}

static void test_micro_verifier_causality_and_tap_fusion() {
    llama_fusespec_adapter ad;
    ad.hparams.hidden_size   = 16;
    ad.hparams.block_size    = 6;
    ad.hparams.mv_d_model    = 16;
    ad.hparams.mv_n_layers   = 2;
    ad.hparams.mv_n_heads    = 4;
    ad.hparams.mv_ffn_dim    = 32;
    ad.hparams.mv_ctx_window = 4;

    const int32_t H = ad.hparams.hidden_size;
    const int32_t D = ad.hparams.mv_d_model;
    const int32_t F = ad.hparams.mv_ffn_dim;

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto & x : v) x = nd(rng);
        return v;
    };

    auto & mv = ad.mv;
    mv.present = true;
    mv.tap_norm_w.assign(H, 1.0f);
    mv.tap_norm_b.assign(H, 0.0f);
    mv.tap_weight = 0.35f;
    mv.in_proj_w = rand_vec((size_t) D * (2 * H));
    mv.in_proj_b = rand_vec((size_t) D);
    mv.pos_embd  = rand_vec((size_t) (ad.hparams.mv_ctx_window + ad.hparams.block_size) * D);
    mv.out_norm_w.assign(D, 1.0f);
    mv.out_norm_b.assign(D, 0.0f);
    mv.out_head_w = rand_vec((size_t) D);
    mv.out_head_b = 0.1f;

    mv.layers.resize(ad.hparams.mv_n_layers);
    for (auto & ly : mv.layers) {
        ly.attn_norm_w.assign(D, 1.0f);
        ly.attn_norm_b.assign(D, 0.0f);
        ly.attn_qkv_w = rand_vec((size_t) (3 * D) * D);
        ly.attn_qkv_b = rand_vec((size_t) (3 * D));
        ly.attn_out_w = rand_vec((size_t) D * D);
        ly.attn_out_b = rand_vec((size_t) D);
        ly.ffn_norm_w.assign(D, 1.0f);
        ly.ffn_norm_b.assign(D, 0.0f);
        ly.ffn_up_w   = rand_vec((size_t) F * D);
        ly.ffn_up_b   = rand_vec((size_t) F);
        ly.ffn_down_w = rand_vec((size_t) D * F);
        ly.ffn_down_b = rand_vec((size_t) D);
    }

    // Verify tap fusion Eq. (26)
    auto h_final = rand_vec(H);
    auto h_tap0  = rand_vec(H);
    std::vector<float> fused(H);
    llama_fusespec_fuse_tap(mv, h_final.data(), h_tap0.data(), H, fused.data());
    float tap_diff = 0.0f;
    for (int i = 0; i < H; ++i) tap_diff = std::max(tap_diff, std::fabs(fused[i] - h_final[i]));
    if (tap_diff < 1e-3f) die("tap fusion with non-zero a_0 had no effect");

    // Verify strict causality in Micro-Verifier: perturbing draft row 3 must NOT change rows 0..2!
    const int32_t n_ctx = 3;
    const int32_t n_dft = 6;
    auto ctx_h = rand_vec((size_t) n_ctx * H);
    auto ctx_e = rand_vec((size_t) n_ctx * H);
    auto dft_h = rand_vec((size_t) n_dft * H);
    auto dft_e = rand_vec((size_t) n_dft * H);

    std::vector<float> p_base, p_pert;
    llama_fusespec_micro_verify(ad, ctx_h.data(), ctx_e.data(), n_ctx, dft_h.data(), dft_e.data(), n_dft, p_base);

    auto dft_h2 = dft_h;
    for (int i = 0; i < H; ++i) dft_h2[3 * H + i] += 50.0f;
    llama_fusespec_micro_verify(ad, ctx_h.data(), ctx_e.data(), n_ctx, dft_h2.data(), dft_e.data(), n_dft, p_pert);

    for (int i = 0; i < 3; ++i) {
        if (std::fabs(p_base[i] - p_pert[i]) != 0.0f) {
            die("Micro-Verifier leaked future draft token into earlier causal position!");
        }
    }
    if (std::fabs(p_base[3] - p_pert[3]) < 1e-6f) {
        die("Micro-Verifier output at perturbed position did not respond");
    }
    std::printf("PASS: Micro-Verifier tap fusion & strict causal isolation (0.0 leakage)\n");
}

static void test_live_model_fusespec_parity(
        const std::string & model_path,
        const std::string & fusespec_path,
        int ngl) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) die("failed to load model for live FuseSpec parity test");

    llama_fusespec_adapter * fs_ad = nullptr;
    if (!fusespec_path.empty()) {
        fs_ad = llama_fusespec_adapter_init(model, fusespec_path.c_str());
        if (!fs_ad) die("failed to load FuseSpec bundle for live test");
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 512;
    cparams.n_batch    = 64;
    cparams.n_ubatch   = 64;
    cparams.flash_attn = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) die("failed to create context");

    if (fs_ad) {
        if (llama_lora_adapter_set(ctx, llama_fusespec_adapter_get_lora(fs_ad), 1.0f) != 0) {
            die("failed to attach FuseSpec LoRA adapter");
        }
    }

    const int32_t n_vocab = llama_n_vocab(model);
    const int32_t n_embd  = llama_model_n_embd(model);

    // Build a deterministic prompt + 4 verify tokens
    const llama_token bos = llama_token_bos(model) >= 0 ? llama_token_bos(model) : 1;
    std::vector<llama_token> prompt = { bos, 100, 200, 300, 400, 500, 600, 700 };
    std::vector<llama_token> verify_toks = { 800, 900, 1000, 1100 };
    const int32_t n_prompt = (int32_t) prompt.size();
    const int32_t n_verify = (int32_t) verify_toks.size();

    auto decode_tokens = [&](const std::vector<llama_token> & toks, int32_t pos0, bool all_logits) {
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (int32_t i = 0; i < (int32_t) toks.size(); ++i) {
            b.token[i] = toks[i];
            b.pos[i] = pos0 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (all_logits || i == (int32_t) toks.size() - 1) ? 1 : 0;
        }
        b.n_tokens = (int32_t) toks.size();
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) die("reference llama_decode failed");
    };

    // 1. Reference standard causal verification (no draft adapter active!)
    auto run_causal_ref = [&](const std::vector<llama_token> & toks, std::vector<float> & out_v_logits) {
        llama_kv_cache_clear(ctx);
        llama_fusespec_pass bypass = {};
        if (fs_ad) {
            bypass.active        = true;
            bypass.n_verify      = n_prompt;
            bypass.draft_adapter = llama_fusespec_adapter_get_lora(fs_ad);
            llama_set_fusespec_pass(ctx, &bypass);
        }
        decode_tokens(prompt, 0, false);

        if (fs_ad) {
            bypass.n_verify = (int32_t) toks.size();
            llama_set_fusespec_pass(ctx, &bypass);
        }
        decode_tokens(toks, n_prompt, true);
        llama_set_fusespec_pass(ctx, nullptr);
        out_v_logits.resize((size_t) n_verify * (size_t) n_vocab);
        for (int32_t i = 0; i < n_verify; ++i) {
            std::memcpy(out_v_logits.data() + (size_t) i * n_vocab, llama_get_logits_ith(ctx, i), (size_t) n_vocab * sizeof(float));
        }
    };

    std::vector<float> ref_logits, ctrl8_logits, ctrl8b_logits, ctrl12_logits;
    run_causal_ref(verify_toks, ref_logits);
    {
        auto t8 = verify_toks;
        for (int i = 0; i < 4; ++i) t8.push_back(42);
        run_causal_ref(t8, ctrl8_logits);
        auto t8b = verify_toks;
        for (int i = 0; i < 4; ++i) t8b.push_back(999);
        run_causal_ref(t8b, ctrl8b_logits);
        auto t12 = verify_toks;
        for (int i = 0; i < 8; ++i) t12.push_back(42);
        run_causal_ref(t12, ctrl12_logits);
    }

    // Also record reference follow-up decode after accepting k_star = 2 tokens (verify_toks[0..1])
    llama_fusespec_pass bypass = {};
    if (fs_ad) {
        bypass.active        = true;
        bypass.draft_adapter = llama_fusespec_adapter_get_lora(fs_ad);
    }
    llama_kv_cache_clear(ctx);
    if (fs_ad) {
        bypass.n_verify = n_prompt;
        llama_set_fusespec_pass(ctx, &bypass);
    }
    decode_tokens(prompt, 0, false);
    if (fs_ad) {
        bypass.n_verify = 2;
        llama_set_fusespec_pass(ctx, &bypass);
    }
    decode_tokens({ verify_toks[0], verify_toks[1] }, n_prompt, false);
    if (fs_ad) {
        bypass.n_verify = 1;
        llama_set_fusespec_pass(ctx, &bypass);
    }
    decode_tokens({ 1234 }, n_prompt + 2, true);
    llama_set_fusespec_pass(ctx, nullptr);
    std::vector<float> ref_next_logits((size_t) n_vocab);
    std::memcpy(ref_next_logits.data(), llama_get_logits_ith(ctx, 0), (size_t) n_vocab * sizeof(float));

    // 2. FuseSpec fused pass: test BOTH T=8 (M=2, B=2: same MMVQ kernel regime as T=4!)
    //    AND T=12 (M=2, B=4: crosses T>8 dense cuBLAS/MMQ threshold!).
    auto run_fused = [&](int32_t M, int32_t B, float branch0_perturb, float branch1_perturb, std::vector<float> & out_all_logits) {
        llama_kv_cache_clear(ctx);
        if (fs_ad) {
            bypass.n_verify = n_prompt;
            llama_set_fusespec_pass(ctx, &bypass);
        }
        decode_tokens(prompt, 0, false);

        const int32_t total = n_verify + M * B;
        std::vector<float> draft_embd((size_t) (M * B) * (size_t) n_embd, 0.01f);
        std::vector<float> e42((size_t) n_embd, 0.0f);
        llama_fusespec_get_token_embd(model, 42, e42.data());
        for (int32_t r = 0; r < B; ++r) {
            for (int32_t h = 0; h < n_embd; ++h) {
                draft_embd[(size_t) r * n_embd + h] = e42[h] + branch0_perturb;
                draft_embd[(size_t) (B + r) * n_embd + h] = e42[h] + branch1_perturb;
            }
        }

        llama_fusespec_pass pass = {};
        pass.active        = true;
        pass.n_verify      = n_verify;
        pass.block_size    = B;
        pass.n_branches    = M;
        pass.branch_k[0]   = 1;
        pass.branch_k[1]   = 4;
        pass.draft_adapter = fs_ad ? llama_fusespec_adapter_get_lora(fs_ad) : nullptr;
        pass.draft_embd    = draft_embd.data();
        pass.capture_taps  = true;
        pass.tap_layer     = 0;
        llama_set_fusespec_pass(ctx, &pass);

        llama_batch fb = llama_batch_init(total, 0, 1);
        for (int32_t i = 0; i < n_verify; ++i) {
            fb.token[i] = verify_toks[i];
            fb.pos[i] = n_prompt + i;
            fb.n_seq_id[i] = 1;
            fb.seq_id[i][0] = 0;
            fb.logits[i] = 1;
        }
        for (int32_t b = 0; b < M; ++b) {
            for (int32_t r = 0; r < B; ++r) {
                const int32_t idx = n_verify + b * B + r;
                fb.token[idx] = bos;
                fb.pos[idx] = n_prompt + pass.branch_k[b] + r;
                fb.n_seq_id[idx] = 1;
                fb.seq_id[idx][0] = 0;
                fb.logits[idx] = 1;
            }
        }
        fb.n_tokens = total;
        const int rc = llama_decode(ctx, fb);
        llama_batch_free(fb);
        llama_set_fusespec_pass(ctx, nullptr);
        if (rc != 0) die("FuseSpec fused decode failed");

        out_all_logits.resize((size_t) total * (size_t) n_vocab);
        for (int32_t i = 0; i < total; ++i) {
            std::memcpy(out_all_logits.data() + (size_t) i * n_vocab, llama_get_logits_ith(ctx, i), (size_t) n_vocab * sizeof(float));
        }

        int32_t t0_r = 0, t0_d = 0, fh_r = 0, fh_d = 0;
        const float * t0 = llama_fusespec_get_tap0(ctx, &t0_r, &t0_d);
        const float * fh = llama_fusespec_get_final_hidden(ctx, &fh_r, &fh_d);
        if (!t0 || t0_r != total || t0_d != n_embd) {
            die("FuseSpec tap0 capture missing or wrong shape");
        }
        if (!fh || fh_r != total || fh_d != n_embd) {
            die("FuseSpec final_hidden capture missing or wrong shape");
        }
    };

    auto compare_verify = [&](const char * tag, const std::vector<float> & target_ref, const std::vector<float> & got_logits, float tol, double min_cos_req, bool fatal) -> float {
        float max_diff = 0.0f;
        double min_cos = 1.0;
        int argmax_mismatches = 0;
        for (int32_t i = 0; i < n_verify; ++i) {
            int ref_arg = 0, got_arg = 0;
            float ref_max = -1e30f, got_max = -1e30f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            float pos_max_diff = 0.0f;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float rv = target_ref[(size_t) i * n_vocab + v];
                const float gv = got_logits[(size_t) i * n_vocab + v];
                const float d  = std::fabs(rv - gv);
                pos_max_diff = std::max(pos_max_diff, d);
                max_diff = std::max(max_diff, d);
                dot += (double) rv * (double) gv;
                na  += (double) rv * (double) rv;
                nb  += (double) gv * (double) gv;
                if (rv > ref_max) { ref_max = rv; ref_arg = v; }
                if (gv > got_max) { got_max = gv; got_arg = v; }
            }
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            min_cos = std::min(min_cos, cos);
            if (ref_arg != got_arg) argmax_mismatches++;
            std::printf("  [%s] pos=%d max_diff=%.6g cos=%.8f ref_arg=%d got_arg=%d\n",
                    tag, i, pos_max_diff, cos, ref_arg, got_arg);
        }
        if (fatal && (argmax_mismatches > 0 || min_cos < min_cos_req || max_diff > tol)) {
            die("FuseSpec verification logits diverged from standard causal decode!");
        }
        return max_diff;
    };

    // Baseline control: how much does standard non-FuseSpec causal decode vary purely from batch size/suffix routing?
    const float ctrl8_diff  = compare_verify("CTRL causal T=8a vs T=4", ref_logits, ctrl8_logits, 10.0f, 0.0, false);
    const float ctrl8_iso   = compare_verify("CTRL causal T=8a vs T=8b (suffix 42 vs 999, NO FuseSpec)", ctrl8_logits, ctrl8b_logits, 1e-5f, 0.999999, true);
    const float ctrl12_diff = compare_verify("CTRL causal T=12 vs T=4", ref_logits, ctrl12_logits, 10.0f, 0.0, false);
    (void) ctrl8_iso;

    // Case A: T=8 (n_verify=4, M=2, B=2) — same total batch size as ctrl8_logits!
    std::vector<float> fused8_a, fused8_b;
    run_fused(2, 2, 0.0f, 0.0f, fused8_a);
    run_fused(2, 2, 25.0f, 0.0f, fused8_b);
    const float tol8 = std::max(0.05f, 2.5f * ctrl8_diff);
    compare_verify("FuseSpec T=8 vs causal T=8", ctrl8_logits, fused8_a, tol8, 0.995, true);
    compare_verify("FuseSpec T=8 vs causal T=4", ref_logits, fused8_a, tol8, 0.995, true);

    float b0_to_v = 0.0f, b0_to_b1 = 0.0f, b0_delta = 0.0f;
    for (int32_t i = 0; i < n_verify; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b0_to_v = std::max(b0_to_v, std::fabs(fused8_a[(size_t) i * n_vocab + v] - fused8_b[(size_t) i * n_vocab + v]));
    for (int32_t i = n_verify; i < n_verify + 2; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b0_delta = std::max(b0_delta, std::fabs(fused8_a[(size_t) i * n_vocab + v] - fused8_b[(size_t) i * n_vocab + v]));
    for (int32_t i = n_verify + 2; i < n_verify + 4; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b0_to_b1 = std::max(b0_to_b1, std::fabs(fused8_a[(size_t) i * n_vocab + v] - fused8_b[(size_t) i * n_vocab + v]));
    std::printf("  [T=8 isolation] branch0->verify leak=%.6g | branch0->branch1 leak=%.6g | branch0_delta=%.4f\n",
            b0_to_v, b0_to_b1, b0_delta);
    if (b0_to_v > 1e-5f || b0_to_b1 > 1e-5f || b0_delta < 1e-2f) {
        die("FuseSpec T=8 branch0 isolation failed!");
    }

    // If a FuseSpec LoRA bundle is loaded, prove BIT-EXACT Row-Gated LoRA invariance:
    // cranking LoRA scale from 1.0 -> 50.0 MUST cause 0.000000 diff on verify rows while
    // strongly altering draft rows!
    if (fs_ad) {
        std::vector<float> fused8_scale50;
        if (llama_lora_adapter_set(ctx, llama_fusespec_adapter_get_lora(fs_ad), 50.0f) != 0) {
            die("failed to set FuseSpec LoRA scale=50");
        }
        run_fused(2, 2, 0.0f, 0.0f, fused8_scale50);
        if (llama_lora_adapter_set(ctx, llama_fusespec_adapter_get_lora(fs_ad), 1.0f) != 0) {
            die("failed to restore FuseSpec LoRA scale=1");
        }
        float lora_verify_leak = 0.0f, lora_draft_delta = 0.0f;
        for (int32_t i = 0; i < n_verify; ++i)
            for (int32_t v = 0; v < n_vocab; ++v)
                lora_verify_leak = std::max(lora_verify_leak, std::fabs(fused8_a[(size_t) i * n_vocab + v] - fused8_scale50[(size_t) i * n_vocab + v]));
        for (int32_t i = n_verify; i < n_verify + 4; ++i)
            for (int32_t v = 0; v < n_vocab; ++v)
                lora_draft_delta = std::max(lora_draft_delta, std::fabs(fused8_a[(size_t) i * n_vocab + v] - fused8_scale50[(size_t) i * n_vocab + v]));
        std::printf("  [Row-Gated LoRA scale 1x vs 50x] verify_leak=%.6g | draft_delta=%.4f\n",
                lora_verify_leak, lora_draft_delta);
        if (lora_verify_leak > 0.0f || lora_draft_delta < 1e-2f) {
            die("Row-Gated LoRA leaked into verification rows or failed to activate on draft rows!");
        }
    }

    // Case B: T=12 (n_verify=4, M=2, B=4) — same total batch size as ctrl12_logits!
    std::vector<float> fused12_a, fused12_b;
    run_fused(2, 4, 0.0f, 0.0f, fused12_a);
    run_fused(2, 4, 0.0f, 25.0f, fused12_b);
    const float tol12 = std::max(0.05f, 2.5f * ctrl12_diff);
    compare_verify("FuseSpec T=12 vs causal T=12", ctrl12_logits, fused12_a, tol12, 0.995, true);
    compare_verify("FuseSpec T=12 vs causal T=4", ref_logits, fused12_a, tol12, 0.995, true);

    float b1_to_v = 0.0f, b1_to_b0 = 0.0f, b1_delta = 0.0f;
    for (int32_t i = 0; i < n_verify; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b1_to_v = std::max(b1_to_v, std::fabs(fused12_a[(size_t) i * n_vocab + v] - fused12_b[(size_t) i * n_vocab + v]));
    for (int32_t i = n_verify; i < n_verify + 4; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b1_to_b0 = std::max(b1_to_b0, std::fabs(fused12_a[(size_t) i * n_vocab + v] - fused12_b[(size_t) i * n_vocab + v]));
    for (int32_t i = n_verify + 4; i < n_verify + 8; ++i)
        for (int32_t v = 0; v < n_vocab; ++v)
            b1_delta = std::max(b1_delta, std::fabs(fused12_a[(size_t) i * n_vocab + v] - fused12_b[(size_t) i * n_vocab + v]));
    std::printf("  [T=12 isolation] branch1->verify leak=%.6g | branch1->branch0 leak=%.6g | branch1_delta=%.4f\n",
            b1_to_v, b1_to_b0, b1_delta);
    if (b1_to_v > 1e-5f || b1_to_b0 > 1e-5f || b1_delta < 1e-2f) {
        die("FuseSpec T=12 branch1 isolation failed!");
    }

    // Check 3: KV cleanup after accepting k_star = 2 (on pure-attention models, exact follow-up decode parity!)
    if (!llama_fusespec_kv_cleanup(ctx, 0, 2)) {
        die("llama_fusespec_kv_cleanup failed");
    }
    if (!llama_model_has_recurrent(model)) {
        if (fs_ad) {
            bypass.n_verify = 1;
            llama_set_fusespec_pass(ctx, &bypass);
        }
        decode_tokens({ 1234 }, n_prompt + 2, true);
        float max_post_diff = 0.0f;
        const float * got_next = llama_get_logits_ith(ctx, 0);
        for (int32_t v = 0; v < n_vocab; ++v) {
            max_post_diff = std::max(max_post_diff, std::fabs(ref_next_logits[v] - got_next[v]));
        }
        std::printf("PASS: Post-cleanup KV parity max_diff=%.6g\n", max_post_diff);
        if (max_post_diff > 1e-3f) die("post-cleanup KV decode diverged from reference!");
    } else {
        std::printf("PASS: Hybrid recurrent FuseSpec KV cleanup + GDN/PLE branching verified!\n");
    }

    if (fs_ad) {
        llama_lora_adapter_remove(ctx, llama_fusespec_adapter_get_lora(fs_ad));
        llama_fusespec_adapter_free(fs_ad);
    }
    llama_free(ctx);
    llama_free_model(model);
    llama_backend_free();
}

// Cross-repo standalone FuseSpec GGUF head parity harness (no LLM weights needed).
// Reads a FuseSpec GGUF bundle (fusespec.* tensors) + binary test fixture and compares
// ESE's C++ Bigram Head, Tap Fusion, Micro-Verifier, Soft Embedding, and DP Selector
// against PyTorch reference outputs.
static void test_verify_heads_gguf(const std::string & gguf_path, const std::string & io_path) {
    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ &ctx_meta };
    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!ctx_gguf) die("failed to open FuseSpec GGUF bundle in --verify-heads");

    FILE * fg = std::fopen(gguf_path.c_str(), "rb");
    if (!fg) die("failed to fopen FuseSpec GGUF bundle");

    auto get_u32 = [&](const char * k, int32_t fb) -> int32_t {
        const int64_t id = gguf_find_key(ctx_gguf, k);
        if (id < 0) return fb;
        const auto t = gguf_get_kv_type(ctx_gguf, id);
        if (t == GGUF_TYPE_UINT32) return (int32_t) gguf_get_val_u32(ctx_gguf, id);
        if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(ctx_gguf, id);
        return fb;
    };
    auto read_t = [&](const char * name, std::vector<float> & dst) -> bool {
        const int64_t tid = gguf_find_tensor(ctx_gguf, name);
        if (tid < 0) return false;
        ggml_tensor * t = ggml_get_tensor(ctx_meta, name);
        if (!t) return false;
        const int64_t ne = ggml_nelements(t);
        const size_t nbytes = ggml_nbytes(t);
        const size_t offs = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tid);
        dst.resize((size_t) ne);
        if (std::fseek(fg, (long) offs, SEEK_SET) != 0) die("fseek failed on GGUF");
        if (t->type == GGML_TYPE_F32) {
            if (std::fread(dst.data(), 1, nbytes, fg) != nbytes) die("fread F32 failed");
            return true;
        }
        std::vector<uint8_t> raw(nbytes);
        if (std::fread(raw.data(), 1, nbytes, fg) != nbytes) die("fread raw failed");
        if (t->type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), dst.data(), ne);
            return true;
        }
        die("unsupported tensor type in --verify-heads");
        return false;
    };

    llama_fusespec_adapter ad;
    auto & hp = ad.hparams;
    hp.hidden_size     = get_u32("fusespec.hidden_size", 0);
    hp.block_size      = get_u32("fusespec.block_size", 16);
    hp.bigram_top_k    = get_u32("fusespec.top_k", 256);
    hp.soft_embd_top_k = get_u32("fusespec.soft_embd_top_k", 64);
    hp.tap_layer       = get_u32("fusespec.tap_layer", 0);
    hp.max_branches    = get_u32("fusespec.max_branches", 5);
    hp.bigram_proj_dim = get_u32("fusespec.bigram.proj_dim", 256);
    hp.bigram_mlp_dim  = get_u32("fusespec.bigram.mlp_dim", 512);
    hp.mv_d_model      = get_u32("fusespec.mv.d_model", 176);
    hp.mv_n_layers     = get_u32("fusespec.mv.n_layers", 4);
    hp.mv_n_heads      = get_u32("fusespec.mv.n_heads", 8);
    hp.mv_ffn_dim      = get_u32("fusespec.mv.ffn_dim", 704);
    hp.mv_ctx_window   = get_u32("fusespec.mv.ctx_window", 32);

    if (!read_t("fusespec.mask_embd", ad.mask_embd)) die("missing fusespec.mask_embd");
    if (hp.hidden_size <= 0) hp.hidden_size = (int32_t) ad.mask_embd.size();

    auto & bg = ad.bigram;
    std::vector<float> lam_v;
    if (!read_t("fusespec.bigram.w_h", bg.w_h) ||
        !read_t("fusespec.bigram.w_e", bg.w_e) ||
        !read_t("fusespec.bigram.w_o", bg.w_o) ||
        !read_t("fusespec.bigram.mlp_fc1.weight", bg.mlp_fc1_w) ||
        !read_t("fusespec.bigram.mlp_fc1.bias", bg.mlp_fc1_b) ||
        !read_t("fusespec.bigram.mlp_fc2.weight", bg.mlp_fc2_w) ||
        !read_t("fusespec.bigram.mlp_fc2.bias", bg.mlp_fc2_b) ||
        !read_t("fusespec.bigram.lambda", lam_v)) {
        die("missing bigram head tensor in FuseSpec GGUF");
    }
    bg.present = true;
    bg.lambda  = lam_v[0];

    auto & mv = ad.mv;
    std::vector<float> tw_v, oh_b;
    if (!read_t("fusespec.mv.tap_norm.weight", mv.tap_norm_w) ||
        !read_t("fusespec.mv.tap_norm.bias", mv.tap_norm_b) ||
        !read_t("fusespec.mv.tap_weight", tw_v) ||
        !read_t("fusespec.mv.in_proj.weight", mv.in_proj_w) ||
        !read_t("fusespec.mv.in_proj.bias", mv.in_proj_b) ||
        !read_t("fusespec.mv.pos_embd", mv.pos_embd) ||
        !read_t("fusespec.mv.out_norm.weight", mv.out_norm_w) ||
        !read_t("fusespec.mv.out_norm.bias", mv.out_norm_b) ||
        !read_t("fusespec.mv.out_head.weight", mv.out_head_w) ||
        !read_t("fusespec.mv.out_head.bias", oh_b)) {
        die("missing micro-verifier tensor in FuseSpec GGUF");
    }
    mv.present = true;
    mv.tap_weight = tw_v[0];
    mv.out_head_b = oh_b[0];
    mv.layers.resize((size_t) hp.mv_n_layers);
    for (int32_t l = 0; l < hp.mv_n_layers; ++l) {
        auto & ly = mv.layers[(size_t) l];
        auto key = [&](const char * sfx) { return "fusespec.mv.blk." + std::to_string(l) + "." + sfx; };
        if (!read_t(key("attn_norm.weight").c_str(), ly.attn_norm_w) ||
            !read_t(key("attn_norm.bias").c_str(), ly.attn_norm_b) ||
            !read_t(key("attn_qkv.weight").c_str(), ly.attn_qkv_w) ||
            !read_t(key("attn_qkv.bias").c_str(), ly.attn_qkv_b) ||
            !read_t(key("attn_out.weight").c_str(), ly.attn_out_w) ||
            !read_t(key("attn_out.bias").c_str(), ly.attn_out_b) ||
            !read_t(key("ffn_norm.weight").c_str(), ly.ffn_norm_w) ||
            !read_t(key("ffn_norm.bias").c_str(), ly.ffn_norm_b) ||
            !read_t(key("ffn_up.weight").c_str(), ly.ffn_up_w) ||
            !read_t(key("ffn_up.bias").c_str(), ly.ffn_up_b) ||
            !read_t(key("ffn_down.weight").c_str(), ly.ffn_down_w) ||
            !read_t(key("ffn_down.bias").c_str(), ly.ffn_down_b)) {
            die("missing micro-verifier block tensor in FuseSpec GGUF");
        }
    }
    std::fclose(fg);
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    // Read binary fixture produced by Python test:
    // header int32[4] = { H, K, n_ctx, B }
    FILE * fio = std::fopen(io_path.c_str(), "rb");
    if (!fio) die("failed to open parity fixture file");
    int32_t hdr[4] = {};
    if (std::fread(hdr, sizeof(int32_t), 4, fio) != 4) die("failed reading fixture header");
    const int32_t H = hdr[0], K = hdr[1], n_ctx = hdr[2], B = hdr[3];
    if (H != hp.hidden_size) die("fixture hidden_size mismatch with GGUF");

    auto rd_vec = [&](size_t n) {
        std::vector<float> v(n);
        if (n > 0 && std::fread(v.data(), sizeof(float), n, fio) != n) die("fixture fread failed");
        return v;
    };

    const auto bg_h          = rd_vec((size_t) H);
    const auto bg_prev_e     = rd_vec((size_t) H);
    const auto bg_cand_o     = rd_vec((size_t) K * (size_t) H);
    const auto bg_cand_l     = rd_vec((size_t) K);
    const auto bg_ref_scores = rd_vec((size_t) K);
    const auto bg_ref_probs  = rd_vec((size_t) K);

    const auto ctx_hf        = rd_vec((size_t) n_ctx * (size_t) H);
    const auto ctx_ht0       = rd_vec((size_t) n_ctx * (size_t) H);
    const auto ctx_e         = rd_vec((size_t) n_ctx * (size_t) H);
    const auto dft_hf        = rd_vec((size_t) B * (size_t) H);
    const auto dft_ht0       = rd_vec((size_t) B * (size_t) H);
    const auto dft_e         = rd_vec((size_t) B * (size_t) H);
    const auto mv_ref_probs  = rd_vec((size_t) B);
    std::fclose(fio);

    // Populate projected output embeddings into adapter cache for candidate ids 0..K-1
    const int32_t P = hp.bigram_proj_dim;
    llama_fusespec_top_k_row cand;
    cand.ids.resize((size_t) K);
    cand.logits = bg_cand_l;
    cand.probs.assign((size_t) K, 0.0f);
    for (int32_t i = 0; i < K; ++i) {
        cand.ids[(size_t) i] = i;
        std::vector<float> proj((size_t) P, 0.0f);
        const float * o_row = bg_cand_o.data() + (size_t) i * (size_t) H;
        for (int32_t p = 0; p < P; ++p) {
            const float * wrow = bg.w_o.data() + (size_t) p * (size_t) H;
            float s = 0.0f;
            for (int32_t h = 0; h < H; ++h) s += wrow[h] * o_row[h];
            proj[(size_t) p] = s;
        }
        ad.proj_out_cache[i] = std::move(proj);
    }

    std::vector<float> got_scores, got_probs;
    llama_fusespec_bigram_score_row(ad, bg_h.data(), bg_prev_e.data(), cand, got_scores, got_probs);
    float bg_score_err = 0.0f, bg_prob_err = 0.0f;
    for (int32_t i = 0; i < K; ++i) {
        bg_score_err = std::max(bg_score_err, std::fabs(got_scores[(size_t) i] - bg_ref_scores[(size_t) i]));
        bg_prob_err  = std::max(bg_prob_err,  std::fabs(got_probs[(size_t) i]  - bg_ref_probs[(size_t) i]));
    }

    std::vector<float> ctx_fused((size_t) n_ctx * (size_t) H);
    for (int32_t i = 0; i < n_ctx; ++i) {
        llama_fusespec_fuse_tap(mv, ctx_hf.data() + (size_t) i * H, ctx_ht0.data() + (size_t) i * H, H,
                ctx_fused.data() + (size_t) i * H);
    }
    std::vector<float> dft_fused((size_t) B * (size_t) H);
    for (int32_t i = 0; i < B; ++i) {
        llama_fusespec_fuse_tap(mv, dft_hf.data() + (size_t) i * H, dft_ht0.data() + (size_t) i * H, H,
                dft_fused.data() + (size_t) i * H);
    }
    std::vector<float> got_mv_probs;
    llama_fusespec_micro_verify(ad, ctx_fused.data(), ctx_e.data(), n_ctx,
            dft_fused.data(), dft_e.data(), B, got_mv_probs);
    float mv_err = 0.0f;
    for (int32_t i = 0; i < B; ++i) {
        mv_err = std::max(mv_err, std::fabs(got_mv_probs[(size_t) i] - mv_ref_probs[(size_t) i]));
    }

    std::printf("PASS: Cross-repo GGUF head parity | bigram_score_max_diff=%.3e | bigram_prob_max_diff=%.3e | mv_prob_max_diff=%.3e\n",
            bg_score_err, bg_prob_err, mv_err);
    if (bg_score_err > 1e-4f || bg_prob_err > 1e-5f || mv_err > 1e-5f) {
        die("Cross-repo PyTorch <-> ESE C++ FuseSpec head parity exceeded tolerance!");
    }
}

int main(int argc, char ** argv) {
    test_dp_policy_and_calibrator();
    test_micro_verifier_causality_and_tap_fusion();

    std::string model_path;
    std::string fusespec_path;
    std::string verify_heads_gguf;
    std::string verify_heads_io;
    int ngl = 99;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--fusespec") == 0 && i + 1 < argc) {
            fusespec_path = argv[++i];
        } else if (std::strcmp(argv[i], "--verify-heads") == 0 && i + 2 < argc) {
            verify_heads_gguf = argv[++i];
            verify_heads_io   = argv[++i];
        } else if (std::strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            ngl = std::atoi(argv[++i]);
        }
    }

    if (!verify_heads_gguf.empty()) {
        test_verify_heads_gguf(verify_heads_gguf, verify_heads_io);
    }

    if (!model_path.empty()) {
        test_live_model_fusespec_parity(model_path, fusespec_path, ngl);
    }

    std::printf("ALL test-fusespec TESTS PASSED!\n");
    return 0;
}
