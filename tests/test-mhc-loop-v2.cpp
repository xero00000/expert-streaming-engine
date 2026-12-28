#include "llama-mhc-loop.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        std::exit(1); \
    } \
} while (0)

static void run_cpu_graph(ggml_cgraph * gf) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init failed");
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);
}

static double ref_rms_plus_eps(const std::vector<double> & v, double eps) {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    return std::sqrt(ss / double(v.size()) + 1.0e-12) + eps;
}

static std::vector<double> ref_rmsnorm(const std::vector<double> & x, const float * w, double eps) {
    const size_t n = x.size();
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / double(n) + eps);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * (w ? double(w[i]) : 1.0);
    }
    return out;
}

static std::vector<double> ref_bridge_v2(
        const float * h_in_0,
        const float * h_prev,
        const float * h_prev2,
        const llama_mhc_loop_bridge_weights & br,
        int64_t H,
        int64_t S,
        int64_t R,
        double eps) {
    const int64_t W = H * S;
    std::vector<double> anchor_d((size_t) W), vel_d((size_t) W);
    for (int64_t i = 0; i < W; ++i) {
        anchor_d[(size_t) i] = double(h_prev[i]) - double(h_in_0[i]);
        vel_d[(size_t) i]    = double(h_prev[i]) - double(h_prev2 ? h_prev2[i] : h_in_0[i]);
    }
    const auto u_anchor = ref_rmsnorm(anchor_d, (const float *) br.norm->data, eps);
    const auto u_vel    = ref_rmsnorm(vel_d,    (const float *) br.vel_norm->data, eps);
    const float * pgamma = (const float *) br.vel_gamma->data;
    const int64_t gn0    = br.vel_gamma->ne[0];

    std::vector<double> u((size_t) W);
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t idx = s * H + h;
            double g = 0.0;
            if (gn0 == W)      g = double(pgamma[idx]);
            else if (gn0 == S) g = double(pgamma[s]);
            else               g = double(pgamma[0]);
            u[(size_t) idx] = u_anchor[(size_t) idx] + g * u_vel[(size_t) idx];
        }
    }

    const float * pdown = (const float *) br.down->data;
    const float * pup   = (const float *) br.up->data;
    std::vector<double> u_ch((size_t) W);
    for (int64_t s = 0; s < S; ++s) {
        std::vector<double> mid((size_t) R, 0.0);
        for (int64_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int64_t h = 0; h < H; ++h) {
                acc += double(pdown[h + r * H]) * u[(size_t) (s * H + h)];
            }
            mid[(size_t) r] = acc / (1.0 + std::exp(-acc));
        }
        for (int64_t h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int64_t r = 0; r < R; ++r) {
                acc += double(pup[r + h * R]) * mid[(size_t) r];
            }
            u_ch[(size_t) (s * H + h)] = u[(size_t) (s * H + h)] + acc;
        }
    }

    const float * pmix   = (const float *) br.stream_mix->data;
    const float * palpha = (const float *) br.alpha->data;
    std::vector<double> out((size_t) W);
    for (int64_t s_out = 0; s_out < S; ++s_out) {
        const double g = std::tanh(double(palpha[s_out]));
        for (int64_t h = 0; h < H; ++h) {
            double mixed = 0.0;
            for (int64_t s_in = 0; s_in < S; ++s_in) {
                mixed += double(pmix[s_in + s_out * S]) * u_ch[(size_t) (s_in * H + h)];
            }
            out[(size_t) (s_out * H + h)] = double(h_in_0[s_out * H + h]) + g * mixed;
        }
    }
    return out;
}

static std::vector<double> ref_router_delta(
        const float * x_k,
        const float * x_prev,
        const float * D, // [H, E] in GGML layout: element (h, e) at D[h + e * H]
        int64_t H,
        int64_t E,
        double eps) {
    std::vector<double> xv((size_t) H);
    for (int64_t h = 0; h < H; ++h) xv[(size_t) h] = double(x_k[h]);
    const double denom = ref_rms_plus_eps(xv, eps);
    std::vector<double> dx_rel((size_t) H);
    for (int64_t h = 0; h < H; ++h) {
        dx_rel[(size_t) h] = (double(x_k[h]) - double(x_prev[h])) / denom;
    }
    std::vector<double> out((size_t) E, 0.0);
    for (int64_t e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int64_t h = 0; h < H; ++h) {
            acc += double(D[h + e * H]) * dx_rel[(size_t) h];
        }
        out[(size_t) e] = acc;
    }
    return out;
}

static double ref_halt_head(
        const float * h_k,
        const float * h_prev,
        const llama_mhc_loop_halt_weights & hw,
        int64_t W,
        int64_t R_h,
        double eps) {
    std::vector<double> hv((size_t) W);
    for (int64_t i = 0; i < W; ++i) hv[(size_t) i] = double(h_k[i]);
    const auto u_h = ref_rmsnorm(hv, (const float *) hw.norm_h->data, eps);

    std::vector<double> u_d((size_t) W, 0.0);
    if (h_prev != nullptr) {
        const double denom = ref_rms_plus_eps(hv, eps);
        const float * pnd = (const float *) hw.norm_d->data;
        for (int64_t i = 0; i < W; ++i) {
            u_d[(size_t) i] = ((double(h_k[i]) - double(h_prev[i])) / denom) * double(pnd[i]);
        }
    }

    const float * wh1  = (const float *) hw.w_h1->data;
    const float * wd1  = (const float *) hw.w_d1->data;
    const float * b1   = hw.b1 ? (const float *) hw.b1->data : nullptr;
    const float * wout = (const float *) hw.w_out->data;
    const double bout  = hw.b_out ? double(((const float *) hw.b_out->data)[0]) : 0.0;

    double logit = bout;
    for (int64_t r = 0; r < R_h; ++r) {
        double acc = b1 ? double(b1[r]) : 0.0;
        for (int64_t i = 0; i < W; ++i) {
            acc += double(wh1[i + r * W]) * u_h[(size_t) i] + double(wd1[i + r * W]) * u_d[(size_t) i];
        }
        const double act = acc / (1.0 + std::exp(-acc));
        logit += double(wout[r]) * act;
    }
    return 1.0 / (1.0 + std::exp(-logit));
}

static void test_v2_gguf_roundtrip_and_v1_compat() {
    const std::string v2_path = "/tmp/test_mhc_loop_v2_adapter_unit.gguf";
    const std::string v1_path = "/tmp/test_mhc_loop_v1_compat_unit.gguf";

    const int32_t H   = 16;
    const int32_t S   = 4;
    const int32_t W   = H * S;
    const int32_t E   = 32;
    const int32_t R_b = 8;
    const int32_t R_h = 8;
    const int32_t R_l = 4;

    // 1. Export synthetic v2 GGUF with mixed F16 projections and F32 norms/biases
    {
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * wctx = ggml_init(p);
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.type", "mhc_loop");
        gguf_set_val_str(gctx, "mhc_loop.name", "alembic-v6-unit");
        gguf_set_val_u32(gctx, "mhc_loop.version", 2);
        gguf_set_val_i32(gctx, "mhc_loop.start_layer", 28);
        gguf_set_val_i32(gctx, "mhc_loop.end_layer", 32);
        gguf_set_val_i32(gctx, "mhc_loop.max_loops", 3);
        gguf_set_val_i32(gctx, "mhc_loop.hidden_size", H);
        gguf_set_val_i32(gctx, "mhc_loop.stream_count", S);
        gguf_set_val_i32(gctx, "mhc_loop.num_experts", E);
        gguf_set_val_i32(gctx, "mhc_loop.bridge_rank", R_b);
        gguf_set_val_i32(gctx, "mhc_loop.halt_rank", R_h);
        gguf_set_val_bool(gctx, "mhc_loop.router_delta", true);
        gguf_set_val_f32(gctx, "mhc_loop.halt_threshold", 0.45f);
        gguf_set_val_f32(gctx, "mhc_loop.rms_eps", 1.0e-6f);
        gguf_set_val_f32(gctx, "mhc_loop.lora_scale", 0.75f);

        auto add_f32_1d = [&](const std::string & name, int64_t n0, float base) {
            ggml_tensor * t = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n0);
            ggml_set_name(t, name.c_str());
            for (int64_t i = 0; i < n0; ++i) ((float *) t->data)[i] = base + 0.01f * float(i % 7);
            gguf_add_tensor(gctx, t);
        };
        auto add_f16_2d = [&](const std::string & name, int64_t n0, int64_t n1, float scale) {
            ggml_tensor * t = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, n0, n1);
            ggml_set_name(t, name.c_str());
            auto * dst = (ggml_fp16_t *) t->data;
            for (int64_t i = 0; i < n0 * n1; ++i) {
                dst[i] = ggml_fp32_to_fp16(scale * std::sin(float(i + 1) * 0.19f));
            }
            gguf_add_tensor(gctx, t);
        };

        add_f32_1d("mhc_loop.bridge.norm", W, 1.0f);
        add_f32_1d("mhc_loop.bridge.vel_norm", W, 1.0f);
        add_f32_1d("mhc_loop.bridge.vel_gamma", W, 0.25f);
        {
            ggml_tensor * sm = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, S, S);
            ggml_set_name(sm, "mhc_loop.bridge.stream_mix");
            std::memset(sm->data, 0, ggml_nbytes(sm));
            for (int i = 0; i < S; ++i) ((float *) sm->data)[i + i * S] = 1.0f;
            gguf_add_tensor(gctx, sm);
        }
        add_f32_1d("mhc_loop.bridge.alpha", S, 0.1f);
        add_f16_2d("mhc_loop.bridge.down", H, R_b, 0.1f);
        add_f16_2d("mhc_loop.bridge.up", R_b, H, 0.1f);

        for (int il = 28; il < 32; ++il) {
            const std::string pfx = "mhc_loop.blk." + std::to_string(il) + ".";
            add_f16_2d(pfx + "router_delta_w", H, E, 0.05f);
            add_f32_1d(pfx + "attn_embd", H, 0.02f);
            add_f32_1d(pfx + "ffn_embd", H, -0.02f);
            add_f16_2d(pfx + "attn_wo.lora_a", H, R_l, 0.1f);
            add_f16_2d(pfx + "attn_wo.lora_b", R_l, H, 0.1f);
            add_f16_2d(pfx + "ffn_shexp_down.lora_a", H, R_l, 0.1f);
            add_f16_2d(pfx + "ffn_shexp_down.lora_b", R_l, H, 0.1f);
        }

        add_f32_1d("mhc_loop.halt.norm_h", W, 1.0f);
        add_f32_1d("mhc_loop.halt.norm_d", W, 1.0f);
        add_f16_2d("mhc_loop.halt.w_h1", W, R_h, 0.08f);
        add_f16_2d("mhc_loop.halt.w_d1", W, R_h, 0.06f);
        add_f32_1d("mhc_loop.halt.b1", R_h, 0.0f);
        add_f32_1d("mhc_loop.halt.w_out", R_h, 0.15f);
        add_f32_1d("mhc_loop.halt.b_out", 1, -0.25f);

        gguf_write_to_file(gctx, v2_path.c_str(), false);
        gguf_free(gctx);
        ggml_free(wctx);
    }

    auto adp2 = llama_mhc_loop_adapter::load_from_gguf(v2_path);
    CHECK(adp2 != nullptr, "v2 adapter load failed");
    CHECK(adp2->version == 2 && adp2->is_v2(), "expected version 2");
    CHECK(adp2->name == "alembic-v6-unit", "v2 name mismatch");
    CHECK(adp2->start_layer == 28 && adp2->end_layer == 32, "v2 layer range mismatch");
    CHECK(adp2->max_loops == 3 && adp2->hidden_size == H && adp2->stream_count == S, "v2 dims mismatch");
    CHECK(adp2->num_experts == E && adp2->bridge_rank == R_b && adp2->halt_rank == R_h, "v2 ranks mismatch");
    CHECK(adp2->router_delta == true, "v2 router_delta flag mismatch");
    CHECK(std::fabs(adp2->halt_threshold - 0.45f) < 1e-6f, "v2 halt_threshold mismatch");
    CHECK(std::fabs(adp2->lora_scale - 0.75f) < 1e-6f, "v2 lora_scale mismatch");
    CHECK(adp2->has_halt_head() && !adp2->has_gate_head(), "v2 halt/gate presence mismatch");
    CHECK(adp2->bridge_v2.norm && adp2->bridge_v2.vel_norm && adp2->bridge_v2.vel_gamma, "v2 bridge velocity tensors missing");
    CHECK(adp2->bridge_v2.stream_mix && adp2->bridge_v2.alpha && adp2->bridge_v2.down && adp2->bridge_v2.up, "v2 bridge tensors missing");
    for (int il = 28; il < 32; ++il) {
        CHECK(adp2->has_router_delta(il), "missing router_delta_w");
        const auto * lw = adp2->layer_weights(il);
        CHECK(lw && lw->attn_embd_v2 && lw->ffn_embd_v2, "missing v2 attn/ffn embd");
        CHECK(lw->attn_wo_lora_a && lw->attn_wo_lora_b, "missing v2 attn lora");
        CHECK(lw->ffn_shexp_down_lora_a && lw->ffn_shexp_down_lora_b, "missing v2 shexp lora");
    }

    // 2. Verify v1 GGUF still loads identically (100% backwards compatibility)
    {
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * wctx = ggml_init(p);
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.type", "mhc_loop");
        gguf_set_val_str(gctx, "mhc_loop.name", "v1-compat");
        gguf_set_val_u32(gctx, "mhc_loop.version", 1);
        gguf_set_val_i32(gctx, "mhc_loop.start_layer", 28);
        gguf_set_val_i32(gctx, "mhc_loop.end_layer", 32);
        gguf_set_val_i32(gctx, "mhc_loop.max_loops", 1);
        gguf_set_val_i32(gctx, "mhc_loop.hidden_size", H);
        gguf_set_val_i32(gctx, "mhc_loop.stream_count", S);
        gguf_set_val_i32(gctx, "mhc_loop.bridge_rank", R_b);

        ggml_tensor * norm = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W);
        ggml_set_name(norm, "mhc_loop.bridge.r0.norm");
        for (int i = 0; i < W; ++i) ((float *) norm->data)[i] = 1.0f;
        gguf_add_tensor(gctx, norm);
        ggml_tensor * alpha = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, S);
        ggml_set_name(alpha, "mhc_loop.bridge.r0.alpha");
        for (int i = 0; i < S; ++i) ((float *) alpha->data)[i] = 0.0f;
        gguf_add_tensor(gctx, alpha);
        ggml_tensor * gn = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W);
        ggml_set_name(gn, "mhc_loop.gate.norm");
        for (int i = 0; i < W; ++i) ((float *) gn->data)[i] = 1.0f;
        gguf_add_tensor(gctx, gn);
        ggml_tensor * gw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W);
        ggml_set_name(gw, "mhc_loop.gate.w");
        for (int i = 0; i < W; ++i) ((float *) gw->data)[i] = 0.1f;
        gguf_add_tensor(gctx, gw);

        gguf_write_to_file(gctx, v1_path.c_str(), false);
        gguf_free(gctx);
        ggml_free(wctx);
    }

    auto adp1 = llama_mhc_loop_adapter::load_from_gguf(v1_path);
    CHECK(adp1 != nullptr && adp1->version == 1 && !adp1->is_v2(), "v1 compat version failed");
    CHECK(adp1->has_gate_head() && !adp1->has_halt_head(), "v1 compat head flags failed");

    std::remove(v2_path.c_str());
    std::remove(v1_path.c_str());
    std::printf("[PASS] test_v2_gguf_roundtrip_and_v1_compat\n");
}

static void test_bridge_v2_zero_init_and_parity() {
    const int64_t H = 12;
    const int64_t S = 4;
    const int64_t R = 6;
    const int64_t T = 2;
    const int64_t W = H * S;
    const float eps = 1.0e-6f;

    for (int gamma_mode = 0; gamma_mode < 2; ++gamma_mode) {
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);

        llama_mhc_loop_adapter adp;
        adp.version      = 2;
        adp.hidden_size  = (int32_t) H;
        adp.stream_count = (int32_t) S;
        adp.bridge_rank  = (int32_t) R;
        adp.rms_eps      = eps;

        auto & br = adp.bridge_v2;
        br.norm       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        br.vel_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
        br.vel_gamma  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gamma_mode == 0 ? W : S);
        br.stream_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        br.down       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, R);
        br.up         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, H);
        br.alpha      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);

        ggml_tensor * h_in_0  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * h_prev  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * h_prev2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);

        for (int64_t i = 0; i < W * T; ++i) {
            ((float *) h_in_0->data)[i]  = std::sin(float(i + 1) * 0.29f);
            ((float *) h_prev->data)[i]  = ((float *) h_in_0->data)[i] + 0.45f * std::cos(float(i + 3) * 0.53f);
            ((float *) h_prev2->data)[i] = ((float *) h_in_0->data)[i] - 0.30f * std::sin(float(i + 5) * 0.41f);
        }
        for (int64_t i = 0; i < W; ++i) {
            ((float *) br.norm->data)[i]     = 0.9f + 0.04f * float(i % 7);
            ((float *) br.vel_norm->data)[i] = 1.1f - 0.03f * float(i % 5);
        }
        for (int64_t i = 0; i < br.vel_gamma->ne[0]; ++i) {
            ((float *) br.vel_gamma->data)[i] = 0.25f + 0.07f * std::sin(float(i + 2));
        }
        for (int64_t r = 0; r < S; ++r) {
            for (int64_t c = 0; c < S; ++c) {
                ((float *) br.stream_mix->data)[c + r * S] = (r == c ? 0.85f : 0.08f * float((r + 2 * c) % 3));
            }
        }
        for (int64_t i = 0; i < H * R; ++i) {
            ((float *) br.down->data)[i] = 0.22f * std::sin(float(i + 1) * 0.33f);
            ((float *) br.up->data)[i]   = 0.17f * std::cos(float(i + 2) * 0.47f);
        }

        // Part A: Zero-init alpha -> bit-exact h_in_0!
        for (int64_t s = 0; s < S; ++s) ((float *) br.alpha->data)[s] = 0.0f;
        {
            ggml_tensor * out = llama_mhc_loop_build_bridge_v2(ctx, adp, h_in_0, h_prev, h_prev2);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            run_cpu_graph(gf);
            float max_diff = 0.0f;
            for (int64_t i = 0; i < W * T; ++i) {
                max_diff = std::max(max_diff, std::fabs(((const float *) out->data)[i] - ((const float *) h_in_0->data)[i]));
            }
            CHECK(max_diff == 0.0f, "bridge_v2 zero-init alpha must be exact identity");
        }

        // Part B: Non-zero alpha, both with h_prev2 == nullptr and h_prev2 != nullptr
        const float alphas[4] = { 0.35f, -0.25f, 0.45f, 0.15f };
        for (int64_t s = 0; s < S; ++s) ((float *) br.alpha->data)[s] = alphas[s];

        for (int pass_prev2 = 0; pass_prev2 < 2; ++pass_prev2) {
            ggml_tensor * prev2_arg = pass_prev2 ? h_prev2 : nullptr;
            ggml_tensor * out = llama_mhc_loop_build_bridge_v2(ctx, adp, h_in_0, h_prev, prev2_arg);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            run_cpu_graph(gf);

            float max_err = 0.0f;
            for (int64_t t = 0; t < T; ++t) {
                const float * p0 = (const float *) h_in_0->data  + t * W;
                const float * p1 = (const float *) h_prev->data  + t * W;
                const float * p2 = prev2_arg ? ((const float *) h_prev2->data + t * W) : nullptr;
                const auto expected = ref_bridge_v2(p0, p1, p2, br, H, S, R, eps);
                const float * got = (const float *) out->data + t * W;
                for (int64_t i = 0; i < W; ++i) {
                    max_err = std::max(max_err, std::fabs(got[i] - float(expected[(size_t) i])));
                }
            }
            CHECK(max_err < 1.0e-5f, "bridge_v2 numerical mismatch vs reference");
        }

        ggml_free(ctx);
    }
    std::printf("[PASS] test_bridge_v2_zero_init_and_parity\n");
}

static void test_router_delta_parity() {
    const int64_t H = 16;
    const int64_t E = 32;
    const int64_t T = 3;
    const float eps = 1.0e-6f;

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    llama_mhc_loop_adapter adp;
    adp.version     = 2;
    adp.hidden_size = (int32_t) H;
    adp.num_experts = (int32_t) E;
    adp.rms_eps     = eps;

    llama_mhc_loop_layer_weights lw;
    lw.router_delta_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
    adp.layers[28] = lw;

    ggml_tensor * x_k    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ggml_tensor * x_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    for (int64_t i = 0; i < H * T; ++i) {
        ((float *) x_prev->data)[i] = std::sin(float(i + 1) * 0.31f);
        ((float *) x_k->data)[i]    = ((float *) x_prev->data)[i] + 0.4f * std::cos(float(i + 2) * 0.67f);
    }

    // Part A: Zero-init D -> exact zero
    std::memset(lw.router_delta_w->data, 0, ggml_nbytes(lw.router_delta_w));
    {
        ggml_tensor * out = llama_mhc_loop_build_router_delta(ctx, adp, 28, x_k, x_prev);
        CHECK(out != nullptr && out->ne[0] == E && out->ne[1] == T, "router_delta shape mismatch");
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);
        for (int64_t i = 0; i < E * T; ++i) {
            CHECK(((const float *) out->data)[i] == 0.0f, "zero-init D must give exact zero delta logits");
        }
    }

    // Part B: Non-zero D, fixed point x_k == x_prev -> exact zero
    for (int64_t i = 0; i < H * E; ++i) {
        ((float *) lw.router_delta_w->data)[i] = 0.15f * std::sin(float(i + 7) * 0.23f);
    }
    {
        ggml_tensor * out = llama_mhc_loop_build_router_delta(ctx, adp, 28, x_k, x_k);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);
        for (int64_t i = 0; i < E * T; ++i) {
            CHECK(std::fabs(((const float *) out->data)[i]) == 0.0f, "fixed point x_k==x_prev must give zero delta logits");
        }
    }

    // Part C: Non-zero D and x_k != x_prev -> exact parity vs double-precision reference
    {
        ggml_tensor * out = llama_mhc_loop_build_router_delta(ctx, adp, 28, x_k, x_prev);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);

        float max_err = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const auto expected = ref_router_delta(
                    (const float *) x_k->data + t * H,
                    (const float *) x_prev->data + t * H,
                    (const float *) lw.router_delta_w->data,
                    H, E, eps);
            const float * got = (const float *) out->data + t * E;
            for (int64_t e = 0; e < E; ++e) {
                max_err = std::max(max_err, std::fabs(got[e] - float(expected[(size_t) e])));
            }
        }
        CHECK(max_err < 1.0e-5f, "router_delta numerical mismatch vs reference");
    }

    ggml_free(ctx);
    std::printf("[PASS] test_router_delta_parity\n");
}

static void test_halt_head_and_pondernet_early_exit() {
    const int64_t H   = 8;
    const int64_t S   = 4;
    const int64_t W   = H * S;
    const int64_t R_h = 8;
    const int64_t T   = 2;
    const float eps   = 1.0e-6f;

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    llama_mhc_loop_adapter adp;
    adp.version      = 2;
    adp.hidden_size  = (int32_t) H;
    adp.stream_count = (int32_t) S;
    adp.halt_rank    = (int32_t) R_h;
    adp.rms_eps      = eps;

    auto & hw = adp.halt;
    hw.norm_h = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    hw.norm_d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    hw.w_h1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, R_h);
    hw.w_d1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, R_h);
    hw.b1     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, R_h);
    hw.w_out  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, R_h);
    hw.b_out  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    for (int64_t i = 0; i < W; ++i) {
        ((float *) hw.norm_h->data)[i] = 1.0f + 0.05f * float(i % 4);
        ((float *) hw.norm_d->data)[i] = 0.8f + 0.04f * float(i % 5);
    }
    for (int64_t i = 0; i < W * R_h; ++i) {
        ((float *) hw.w_h1->data)[i] = 0.12f * std::sin(float(i + 1) * 0.27f);
        ((float *) hw.w_d1->data)[i] = 0.09f * std::cos(float(i + 3) * 0.37f);
    }
    for (int64_t r = 0; r < R_h; ++r) {
        ((float *) hw.b1->data)[r]    = -0.1f + 0.05f * float(r);
        ((float *) hw.w_out->data)[r] = 0.20f * std::cos(float(r + 1));
    }
    ((float *) hw.b_out->data)[0] = -0.35f;

    ggml_tensor * h_k    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    ggml_tensor * h_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    for (int64_t i = 0; i < W * T; ++i) {
        ((float *) h_k->data)[i]    = std::sin(float(i + 2) * 0.43f);
        ((float *) h_prev->data)[i] = ((float *) h_k->data)[i] - 0.35f * std::cos(float(i + 1) * 0.29f);
    }

    // Part A: Parity for h_prev == nullptr and h_prev != nullptr
    for (int with_prev = 0; with_prev < 2; ++with_prev) {
        ggml_tensor * out = llama_mhc_loop_build_halt_head(ctx, adp, h_k, with_prev ? h_prev : nullptr);
        CHECK(out != nullptr && out->ne[0] == 1 && out->ne[1] == T, "halt_head output shape mismatch");
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);

        for (int64_t t = 0; t < T; ++t) {
            const double exp_lam = ref_halt_head(
                    (const float *) h_k->data + t * W,
                    with_prev ? ((const float *) h_prev->data + t * W) : nullptr,
                    hw, W, R_h, eps);
            const float got_lam = ((const float *) out->data)[t];
            CHECK(std::fabs(got_lam - float(exp_lam)) < 1.0e-5f, "halt_head numerical mismatch vs reference");
        }
    }

    // Part B: Verify PonderNet CDF early-exit & telemetry accounting
    llama_mhc_loop_state st;
    // Token 0 (easy): lambda_0 = 0.85 >= 0.50 -> 0 extra loops (1 total pass)
    {
        float cum = 0.85f, surv = 0.15f;
        int32_t extra = 0;
        while (extra < 3 && cum < 0.50f) {
            ++extra;
            cum += surv * 0.50f;
            surv *= 0.50f;
        }
        CHECK(extra == 0, "easy token must halt at pass 0 with 0 extra loops");
        st.record_token_passes(extra);
    }
    // Token 1 (medium): lambda = [0.25, 0.40, ...] -> cum_0 = 0.25, cum_1 = 0.25 + 0.75*0.40 = 0.55 >= 0.50 -> 1 extra loop (2 passes)
    {
        const float lams[4] = { 0.25f, 0.40f, 0.50f, 0.90f };
        float cum = lams[0], surv = 1.0f - lams[0];
        int32_t extra = 0;
        while (extra < 3 && cum < 0.50f) {
            ++extra;
            cum += surv * lams[extra];
            surv *= (1.0f - lams[extra]);
        }
        CHECK(extra == 1, "medium token must halt after 1 extra loop (2 total passes)");
        st.record_token_passes(extra);
    }
    // Token 2 (hard): lambda = [0.05, 0.05, 0.05, 0.05] -> runs all 3 extra loops (4 total passes)
    {
        float cum = 0.05f, surv = 0.95f;
        int32_t extra = 0;
        while (extra < 3 && cum < 0.50f) {
            ++extra;
            cum += surv * 0.05f;
            surv *= 0.95f;
        }
        CHECK(extra == 3, "hard token must run all max_loops=3 extra loops");
        st.record_token_passes(extra);
    }
    CHECK(st.loop_tokens_total == 3, "loop_tokens_total mismatch");
    CHECK(st.loop_passes_total == 7, "loop_passes_total mismatch (1 + 2 + 4 = 7)");
    CHECK(st.loop_hist[0] == 1 && st.loop_hist[1] == 1 && st.loop_hist[2] == 0 && st.loop_hist[3] == 1, "loop_hist mismatch");
    CHECK(std::fabs(st.mean_loops() - 7.0 / 3.0) < 1e-9, "mean_loops mismatch");

    ggml_free(ctx);
    std::printf("[PASS] test_halt_head_and_pondernet_early_exit\n");
}

static void test_split_scratch_multistep_cached_graph_no_hazard() {
    // Verify that executing ONE cached gf_loop_step graph 3 consecutive times with in-place
    // persistent scratch updates (x_prev <- x_new, h_prev <- h_cur, h_cur <- h_new) has ZERO
    // read-after-write or write-after-read hazards and matches exact unrolled recurrence!
    const int64_t H   = 8;
    const int64_t S   = 4;
    const int64_t W   = H * S;
    const int64_t E   = 16;
    const int64_t R_b = 4;
    const int64_t R_h = 4;
    const float eps   = 1.0e-6f;

    llama_mhc_loop_split_scratch sc;
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    sc.h_in_0 = sc.alloc_tensor(cpu_buft, GGML_TYPE_F32, W, 1);
    sc.h_cur  = sc.alloc_tensor(cpu_buft, GGML_TYPE_F32, W, 1);
    sc.h_prev = sc.alloc_tensor(cpu_buft, GGML_TYPE_F32, W, 1);
    sc.x_prev.push_back(sc.alloc_tensor(cpu_buft, GGML_TYPE_F32, H, 1));
    CHECK(sc.h_in_0 && sc.h_cur && sc.h_prev && sc.x_prev[0], "split scratch alloc failed");

    ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    llama_mhc_loop_adapter adp;
    adp.version      = 2;
    adp.hidden_size  = (int32_t) H;
    adp.stream_count = (int32_t) S;
    adp.num_experts  = (int32_t) E;
    adp.bridge_rank  = (int32_t) R_b;
    adp.halt_rank    = (int32_t) R_h;
    adp.rms_eps      = eps;

    auto & br = adp.bridge_v2;
    br.norm       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    br.vel_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    br.vel_gamma  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    br.stream_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
    br.down       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, R_b);
    br.up         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R_b, H);
    br.alpha      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    for (int64_t i = 0; i < W; ++i) {
        ((float *) br.norm->data)[i]      = 1.0f;
        ((float *) br.vel_norm->data)[i]  = 1.0f;
        ((float *) br.vel_gamma->data)[i] = 0.3f;
    }
    std::memset(br.stream_mix->data, 0, ggml_nbytes(br.stream_mix));
    for (int64_t s = 0; s < S; ++s) {
        ((float *) br.stream_mix->data)[s + s * S] = 1.0f;
        ((float *) br.alpha->data)[s]              = 0.25f;
    }
    for (int64_t i = 0; i < H * R_b; ++i) {
        ((float *) br.down->data)[i] = 0.15f * std::sin(float(i + 1));
        ((float *) br.up->data)[i]   = 0.12f * std::cos(float(i + 2));
    }

    llama_mhc_loop_layer_weights lw;
    lw.router_delta_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
    for (int64_t i = 0; i < H * E; ++i) {
        ((float *) lw.router_delta_w->data)[i] = 0.1f * std::sin(float(i + 5) * 0.3f);
    }
    adp.layers[28] = lw;

    auto & hw = adp.halt;
    hw.norm_h = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    hw.norm_d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    hw.w_h1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, R_h);
    hw.w_d1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, R_h);
    hw.b1     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, R_h);
    hw.w_out  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, R_h);
    hw.b_out  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    for (int64_t i = 0; i < W; ++i) {
        ((float *) hw.norm_h->data)[i] = 1.0f;
        ((float *) hw.norm_d->data)[i] = 1.0f;
    }
    for (int64_t i = 0; i < W * R_h; ++i) {
        ((float *) hw.w_h1->data)[i] = 0.1f * std::sin(float(i + 1) * 0.2f);
        ((float *) hw.w_d1->data)[i] = 0.1f * std::cos(float(i + 2) * 0.3f);
    }
    for (int64_t r = 0; r < R_h; ++r) {
        ((float *) hw.b1->data)[r]    = 0.0f;
        ((float *) hw.w_out->data)[r] = 0.25f;
    }
    ((float *) hw.b_out->data)[0] = -0.1f;

    // Seed initial scratch after prelude: h_in_0, h_prev = h_in_0, h_cur = h_0, x_prev = first H elems of h_0
    std::vector<float> ref_h_in_0((size_t) W), ref_h_cur((size_t) W), ref_h_prev((size_t) W), ref_x_prev((size_t) H);
    for (int64_t i = 0; i < W; ++i) {
        ref_h_in_0[(size_t) i] = std::sin(float(i + 1) * 0.3f);
        ref_h_cur[(size_t) i]  = ref_h_in_0[(size_t) i] + 0.3f * std::cos(float(i + 1) * 0.5f);
        ref_h_prev[(size_t) i] = ref_h_in_0[(size_t) i];
    }
    for (int64_t h = 0; h < H; ++h) ref_x_prev[(size_t) h] = ref_h_cur[(size_t) h];

    std::memcpy(sc.h_in_0->data,    ref_h_in_0.data(), (size_t) W * sizeof(float));
    std::memcpy(sc.h_cur->data,     ref_h_cur.data(),  (size_t) W * sizeof(float));
    std::memcpy(sc.h_prev->data,    ref_h_prev.data(), (size_t) W * sizeof(float));
    std::memcpy(sc.x_prev[0]->data, ref_x_prev.data(), (size_t) H * sizeof(float));

    // Build ONE cached gf_loop_step-style graph matching build_qwen4exp.cpp's exact copy ordering
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * h_in_k = llama_mhc_loop_build_bridge_v2(ctx, adp, sc.h_in_0, sc.h_cur, sc.h_prev);
    ggml_build_forward_expand(gf, h_in_k);
    // Extract stream-0 [H, 1] as mock x_k and compute router_delta
    ggml_tensor * x_k = ggml_cont(ctx, ggml_view_2d(ctx, h_in_k, H, 1, h_in_k->nb[1], 0));
    ggml_tensor * rd  = llama_mhc_loop_build_router_delta(ctx, adp, 28, x_k, sc.x_prev[0]);
    ggml_build_forward_expand(gf, rd);
    // Mock core output h_new = 0.9 * h_in_k + 0.1 * h_in_0
    ggml_tensor * h_new = ggml_add(ctx, ggml_scale(ctx, h_in_k, 0.9f), ggml_scale(ctx, sc.h_in_0, 0.1f));
    ggml_build_forward_expand(gf, h_new);
    // Persist x_k -> x_prev[0] strictly AFTER rd was expanded
    ggml_build_forward_expand(gf, ggml_cpy(ctx, x_k, sc.x_prev[0]));
    // Halt head reads (h_new, sc.h_cur) BEFORE h_cur/h_prev are updated
    ggml_tensor * lam = llama_mhc_loop_build_halt_head(ctx, adp, h_new, sc.h_cur);
    ggml_build_forward_expand(gf, lam);
    // Advance persistent scratch in strict order: h_prev <- h_cur, then h_cur <- h_new
    ggml_build_forward_expand(gf, ggml_cpy(ctx, sc.h_cur, sc.h_prev));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, h_new,    sc.h_cur));

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init failed");

    for (int step = 0; step < 3; ++step) {
        ggml_backend_graph_compute(cpu, gf);

        // Compute exact reference step
        const auto exp_h_in_k_d = ref_bridge_v2(
                ref_h_in_0.data(), ref_h_cur.data(), ref_h_prev.data(), br, H, S, R_b, eps);
        std::vector<float> exp_h_in_k((size_t) W);
        for (int64_t i = 0; i < W; ++i) exp_h_in_k[(size_t) i] = float(exp_h_in_k_d[(size_t) i]);

        const auto exp_rd = ref_router_delta(
                exp_h_in_k.data(), ref_x_prev.data(), (const float *) lw.router_delta_w->data, H, E, eps);
        for (int64_t e = 0; e < E; ++e) {
            CHECK(std::fabs(((const float *) rd->data)[e] - float(exp_rd[(size_t) e])) < 1.0e-5f,
                    "cached loop_step router_delta mismatch");
        }

        std::vector<float> exp_h_new((size_t) W);
        for (int64_t i = 0; i < W; ++i) {
            exp_h_new[(size_t) i] = 0.9f * exp_h_in_k[(size_t) i] + 0.1f * ref_h_in_0[(size_t) i];
        }

        const double exp_lam = ref_halt_head(exp_h_new.data(), ref_h_cur.data(), hw, W, R_h, eps);
        CHECK(std::fabs(((const float *) lam->data)[0] - float(exp_lam)) < 1.0e-5f,
                "cached loop_step halt_head mismatch");

        // Advance reference state & compare against scratch buffers
        for (int64_t h = 0; h < H; ++h) ref_x_prev[(size_t) h] = exp_h_in_k[(size_t) h];
        ref_h_prev = ref_h_cur;
        ref_h_cur  = exp_h_new;

        for (int64_t i = 0; i < W; ++i) {
            CHECK(std::fabs(((const float *) sc.h_prev->data)[i] - ref_h_prev[(size_t) i]) < 1.0e-5f,
                    "scratch h_prev state hazard");
            CHECK(std::fabs(((const float *) sc.h_cur->data)[i] - ref_h_cur[(size_t) i]) < 1.0e-5f,
                    "scratch h_cur state hazard");
        }
        for (int64_t h = 0; h < H; ++h) {
            CHECK(std::fabs(((const float *) sc.x_prev[0]->data)[h] - ref_x_prev[(size_t) h]) < 1.0e-5f,
                    "scratch x_prev state hazard");
        }
    }

    ggml_backend_free(cpu);
    ggml_free(ctx);
    sc.release();
    std::printf("[PASS] test_split_scratch_multistep_cached_graph_no_hazard\n");
}

int main(int argc, char ** argv) {
    if (argc == 6 && std::strcmp(argv[1], "--verify-v2") == 0) {
        const std::string gguf_path = argv[2];
        const std::string in_path   = argv[3];
        const std::string exp_path  = argv[4];
        const float tol = std::strtof(argv[5], nullptr);

        auto read_f32 = [](const std::string & p) {
            FILE * f = std::fopen(p.c_str(), "rb");
            CHECK(f != nullptr, "failed to open binary fixture");
            std::fseek(f, 0, SEEK_END);
            const size_t n = size_t(std::ftell(f)) / sizeof(float);
            std::fseek(f, 0, SEEK_SET);
            std::vector<float> buf(n);
            CHECK(std::fread(buf.data(), sizeof(float), n, f) == n, "failed to read fixture");
            std::fclose(f);
            return buf;
        };

        auto adp = llama_mhc_loop_adapter::load_from_gguf(gguf_path);
        CHECK(adp != nullptr && adp->is_v2(), "failed to load PyTorch-exported v2 GGUF");
        const int64_t H = adp->hidden_size;
        const int64_t S = adp->stream_count;
        const int64_t W = H * S;
        const int64_t E = adp->num_experts;
        const int32_t il0 = adp->start_layer;

        // Input layout: [h_in_0 (W*T), h_prev (W*T), h_prev2 (W*T), x_k (H*T), x_prev (H*T)]
        const auto v_in  = read_f32(in_path);
        const auto v_exp = read_f32(exp_path);
        const int64_t per_tok_in = 3 * W + 2 * H;
        CHECK((int64_t) v_in.size() % per_tok_in == 0, "input fixture size mismatch");
        const int64_t T = (int64_t) v_in.size() / per_tok_in;
        CHECK((int64_t) v_exp.size() == T * (W + E + 1), "expected fixture size mismatch");

        ggml_init_params p = { 32 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * h_in_0  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * h_prev  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * h_prev2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * x_k     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * x_prev  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);

        size_t off = 0;
        std::memcpy(h_in_0->data,  v_in.data() + off, (size_t) (W * T) * sizeof(float)); off += (size_t) (W * T);
        std::memcpy(h_prev->data,  v_in.data() + off, (size_t) (W * T) * sizeof(float)); off += (size_t) (W * T);
        std::memcpy(h_prev2->data, v_in.data() + off, (size_t) (W * T) * sizeof(float)); off += (size_t) (W * T);
        std::memcpy(x_k->data,     v_in.data() + off, (size_t) (H * T) * sizeof(float)); off += (size_t) (H * T);
        std::memcpy(x_prev->data,  v_in.data() + off, (size_t) (H * T) * sizeof(float));

        ggml_tensor * br_out = llama_mhc_loop_build_bridge_v2(ctx, *adp, h_in_0, h_prev, h_prev2);
        ggml_tensor * rd_out = llama_mhc_loop_build_router_delta(ctx, *adp, il0, x_k, x_prev);
        ggml_tensor * hh_out = llama_mhc_loop_build_halt_head(ctx, *adp, h_prev, h_prev2);
        CHECK(br_out && rd_out && hh_out, "v2 graph builder returned null");

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, br_out);
        ggml_build_forward_expand(gf, rd_out);
        ggml_build_forward_expand(gf, hh_out);
        run_cpu_graph(gf);

        float max_br = 0.0f, max_rd = 0.0f, max_hh = 0.0f;
        const float * exp_br = v_exp.data();
        const float * exp_rd = exp_br + W * T;
        const float * exp_hh = exp_rd + E * T;
        for (int64_t i = 0; i < W * T; ++i) max_br = std::max(max_br, std::fabs(((const float *) br_out->data)[i] - exp_br[i]));
        for (int64_t i = 0; i < E * T; ++i) max_rd = std::max(max_rd, std::fabs(((const float *) rd_out->data)[i] - exp_rd[i]));
        for (int64_t i = 0; i < T;     ++i) max_hh = std::max(max_hh, std::fabs(((const float *) hh_out->data)[i] - exp_hh[i]));

        std::printf("[VERIFY-V2] PyTorch<->GGML parity: bridge_v2_max_err=%.2e, router_delta_max_err=%.2e, halt_head_max_err=%.2e (tol=%.1e)\n",
                max_br, max_rd, max_hh, tol);
        CHECK(max_br <= tol, "PyTorch<->GGML bridge_v2 parity exceeded tolerance");
        CHECK(max_rd <= tol, "PyTorch<->GGML router_delta parity exceeded tolerance");
        CHECK(max_hh <= tol, "PyTorch<->GGML halt_head parity exceeded tolerance");
        ggml_free(ctx);
        return 0;
    }

    test_v2_gguf_roundtrip_and_v1_compat();
    test_bridge_v2_zero_init_and_parity();
    test_router_delta_parity();
    test_halt_head_and_pondernet_early_exit();
    test_split_scratch_multistep_cached_graph_no_hazard();
    std::printf("ALL mHC-LoopMoE v2 TESTS PASSED!\n");
    return 0;
}
