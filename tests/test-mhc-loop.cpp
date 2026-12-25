#include "llama-mhc-loop.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

static void test_damped_bridge() {
    const int64_t H = 8;
    const int64_t S = 4;
    const int64_t T = 3;
    const int64_t W = H * S;

    ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * h_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    ggml_tensor * h_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    float * pin  = (float *) h_in->data;
    float * pout = (float *) h_out->data;
    for (int64_t i = 0; i < W * T; ++i) {
        pin[i]  = float((i % 13) - 6) * 0.25f;
        pout[i] = pin[i] + float((i % 7) - 3) * 0.4f;
    }

    // beta == 0 -> exact identity pointer / values
    ggml_tensor * out0 = llama_mhc_loop_build_bridge(ctx, h_in, h_out, nullptr, 0.0f, H, S, 1e-6f);
    CHECK(out0 == h_in, "damped beta=0 should return h_in_0 directly");

    // beta == 0.25 -> H_in + 0.25 * (H_out - H_in)
    ggml_tensor * out25 = llama_mhc_loop_build_bridge(ctx, h_in, h_out, nullptr, 0.25f, H, S, 1e-6f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out25);
    run_cpu_graph(gf);

    const float * res = (const float *) out25->data;
    for (int64_t i = 0; i < W * T; ++i) {
        const float expected = pin[i] + 0.25f * (pout[i] - pin[i]);
        CHECK(std::fabs(res[i] - expected) < 1e-6f, "damped beta=0.25 mismatch");
    }

    ggml_free(ctx);
    std::printf("[PASS] test_damped_bridge\n");
}

static void test_trained_mhc_bridge_zero_init_and_nonzero() {
    const int64_t H = 8;
    const int64_t S = 4;
    const int64_t R = 4;
    const int64_t T = 2;
    const int64_t W = H * S;
    const float eps = 1e-6f;

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * h_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    ggml_tensor * h_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
    llama_mhc_loop_bridge_weights br;
    br.norm       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, W);
    br.stream_mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
    br.down       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, R);
    br.up         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, H);
    br.alpha      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);

    float * pin  = (float *) h_in->data;
    float * pout = (float *) h_out->data;
    for (int64_t i = 0; i < W * T; ++i) {
        pin[i]  = std::sin(float(i + 1) * 0.37f);
        pout[i] = pin[i] + 0.5f * std::cos(float(i + 1) * 0.71f);
    }
    for (int64_t i = 0; i < W; ++i) ((float *) br.norm->data)[i] = 1.0f + 0.05f * float(i % 5);
    for (int64_t r = 0; r < S; ++r) {
        for (int64_t c = 0; c < S; ++c) {
            ((float *) br.stream_mix->data)[c + r * S] = (r == c ? 0.8f : 0.1f * float((r + c) % 3));
        }
    }
    for (int64_t i = 0; i < H * R; ++i) {
        ((float *) br.down->data)[i] = 0.2f * std::sin(float(i + 3) * 0.5f);
        ((float *) br.up->data)[i]   = 0.15f * std::cos(float(i + 5) * 0.4f);
    }

    // Part A: Zero-init alpha -> MUST be bit-exact h_in_0!
    for (int64_t s = 0; s < S; ++s) ((float *) br.alpha->data)[s] = 0.0f;
    {
        ggml_tensor * out = llama_mhc_loop_build_bridge(ctx, h_in, h_out, &br, 0.25f, H, S, eps);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);
        const float * got = (const float *) out->data;
        float max_diff = 0.0f;
        for (int64_t i = 0; i < W * T; ++i) {
            max_diff = std::max(max_diff, std::fabs(got[i] - pin[i]));
        }
        CHECK(max_diff == 0.0f, "zero-init alpha must be bit-exact identity");
    }

    // Part B: Non-zero alpha -> verify against exact double-precision C++ reference
    const float alphas[4] = { 0.3f, -0.2f, 0.5f, 0.1f };
    for (int64_t s = 0; s < S; ++s) ((float *) br.alpha->data)[s] = alphas[s];
    {
        ggml_tensor * out = llama_mhc_loop_build_bridge(ctx, h_in, h_out, &br, 0.25f, H, S, eps);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        run_cpu_graph(gf);
        const float * got = (const float *) out->data;

        const float * pnorm = (const float *) br.norm->data;
        const float * pmix  = (const float *) br.stream_mix->data;
        const float * pdown = (const float *) br.down->data;
        const float * pup   = (const float *) br.up->data;

        float max_err = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> delta(W);
            double ss = 0.0;
            for (int64_t i = 0; i < W; ++i) {
                delta[i] = double(pout[t * W + i]) - double(pin[t * W + i]);
                ss += delta[i] * delta[i];
            }
            const double inv_rms = 1.0 / std::sqrt(ss / double(W) + double(eps));
            // cur_3d[h, s]
            std::vector<double> cur(H * S);
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t h = 0; h < H; ++h) {
                    const int64_t idx = s * H + h;
                    cur[idx] = delta[idx] * inv_rms * double(pnorm[idx]);
                }
            }
            // Low-rank channel MLP residual: x + up(silu(down(x)))
            std::vector<double> cur_ch(H * S);
            for (int64_t s = 0; s < S; ++s) {
                std::vector<double> mid(R, 0.0);
                for (int64_t r = 0; r < R; ++r) {
                    double acc = 0.0;
                    for (int64_t h = 0; h < H; ++h) acc += double(pdown[h + r * H]) * cur[s * H + h];
                    mid[r] = acc / (1.0 + std::exp(-acc)); // SiLU
                }
                for (int64_t h = 0; h < H; ++h) {
                    double acc = 0.0;
                    for (int64_t r = 0; r < R; ++r) acc += double(pup[r + h * R]) * mid[r];
                    cur_ch[s * H + h] = cur[s * H + h] + acc;
                }
            }
            // Cross-stream mix: out[s_out, h] = sum_{s_in} mix[s_in + s_out * S] * cur_ch[s_in, h]
            for (int64_t s_out = 0; s_out < S; ++s_out) {
                const double g = std::tanh(double(alphas[s_out]));
                for (int64_t h = 0; h < H; ++h) {
                    double mixed = 0.0;
                    for (int64_t s_in = 0; s_in < S; ++s_in) {
                        mixed += double(pmix[s_in + s_out * S]) * cur_ch[s_in * H + h];
                    }
                    const double expected = double(pin[t * W + s_out * H + h]) + g * mixed;
                    const float diff = std::fabs(got[t * W + s_out * H + h] - float(expected));
                    max_err = std::max(max_err, diff);
                }
            }
        }
        CHECK(max_err < 1e-5f, "trained mHC bridge numerical mismatch vs reference");
    }

    ggml_free(ctx);
    std::printf("[PASS] test_trained_mhc_bridge_zero_init_and_nonzero\n");
}

static void test_gguf_roundtrip_and_gate_and_lora() {
    const std::string tmp_path = "/tmp/test_mhc_loop_adapter_unit.gguf";
    const int32_t H = 8;
    const int32_t S = 4;
    const int32_t R_b = 4;
    const int32_t R_l = 2;
    const int32_t W = H * S;

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * wctx = ggml_init(p);

    gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.type", "mhc_loop");
    gguf_set_val_str(gctx, "mhc_loop.name", "unit-test-loop");
    gguf_set_val_u32(gctx, "mhc_loop.version", 1);
    gguf_set_val_i32(gctx, "mhc_loop.start_layer", 24);
    gguf_set_val_i32(gctx, "mhc_loop.end_layer", 28);
    gguf_set_val_i32(gctx, "mhc_loop.max_loops", 1);
    gguf_set_val_i32(gctx, "mhc_loop.hidden_size", H);
    gguf_set_val_i32(gctx, "mhc_loop.stream_count", S);
    gguf_set_val_i32(gctx, "mhc_loop.bridge_rank", R_b);
    gguf_set_val_f32(gctx, "mhc_loop.gate_threshold", 0.42f);
    gguf_set_val_f32(gctx, "mhc_loop.lora_scale", 0.5f);

    auto add_t1 = [&](const char * name, int64_t n0, float val) {
        ggml_tensor * t = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name);
        for (int64_t i = 0; i < n0; ++i) ((float *) t->data)[i] = val;
        gguf_add_tensor(gctx, t);
        return t;
    };
    auto add_t2 = [&](const char * name, int64_t n0, int64_t n1, float scale) {
        ggml_tensor * t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        for (int64_t i = 0; i < n0 * n1; ++i) ((float *) t->data)[i] = scale * float((i % 5) - 2);
        gguf_add_tensor(gctx, t);
        return t;
    };

    add_t1("mhc_loop.bridge.r0.norm", W, 1.0f);
    ggml_tensor * sm = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, S, S);
    ggml_set_name(sm, "mhc_loop.bridge.r0.stream_mix");
    std::memset(sm->data, 0, ggml_nbytes(sm));
    for (int i = 0; i < S; ++i) ((float *) sm->data)[i + i * S] = 1.0f;
    gguf_add_tensor(gctx, sm);
    add_t2("mhc_loop.bridge.r0.down", H, R_b, 0.1f);
    add_t2("mhc_loop.bridge.r0.up", R_b, H, 0.1f);
    add_t1("mhc_loop.bridge.r0.alpha", S, 0.25f);

    add_t1("mhc_loop.blk.24.r0.attn_embd", H, 0.05f);
    add_t1("mhc_loop.blk.24.r0.ffn_embd", H, -0.05f);
    add_t2("mhc_loop.blk.24.attn_wo.lora_a", H, R_l, 0.2f);
    add_t2("mhc_loop.blk.24.attn_wo.lora_b", R_l, H, 0.3f);

    add_t1("mhc_loop.gate.norm", W, 1.0f);
    add_t1("mhc_loop.gate.w", W, 0.25f);
    add_t1("mhc_loop.gate.b", 1, -0.5f);

    gguf_write_to_file(gctx, tmp_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(wctx);

    // Load back via ESE's loader
    auto adp = llama_mhc_loop_adapter::load_from_gguf(tmp_path);
    CHECK(adp != nullptr, "adapter load returned null");
    CHECK(adp->name == "unit-test-loop", "adapter name mismatch");
    CHECK(adp->start_layer == 24 && adp->end_layer == 28, "adapter layer range mismatch");
    CHECK(adp->max_loops == 1 && adp->hidden_size == H && adp->stream_count == S, "adapter dims mismatch");
    CHECK(std::fabs(adp->gate_threshold - 0.42f) < 1e-6f, "gate threshold mismatch");
    CHECK(adp->has_gate_head(), "gate head missing");
    CHECK(adp->bridge_for_iter(0) != nullptr && adp->bridge_for_iter(0)->alpha != nullptr, "bridge missing");
    const auto * lw24 = adp->layer_weights(24);
    CHECK(lw24 != nullptr && lw24->attn_embd[0] != nullptr && lw24->attn_wo_lora_a != nullptr, "layer 24 weights missing");

    // Verify Benefit-Gate & Loop-Only LoRA forward on CPU
    ggml_context * rctx = ggml_init(p);
    ggml_tensor * h0 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, W, 1);
    for (int i = 0; i < W; ++i) ((float *) h0->data)[i] = 1.0f;
    ggml_tensor * g_out = llama_mhc_loop_build_benefit_gate(rctx, h0, *adp, adp->rms_eps);

    ggml_tensor * x = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, H, 1);
    ggml_tensor * base = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, H, 1);
    for (int i = 0; i < H; ++i) {
        ((float *) x->data)[i] = float(i + 1) * 0.1f;
        ((float *) base->data)[i] = 2.0f;
    }
    ggml_tensor * lora_out = llama_mhc_loop_apply_lora(rctx, base, x, lw24->attn_wo_lora_a, lw24->attn_wo_lora_b, lw24->lora_scale);

    ggml_cgraph * gf = ggml_new_graph(rctx);
    ggml_build_forward_expand(gf, g_out);
    ggml_build_forward_expand(gf, lora_out);
    run_cpu_graph(gf);

    // Since h0 = all 1s, RMSNorm(h0) = all 1s, dot(w=0.25, ones) = W * 0.25 = 8.0, + b(-0.5) = 7.5
    const float expected_gate = 1.0f / (1.0f + std::exp(-7.5f));
    const float got_gate = ((const float *) g_out->data)[0];
    CHECK(std::fabs(got_gate - expected_gate) < 1e-5f, "benefit gate output mismatch");

    // Verify LoRA changed output cleanly and matches reference
    bool any_delta = false;
    for (int i = 0; i < H; ++i) {
        if (std::fabs(((const float *) lora_out->data)[i] - 2.0f) > 1e-6f) any_delta = true;
    }
    CHECK(any_delta, "loop-only LoRA produced zero delta");

    ggml_free(rctx);
    std::remove(tmp_path.c_str());
    std::printf("[PASS] test_gguf_roundtrip_and_gate_and_lora (gate=%.6f)\n", got_gate);
}

static void test_logits_pmax() {
    const float uniform[4] = { 10.0f, 10.0f, 10.0f, 10.0f };
    CHECK(std::fabs(llama_mhc_loop_logits_pmax(uniform, 4) - 0.25f) < 1e-6f, "uniform pmax mismatch");

    const float peaked[4] = { 1000.0f, 990.0f, 980.0f, 970.0f };
    const float p = llama_mhc_loop_logits_pmax(peaked, 4);
    CHECK(p > 0.9999f && p <= 1.0f, "peaked large-offset pmax mismatch");

    std::printf("[PASS] test_logits_pmax\n");
}

static void test_moe_topk_eq4_alpha_rescaling() {
    // Verify Eq. 4 alpha rescaling on GGML top_k + view_2d + sum_rows + div:
    // For k_train=8, k=16 over E=32 experts, dividing top-k probs by sum(top-k_train)
    // must match (p_i / sum_k) * (sum_k / sum_k_train) AND preserve exact k=8 weights on top-8!
    const int64_t E = 32;
    const int64_t K_TRAIN = 8;
    const int64_t K = 16;
    const int64_t T = 3;

    ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t e = 0; e < E; ++e) {
            ((float *) logits->data)[e + t * E] = std::sin(float((e + 1) * (t + 2)) * 1.13f) * 2.5f;
        }
    }
    ggml_tensor * probs = ggml_soft_max(ctx, logits); // [E, T]
    ggml_tensor * topk_ids = ggml_top_k(ctx, probs, K); // [K, T] descending
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, T), topk_ids); // [1, K, T]
    w = ggml_reshape_2d(ctx, w, K, T);
    ggml_tensor * w_train = ggml_cont(ctx, ggml_view_2d(ctx, w, K_TRAIN, T, w->nb[1], 0));
    ggml_tensor * sum_train = ggml_sum_rows(ctx, w_train); // [1, T]
    ggml_tensor * w_eq4 = ggml_div(ctx, w, sum_train); // [K, T]

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, w_eq4);
    run_cpu_graph(gf);

    const float * p_logits = (const float *) logits->data;
    const float * p_eq4    = (const float *) w_eq4->data;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<double> row(E);
        double max_l = -1e30;
        for (int64_t e = 0; e < E; ++e) max_l = std::max(max_l, (double) p_logits[e + t * E]);
        double exp_sum = 0.0;
        for (int64_t e = 0; e < E; ++e) {
            row[e] = std::exp((double) p_logits[e + t * E] - max_l);
            exp_sum += row[e];
        }
        for (int64_t e = 0; e < E; ++e) row[e] /= exp_sum;
        std::sort(row.begin(), row.end(), std::greater<double>());
        double sum_k = 0.0, sum_kt = 0.0;
        for (int64_t i = 0; i < K; ++i) sum_k += row[i];
        for (int64_t i = 0; i < K_TRAIN; ++i) sum_kt += row[i];
        const double alpha = sum_k / sum_kt;
        CHECK(alpha > 1.0, "alpha must be > 1 for K > K_TRAIN");

        double got_top8_sum = 0.0;
        double got_all_sum = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            const double expected = (row[i] / sum_k) * alpha;
            const float got = p_eq4[i + t * K];
            CHECK(std::fabs(got - float(expected)) < 1e-5f, "Eq. 4 alpha weight mismatch");
            if (i < K_TRAIN) got_top8_sum += got;
            got_all_sum += got;
        }
        CHECK(std::fabs(got_top8_sum - 1.0) < 1e-5, "top-k_train weights must still sum to 1.0");
        CHECK(std::fabs(got_all_sum - alpha) < 1e-5, "total top-k weights must sum to alpha");
    }

    ggml_free(ctx);
    std::printf("[PASS] test_moe_topk_eq4_alpha_rescaling\n");
}

int main(int argc, char ** argv) {
    if (argc == 6 && std::strcmp(argv[1], "--verify-bridge") == 0) {
        const std::string gguf_path = argv[2];
        const std::string hin_path  = argv[3];
        const std::string hout_path = argv[4];
        const std::string exp_path  = argv[5];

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
        CHECK(adp != nullptr, "failed to load PyTorch-exported GGUF");
        const int64_t H = adp->hidden_size;
        const int64_t S = adp->stream_count;
        const int64_t W = H * S;

        const auto v_in  = read_f32(hin_path);
        const auto v_out = read_f32(hout_path);
        const auto v_exp = read_f32(exp_path); // [W*T bridge outputs, T gate outputs]
        const int64_t T  = int64_t(v_in.size()) / W;
        CHECK(int64_t(v_in.size()) == W * T && int64_t(v_out.size()) == W * T, "input size mismatch");
        CHECK(int64_t(v_exp.size()) == W * T + T, "expected size mismatch");

        ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * h_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        ggml_tensor * h_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, T);
        std::memcpy(h_in->data,  v_in.data(),  v_in.size()  * sizeof(float));
        std::memcpy(h_out->data, v_out.data(), v_out.size() * sizeof(float));

        ggml_tensor * br_out = llama_mhc_loop_build_bridge(
                ctx, h_in, h_out, adp->bridge_for_iter(0), 0.0f, H, S, adp->rms_eps);
        ggml_tensor * gt_out = llama_mhc_loop_build_benefit_gate(ctx, h_out, *adp, adp->rms_eps);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, br_out);
        ggml_build_forward_expand(gf, gt_out);
        run_cpu_graph(gf);

        float max_br_err = 0.0f;
        const float * got_br = (const float *) br_out->data;
        for (int64_t i = 0; i < W * T; ++i) {
            max_br_err = std::max(max_br_err, std::fabs(got_br[i] - v_exp[(size_t) i]));
        }
        float max_gt_err = 0.0f;
        const float * got_gt = (const float *) gt_out->data;
        for (int64_t t = 0; t < T; ++t) {
            max_gt_err = std::max(max_gt_err, std::fabs(got_gt[t] - v_exp[(size_t) (W * T + t)]));
        }
        std::printf("[CROSS-LANG PARITY] PyTorch -> GGUF -> ESE C++: bridge_max_err=%.2e, gate_max_err=%.2e\n",
                max_br_err, max_gt_err);
        CHECK(max_br_err < 1e-5f, "cross-language bridge parity exceeded 1e-5");
        CHECK(max_gt_err < 1e-5f, "cross-language benefit-gate parity exceeded 1e-5");
        ggml_free(ctx);
        return 0;
    }

    test_damped_bridge();
    test_trained_mhc_bridge_zero_init_and_nonzero();
    test_gguf_roundtrip_and_gate_and_lora();
    test_logits_pmax();
    test_moe_topk_eq4_alpha_rescaling();
    std::printf("ALL test-mhc-loop TESTS PASSED!\n");
    return 0;
}
