#include "common.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// Internal runtime helpers declared in src/llama.cpp & test-nemotron-mtp-inspect.cpp
extern void llama_set_mtp_step_idx(struct llama_context * ctx, int32_t mtp_step_idx);
extern void llama_set_mtp_n_heads(struct llama_context * ctx, int32_t mtp_n_heads);
bool nemotron_test_layer_is_recurrent(const llama_model * model, uint32_t il);
bool nemotron_test_layer_has_eh_proj(const llama_model * model, uint32_t il);
bool nemotron_test_layer_has_attn_norm(const llama_model * model, uint32_t il);
bool nemotron_test_ctx_mtp_enabled(const llama_context * ctx);
size_t nemotron_test_kv_k_size(const llama_context * ctx);
size_t nemotron_test_kv_v_size(const llama_context * ctx);
bool nemotron_test_kv_has_k(const llama_context * ctx, uint32_t il);
bool nemotron_test_kv_has_v(const llama_context * ctx, uint32_t il);
bool nemotron_test_kv_has_s(const llama_context * ctx, uint32_t il);

static void check(bool cond, const char * msg) {
    if (!cond) {
        throw std::runtime_error(std::string("CHECK FAILED: ") + msg);
    }
}

namespace {

// Deterministic PRNG for reproducible synthetic weights (no std::mt19937 platform drift)
struct lcg_rng {
    uint64_t state;
    explicit lcg_rng(uint64_t seed) : state(seed) {}
    float uniform(float lo, float hi) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = double((state >> 11) & 0x1FFFFFFFFFFFFFULL) / double(1ULL << 53);
        return float(lo + (hi - lo) * u);
    }
};

struct nemotron_fixture_cfg {
    bool is_moe               = true;
    bool use_latent_moe       = true;
    bool use_shared_expert    = true;
    bool include_trunk        = true;
    bool include_mtp_tensors  = true;
    bool use_ffn_norm_alias   = false; // true => blk.{i}.ffn_norm instead of post_attention_norm
    uint32_t n_nextn          = 1;     // declared nextn_predict_layers

    uint32_t n_vocab          = 32;
    uint32_t n_embd           = 16;
    uint32_t n_head           = 2;
    uint32_t n_head_kv        = 1;
    uint32_t head_dim         = 8;

    uint32_t d_conv           = 4;
    uint32_t d_inner          = 16;
    uint32_t d_state          = 8;
    uint32_t ssm_dt_rank      = 2;
    uint32_t ssm_n_group      = 2;

    uint32_t n_expert         = 4;
    uint32_t n_expert_used    = 2;
    uint32_t n_ff_dense       = 12;
    uint32_t n_ff_exp         = 12;
    uint32_t n_ff_shexp       = 8;
    uint32_t moe_latent_size  = 8;
    bool     expert_w_norm    = true;
    float    expert_w_scale   = 2.5f;
    float    norm_eps         = 1e-5f;
    uint64_t seed             = 0xCAFEBABE12345678ULL;
};

struct mtp_block_weights {
    std::vector<float> enorm;
    std::vector<float> hnorm;
    std::vector<float> eh_proj;          // [2*n_embd, n_embd] (GGML ne0=2*n_embd, ne1=n_embd)
    std::vector<float> attn_norm;
    std::vector<float> wq;               // [n_embd, n_head*head_dim]
    std::vector<float> wk;               // [n_embd, n_head_kv*head_dim]
    std::vector<float> wv;               // [n_embd, n_head_kv*head_dim]
    std::vector<float> wo;               // [n_head*head_dim, n_embd]
    std::vector<float> post_attn_norm;   // [n_embd]
    // MoE
    std::vector<float> gate_inp;         // [n_embd, n_expert]
    std::vector<float> exp_probs_b;      // [n_expert]
    std::vector<float> latent_down;      // [n_embd, moe_n_embd]
    std::vector<float> latent_up;        // [moe_n_embd, n_embd]
    std::vector<float> up_exps;          // [moe_n_embd, n_ff_exp, n_expert]
    std::vector<float> down_exps;        // [n_ff_exp, moe_n_embd, n_expert]
    std::vector<float> up_shexp;         // [n_embd, n_ff_shexp]
    std::vector<float> down_shexp;       // [n_ff_shexp, n_embd]
    // Dense FFN (when !is_moe)
    std::vector<float> ffn_up;           // [n_embd, n_ff_dense]
    std::vector<float> ffn_down;         // [n_ff_dense, n_embd]
    std::vector<float> shared_head_norm; // [n_embd]
};

struct nemotron_fixture_data {
    std::filesystem::path path;
    std::vector<float> tok_embd;         // [n_embd, n_vocab]
    std::vector<float> output_norm;      // [n_embd]
    std::vector<float> output;           // [n_embd, n_vocab]
    std::vector<mtp_block_weights> mtp_blocks;

    ~nemotron_fixture_data() {
        std::error_code ec;
        if (!path.empty()) {
            std::filesystem::remove(path, ec);
        }
    }
};

static nemotron_fixture_data write_nemotron_fixture(const nemotron_fixture_cfg & cfg, const char * tag) {
    nemotron_fixture_data out;
    out.path = std::filesystem::temp_directory_path() /
        ("ese-nemotron-mtp-" + std::string(tag) + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");

    // Trunk: 3 layers = [0: Mamba-2 SSM, 1: NoPE Attention, 2: FFN/MoE]
    const uint32_t n_trunk = 3;
    const uint32_t n_layer = n_trunk + cfg.n_nextn;
    const std::string arch = cfg.is_moe ? "nemotron_h_moe" : "nemotron_h";

    auto * ctx_t = ggml_init({512 * ggml_tensor_overhead(), nullptr, true});
    check(ctx_t != nullptr, "ggml_init for synthetic Nemotron GGUF");
    auto * meta = gguf_init_empty();
    check(meta != nullptr, "gguf_init_empty");

    auto key = [&](const char * suffix) { return arch + "." + suffix; };

    gguf_set_val_str(meta, "general.architecture", arch.c_str());
    gguf_set_val_str(meta, "general.name", "synthetic-nemotron-mtp");

    // Simple deterministic vocab
    gguf_set_val_str(meta, "tokenizer.ggml.model", "gpt2");
    std::vector<std::string> tok_strs(cfg.n_vocab);
    std::vector<const char *> tok_ptrs(cfg.n_vocab);
    std::vector<int32_t> tok_types(cfg.n_vocab, 1);
    for (uint32_t v = 0; v < cfg.n_vocab; ++v) {
        tok_strs[v] = "tok_" + std::to_string(v);
        tok_ptrs[v] = tok_strs[v].c_str();
    }
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tok_ptrs.data(), cfg.n_vocab);
    gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), cfg.n_vocab);
    const char * dummy_merges[1] = { "tok_0 tok_1" };
    gguf_set_arr_str(meta, "tokenizer.ggml.merges", dummy_merges, 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(meta, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(meta, "tokenizer.ggml.add_eos_token", false);

    gguf_set_val_u32(meta, key("block_count").c_str(), n_layer);
    gguf_set_val_u32(meta, key("vocab_size").c_str(), cfg.n_vocab);
    gguf_set_val_u32(meta, key("context_length").c_str(), 128);
    gguf_set_val_u32(meta, key("embedding_length").c_str(), cfg.n_embd);
    gguf_set_val_u32(meta, key("attention.head_count").c_str(), cfg.n_head);
    gguf_set_val_u32(meta, key("attention.key_length").c_str(), cfg.head_dim);
    gguf_set_val_u32(meta, key("attention.value_length").c_str(), cfg.head_dim);
    gguf_set_val_f32(meta, key("attention.layer_norm_epsilon").c_str(), cfg.norm_eps);

    // Per-layer feed_forward_length & head_count_kv arrays
    std::vector<uint32_t> ff_arr(n_layer, 0);
    std::vector<uint32_t> kv_arr(n_layer, 0);
    kv_arr[1] = cfg.n_head_kv; // Layer 1: Attention
    ff_arr[2] = cfg.is_moe ? cfg.n_ff_exp : cfg.n_ff_dense; // Layer 2: FFN/MoE
    for (uint32_t i = n_trunk; i < n_layer; ++i) {
        kv_arr[i] = cfg.n_head_kv;
        ff_arr[i] = cfg.is_moe ? cfg.n_ff_exp : cfg.n_ff_dense;
    }
    gguf_set_arr_data(meta, key("feed_forward_length").c_str(), GGUF_TYPE_UINT32, ff_arr.data(), n_layer);
    gguf_set_arr_data(meta, key("attention.head_count_kv").c_str(), GGUF_TYPE_UINT32, kv_arr.data(), n_layer);

    // SSM metadata
    gguf_set_val_u32(meta, key("ssm.conv_kernel").c_str(), cfg.d_conv);
    gguf_set_val_u32(meta, key("ssm.inner_size").c_str(), cfg.d_inner);
    gguf_set_val_u32(meta, key("ssm.state_size").c_str(), cfg.d_state);
    gguf_set_val_u32(meta, key("ssm.time_step_rank").c_str(), cfg.ssm_dt_rank);
    gguf_set_val_u32(meta, key("ssm.group_count").c_str(), cfg.ssm_n_group);

    if (cfg.is_moe) {
        gguf_set_val_u32(meta, key("expert_count").c_str(), cfg.n_expert);
        gguf_set_val_u32(meta, key("expert_used_count").c_str(), cfg.n_expert_used);
        gguf_set_val_u32(meta, key("expert_feed_forward_length").c_str(), cfg.n_ff_exp);
        if (cfg.use_shared_expert) {
            gguf_set_val_u32(meta, key("expert_shared_feed_forward_length").c_str(), cfg.n_ff_shexp);
            gguf_set_val_u32(meta, key("expert_shared_count").c_str(), 1);
        }
        gguf_set_val_bool(meta, key("expert_weights_norm").c_str(), cfg.expert_w_norm);
        gguf_set_val_f32(meta, key("expert_weights_scale").c_str(), cfg.expert_w_scale);
        if (cfg.use_latent_moe) {
            gguf_set_val_u32(meta, key("moe_latent_size").c_str(), cfg.moe_latent_size);
        }
    }
    if (cfg.n_nextn > 0) {
        gguf_set_val_u32(meta, key("nextn_predict_layers").c_str(), cfg.n_nextn);
    }

    lcg_rng rng(cfg.seed);
    std::deque<std::vector<float>> storage;

    auto add_1d = [&](const std::string & name, int64_t ne0, float lo, float hi) -> const std::vector<float> & {
        auto * t = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back((size_t) ne0);
        for (float & v : storage.back()) v = rng.uniform(lo, hi);
        t->data = storage.back().data();
        gguf_add_tensor(meta, t);
        return storage.back();
    };
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, float lo, float hi) -> const std::vector<float> & {
        auto * t = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back((size_t) (ne0 * ne1));
        for (float & v : storage.back()) v = rng.uniform(lo, hi);
        t->data = storage.back().data();
        gguf_add_tensor(meta, t);
        return storage.back();
    };
    auto add_3d = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, float lo, float hi) -> const std::vector<float> & {
        auto * t = ggml_new_tensor_3d(ctx_t, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back((size_t) (ne0 * ne1 * ne2));
        for (float & v : storage.back()) v = rng.uniform(lo, hi);
        t->data = storage.back().data();
        gguf_add_tensor(meta, t);
        return storage.back();
    };

    // Shared embeddings and output head
    out.tok_embd    = add_2d("token_embd.weight",  cfg.n_embd, cfg.n_vocab, -0.4f, 0.4f);
    out.output_norm = add_1d("output_norm.weight", cfg.n_embd, 0.7f, 1.3f);
    out.output      = add_2d("output.weight",      cfg.n_embd, cfg.n_vocab, -0.35f, 0.35f);

    const int64_t moe_n_embd = (cfg.is_moe && cfg.use_latent_moe) ? (int64_t) cfg.moe_latent_size : (int64_t) cfg.n_embd;

    if (cfg.include_trunk) {
        // Layer 0: Mamba-2 SSM
        const int64_t ch = (int64_t) cfg.d_inner + 2 * (int64_t) cfg.ssm_n_group * (int64_t) cfg.d_state;
        const int64_t d_in_proj = 2 * (int64_t) cfg.d_inner + 2 * (int64_t) cfg.ssm_n_group * (int64_t) cfg.d_state + (int64_t) cfg.ssm_dt_rank;
        add_1d("blk.0.attn_norm.weight", cfg.n_embd, 0.8f, 1.2f);
        add_2d("blk.0.ssm_in.weight", cfg.n_embd, d_in_proj, -0.2f, 0.2f);
        add_2d("blk.0.ssm_conv1d.weight", cfg.d_conv, ch, -0.2f, 0.2f);
        add_1d("blk.0.ssm_conv1d.bias", ch, -0.1f, 0.1f);
        add_1d("blk.0.ssm_dt.bias", cfg.ssm_dt_rank, -0.5f, 0.5f);
        add_2d("blk.0.ssm_a", 1, cfg.ssm_dt_rank, -1.0f, -0.1f);
        add_2d("blk.0.ssm_d", 1, cfg.ssm_dt_rank, 0.5f, 1.5f);
        add_2d("blk.0.ssm_norm.weight", cfg.d_inner / cfg.ssm_n_group, cfg.ssm_n_group, 0.8f, 1.2f);
        add_2d("blk.0.ssm_out.weight", cfg.d_inner, cfg.n_embd, -0.2f, 0.2f);

        // Layer 1: NoPE GQA Attention
        add_1d("blk.1.attn_norm.weight", cfg.n_embd, 0.8f, 1.2f);
        add_2d("blk.1.attn_q.weight", cfg.n_embd, cfg.n_head * cfg.head_dim, -0.25f, 0.25f);
        add_2d("blk.1.attn_k.weight", cfg.n_embd, cfg.n_head_kv * cfg.head_dim, -0.25f, 0.25f);
        add_2d("blk.1.attn_v.weight", cfg.n_embd, cfg.n_head_kv * cfg.head_dim, -0.25f, 0.25f);
        add_2d("blk.1.attn_output.weight", cfg.n_head * cfg.head_dim, cfg.n_embd, -0.25f, 0.25f);

        // Layer 2: MoE or Dense FFN
        add_1d("blk.2.attn_norm.weight", cfg.n_embd, 0.8f, 1.2f);
        if (cfg.is_moe) {
            add_2d("blk.2.ffn_gate_inp.weight", cfg.n_embd, cfg.n_expert, -0.3f, 0.3f);
            add_1d("blk.2.exp_probs_b.bias", cfg.n_expert, -0.1f, 0.1f);
            if (cfg.use_latent_moe) {
                add_2d("blk.2.ffn_latent_down.weight", cfg.n_embd, moe_n_embd, -0.25f, 0.25f);
                add_2d("blk.2.ffn_latent_up.weight", moe_n_embd, cfg.n_embd, -0.25f, 0.25f);
            }
            add_3d("blk.2.ffn_up_exps.weight", moe_n_embd, cfg.n_ff_exp, cfg.n_expert, -0.25f, 0.25f);
            add_3d("blk.2.ffn_down_exps.weight", cfg.n_ff_exp, moe_n_embd, cfg.n_expert, -0.25f, 0.25f);
            if (cfg.use_shared_expert) {
                add_2d("blk.2.ffn_up_shexp.weight", cfg.n_embd, cfg.n_ff_shexp, -0.25f, 0.25f);
                add_2d("blk.2.ffn_down_shexp.weight", cfg.n_ff_shexp, cfg.n_embd, -0.25f, 0.25f);
            }
        } else {
            add_2d("blk.2.ffn_up.weight", cfg.n_embd, cfg.n_ff_dense, -0.25f, 0.25f);
            add_2d("blk.2.ffn_down.weight", cfg.n_ff_dense, cfg.n_embd, -0.25f, 0.25f);
        }
    }

    if (cfg.include_mtp_tensors && cfg.n_nextn > 0) {
        out.mtp_blocks.resize(cfg.n_nextn);
        for (uint32_t d = 0; d < cfg.n_nextn; ++d) {
            const uint32_t il = n_trunk + d;
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & w = out.mtp_blocks[d];

            w.enorm   = add_1d(p + "nextn.enorm.weight",   cfg.n_embd, 0.6f, 1.4f);
            w.hnorm   = add_1d(p + "nextn.hnorm.weight",   cfg.n_embd, 0.6f, 1.4f);
            w.eh_proj = add_2d(p + "nextn.eh_proj.weight", 2 * cfg.n_embd, cfg.n_embd, -0.25f, 0.25f);

            w.attn_norm = add_1d(p + "attn_norm.weight",   cfg.n_embd, 0.7f, 1.3f);
            w.wq        = add_2d(p + "attn_q.weight",      cfg.n_embd, cfg.n_head * cfg.head_dim, -0.25f, 0.25f);
            w.wk        = add_2d(p + "attn_k.weight",      cfg.n_embd, cfg.n_head_kv * cfg.head_dim, -0.25f, 0.25f);
            w.wv        = add_2d(p + "attn_v.weight",      cfg.n_embd, cfg.n_head_kv * cfg.head_dim, -0.25f, 0.25f);
            w.wo        = add_2d(p + "attn_output.weight", cfg.n_head * cfg.head_dim, cfg.n_embd, -0.25f, 0.25f);

            const std::string post_norm_name = cfg.use_ffn_norm_alias
                ? (p + "ffn_norm.weight")
                : (p + "post_attention_norm.weight");
            w.post_attn_norm = add_1d(post_norm_name, cfg.n_embd, 0.7f, 1.3f);

            if (cfg.is_moe) {
                w.gate_inp    = add_2d(p + "ffn_gate_inp.weight", cfg.n_embd, cfg.n_expert, -0.35f, 0.35f);
                w.exp_probs_b = add_1d(p + "exp_probs_b.bias",    cfg.n_expert, -0.15f, 0.15f);
                if (cfg.use_latent_moe) {
                    w.latent_down = add_2d(p + "ffn_latent_down.weight", cfg.n_embd, moe_n_embd, -0.25f, 0.25f);
                    w.latent_up   = add_2d(p + "ffn_latent_up.weight",   moe_n_embd, cfg.n_embd, -0.25f, 0.25f);
                }
                w.up_exps   = add_3d(p + "ffn_up_exps.weight",   moe_n_embd, cfg.n_ff_exp, cfg.n_expert, -0.25f, 0.25f);
                w.down_exps = add_3d(p + "ffn_down_exps.weight", cfg.n_ff_exp, moe_n_embd, cfg.n_expert, -0.25f, 0.25f);
                if (cfg.use_shared_expert) {
                    w.up_shexp   = add_2d(p + "ffn_up_shexp.weight",   cfg.n_embd, cfg.n_ff_shexp, -0.25f, 0.25f);
                    w.down_shexp = add_2d(p + "ffn_down_shexp.weight", cfg.n_ff_shexp, cfg.n_embd, -0.25f, 0.25f);
                }
            } else {
                w.ffn_up   = add_2d(p + "ffn_up.weight",   cfg.n_embd, cfg.n_ff_dense, -0.25f, 0.25f);
                w.ffn_down = add_2d(p + "ffn_down.weight", cfg.n_ff_dense, cfg.n_embd, -0.25f, 0.25f);
            }

            w.shared_head_norm = add_1d(p + "nextn.shared_head_norm.weight", cfg.n_embd, 0.7f, 1.3f);
        }
    }

    gguf_write_to_file(meta, out.path.string().c_str(), false);
    gguf_free(meta);
    ggml_free(ctx_t);
    return out;
}

// ---- Independent FP64 mathematical reference for Nemotron-H / Nemotron-H-MoE MTP ----
static std::vector<double> ref_rmsnorm(const std::vector<double> & x, const std::vector<float> & gamma, double eps) {
    const size_t n = x.size();
    double sum_sq = 0.0;
    for (double v : x) sum_sq += v * v;
    const double inv_rms = 1.0 / std::sqrt(sum_sq / double(n) + eps);
    std::vector<double> y(n);
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] * inv_rms * double(gamma[i]);
    }
    return y;
}

// GGML matmul convention: W has shape [in_dim, out_dim] (row-major: out_row * in_dim + in_col)
static std::vector<double> ref_linear(const std::vector<double> & x, const std::vector<float> & W, size_t in_dim, size_t out_dim, size_t offset = 0) {
    std::vector<double> y(out_dim, 0.0);
    for (size_t o = 0; o < out_dim; ++o) {
        double acc = 0.0;
        const size_t row = offset + o * in_dim;
        for (size_t i = 0; i < in_dim; ++i) {
            acc += double(W[row + i]) * x[i];
        }
        y[o] = acc;
    }
    return y;
}

struct ref_mtp_kv_cache {
    std::vector<std::vector<double>> K; // [pos][n_head_kv * head_dim]
    std::vector<std::vector<double>> V; // [pos][n_head_kv * head_dim]
};

static void ref_mtp_step(
        const nemotron_fixture_cfg  & cfg,
        const nemotron_fixture_data & fix,
        const mtp_block_weights     & w,
        ref_mtp_kv_cache            & kv,
        llama_token                   tok,
        const std::vector<double>   & prev_hidden,
        bool                          compute_output,
        std::vector<double>         * out_hidden,
        std::vector<double>         * out_logits) {
    const size_t D = cfg.n_embd;

    // 1. Token embedding lookup
    std::vector<double> tok_emb(D);
    for (size_t i = 0; i < D; ++i) {
        tok_emb[i] = double(fix.tok_embd[size_t(tok) * D + i]);
    }

    // 2. enorm(tok_emb), hnorm(prev_hidden), concat([e_norm, h_norm]), eh_proj
    auto e_norm = ref_rmsnorm(tok_emb, w.enorm, cfg.norm_eps);
    auto h_norm = ref_rmsnorm(prev_hidden, w.hnorm, cfg.norm_eps);
    std::vector<double> concat(2 * D);
    for (size_t i = 0; i < D; ++i) {
        concat[i]     = e_norm[i];
        concat[D + i] = h_norm[i];
    }
    std::vector<double> cur = ref_linear(concat, w.eh_proj, 2 * D, D);

    // 3. NoPE GQA Attention sub-layer + residual
    {
        auto attn_in = ref_rmsnorm(cur, w.attn_norm, cfg.norm_eps);
        const size_t q_dim  = cfg.n_head * cfg.head_dim;
        const size_t kv_dim = cfg.n_head_kv * cfg.head_dim;
        auto q = ref_linear(attn_in, w.wq, D, q_dim);
        auto k = ref_linear(attn_in, w.wk, D, kv_dim);
        auto v = ref_linear(attn_in, w.wv, D, kv_dim);
        kv.K.push_back(k);
        kv.V.push_back(v);

        const size_t n_past = kv.K.size();
        const double scale  = 1.0 / std::sqrt(double(cfg.head_dim));
        const size_t gqa_ratio = cfg.n_head / cfg.n_head_kv;

        std::vector<double> attn_cat(q_dim, 0.0);
        for (size_t h = 0; h < cfg.n_head; ++h) {
            const size_t h_kv = h / gqa_ratio;
            std::vector<double> scores(n_past, 0.0);
            double max_s = -1e300;
            for (size_t t = 0; t < n_past; ++t) {
                double dot = 0.0;
                for (size_t j = 0; j < cfg.head_dim; ++j) {
                    dot += q[h * cfg.head_dim + j] * kv.K[t][h_kv * cfg.head_dim + j];
                }
                scores[t] = dot * scale;
                max_s = std::max(max_s, scores[t]);
            }
            double sum_e = 0.0;
            for (size_t t = 0; t < n_past; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            for (size_t t = 0; t < n_past; ++t) {
                const double p = scores[t] / sum_e;
                for (size_t j = 0; j < cfg.head_dim; ++j) {
                    attn_cat[h * cfg.head_dim + j] += p * kv.V[t][h_kv * cfg.head_dim + j];
                }
            }
        }
        auto attn_out = ref_linear(attn_cat, w.wo, q_dim, D);
        for (size_t i = 0; i < D; ++i) {
            cur[i] += attn_out[i];
        }
    }

    if (!compute_output) {
        return;
    }

    // 4. MoE (LatentMoE + Shared Expert) or Dense FFN sub-layer + residual
    {
        auto ffn_in = ref_rmsnorm(cur, w.post_attn_norm, cfg.norm_eps);
        std::vector<double> ffn_out(D, 0.0);

        if (cfg.is_moe) {
            const size_t moe_D = cfg.use_latent_moe ? cfg.moe_latent_size : D;
            auto router_logits = ref_linear(ffn_in, w.gate_inp, D, cfg.n_expert);
            std::vector<double> probs(cfg.n_expert);
            std::vector<double> sel_scores(cfg.n_expert);
            for (size_t e = 0; e < cfg.n_expert; ++e) {
                probs[e]      = 1.0 / (1.0 + std::exp(-router_logits[e]));
                sel_scores[e] = probs[e] + double(w.exp_probs_b[e]);
            }
            std::vector<size_t> order(cfg.n_expert);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return sel_scores[a] > sel_scores[b];
            });

            double w_sum = 0.0;
            for (size_t k = 0; k < cfg.n_expert_used; ++k) {
                w_sum += probs[order[k]];
            }
            auto inp_latent = cfg.use_latent_moe
                ? ref_linear(ffn_in, w.latent_down, D, moe_D)
                : ffn_in;

            std::vector<double> moe_accum(moe_D, 0.0);
            for (size_t k = 0; k < cfg.n_expert_used; ++k) {
                const size_t e = order[k];
                double weight = probs[e];
                if (cfg.expert_w_norm) {
                    weight /= (w_sum + 1e-20);
                }
                if (cfg.expert_w_scale > 0.0f && cfg.expert_w_scale != 1.0f) {
                    weight *= double(cfg.expert_w_scale);
                }
                const size_t up_off   = e * (moe_D * cfg.n_ff_exp);
                const size_t down_off = e * (cfg.n_ff_exp * moe_D);
                auto h = ref_linear(inp_latent, w.up_exps, moe_D, cfg.n_ff_exp, up_off);
                for (double & v : h) {
                    const double r = std::max(0.0, v);
                    v = r * r;
                }
                auto e_out = ref_linear(h, w.down_exps, cfg.n_ff_exp, moe_D, down_off);
                for (size_t i = 0; i < moe_D; ++i) {
                    moe_accum[i] += weight * e_out[i];
                }
            }
            auto moe_proj = cfg.use_latent_moe
                ? ref_linear(moe_accum, w.latent_up, moe_D, D)
                : moe_accum;

            ffn_out = moe_proj;
            if (cfg.use_shared_expert) {
                auto sh = ref_linear(ffn_in, w.up_shexp, D, cfg.n_ff_shexp);
                for (double & v : sh) {
                    const double r = std::max(0.0, v);
                    v = r * r;
                }
                auto sh_out = ref_linear(sh, w.down_shexp, cfg.n_ff_shexp, D);
                for (size_t i = 0; i < D; ++i) {
                    ffn_out[i] += sh_out[i];
                }
            }
        } else {
            auto h = ref_linear(ffn_in, w.ffn_up, D, cfg.n_ff_dense);
            for (double & v : h) {
                const double r = std::max(0.0, v);
                v = r * r;
            }
            ffn_out = ref_linear(h, w.ffn_down, cfg.n_ff_dense, D);
        }

        for (size_t i = 0; i < D; ++i) {
            cur[i] += ffn_out[i];
        }
    }

    // 5. Final head RMSNorm (shared_head_norm) + LM head
    auto h_out = ref_rmsnorm(cur, w.shared_head_norm, cfg.norm_eps);
    auto logits = ref_linear(h_out, fix.output, D, cfg.n_vocab);
    if (out_hidden) *out_hidden = std::move(h_out);
    if (out_logits) *out_logits = std::move(logits);
}

static double max_abs_diff(const float * a, const std::vector<double> & b) {
    double m = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        m = std::max(m, std::abs(double(a[i]) - b[i]));
    }
    return m;
}

static double max_abs_diff_f32(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "vector sizes match");
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    }
    return m;
}

// Test 1: Hparams preservation, KV/recurrent isolation, opt-out, legacy trim fallback, companion package
static void test_hparams_and_packaging() {
    std::printf("[Test 1] Hparams preservation, KV/recurrent isolation, fallback & companion packaging...\n");

    nemotron_fixture_cfg cfg;
    auto fix = write_nemotron_fixture(cfg, "embedded-moe");

    // 1A. Embedded MTP loaded with mparams.mtp = true
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.mtp = true;
    llama_model * model = llama_model_load_from_file(fix.path.string().c_str(), mparams);
    check(model != nullptr, "load embedded Nemotron-H-MoE MTP model");
    check(llama_model_is_nemotron_h_family(model), "llama_model_is_nemotron_h_family");
    check(llama_n_layer(model) == 4, "n_layer == 4 (3 trunk + 1 MTP)");
    check(llama_model_n_nextn_layer(model) == 1, "nextn_predict_layers == 1");
    check(llama_model_mtp_package(model) == LLAMA_MTP_PACKAGE_EMBEDDED, "package == EMBEDDED");

    // Verify recurrent mask: ONLY trunk layer 0 is recurrent; MTP layer 3 is NEVER recurrent
    check( nemotron_test_layer_is_recurrent(model, 0), "layer 0 (Mamba-2) is recurrent");
    check(!nemotron_test_layer_is_recurrent(model, 1), "layer 1 (Attention) is not recurrent");
    check(!nemotron_test_layer_is_recurrent(model, 2), "layer 2 (LatentMoE) is not recurrent");
    check(!nemotron_test_layer_is_recurrent(model, 3), "layer 3 (MTP) is NOT recurrent");

    // Verify MTP context allocates KV ONLY for layer 3 and ZERO recurrent states
    llama_context_params cparams_mtp = llama_context_default_params();
    cparams_mtp.n_ctx = 64;
    cparams_mtp.n_batch = 16;
    cparams_mtp.n_ubatch = 16;
    cparams_mtp.n_seq_max = 1;
    cparams_mtp.flash_attn = false;
    cparams_mtp.offload_kqv = false;
    cparams_mtp.mtp = true;
    cparams_mtp.mtp_op_type = MTP_OP_WARMUP;
    cparams_mtp.embeddings = true;
    llama_context * ctx_mtp = llama_init_from_model(model, cparams_mtp);
    check(ctx_mtp != nullptr, "create MTP-only context");
    check(nemotron_test_ctx_mtp_enabled(ctx_mtp), "cparams.mtp preserved for Nemotron-H-MoE");
    check(nemotron_test_kv_k_size(ctx_mtp) == 4 && nemotron_test_kv_v_size(ctx_mtp) == 4, "MTP KV vectors sized to 4");
    check(!nemotron_test_kv_has_k(ctx_mtp, 0) && !nemotron_test_kv_has_k(ctx_mtp, 1) && !nemotron_test_kv_has_k(ctx_mtp, 2),
          "MTP context skips trunk KV layers 0..2");
    check(!nemotron_test_kv_has_s(ctx_mtp, 0) && !nemotron_test_kv_has_s(ctx_mtp, 3),
          "MTP context allocates zero trunk SSM states");
    check(nemotron_test_kv_has_k(ctx_mtp, 3) && nemotron_test_kv_has_v(ctx_mtp, 3),
          "MTP context allocates K/V for layer 3");
    llama_free(ctx_mtp);

    // Capture trunk logits when loaded with mtp=true
    llama_context_params cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx = 64;
    cparams_tgt.n_batch = 16;
    cparams_tgt.n_ubatch = 16;
    cparams_tgt.n_seq_max = 1;
    cparams_tgt.flash_attn = false;
    cparams_tgt.offload_kqv = false;
    cparams_tgt.mtp = true;
    cparams_tgt.mtp_op_type = MTP_OP_NONE;
    llama_context * ctx_tgt = llama_init_from_model(model, cparams_tgt);
    check(ctx_tgt != nullptr, "create target context with mtp=true");
    check(nemotron_test_kv_has_s(ctx_tgt, 0) && nemotron_test_kv_has_k(ctx_tgt, 0), "trunk layer 0 Mamba-2 caches present");
    check(!nemotron_test_kv_has_s(ctx_tgt, 3), "trunk context does not allocate SSM state for MTP layer 3");

    llama_batch b = llama_batch_init(3, 0, 1);
    common_batch_add(b, 3, 0, {0}, false);
    common_batch_add(b, 7, 1, {0}, false);
    common_batch_add(b, 11, 2, {0}, true);
    check(llama_decode(ctx_tgt, b) == 0, "trunk decode with mtp=true");
    const float * l_mtp_on = llama_get_logits_ith(ctx_tgt, 2);
    check(l_mtp_on != nullptr, "logits present with mtp=true");
    std::vector<float> logits_mtp_on(l_mtp_on, l_mtp_on + cfg.n_vocab);
    llama_free(ctx_tgt);
    llama_free_model(model);

    // 1B. Same GGUF loaded with mparams.mtp = false (opt-out): skips MTP tensors, trunk logits identical
    mparams.mtp = false;
    llama_model * model_off = llama_model_load_from_file(fix.path.string().c_str(), mparams);
    check(model_off != nullptr, "load embedded GGUF with mtp=false");
    check(llama_model_mtp_package(model_off) == LLAMA_MTP_PACKAGE_TARGET_ONLY, "mtp=false skips MTP tail -> TARGET_ONLY");
    check(!nemotron_test_layer_has_eh_proj(model_off, 3), "mtp=false skipped blk.3.nextn.eh_proj");

    cparams_tgt.mtp = false;
    llama_context * ctx_off = llama_init_from_model(model_off, cparams_tgt);
    check(ctx_off != nullptr, "create target context with mtp=false");
    check(llama_decode(ctx_off, b) == 0, "trunk decode with mtp=false");
    const float * l_mtp_off = llama_get_logits_ith(ctx_off, 2);
    check(l_mtp_off != nullptr, "logits present with mtp=false");
    std::vector<float> logits_mtp_off(l_mtp_off, l_mtp_off + cfg.n_vocab);
    const double diff_on_off = max_abs_diff_f32(logits_mtp_on, logits_mtp_off);
    check(diff_on_off < 1e-5, "trunk logits identical between mtp=true and mtp=false");
    llama_free(ctx_off);
    llama_free_model(model_off);

    // 1C. Legacy/stripped GGUF declaring nextn_predict_layers = 1 WITHOUT MTP tensors -> trims cleanly
    nemotron_fixture_cfg legacy_cfg = cfg;
    legacy_cfg.include_mtp_tensors = false;
    auto legacy_fix = write_nemotron_fixture(legacy_cfg, "legacy-stripped");
    mparams.mtp = true;
    llama_model * model_legacy = llama_model_load_from_file(legacy_fix.path.string().c_str(), mparams);
    check(model_legacy != nullptr, "load legacy stripped Nemotron GGUF gracefully");
    check(llama_n_layer(model_legacy) == 3, "legacy stripped trims n_layer to 3");
    check(llama_model_n_nextn_layer(model_legacy) == 0, "legacy stripped sets nextn_predict_layers=0");
    check(llama_model_mtp_package(model_legacy) == LLAMA_MTP_PACKAGE_TARGET_ONLY, "legacy stripped -> TARGET_ONLY");

    llama_context * ctx_legacy = llama_init_from_model(model_legacy, cparams_tgt);
    check(ctx_legacy != nullptr, "create context for legacy stripped model");
    check(llama_decode(ctx_legacy, b) == 0, "decode legacy stripped model");
    llama_free(ctx_legacy);
    llama_free_model(model_legacy);

    // 1D. Companion-only Nemotron MTP GGUF (predictor-only, no trunk blk.0..2)
    nemotron_fixture_cfg comp_cfg = cfg;
    comp_cfg.include_trunk = false;
    auto comp_fix = write_nemotron_fixture(comp_cfg, "companion-only");
    mparams.mtp = true;
    llama_model * model_comp = llama_model_load_from_file(comp_fix.path.string().c_str(), mparams);
    check(model_comp != nullptr, "load standalone companion Nemotron MTP GGUF");
    check(llama_model_mtp_package(model_comp) == LLAMA_MTP_PACKAGE_COMPANION, "companion package == COMPANION");
    check(!nemotron_test_layer_has_attn_norm(model_comp, 0) && nemotron_test_layer_has_eh_proj(model_comp, 3),
          "companion has no trunk tensors and has MTP tail tensors");
    llama_free_model(model_comp);

    llama_batch_free(b);
    std::printf("  PASSED (trunk mtp_on vs mtp_off max_abs_diff = %.2e)\n", diff_on_off);
}

// Test 2: Exact numerical forward-pass parity (warmup + step 0 + chained shared-weight step 1)
static void test_mtp_numerical_parity() {
    std::printf("[Test 2] Nemotron-H-MoE MTP numerical parity (LatentMoE + SharedExp + NoPE + RMSNorm + chained repeated step)...\n");

    nemotron_fixture_cfg cfg;
    cfg.is_moe = true;
    cfg.use_latent_moe = true;
    cfg.use_shared_expert = true;
    cfg.n_nextn = 1;
    auto fix = write_nemotron_fixture(cfg, "parity-moe");

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.mtp = true;
    llama_model * model = llama_model_load_from_file(fix.path.string().c_str(), mparams);
    check(model != nullptr, "load parity model");

    llama_context_params cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx = 64;
    cparams_tgt.n_batch = 16;
    cparams_tgt.n_ubatch = 16;
    cparams_tgt.n_seq_max = 1;
    cparams_tgt.flash_attn = false;
    cparams_tgt.offload_kqv = false;
    cparams_tgt.mtp = true;
    cparams_tgt.mtp_op_type = MTP_OP_NONE;
    llama_context * ctx_tgt = llama_init_from_model(model, cparams_tgt);
    check(ctx_tgt != nullptr, "create parity target ctx");

    llama_context_params cparams_mtp = cparams_tgt;
    cparams_mtp.mtp_op_type = MTP_OP_WARMUP;
    cparams_mtp.embeddings = true;
    cparams_mtp.type_k = GGML_TYPE_F32;
    cparams_mtp.type_v = GGML_TYPE_F32;
    llama_context * ctx_mtp = llama_init_from_model(model, cparams_mtp);
    check(ctx_mtp != nullptr, "create parity MTP ctx");

    // 1. Target trunk forward on 3-token prompt [4, 9, 15]
    const std::vector<llama_token> prompt = {4, 9, 15};
    llama_batch b_prompt = llama_batch_init(3, 0, 1);
    for (int i = 0; i < 3; ++i) {
        common_batch_add(b_prompt, prompt[i], i, {0}, i == 2);
    }
    check(llama_decode(ctx_tgt, b_prompt) == 0, "target trunk prompt decode");

    // Extract all 3 target hidden rows from result_norm (contiguously stored in ctx_tgt->embd when cparams.mtp=true)
    const float * all_tgt_h = llama_get_embeddings(ctx_tgt);
    check(all_tgt_h != nullptr, "target hidden rows buffer available for MTP");
    std::vector<std::vector<double>> tgt_h(3, std::vector<double>(cfg.n_embd, 0.0));
    for (int i = 0; i < 3; ++i) {
        const float * h = all_tgt_h + (size_t) i * cfg.n_embd;
        for (uint32_t j = 0; j < cfg.n_embd; ++j) tgt_h[i][j] = double(h[j]);
    }

    // 2. MTP prompt warmup with shifted hidden rows: [0, H_0, H_1]
    std::vector<float> shifted_h(3 * cfg.n_embd, 0.0f);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) {
        shifted_h[1 * cfg.n_embd + j] = float(tgt_h[0][j]);
        shifted_h[2 * cfg.n_embd + j] = float(tgt_h[1][j]);
    }
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, shifted_h.data(), shifted_h.size()),
          "set warmup hidden rows");

    llama_batch b_warm = llama_batch_init(3, 0, 1);
    for (int i = 0; i < 3; ++i) {
        common_batch_add(b_warm, prompt[i], i, {0}, false);
    }
    llama_set_mtp_op_type(ctx_mtp, MTP_OP_WARMUP);
    check(llama_decode(ctx_mtp, b_warm) == 0, "MTP warmup decode");

    // Mirror warmup in FP64 reference KV cache
    ref_mtp_kv_cache ref_kv;
    std::vector<double> zero_h(cfg.n_embd, 0.0);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv, prompt[0], zero_h,   false, nullptr, nullptr);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv, prompt[1], tgt_h[0], false, nullptr, nullptr);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv, prompt[2], tgt_h[1], false, nullptr, nullptr);

    // 3. MTP Draft Step 0 (pos=3, token=21, hidden=H_2)
    const llama_token tok_s0 = 21;
    std::vector<float> h_s0(cfg.n_embd);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) h_s0[j] = float(tgt_h[2][j]);
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, h_s0.data(), h_s0.size()),
          "set step-0 hidden state");

    llama_batch b_step = llama_batch_init(1, 0, 1);
    common_batch_add(b_step, tok_s0, 3, {0}, true);
    llama_set_mtp_n_heads(ctx_mtp, 1);
    llama_set_mtp_step_idx(ctx_mtp, 0);
    llama_set_mtp_op_type(ctx_mtp, MTP_OP_DRAFT_GEN);
    check(llama_decode(ctx_mtp, b_step) == 0, "MTP draft step 0 decode");

    const float * ggml_h0 = llama_get_embeddings_ith(ctx_mtp, 0);
    const float * ggml_l0 = llama_get_logits_ith(ctx_mtp, 0);
    check(ggml_h0 != nullptr && ggml_l0 != nullptr, "step 0 outputs non-null");

    std::vector<double> ref_h0, ref_l0;
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv, tok_s0, tgt_h[2], true, &ref_h0, &ref_l0);

    const double err_h0 = max_abs_diff(ggml_h0, ref_h0);
    const double err_l0 = max_abs_diff(ggml_l0, ref_l0);
    check(err_h0 < 1e-4, "MTP step-0 hidden state matches FP64 reference");
    check(err_l0 < 1e-4, "MTP step-0 logits match FP64 reference");

    // 4. MTP Chained Draft Step 1 (shared-weight repeated MTP: pos=4, token=6, hidden=ggml_h0)
    const llama_token tok_s1 = 6;
    std::vector<float> h_s1(ggml_h0, ggml_h0 + cfg.n_embd);
    std::vector<double> h_s1_d(cfg.n_embd);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) h_s1_d[j] = double(h_s1[j]);
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, h_s1.data(), h_s1.size()),
          "set step-1 chained hidden state");

    b_step.n_tokens = 0;
    common_batch_add(b_step, tok_s1, 4, {0}, true);
    llama_set_mtp_step_idx(ctx_mtp, 0);
    check(llama_decode(ctx_mtp, b_step) == 0, "MTP draft step 1 (repeated) decode");

    const float * ggml_h1 = llama_get_embeddings_ith(ctx_mtp, 0);
    const float * ggml_l1 = llama_get_logits_ith(ctx_mtp, 0);
    check(ggml_h1 != nullptr && ggml_l1 != nullptr, "step 1 outputs non-null");

    std::vector<double> ref_h1, ref_l1;
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv, tok_s1, h_s1_d, true, &ref_h1, &ref_l1);

    const double err_h1 = max_abs_diff(ggml_h1, ref_h1);
    const double err_l1 = max_abs_diff(ggml_l1, ref_l1);
    check(err_h1 < 1e-4, "MTP step-1 (repeated) hidden state matches FP64 reference");
    check(err_l1 < 1e-4, "MTP step-1 (repeated) logits match FP64 reference");

    llama_batch_free(b_prompt);
    llama_batch_free(b_warm);
    llama_batch_free(b_step);
    llama_free(ctx_mtp);
    llama_free(ctx_tgt);
    llama_free_model(model);

    std::printf("  PASSED (step0 err_h=%.2e err_l=%.2e | chained step1 err_h=%.2e err_l=%.2e)\n",
            err_h0, err_l0, err_h1, err_l1);
}

// Test 3: Multi-block dedicated MTP (nextn_predict_layers = 2) on dense nemotron_h + ffn_norm fallback
static void test_multi_head_dense_mtp() {
    std::printf("[Test 3] Multi-block dedicated MTP (nextn_predict_layers=2) on dense nemotron_h + ffn_norm alias...\n");

    nemotron_fixture_cfg cfg;
    cfg.is_moe = false;
    cfg.use_latent_moe = false;
    cfg.use_shared_expert = false;
    cfg.use_ffn_norm_alias = true; // tests fallback from post_attention_norm -> ffn_norm
    cfg.n_nextn = 2;
    cfg.seed = 0x13579BDF2468ACE0ULL;
    auto fix = write_nemotron_fixture(cfg, "dense-multihead");

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.mtp = true;
    llama_model * model = llama_model_load_from_file(fix.path.string().c_str(), mparams);
    check(model != nullptr, "load dense 2-head Nemotron-H MTP model");
    check(llama_n_layer(model) == 5, "n_layer == 5 (3 trunk + 2 MTP)");
    check(llama_model_n_nextn_layer(model) == 2, "nextn_predict_layers == 2");
    check(!nemotron_test_layer_is_recurrent(model, 3) && !nemotron_test_layer_is_recurrent(model, 4),
          "both MTP layers 3 and 4 are non-recurrent");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 16;
    cparams.n_ubatch = 16;
    cparams.n_seq_max = 1;
    cparams.flash_attn = false;
    cparams.offload_kqv = false;
    cparams.mtp = true;
    cparams.mtp_op_type = MTP_OP_WARMUP;
    cparams.embeddings = true;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    llama_context * ctx_mtp = llama_init_from_model(model, cparams);
    check(ctx_mtp != nullptr, "create 2-head MTP ctx");
    check(nemotron_test_kv_has_k(ctx_mtp, 3) && nemotron_test_kv_has_k(ctx_mtp, 4),
          "both MTP heads 3 and 4 received KV caches");

    // Warm up both heads on 2 prompt tokens [2, 5]
    std::vector<double> h_seed0(cfg.n_embd, 0.0);
    std::vector<double> h_seed1(cfg.n_embd);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) h_seed1[j] = 0.1 * double(int(j) - 7);
    std::vector<float> warm_h(2 * cfg.n_embd, 0.0f);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) warm_h[cfg.n_embd + j] = float(h_seed1[j]);
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, warm_h.data(), warm_h.size()), "set 2-head warmup h");

    llama_batch b = llama_batch_init(2, 0, 1);
    common_batch_add(b, 2, 0, {0}, false);
    common_batch_add(b, 5, 1, {0}, false);
    llama_set_mtp_n_heads(ctx_mtp, 2);
    llama_set_mtp_step_idx(ctx_mtp, 0);
    llama_set_mtp_op_type(ctx_mtp, MTP_OP_WARMUP);
    check(llama_decode(ctx_mtp, b) == 0, "2-head MTP warmup decode");

    ref_mtp_kv_cache ref_kv0, ref_kv1;
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv0, 2, h_seed0, false, nullptr, nullptr);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv0, 5, h_seed1, false, nullptr, nullptr);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[1], ref_kv1, 2, h_seed0, false, nullptr, nullptr);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[1], ref_kv1, 5, h_seed1, false, nullptr, nullptr);

    // Step 0 (UPDATE_ACCEPTED / DRAFT_GEN at pos=2): emits head 0 (blk.3) logits and populates head 1 (blk.4) KV at pos=2
    std::vector<double> h_in0(cfg.n_embd);
    std::vector<float> h_in0_f(cfg.n_embd);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) {
        h_in0[j]   = 0.15 * std::sin(double(j + 1));
        h_in0_f[j] = float(h_in0[j]);
    }
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, h_in0_f.data(), h_in0_f.size()), "set head0 h");
    b.n_tokens = 0;
    common_batch_add(b, 12, 2, {0}, true);
    llama_set_mtp_op_type(ctx_mtp, MTP_OP_UPDATE_ACCEPTED);
    llama_set_mtp_step_idx(ctx_mtp, 0);
    check(llama_decode(ctx_mtp, b) == 0, "head 0 update_accepted decode");

    std::vector<double> ref_h0, ref_l0;
    ref_mtp_step(cfg, fix, fix.mtp_blocks[0], ref_kv0, 12, h_in0, true,  &ref_h0, &ref_l0);
    ref_mtp_step(cfg, fix, fix.mtp_blocks[1], ref_kv1, 12, h_in0, false, nullptr, nullptr);
    const double err_head0 = max_abs_diff(llama_get_logits_ith(ctx_mtp, 0), ref_l0);
    if (err_head0 >= 1e-4) {
        std::fprintf(stderr, "  head0 err_l = %.6e (err_h = %.6e)\n",
                err_head0, max_abs_diff(llama_get_embeddings_ith(ctx_mtp, 0), ref_h0));
    }
    check(err_head0 < 1e-4, "dedicated head 0 matches FP64 reference");

    // Step 1 uses head 1 (blk.4) via DRAFT_GEN at pos=3
    const float * h_after0 = llama_get_embeddings_ith(ctx_mtp, 0);
    std::vector<float> h_in1_f(h_after0, h_after0 + cfg.n_embd);
    std::vector<double> h_in1(cfg.n_embd);
    for (uint32_t j = 0; j < cfg.n_embd; ++j) h_in1[j] = double(h_in1_f[j]);
    check(llama_set_draft_input_hidden_state_copy(ctx_mtp, h_in1_f.data(), h_in1_f.size()), "set head1 h");
    b.n_tokens = 0;
    common_batch_add(b, 18, 3, {0}, true);
    llama_set_mtp_op_type(ctx_mtp, MTP_OP_DRAFT_GEN);
    llama_set_mtp_step_idx(ctx_mtp, 1);
    check(llama_decode(ctx_mtp, b) == 0, "head 1 draft decode");

    std::vector<double> ref_h1, ref_l1;
    ref_mtp_step(cfg, fix, fix.mtp_blocks[1], ref_kv1, 18, h_in1, true, &ref_h1, &ref_l1);
    const double err_head1 = max_abs_diff(llama_get_logits_ith(ctx_mtp, 0), ref_l1);
    if (err_head1 >= 1e-4) {
        std::fprintf(stderr, "  head1 err_l = %.6e (err_h = %.6e)\n",
                err_head1, max_abs_diff(llama_get_embeddings_ith(ctx_mtp, 0), ref_h1));
    }
    check(err_head1 < 1e-4, "dedicated head 1 matches FP64 reference");

    llama_batch_free(b);
    llama_free(ctx_mtp);
    llama_free_model(model);

    std::printf("  PASSED (head0 err_l=%.2e | head1 err_l=%.2e)\n", err_head0, err_head1);
}

// Test 4: End-to-end common_speculative MTP driver + lossless Mamba-2 (conv+SSM) checkpoint rollback
static void test_speculative_e2e_and_mamba2_rollback() {
    std::printf("[Test 4] End-to-end common_speculative MTP drafting + lossless Mamba-2 conv+SSM rollback...\n");

    nemotron_fixture_cfg cfg;
    cfg.seed = 0xDEADBEEF87654321ULL;
    auto fix = write_nemotron_fixture(cfg, "spec-e2e");

    gpt_params params;
    params.model = fix.path.string();
    params.n_ctx = 64;
    params.n_batch = 16;
    params.n_ubatch = 16;
    params.n_parallel = 1;
    params.n_gpu_layers = 0;
    params.no_kv_offload = true;
    params.flash_attn = false;
    params.speculative.type = COMMON_SPECULATIVE_TYPE_MTP;
    params.speculative.n_max = 3;
    params.speculative.p_min = 0.0f;

    check(common_speculative_prepare_startup(params), "common_speculative_prepare_startup");
    llama_init_result init = llama_init_from_gpt_params(params);
    check(init.model != nullptr && init.context != nullptr, "llama_init_from_gpt_params");
    check(common_speculative_finalize_startup(params, init.model), "common_speculative_finalize_startup");

    llama_set_embeddings(init.context, true);
    common_speculative * spec = nullptr;
    const auto status = common_speculative_try_init(params.speculative, init.context, &spec);
    check(status == COMMON_SPECULATIVE_INIT_READY && spec != nullptr, "common_speculative_try_init == READY");

    // Also create a clean reference context (no speculative rollback) to verify bit-exact Mamba-2 rollback
    llama_context_params cparams_ref = llama_context_default_params();
    cparams_ref.n_ctx = 64;
    cparams_ref.n_batch = 16;
    cparams_ref.n_ubatch = 16;
    cparams_ref.n_seq_max = 1;
    cparams_ref.flash_attn = false;
    cparams_ref.offload_kqv = false;
    cparams_ref.mtp = false;
    llama_context * ctx_ref = llama_init_from_model(init.model, cparams_ref);
    check(ctx_ref != nullptr, "create clean reference context");

    // Prefill prompt [1, 5, 9, 13] on both contexts
    const llama_tokens prompt = {1, 5, 9, 13};
    llama_batch b_prompt = llama_batch_init(4, 0, 1);
    for (int i = 0; i < 4; ++i) {
        common_batch_add(b_prompt, prompt[i], i, {0}, i == 3);
    }
    check(llama_decode(init.context, b_prompt) == 0, "target prefill decode");
    check(llama_decode(ctx_ref, b_prompt) == 0, "reference prefill decode");

    // Warm up MTP via common_speculative
    check(common_speculative_on_target_seq_batch(spec, init.context, b_prompt, 0, /*is_prompt_warmup=*/ true) == 0,
          "common_speculative MTP prompt warmup");

    // Generate 3 chained MTP draft tokens
    common_params_sampling sparams;
    sparams.temp = 0.0f; // greedy
    common_sampler * smpl = common_sampler_init(init.model, sparams);
    check(smpl != nullptr, "create greedy sampler");

    const llama_token id_sampled = common_sampler_sample(smpl, init.context, 3);
    const llama_tokens drafts = common_speculative_draft(spec, params.speculative, prompt, id_sampled, 4, 0);
    check(drafts.size() == 3, "MTP generated 3 chained draft tokens");
    for (llama_token dt : drafts) {
        check(dt >= 0 && dt < (llama_token) cfg.n_vocab, "draft token within vocab bounds");
    }

    // Save Mamba-2 + KV checkpoint BEFORE verifying bogus rejected tokens
    check(common_speculative_before_draft(spec, init.model, init.context, smpl, sparams, 0, 4, id_sampled, 4,
                                          params.speculative.spec_ckpt_mode),
          "save Mamba-2 speculative checkpoint");

    // Corrupt live Mamba-2 conv + SSM state by decoding 3 tokens (id_sampled + 2 bogus drafts)
    llama_batch b_verify = llama_batch_init(3, 0, 1);
    common_batch_add(b_verify, id_sampled, 4, {0}, true);
    common_batch_add(b_verify, (id_sampled + 7) % cfg.n_vocab, 5, {0}, true);
    common_batch_add(b_verify, (id_sampled + 13) % cfg.n_vocab, 6, {0}, true);
    check(llama_decode(init.context, b_verify) == 0, "verify batch advancing Mamba-2 state");

    // Restore checkpoint back to pos=4 (all drafts rejected), then decode the true token id_sampled at pos=4
    const auto restore_res = llama_spec_ckpt_restore_ex(init.context, 0, 4, 0);
    check(restore_res != LLAMA_SPEC_CKPT_RESTORE_FAILED, "Mamba-2 checkpoint restore succeeded");

    llama_batch b_next = llama_batch_init(1, 0, 1);
    common_batch_add(b_next, id_sampled, 4, {0}, true);
    check(llama_decode(init.context, b_next) == 0, "re-decode token at pos 4 after rollback");
    check(llama_decode(ctx_ref, b_next) == 0, "clean reference decode at pos 4");

    // Advance one more token so the rolling Mamba-2 conv1d window (d_conv=4) strictly depends on
    // restored conv history from positions 1, 2, 3, 4 (would diverge immediately if k_l wasn't restored!)
    const llama_token tok_pos5 = 17;
    b_next.n_tokens = 0;
    common_batch_add(b_next, tok_pos5, 5, {0}, true);
    check(llama_decode(init.context, b_next) == 0, "decode pos 5 after rollback");
    check(llama_decode(ctx_ref, b_next) == 0, "clean reference decode at pos 5");

    const float * l_rolled = llama_get_logits_ith(init.context, 0);
    const float * l_clean  = llama_get_logits_ith(ctx_ref, 0);
    std::vector<float> v_rolled(l_rolled, l_rolled + cfg.n_vocab);
    std::vector<float> v_clean(l_clean, l_clean + cfg.n_vocab);
    const double rollback_err = max_abs_diff_f32(v_rolled, v_clean);
    check(rollback_err < 1e-5, "post-rollback Mamba-2 (conv+SSM) logits match clean reference exactly");

    llama_batch_free(b_prompt);
    llama_batch_free(b_verify);
    llama_batch_free(b_next);
    common_sampler_free(smpl);
    common_speculative_free(spec);
    llama_free(ctx_ref);
    llama_free(init.context);
    llama_free_model(init.model);

    std::printf("  PASSED (drafts=[%d,%d,%d], post-rollback Mamba-2 max_abs_diff = %.2e)\n",
            drafts[0], drafts[1], drafts[2], rollback_err);
}

} // namespace

int main() {
    llama_backend_init();
    try {
        test_hparams_and_packaging();
        test_mtp_numerical_parity();
        test_multi_head_dense_mtp();
        test_speculative_e2e_and_mamba2_rollback();
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-nemotron-mtp FAILED: %s\n", err.what());
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    std::printf("ALL test-nemotron-mtp CHECKS PASSED!\n");
    return 0;
}
