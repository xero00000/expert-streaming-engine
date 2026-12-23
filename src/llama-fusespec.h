#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_fusespec_hparams {
    int32_t hidden_size     = 0;
    int32_t block_size      = 16;
    int32_t bigram_top_k    = 256;
    int32_t soft_embd_top_k = 64;
    int32_t tap_layer       = 0;
    int32_t max_branches    = 5;

    // Bigram correction head (Table 7, Eq. 10)
    int32_t bigram_proj_dim = 256;
    int32_t bigram_mlp_dim  = 512;

    // Micro-verifier (Table 7, Eq. 11 & 26)
    int32_t mv_d_model      = 176;
    int32_t mv_n_layers     = 4;
    int32_t mv_n_heads      = 8;
    int32_t mv_ffn_dim      = 704;
    int32_t mv_ctx_window   = 32;
};

struct llama_fusespec_bigram_weights {
    bool present = false;
    std::vector<float> w_h;           // [P, H] row-major
    std::vector<float> w_e;           // [P, H] row-major
    std::vector<float> w_o;           // [P, H] row-major
    std::vector<float> mlp_fc1_w;     // [M, P] row-major
    std::vector<float> mlp_fc1_b;     // [M]
    std::vector<float> mlp_fc2_w;     // [P, M] row-major
    std::vector<float> mlp_fc2_b;     // [P]
    float lambda = 1.0f;
};

struct llama_fusespec_mv_layer {
    std::vector<float> attn_norm_w;   // [D]
    std::vector<float> attn_norm_b;   // [D]
    std::vector<float> attn_qkv_w;    // [3D, D] row-major
    std::vector<float> attn_qkv_b;    // [3D]
    std::vector<float> attn_out_w;    // [D, D] row-major
    std::vector<float> attn_out_b;    // [D]
    std::vector<float> ffn_norm_w;    // [D]
    std::vector<float> ffn_norm_b;    // [D]
    std::vector<float> ffn_up_w;      // [F, D] row-major
    std::vector<float> ffn_up_b;      // [F]
    std::vector<float> ffn_down_w;    // [D, F] row-major
    std::vector<float> ffn_down_b;    // [D]
};

struct llama_fusespec_mv_weights {
    bool present = false;
    std::vector<float> tap_norm_w;    // [H]
    std::vector<float> tap_norm_b;    // [H]
    float tap_weight = 0.0f;          // learned scalar a_0 (Eq. 26)
    std::vector<float> in_proj_w;     // [D, 2H] row-major
    std::vector<float> in_proj_b;     // [D]
    std::vector<float> pos_embd;      // [ctx_window + block_size, D] row-major
    std::vector<llama_fusespec_mv_layer> layers;
    std::vector<float> out_norm_w;    // [D]
    std::vector<float> out_norm_b;    // [D]
    std::vector<float> out_head_w;    // [D]
    float out_head_b = 0.0f;
};

struct llama_fusespec_adapter {
    const struct llama_model * base_model = nullptr;
    struct llama_lora_adapter * lora      = nullptr;
    llama_fusespec_hparams hparams;
    std::vector<float> mask_embd;     // [H]
    llama_fusespec_bigram_weights bigram;
    llama_fusespec_mv_weights mv;

    // Optional pre-projected candidate cache (used by standalone head parity tests without base_model)
    mutable std::unordered_map<llama_token, std::vector<float>> proj_out_cache;
    // Cached frozen token embeddings for hot tokens
    mutable std::unordered_map<llama_token, std::vector<float>> tok_embd_cache;

    // Bulk host-RAM shadow of GPU-resident output / tok_embd tensors (<= 512 MiB) so
    // Bigram / soft-embedding lookups never trigger per-token synchronous cudaMemcpy stalls.
    std::vector<uint8_t> output_raw_host;
    ggml_type output_raw_type = GGML_TYPE_COUNT;
    size_t    output_row_bytes = 0;
    int64_t   output_n_rows = 0;
    std::vector<uint8_t> tok_raw_host;
    ggml_type tok_raw_type = GGML_TYPE_COUNT;
    size_t    tok_row_bytes = 0;
    int64_t   tok_n_rows = 0;

    ~llama_fusespec_adapter();
};

struct llama_fusespec_top_k_row {
    std::vector<llama_token> ids;     // length K
    std::vector<float> logits;        // raw draft logits length K
    std::vector<float> probs;         // softmax over top-K (or full vocab denom) length K
};

// Extract top-K token ids, raw logits, and normalized probabilities from full-vocab logits.
llama_fusespec_top_k_row llama_fusespec_extract_top_k(
        const float * logits,
        int32_t n_vocab,
        int32_t k);

// Read a frozen token embedding using the adapter's host shadow + cache (avoids GPU->CPU sync).
bool llama_fusespec_get_cached_token_embd(
        const llama_fusespec_adapter & adapter,
        llama_token token,
        float * out_embd);

// Eq. (10): Compute corrected logits s_i = lambda * l_i + (O_i W_o^T) MLP(W_h h_i + W_e e_{prev})
// over the K candidates for a single draft position.
void llama_fusespec_bigram_score_row(
        const llama_fusespec_adapter & adapter,
        const float * draft_hidden,
        const float * prev_tok_embd,
        const llama_fusespec_top_k_row & cand,
        std::vector<float> & out_scores,
        std::vector<float> & out_probs);

// Eq. (26): Fuse tap0 h^(0) and final h^(L): h_tilde = h^(L) + a_0 * LayerNorm(h^(0)).
void llama_fusespec_fuse_tap(
        const llama_fusespec_mv_weights & mv,
        const float * h_final,
        const float * h_tap0,
        int32_t H,
        float * out_fused);

// Eq. (11) & Table 7: Run the 4-layer causal pre-norm Micro-Verifier over
// `n_ctx_rows` verified context features followed by `n_draft_rows` draft features.
// Each row has fused hidden state [H] and token embedding [H].
// Outputs `n_draft_rows` token-level acceptance probabilities in [0, 1].
void llama_fusespec_micro_verify(
        const llama_fusespec_adapter & adapter,
        const float * ctx_fused_hidden,   // [n_ctx_rows * H] (nullable if n_ctx_rows == 0)
        const float * ctx_tok_embd,       // [n_ctx_rows * H] (nullable if n_ctx_rows == 0)
        int32_t n_ctx_rows,
        const float * draft_fused_hidden, // [n_draft_rows * H]
        const float * draft_tok_embd,     // [n_draft_rows * H]
        int32_t n_draft_rows,
        std::vector<float> & out_accept_probs);

// Eq. (16): Compute soft query embedding for overlapping position j (k_hat < j <= B)
// as probability-weighted sum of top-64 candidate frozen input embeddings.
void llama_fusespec_build_soft_embd(
        const llama_fusespec_adapter & adapter,
        const llama_fusespec_top_k_row & cand,
        int32_t top_m,
        float * out_embd);

// Eq. (9, 19-24) & Appendix D.1: Latency-aware DP provisional prefix selection.
struct llama_fusespec_policy_result {
    std::vector<int32_t> selected_k;  // 1 <= k_1 < ... < k_M <= B
    float expected_progress = 0.0f;
    float coverage_prob     = 0.0f;
    float objective         = 0.0f;
};

llama_fusespec_policy_result llama_fusespec_select_prefixes_dp(
        const std::vector<float> & mv_probs,    // length B (index 0 is authoritative token -> S_1 = 1)
        const std::vector<float> & draft_probs, // length B
        int32_t m_max,
        float gamma_lat,
        bool is_reused_tail,
        float moe_token_lat_ratio = 0.0f,       // sparse-MoE per-token latency slope (0 = dense Eq. 24)
        int32_t block_size = 0);                // draft block size B for total-batch MoE cost model

// Online marginal latency calibrator (Appendix D.1).
struct llama_fusespec_latency_calibrator {
    struct sample {
        int32_t m = 0;
        float latency_ms = 0.0f;
        int32_t round_id = 0;
    };
    std::vector<sample> history;
    float ema_ms_per_draft = 0.0f;
    float init_sum = 0.0f;
    int32_t init_count = 0;
    bool initialized = false;
    int32_t round_counter = 0;

    void reset();
    void observe(int32_t m, float latency_ms);
    float gamma(int32_t valid_len) const;
};
