#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

enum class llama_mhc_loop_gate_mode : int32_t {
    OFF     = 0,
    ALWAYS  = 1,
    ENTROPY = 2,
    AUTO    = 3,
};

enum class llama_mhc_loop_graph_stage : int32_t {
    FULL      = 0, // single-graph full forward (v1, non-loop, or v2 inline fallback)
    PRELUDE   = 1, // Graph 1: layers [0 .. end_layer) + save scratch + HaltHead -> lambda_0
    LOOP_STEP = 2, // Graph 2: bridge_v2 + read-only [start_layer .. end_layer) + D*dx + HaltHead -> lambda_k
    CODA      = 3, // Graph 3: layers [end_layer .. n_trunk) + output norm + lm_head (from scratch.h_cur)
};

struct llama_mhc_loop_config {
    bool                     enabled           = false;
    int32_t                  start_layer       = -1;     // inclusive trunk layer index
    int32_t                  end_layer         = -1;     // exclusive trunk layer index
    int32_t                  max_loops         = 0;      // extra refinement iterations R >= 0 (total passes K = 1 + max_loops)
    llama_mhc_loop_gate_mode gate_mode         = llama_mhc_loop_gate_mode::OFF;
    float                    damped_beta       = 0.25f;  // training-free damped Euler residual weight
    float                    entropy_threshold = 0.65f;  // trigger loop when Loop-0 p_max < threshold
    float                    gate_threshold    = 0.50f;  // trigger loop when v1 Benefit-Gate prob >= threshold
    float                    halt_threshold    = 0.50f;  // v2 PonderNet cumulative halt threshold (halt when cum_halt >= thresh)
    bool                     loop_prefill      = false;  // decode-only by default (zero prefill leakage)

    bool is_valid(int32_t n_trunk) const noexcept {
        return enabled &&
               gate_mode != llama_mhc_loop_gate_mode::OFF &&
               max_loops > 0 &&
               start_layer >= 0 &&
               end_layer > start_layer &&
               end_layer <= n_trunk;
    }
};

// 4-stream zero-init Hyper-Connection bridge tensors (v1 per-iter and v2 shared velocity-aware).
struct llama_mhc_loop_bridge_weights {
    ggml_tensor * norm       = nullptr; // [H * S] F32 RMSNorm weight on (H_out - H_in_0)
    ggml_tensor * vel_norm   = nullptr; // [H * S] F32 RMSNorm weight on (H_{k-1} - H_{k-2}) (v2 only)
    ggml_tensor * vel_gamma  = nullptr; // [H * S] (or [S] or [1]) F32 velocity scale (v2 only)
    ggml_tensor * stream_mix = nullptr; // [S, S]  F32 cross-stream mixer (init = I_S)
    ggml_tensor * down          = nullptr; // [H, R_b] F32/F16 channel down-projection (optional)
    ggml_tensor * up            = nullptr; // [R_b, H] F32/F16 channel up-projection (zero-init)
    ggml_tensor * alpha         = nullptr; // [S]      F32 per-stream gate (zero-init, applied via tanh)
    // Optional Blockwise Conformal Depth-RoPE ("Rotate the Loop", arXiv:2610.14030):
    // precomputed c_{g(i)} * cos(theta_i) and c_{g(i)} * sin(theta_i) across P = H / 2 2D planes.
    ggml_tensor * conformal_cos = nullptr; // [H / 2]  F32
    ggml_tensor * conformal_sin = nullptr; // [H / 2]  F32
};

// Schedule-agnostic PonderNet Adaptive HaltHead weights (v2 only).
struct llama_mhc_loop_halt_weights {
    ggml_tensor * norm_h = nullptr; // [H * S]      F32 RMSNorm weight on h_k
    ggml_tensor * norm_d = nullptr; // [H * S]      F32 scale weight on dh_k / (RMS(h_k) + eps)
    ggml_tensor * w_h1   = nullptr; // [H * S, R_h] F16/F32 first hidden projection on u_h
    ggml_tensor * w_d1   = nullptr; // [H * S, R_h] F16/F32 first hidden projection on u_d
    ggml_tensor * b1     = nullptr; // [R_h]        F32 hidden bias
    ggml_tensor * w_out  = nullptr; // [R_h]        F32 output vector
    ggml_tensor * b_out  = nullptr; // [1]          F32 output bias
};

// Optional per-layer loop-step embeddings, State-Aware Delta Router, and Loop-Only LoRA (active strictly on r >= 1).
struct llama_mhc_loop_layer_weights {
    // v1 per-iter tensors (indexed by r = 0 .. max_loops - 1)
    std::vector<ggml_tensor *> attn_embd;   // per loop r: [H] F32 added to attn mixed_input
    std::vector<ggml_tensor *> ffn_embd;    // per loop r: [H] F32 added to ffn mixed_input
    std::vector<ggml_tensor *> router_bias; // per loop r: [E] F32 added to MoE router logits

    // v2 schedule-agnostic shared tensors (active across all k >= 1)
    ggml_tensor * attn_embd_v2   = nullptr; // [H]    F32 shared attn conditioning embedding
    ggml_tensor * ffn_embd_v2    = nullptr; // [H]    F32 shared ffn conditioning embedding
    ggml_tensor * router_delta_w = nullptr; // [H, E] F16/F32 full-rank state-aware delta router D_il

    // Loop-only LoRA pairs (shared across r >= 1, inactive on Loop-0 for 100% bit-exact Loop-0!)
    ggml_tensor * attn_wo_lora_a = nullptr; // [H, R_l]
    ggml_tensor * attn_wo_lora_b = nullptr; // [R_l, H]
    ggml_tensor * ffn_shexp_down_lora_a = nullptr;
    ggml_tensor * ffn_shexp_down_lora_b = nullptr;
    float         lora_scale = 1.0f;

    ggml_tensor * attn_embd_for_iter(int32_t r_zero_based) const noexcept {
        if (attn_embd_v2 != nullptr) return attn_embd_v2;
        if (r_zero_based >= 0 && (size_t) r_zero_based < attn_embd.size()) return attn_embd[(size_t) r_zero_based];
        return nullptr;
    }

    ggml_tensor * ffn_embd_for_iter(int32_t r_zero_based) const noexcept {
        if (ffn_embd_v2 != nullptr) return ffn_embd_v2;
        if (r_zero_based >= 0 && (size_t) r_zero_based < ffn_embd.size()) return ffn_embd[(size_t) r_zero_based];
        return nullptr;
    }
};

// Loaded compact mHC-LoopMoE adapter bundle (general.type = "mhc_loop", version 1 or 2).
struct llama_mhc_loop_adapter {
    std::string path;
    std::string name;
    uint32_t    version        = 1;
    int32_t     start_layer    = -1;
    int32_t     end_layer      = -1;
    int32_t     max_loops      = 1;
    int32_t     hidden_size    = 0;
    int32_t     stream_count   = 4;
    int32_t     num_experts    = 0;
    int32_t     bridge_rank    = 0;
    int32_t     halt_rank      = 0;
    bool        router_delta   = false;
    float       gate_threshold = 0.50f;
    float       halt_threshold = 0.50f;
    float       rms_eps        = 1.0e-6f;
    float       lora_scale     = 1.0f;

    // v1 per-loop bridges (size = max_loops, indexed by r-1)
    std::vector<llama_mhc_loop_bridge_weights> bridges;
    // v2 shared velocity-aware bridge
    llama_mhc_loop_bridge_weights bridge_v2;

    std::unordered_map<int32_t, llama_mhc_loop_layer_weights> layers;

    // v1 Lightweight Oracle Benefit-Gate head predicting P(loop helps | H_out^(0))
    ggml_tensor * gate_norm = nullptr; // [H * S] F32
    ggml_tensor * gate_w    = nullptr; // [H * S] F32
    ggml_tensor * gate_b    = nullptr; // [1]     F32

    // v2 Schedule-agnostic PonderNet Adaptive HaltHead
    llama_mhc_loop_halt_weights halt;

    // Optional per-core-layer learned soft expert-exclusion penalty [n_core] F32
    ggml_tensor * expert_excl_beta = nullptr;

    // Backing GGML storage (placed on target backend buffer, e.g. GPU of start_layer or CPU)
    ggml_context        * ggml_ctx = nullptr;
    ggml_backend_buffer_t buffer   = nullptr;
    size_t                memory_bytes = 0;

    ~llama_mhc_loop_adapter();

    llama_mhc_loop_adapter() = default;
    llama_mhc_loop_adapter(const llama_mhc_loop_adapter &) = delete;
    llama_mhc_loop_adapter & operator=(const llama_mhc_loop_adapter &) = delete;

    bool is_v2() const noexcept {
        return version >= 2u;
    }

    bool has_conformal_rot() const noexcept {
        return bridge_v2.conformal_cos != nullptr && bridge_v2.conformal_sin != nullptr;
    }

    bool has_gate_head() const noexcept {
        return gate_norm != nullptr && gate_w != nullptr;
    }

    bool has_halt_head() const noexcept {
        return halt.norm_h != nullptr &&
               halt.norm_d != nullptr &&
               halt.w_h1   != nullptr &&
               halt.w_d1   != nullptr &&
               halt.w_out  != nullptr;
    }

    bool has_router_delta(int32_t il) const noexcept {
        const auto * lw = layer_weights(il);
        return lw != nullptr && lw->router_delta_w != nullptr;
    }

    const llama_mhc_loop_bridge_weights * bridge_for_iter(int32_t r_zero_based) const noexcept {
        if (is_v2()) {
            return &bridge_v2;
        }
        if (bridges.empty()) return nullptr;
        const size_t idx = (size_t) (r_zero_based < (int32_t) bridges.size() ? r_zero_based : (int32_t) bridges.size() - 1);
        return &bridges[idx];
    }

    const llama_mhc_loop_layer_weights * layer_weights(int32_t il) const noexcept {
        auto it = layers.find(il);
        return it == layers.end() ? nullptr : &it->second;
    }

    static std::unique_ptr<llama_mhc_loop_adapter> load_from_gguf(
            const std::string & path,
            ggml_backend_buffer_type_t buft = nullptr);
};

// Persistent backend scratch buffers bridging gf_prelude -> gf_loop_step* -> gf_coda (n_tokens == 1).
struct llama_mhc_loop_split_scratch {
    int32_t start_layer  = -1;
    int32_t end_layer    = -1;
    int64_t hidden_size  = 0;
    int64_t stream_count = 0;

    ggml_tensor * h_in_0 = nullptr; // [H*S, 1] F32: Loop-0 core input before start_layer
    ggml_tensor * h_cur  = nullptr; // [H*S, 1] F32: latest core output h^{(k)}
    ggml_tensor * h_prev = nullptr; // [H*S, 1] F32: previous core state h^{(k-1)} (init h_in_0)

    // Indexed by core_idx = (il - start_layer) for il in [start_layer, end_layer):
    std::vector<ggml_tensor *> x_prev;          // [H, 1] F32: previous MoE router input
    std::vector<ggml_tensor *> conv_pre;        // [conv_state_dim, 1] F32: pre-step conv state (recurrent layers)
    std::vector<ggml_tensor *> qsa_kv_idx;      // [max_kv_idx_cols, 1] I32: compact QSA selected KV indices
    std::vector<int64_t>       qsa_kv_idx_cols; // active valid cols written by gf_prelude (0 => dense n_visible)
    std::vector<ggml_tensor *> qsa_mask;        // [seq_keys, mask_rows] F16/F32: non-compact QSA sparse mask
    std::vector<bool>          qsa_mask_active; // true when gf_prelude persisted a sparse mask for this layer

    std::vector<ggml_context *>        ctxs;
    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<ggml_context *>        mask_ctxs;
    std::vector<ggml_backend_buffer_t> mask_bufs;

    ~llama_mhc_loop_split_scratch() { release(); }

    void release() noexcept;
    ggml_tensor * alloc_tensor(ggml_backend_buffer_type_t buft, ggml_type type, int64_t ne0, int64_t ne1);
    ggml_tensor * ensure_qsa_mask(int32_t core_idx, ggml_backend_buffer_type_t buft, ggml_type type, int64_t ne0, int64_t ne1);
};

// Ephemeral per-decode pass control (used by v1 inline/selective and v2 3-graph split decode).
struct llama_mhc_loop_pass_state {
    llama_mhc_loop_graph_stage stage = llama_mhc_loop_graph_stage::FULL;
    int32_t       active_loops       = 0;     // how many extra passes [loop_start..loop_end) to build in FULL graph
    bool          read_only_commit   = false; // true on Pass 2: Loop-0 already committed KV/GDN/PLE, do not rewrite!
    bool          emit_gate_probe    = false; // true on Pass 1 (AUTO): emit scalar Benefit-Gate or HaltHead prob tensor
    ggml_tensor * gate_out_tensor    = nullptr;
    ggml_tensor * halt_out_tensor    = nullptr;
    llama_mhc_loop_split_scratch * scratch = nullptr; // non-null during PRELUDE / LOOP_STEP / CODA
    std::vector<float> saved_ple_p1;
};

// Persistent per-context mHC-LoopMoE state & telemetry.
struct llama_mhc_loop_state {
    llama_mhc_loop_config config;
    std::unique_ptr<llama_mhc_loop_adapter> adapter;
    llama_mhc_loop_pass_state pass;
    llama_mhc_loop_split_scratch split_scratch;

    // Live telemetry counters (v1 + v2)
    uint64_t total_tokens           = 0;
    uint64_t looped_tokens          = 0;
    uint64_t total_extra_loops      = 0;
    uint64_t entropy_triggers       = 0;
    uint64_t gate_triggers          = 0;
    float    last_p_max             = 1.0f;
    float    last_gate_prob         = 0.0f;

    // v2 per-token pass telemetry & split-graph counters
    uint64_t loop_tokens_total      = 0;
    uint64_t loop_passes_total      = 0;
    uint64_t loop_hist[8]           = {0, 0, 0, 0, 0, 0, 0, 0}; // bucket i = (i + 1) total passes (bucket 7 = 8+ passes)
    float    last_halt_prob         = 1.0f;
    uint64_t split_graph_dispatches = 0;
    uint64_t split_early_exits      = 0;

    void record_token_passes(int32_t extra_loops) noexcept {
        const int32_t clamped = extra_loops < 0 ? 0 : extra_loops;
        const uint64_t passes = uint64_t(clamped) + 1ull;
        total_tokens++;
        loop_tokens_total++;
        loop_passes_total += passes;
        total_extra_loops += uint64_t(clamped);
        if (clamped > 0) {
            looped_tokens++;
        }
        const size_t bucket = clamped < 7 ? (size_t) clamped : 7u;
        loop_hist[bucket]++;
    }

    double mean_loops() const noexcept {
        return loop_tokens_total > 0 ? double(loop_passes_total) / double(loop_tokens_total) : 0.0;
    }

    void reset_telemetry() noexcept {
        total_tokens           = 0;
        looped_tokens          = 0;
        total_extra_loops      = 0;
        entropy_triggers       = 0;
        gate_triggers          = 0;
        last_p_max             = 1.0f;
        last_gate_prob         = 0.0f;
        loop_tokens_total      = 0;
        loop_passes_total      = 0;
        for (int i = 0; i < 8; ++i) loop_hist[i] = 0;
        last_halt_prob         = 1.0f;
        split_graph_dispatches = 0;
        split_early_exits      = 0;
    }
};

// Build the v1 4-stream Hyper-Connection residual bridge mapping (H_in_0, H_out_prev) -> H_in_r.
// Guarantees 100% bit-exact identity H_in_r == H_in_0 when alpha == 0 (trained) or beta == 0 (damped).
ggml_tensor * llama_mhc_loop_build_bridge(
        ggml_context * ctx,
        ggml_tensor  * h_in_0,
        ggml_tensor  * h_out_prev,
        const llama_mhc_loop_bridge_weights * bridge,
        float          damped_beta,
        int64_t        hidden_size,
        int64_t        stream_count,
        float          rms_eps);

// Build the v2 velocity-aware anchored 4-stream bridge:
//   u_k = RMSNorm(h_prev - h_in_0) + vel_gamma * RMSNorm(h_prev - h_prev2)
//   h_in_k = h_in_0 + tanh(alpha) * Mix(u_k + W_up(SiLU(W_down(u_k))))
// If h_prev2 is null, dh defaults to (h_prev - h_in_0). Zero-init alpha guarantees exact identity.
ggml_tensor * llama_mhc_loop_build_bridge_v2(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        ggml_tensor  * h_in_0,
        ggml_tensor  * h_prev,
        ggml_tensor  * h_prev2);

// Build v2 State-Aware MoE Delta Router logit offset:
//   dx_rel = (x_k - x_prev) / (sqrt(mean(x_k^2) + 1e-12) + rms_eps)
//   delta_logits = D_il @ dx_rel -> [n_expert, n_tokens]
// Returns nullptr if layer il has no router_delta_w or x_prev is null.
ggml_tensor * llama_mhc_loop_build_router_delta(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        int32_t        il,
        ggml_tensor  * x_k,
        ggml_tensor  * x_prev);

// Build v2 schedule-agnostic PonderNet Adaptive HaltHead:
//   u_h = RMSNorm(h_k) * norm_h
//   u_d = ((h_k - h_prev) / (sqrt(mean(h_k^2) + 1e-12) + rms_eps)) * norm_d  (or 0 if h_prev == null)
//   lambda_k = sigmoid(w_out^T SiLU(W_h1 u_h + W_d1 u_d + b1) + b_out) -> [1, n_tokens]
ggml_tensor * llama_mhc_loop_build_halt_head(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        ggml_tensor  * h_k,
        ggml_tensor  * h_prev);

// Build the v1 lightweight Oracle Benefit-Gate probe: sigmoid(w . RMSNorm(H_out_0) + b) -> [1, n_tokens].
ggml_tensor * llama_mhc_loop_build_benefit_gate(
        ggml_context * ctx,
        ggml_tensor  * h_out_0,
        const llama_mhc_loop_adapter & adapter,
        float          rms_eps);

// Apply a Loop-Only LoRA delta: base_out + scale * ((x @ A) @ B).
// Returns base_out unchanged if lora_a or lora_b is null.
ggml_tensor * llama_mhc_loop_apply_lora(
        ggml_context * ctx,
        ggml_tensor  * base_out,
        ggml_tensor  * x,
        ggml_tensor  * lora_a,
        ggml_tensor  * lora_b,
        float          scale);

// Compute max softmax probability p_max over a single logits row (used for selective entropy trigger).
float llama_mhc_loop_logits_pmax(const float * logits, int32_t n_vocab) noexcept;
