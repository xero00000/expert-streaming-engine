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

struct llama_mhc_loop_config {
    bool                     enabled           = false;
    int32_t                  start_layer       = -1;     // inclusive trunk layer index
    int32_t                  end_layer         = -1;     // exclusive trunk layer index
    int32_t                  max_loops         = 0;      // extra refinement iterations R >= 0
    llama_mhc_loop_gate_mode gate_mode         = llama_mhc_loop_gate_mode::OFF;
    float                    damped_beta       = 0.25f;  // training-free damped Euler residual weight
    float                    entropy_threshold = 0.65f;  // trigger loop when Loop-0 p_max < threshold
    float                    gate_threshold    = 0.50f;  // trigger loop when Benefit-Gate prob >= threshold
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

// Per-loop 4-stream zero-init Hyper-Connection bridge tensors.
struct llama_mhc_loop_bridge_weights {
    ggml_tensor * norm       = nullptr; // [H * S] F32 RMSNorm weight on (H_out - H_in_0)
    ggml_tensor * stream_mix = nullptr; // [S, S]  F32 cross-stream mixer (init = I_S)
    ggml_tensor * down       = nullptr; // [H, R_b] F32/F16 channel down-projection (optional)
    ggml_tensor * up         = nullptr; // [R_b, H] F32/F16 channel up-projection (zero-init)
    ggml_tensor * alpha      = nullptr; // [S]     F32 per-stream gate (zero-init, applied via tanh)
};

// Optional per-layer loop-step embeddings and Loop-Only LoRA (active strictly on r >= 1).
struct llama_mhc_loop_layer_weights {
    std::vector<ggml_tensor *> attn_embd;   // per loop r: [H] F32 added to attn mixed_input
    std::vector<ggml_tensor *> ffn_embd;    // per loop r: [H] F32 added to ffn mixed_input
    std::vector<ggml_tensor *> router_bias; // per loop r: [E] F32 added to MoE router logits

    // Loop-only LoRA pairs (shared across r >= 1, inactive on Loop-0 for 100% bit-exact Loop-0!)
    ggml_tensor * attn_wo_lora_a = nullptr; // [H, R_l]
    ggml_tensor * attn_wo_lora_b = nullptr; // [R_l, H]
    ggml_tensor * ffn_shexp_down_lora_a = nullptr;
    ggml_tensor * ffn_shexp_down_lora_b = nullptr;
    float         lora_scale = 1.0f;
};

// Loaded compact mHC-LoopMoE adapter bundle (general.type = "mhc_loop").
struct llama_mhc_loop_adapter {
    std::string path;
    std::string name;
    uint32_t    version      = 1;
    int32_t     start_layer  = -1;
    int32_t     end_layer    = -1;
    int32_t     max_loops    = 1;
    int32_t     hidden_size  = 0;
    int32_t     stream_count = 4;
    int32_t     bridge_rank  = 0;
    float       gate_threshold = 0.50f;
    float       rms_eps        = 1.0e-6f;
    float       lora_scale     = 1.0f;

    std::vector<llama_mhc_loop_bridge_weights> bridges; // size = max_loops (indexed by r-1)
    std::unordered_map<int32_t, llama_mhc_loop_layer_weights> layers;

    // Lightweight Oracle Benefit-Gate head predicting P(loop helps | H_out^(0))
    ggml_tensor * gate_norm = nullptr; // [H * S] F32
    ggml_tensor * gate_w    = nullptr; // [H * S] F32
    ggml_tensor * gate_b    = nullptr; // [1]     F32

    // Backing GGML storage (placed on target backend buffer, e.g. GPU of start_layer or CPU)
    ggml_context        * ggml_ctx = nullptr;
    ggml_backend_buffer_t buffer   = nullptr;
    size_t                memory_bytes = 0;

    ~llama_mhc_loop_adapter();

    llama_mhc_loop_adapter() = default;
    llama_mhc_loop_adapter(const llama_mhc_loop_adapter &) = delete;
    llama_mhc_loop_adapter & operator=(const llama_mhc_loop_adapter &) = delete;

    bool has_gate_head() const noexcept {
        return gate_norm != nullptr && gate_w != nullptr;
    }

    const llama_mhc_loop_bridge_weights * bridge_for_iter(int32_t r_zero_based) const noexcept {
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

// Ephemeral per-decode pass control (used by two-stage selective pivot halting).
struct llama_mhc_loop_pass_state {
    int32_t       active_loops    = 0;     // how many extra passes [loop_start..loop_end) to build in this graph
    bool          read_only_commit = false; // true on Pass 2: Loop-0 already committed KV/GDN/PLE, do not rewrite!
    bool          emit_gate_probe = false; // true on Pass 1 (AUTO): emit scalar Benefit-Gate prob tensor
    ggml_tensor * gate_out_tensor = nullptr;
    std::vector<float> saved_ple_p1;
};

// Persistent per-context mHC-LoopMoE state & telemetry.
struct llama_mhc_loop_state {
    llama_mhc_loop_config config;
    std::unique_ptr<llama_mhc_loop_adapter> adapter;
    llama_mhc_loop_pass_state pass;

    // Live telemetry counters
    uint64_t total_tokens      = 0;
    uint64_t looped_tokens     = 0;
    uint64_t total_extra_loops = 0;
    uint64_t entropy_triggers  = 0;
    uint64_t gate_triggers     = 0;
    float    last_p_max        = 1.0f;
    float    last_gate_prob    = 0.0f;

    void reset_telemetry() noexcept {
        total_tokens      = 0;
        looped_tokens     = 0;
        total_extra_loops = 0;
        entropy_triggers  = 0;
        gate_triggers     = 0;
        last_p_max        = 1.0f;
        last_gate_prob    = 0.0f;
    }
};

// Build the 4-stream Hyper-Connection residual bridge mapping (H_in_0, H_out_prev) -> H_in_r.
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

// Build the lightweight Oracle Benefit-Gate probe: sigmoid(w . RMSNorm(H_out_0) + b) -> [1, n_tokens].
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
