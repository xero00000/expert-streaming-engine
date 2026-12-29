#pragma once

#include "llama-build-context.h"

#include <utility>

struct delta_net {
    delta_net(llama_context & lctx, const llama_batch & batch);
    ~delta_net();

    // Qwen4Exp GGUF conversion stores value heads in cyclic key-head order.
    // Verified against original layer-0 alpha/beta/conv/decay tensors: source
    // repeat_interleave heads are transposed [key_head,repeat] -> [repeat,key_head].
    static constexpr int qwen4exp_repeat_type = 1;

    // Used for speculative decoding to enable per-step state checkpoint restoration.
    bool save_per_step_states = false;

    static std::pair<ggml_tensor *, ggml_tensor *> build_fused_delta_net(ggml_context * ctx0,
                      ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                      ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state,
                      int il, const llm_build_cb & cb, int repeat_type,
                      ggml_tensor * per_step_ckpt = nullptr);

    ggml_tensor * build_layer_attn_linear_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
            bool external_residual = false, ggml_unary_op gate_op = GGML_UNARY_OP_SILU) const;

    // external_residual: the caller has already normalized the input and owns the residual
    // add, as a hyper-connection stack does. The layer then returns just its own output.
    ggml_tensor * build_layer_attn_linear(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
            bool external_residual = false, ggml_unary_op gate_op = GGML_UNARY_OP_SILU) const;

    ggml_tensor * build_layer_attn_kda(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
            bool add_residual = true) const;

    // Raon-1 nano RDA (fused qkv layout)
    ggml_tensor * build_layer_attn_kda_nano(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
            bool add_residual = false) const;

    ggml_tensor * build_layer_attn_kda_nano_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
            bool add_residual) const;

    ggml_tensor * build_layer_attn_kda_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * delta_input, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
            bool add_residual = true) const;

    // which recurrent state slot a token owns. Other per-sequence state in the same row shares
    // the slot, so callers read it here rather than resolving the batch again
    bool     batch_shares_one_seq()  const { return all_same_seq; }
    bool     has_unique_seqs()       const { return has_unique_seq_ids; }
    bool     has_disjoint_runs()     const { return has_disjoint_seq_runs; }
    uint32_t state_slot(int32_t i)   const { return (uint32_t) token_seq_ids[i]; }

    // Qwen4Exp applies its four-stream GR before the recurrent block and its
    // stream injection after it, so this variant intentionally omits the
    // ordinary pre-norm and residual add performed by build_layer_attn_linear.
    ggml_tensor * build_qwen4exp_attn_linear(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * mixed_input, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
            ggml_tensor * ple_prefix_states = nullptr, bool read_only = false) const;

    // Snapshot pre-step Qwen4Exp GDN conv_state before Loop-0 mutates s_l[il] (for exact read-only conv1d in Loop-1+).
    ggml_tensor * snapshot_qwen4exp_conv_state(ggml_context * ctx0, ggml_cgraph * gf, int il) const;

    // Zero-KV/state-growth associative memory lookup for mHC-LoopMoE refinement passes (r >= 1):
    // projects refined q_r and z_r (with exact pre-step conv1d when provided), queries Loop-0's
    // committed S_t in kv_self.s_l[il] via a single ggml_mul_mat without mutating conv_state or ssm_state.
    ggml_tensor * build_qwen4exp_attn_linear_readonly(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * mixed_input, int il, const llm_build_cb & cb,
            ggml_tensor * conv_state_pre = nullptr) const;

    ggml_tensor * build_layer_kda(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb) const;

    // NemoChonk Gated Delta Product (rank-r Householder state updates + Mamba2 output gate)
    ggml_tensor * build_nemochonk_gdp(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb) const;

private:

    llama_context     & lctx;
    const llama_batch & batch;
    std::vector<llama_seq_id> token_seq_ids;
    bool all_same_seq;
    bool has_unique_seq_ids;
    bool has_disjoint_seq_runs;

    static std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(llama_context & lctx, ggml_context * ctx0,
            ggml_tensor * wqkv, ggml_tensor * wqkv_gate, ggml_tensor * input, int il, const llm_build_cb & cb,
            ggml_cgraph * gf);

    static std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(llama_context & lctx, ggml_context * ctx0, ggml_tensor * ssm_in,
            int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads, ggml_tensor * input, int il,
            const llm_build_cb & cb);

    static std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(llama_context & lctx, ggml_context * ctx0,
            ggml_tensor * wqkv, ggml_tensor * wqkv_gate, ggml_tensor * ssm_in,
            int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads, ggml_tensor * input,
            int il, const llm_build_cb & cb, ggml_cgraph * gf);

    static std::pair<ggml_tensor *, ggml_tensor *> build_beta_gate(llama_context & lctx, ggml_context * ctx0,
            ggml_tensor * ssm_beta_alpha, ggml_tensor * ssm_beta, ggml_tensor * ssm_alpha,
            ggml_tensor * ssm_dt, ggml_tensor * ssm_a, int64_t num_k_heads, int64_t num_v_heads, int64_t n_seqs,
            ggml_tensor * cur, int il, const llm_build_cb & cb, ggml_cgraph * gf);

    static ggml_tensor * build_qkv(ggml_context * ctx0, ggml_tensor * state_storage, ggml_tensor * ssm_conv1d,
            ggml_tensor * qkv_mixed, ggml_tensor * inp_s_seq_qnext, ggml_tensor * beta, ggml_tensor * gate,
            int64_t head_k_dim, int64_t num_k_heads, int64_t head_v_dim, int64_t num_v_heads, int64_t ssm_d_conv,
            int64_t state_seq_id_local, uint32_t qnext_state_slots, bool reset_state_local,
            float eps_norm, int repeat_type, int il, const llm_build_cb & cb, ggml_cgraph * gf,
            ggml_tensor * per_step_ssm = nullptr, ggml_tensor * per_step_conv = nullptr,
            bool qwen4exp_l2 = false, ggml_tensor * prefix_destination = nullptr,
            ggml_tensor * ple_prefix_states = nullptr, ggml_tensor * rda_delta = nullptr,
            ggml_tensor * deferred_ssm_dst = nullptr,
            const llama_fusespec_pass * fs_pass = nullptr,
            bool read_only = false,
            ggml_tensor * ssm_state_storage = nullptr);

    // gate_op selects the output gate: SiLU for the Qwen3-Next family, SIGMOID for qwen4exp
    static ggml_tensor * build_gated_output(llama_context & lctx, ggml_context * ctx0, ggml_tensor * ssm_norm, ggml_tensor * ssm_out,
            ggml_tensor * output, ggml_tensor * z, int64_t head_v_dim, int64_t num_v_heads, int64_t n_tok, int il, const llm_build_cb & cb, ggml_unary_op gate_op = GGML_UNARY_OP_SILU);

    ggml_tensor * build_layer_kda_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id, bool reset_state, int il, const llm_build_cb & cb) const;

    ggml_tensor * build_qwen4exp_attn_linear_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * mixed_input, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id, bool reset_state, int il, const llm_build_cb & cb,
            ggml_tensor * ple_prefix_states = nullptr, bool read_only = false) const;

    ggml_tensor * build_nemochonk_gdp_core(ggml_context * ctx0, ggml_cgraph * gf,
            ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
            uint32_t state_seq_id, bool reset_state, int il, const llm_build_cb & cb) const;
};

bool llama_qwen4exp_can_defer_ssm(const llama_kv_cache & kv, const llama_hparams & hparams,
        llama_seq_id seq_id, int prefix_offset, int64_t n_tok);
