// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Apache-2.0 KVBits (2,052 B/tok) binary sidecar format, loader, and
// runtime GPU/CPU shared INT4 cyclic-ring KV cache manager.
//
// Layout & math match `ggml/include/ggml-kvbits.h`, `ggml/src/ggml-cuda/kvbits-attn.cu`,
// and the distilled codec format (cyclic slice S_l = [0..G_slice) U [G_slice + (off_l + k) % (R - G_slice))).

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

static constexpr char     LLAMA_KVBITS_MAGIC[4]       = { 'K', 'V', 'B', 'T' };
static constexpr uint32_t LLAMA_KVBITS_VERSION        = 1u;
static constexpr uint32_t LLAMA_KVBITS_FLAG_WEIGHTS_F16 = 1u << 0;

// 64-byte self-describing little-endian binary header for `.kvbits` codec sidecars.
struct llama_kvbits_header {
    char     magic[4]    = { 'K', 'V', 'B', 'T' };
    uint32_t version     = LLAMA_KVBITS_VERSION;
    uint32_t flags       = 0u;      // bit 0: weights stored as IEEE FP16 (else FP32)
    uint32_t n_layer     = 0u;      // L
    uint32_t n_head_q    = 0u;      // Hq (0 => generic GQA multiple of n_head_kv)
    uint32_t n_head_kv   = 0u;      // Hkv
    uint32_t head_dim    = 0u;      // D (even > 0)
    uint32_t R           = 4096u;   // shared code width (even > 0; 4096 => 2052 B/tok)
    uint32_t G_slice     = 256u;    // shared global band width
    uint32_t B_slice     = 1280u;   // per-layer cyclic ring band width
    uint32_t S_slice     = 1536u;   // G_slice + B_slice (> 0, <= R)
    float    rope_theta  = 10000.0f;
    uint32_t reserved[4] = { 0u, 0u, 0u, 0u };
};

static_assert(sizeof(llama_kvbits_header) == 64, "llama_kvbits_header must be 64 bytes");

// Host-side validated KVBits codec weights & geometry.
// Payload order in `.kvbits` file (all contiguous, little-endian):
//   1. header                                      (64 bytes)
//   2. layer_offset[L]                             (int32_t)
//   3. mu[L * Hkv * D]                             (float, pre-RoPE mean key)
//   4. c_bias[L * Hq_bias]                         (float, Hq_bias = n_head_q > 0 ? n_head_q : n_head_kv)
//   5. w_enc[L * (2 * Hkv * D) * S_slice]          (FP16 if flag bit 0 else FP32; [L, kv_dim, S_slice])
//   6. w_dec_k[L * S_slice * Hkv * D]              (FP16 if flag bit 0 else FP32; [L, S_slice, Hkv, D])
//   7. w_dec_v[L * S_slice * Hkv * D]              (FP16 if flag bit 0 else FP32; [L, S_slice, Hkv, D])
struct llama_kvbits_codec {
    llama_kvbits_header  header;
    std::vector<int32_t> layer_offset; // [L]
    std::vector<float>   mu;           // [L, Hkv, D]
    std::vector<float>   c_bias;       // [L, c_bias_heads()]
    std::vector<float>   w_enc;        // [L, 2 * Hkv * D, S_slice]
    std::vector<float>   w_dec_k;      // [L, S_slice, Hkv, D]
    std::vector<float>   w_dec_v;      // [L, S_slice, Hkv, D]
    std::vector<float>   inv_freq;     // [D / 2]

    uint32_t c_bias_heads() const noexcept {
        return header.n_head_q > 0u ? header.n_head_q : header.n_head_kv;
    }

    uint32_t kv_dim_per_layer() const noexcept {
        return 2u * header.n_head_kv * header.head_dim;
    }

    uint32_t ring_len() const noexcept {
        return header.R >= header.G_slice ? (header.R - header.G_slice) : 0u;
    }

    // Shared INT4 packed code (R/2 bytes) + per-token FP32 scale (4 bytes) across ALL layers.
    uint32_t bytes_per_token() const noexcept {
        return (header.R >> 1) + static_cast<uint32_t>(sizeof(float));
    }

    // Equivalent unquantized FP16 K+V footprint across all L layers (L * 2 * Hkv * D * 2 bytes).
    uint64_t fp16_kv_bytes_per_token() const noexcept {
        return static_cast<uint64_t>(header.n_layer) * 2ull *
               static_cast<uint64_t>(header.n_head_kv) *
               static_cast<uint64_t>(header.head_dim) * 2ull;
    }

    double compression_ratio() const noexcept {
        const uint32_t bpt = bytes_per_token();
        return bpt > 0u ? static_cast<double>(fp16_kv_bytes_per_token()) / static_cast<double>(bpt) : 1.0;
    }

    void rebuild_inv_freq();

    bool validate(std::string * err_out = nullptr) const;

    bool save_to_file(
            const std::string & path,
            bool                weights_f16 = false,
            std::string       * err_out     = nullptr) const;

    static bool load_from_file(
            const std::string  & path,
            llama_kvbits_codec & out,
            std::string        * err_out = nullptr);

    // Search `<model_path>.kvbits`, `<model_stem>.kvbits`, and `<model_dir>/codec.kvbits`.
    static std::string resolve_auto_path(const std::string & model_path);
};

// Runtime KVBits manager holding the single shared packed INT4 cyclic ring `[T_max, R/2]`
// + FP32 scales `[T_max]` across all layers (2,052 B/tok for R=4096), pre-resident GPU
// decode tables, and live CUDA/CPU encode + cyclic attention entrypoints.
struct llama_kvbits_runtime {
    llama_kvbits_codec codec;
    std::string        source_path;
    uint32_t           capacity_tokens = 0u;
    uint32_t           n_tokens        = 0u;
    int32_t            cuda_device     = -1;
    bool               cuda_active     = false;

    uint64_t encode_calls = 0u;
    uint64_t attn_calls   = 0u;

    // Host fallback / mirrored metadata
    std::vector<float>   w_dec_k_by_head; // [L, Hkv, S_slice, D] for fast contiguous query folding
    std::vector<uint8_t> h_z_packed;      // CPU fallback ring [T_max, R/2]
    std::vector<float>   h_z_scale;       // CPU fallback scales [T_max]

    // GPU-resident shared ring + pre-uploaded decode tables (managed via GGML CUDA backend buffer)
    ggml_context        * dev_ring_ctx   = nullptr;
    ggml_backend_buffer_t dev_ring_buf   = nullptr;
    ggml_tensor         * t_z_packed     = nullptr; // [R/2, T_max] I8 (raw uint8_t)
    ggml_tensor         * t_z_scale      = nullptr; // [T_max] F32

    ggml_context        * dev_codec_ctx  = nullptr;
    ggml_backend_buffer_t dev_codec_buf  = nullptr;
    ggml_tensor         * t_w_v          = nullptr; // [D, S_slice, Hkv, L] F32
    ggml_tensor         * t_mu_gqa       = nullptr; // [D, G_gqa, Hkv, L] F32 (expanded for zero-copy launch)
    ggml_tensor         * t_c_bias       = nullptr; // [Hq_eff, L] F32
    ggml_tensor         * t_inv_freq     = nullptr; // [D/2] F32
    uint32_t              gpu_hq_eff     = 0u;
    uint32_t              gpu_gqa_group  = 1u;

    // Reusable device scratch staging for encode/decode launches (lazily grown, freed on destruction)
    ggml_context        * dev_scratch_ctx   = nullptr;
    ggml_backend_buffer_t dev_scratch_buf   = nullptr;
    ggml_tensor         * t_scratch_z_fp32  = nullptr; // [R, scratch_enc_tokens] F32
    ggml_tensor         * t_scratch_q_tilde = nullptr; // [S_slice, scratch_q_bh] F32
    ggml_tensor         * t_scratch_q_raw   = nullptr; // [D, scratch_q_bh] F32
    ggml_tensor         * t_scratch_out     = nullptr; // [D, scratch_q_bh] F32
    uint32_t              scratch_enc_tokens = 0u;
    uint32_t              scratch_q_bh       = 0u;

    llama_kvbits_runtime() = default;
    ~llama_kvbits_runtime();

    llama_kvbits_runtime(const llama_kvbits_runtime &) = delete;
    llama_kvbits_runtime & operator=(const llama_kvbits_runtime &) = delete;

    // Initialize runtime from a validated codec. Set `preferred_cuda_device < 0` to force CPU fallback.
    bool init(
            llama_kvbits_codec && codec_in,
            uint32_t              max_tokens,
            int32_t               preferred_cuda_device,
            const std::string   & path,
            std::string         * err_out = nullptr);

    // Load `.kvbits` file from disk and initialize runtime in one call.
    static std::unique_ptr<llama_kvbits_runtime> load_and_init(
            const std::string & path,
            uint32_t            max_tokens,
            int32_t             preferred_cuda_device,
            std::string       * err_out = nullptr);

    // Verify compatibility against a loaded model's attention geometry.
    bool check_model_compat(
            uint32_t      model_n_layer,
            uint32_t      model_n_head_q,
            uint32_t      model_n_head_kv,
            uint32_t      model_head_dim,
            std::string * err_out = nullptr) const;

    void clear() noexcept;
    void truncate(uint32_t new_n_tokens) noexcept;
    void free_device_resources() noexcept;

    // Encode `n_tok` tokens' already-centered per-layer KV vectors `kv_layers_f32`
    // of shape `[n_tok, L, 2 * Hkv * D]` into the shared INT4 cyclic ring at `[pos_start .. pos_start + n_tok)`.
    bool encode_centered_kv(
            int32_t       pos_start,
            int32_t       n_tok,
            const float * kv_layers_f32,
            std::string * err_out = nullptr);

    // Encode `n_tok` tokens' raw RoPE-rotated keys `k_rope_layers_f32` `[n_tok, L, Hkv, D]` and
    // values `v_layers_f32` `[n_tok, L, Hkv, D]` (automatically subtracts `R_pos * mu[l]`).
    bool encode_raw_kv(
            int32_t       pos_start,
            int32_t       n_tok,
            const float * k_rope_layers_f32,
            const float * v_layers_f32,
            std::string * err_out = nullptr);

    // Directly pack pre-encoded FP32 codes `z_fp32` `[n_tok, R]` into the shared INT4 ring at `pos_start`.
    bool encode_codes_fp32(
            int32_t       pos_start,
            int32_t       n_tok,
            const float * z_fp32,
            std::string * err_out = nullptr);

    // Execute direct code-space cyclic-slice decode attention for layer `layer_idx` over the
    // `n_tokens` cached tokens in the shared ring (zero K/V materialization).
    // `q_rope`: [B, Hq, D] FP32 (RoPE-rotated queries) -> `out`: [B, Hq, D] FP32.
    bool decode_layer_attn(
            int32_t       layer_idx,
            const float * q_rope,
            int32_t       B,
            int32_t       Hq,
            float         attn_scale,
            float       * out,
            std::string * err_out = nullptr);

    // Copy active `[0..n_tokens)` ring bytes & scales back to host vectors (for inspection/tests).
    bool readback_ring(
            std::vector<uint8_t> & z_packed_out,
            std::vector<float>   & z_scale_out) const;

    uint32_t bytes_per_token() const noexcept {
        return codec.bytes_per_token();
    }

    uint64_t kv_ring_bytes() const noexcept {
        return static_cast<uint64_t>(capacity_tokens) * static_cast<uint64_t>(bytes_per_token());
    }

    uint64_t fp16_equiv_bytes() const noexcept {
        return static_cast<uint64_t>(capacity_tokens) * codec.fp16_kv_bytes_per_token();
    }

    uint64_t codec_bytes() const noexcept;

    double compression_ratio() const noexcept {
        return codec.compression_ratio();
    }

private:
    bool ensure_device_scratch(uint32_t need_enc_tokens, uint32_t need_q_bh, std::string * err_out);
};
