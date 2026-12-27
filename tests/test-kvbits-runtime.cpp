// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// End-to-end verification for ESE KVBits (2,052 B/tok) binary sidecar format,
// runtime GPU/CPU shared INT4 cyclic-ring encode + multi-layer decode attention,
// CLI parameter plumbing, and CacheSpec-MoE n_max_user_set handling.

#include "common.h"
#include "ggml-kvbits.h"
#include "llama-kvbits.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static inline int32_t unpack_s4_ref(uint8_t packed, int32_t is_hi) {
    const int32_t n = static_cast<int32_t>((packed >> (is_hi ? 4 : 0)) & 0xFu);
    return (n >= 8) ? (n - 16) : n;
}

static void kvbits_layer_attn_fp64_ref(
        const llama_kvbits_codec & codec,
        int32_t                    layer_idx,
        const float              * q_rope,   // [B, Hq, D]
        const uint8_t            * z_packed, // [T, R/2]
        const float              * z_scale,  // [T]
        int32_t                    B,
        int32_t                    Hq,
        int32_t                    T,
        double                     attn_scale,
        std::vector<double>      & out_ref) {
    const uint32_t Hkv      = codec.header.n_head_kv;
    const uint32_t D        = codec.header.head_dim;
    const uint32_t R        = codec.header.R;
    const uint32_t G_slice  = codec.header.G_slice;
    const uint32_t S_slice  = codec.header.S_slice;
    const uint32_t ring_len = codec.ring_len();
    const uint32_t r_bytes  = R >> 1;
    const uint32_t d_half   = D >> 1;
    const uint32_t G_gqa    = static_cast<uint32_t>(Hq) / Hkv;
    const uint32_t Hcb      = codec.c_bias_heads();
    const int32_t  raw_off  = codec.layer_offset[static_cast<size_t>(layer_idx)];
    const uint32_t norm_off = (ring_len > 0u)
        ? static_cast<uint32_t>(((raw_off % static_cast<int32_t>(ring_len)) + static_cast<int32_t>(ring_len)) % static_cast<int32_t>(ring_len))
        : 0u;

    out_ref.assign(static_cast<size_t>(B) * Hq * D, 0.0);
    std::vector<double> q_tilde(S_slice);
    std::vector<double> scores(static_cast<size_t>(T));
    std::vector<double> z_bar(S_slice);

    for (int32_t b = 0; b < B; ++b) {
        for (uint32_t g = 0; g < Hkv; ++g) {
            const float * mu_lg = codec.mu.data() + ((static_cast<size_t>(layer_idx) * Hkv + g) * D);
            for (uint32_t qh = 0; qh < G_gqa; ++qh) {
                const uint32_t h_full = g * G_gqa + qh;
                const float * qr = q_rope + ((static_cast<size_t>(b) * Hq + h_full) * D);
                const uint32_t cb_idx = (Hcb == static_cast<uint32_t>(Hq)) ? h_full : (g % Hcb);
                const double cb = static_cast<double>(codec.c_bias[static_cast<size_t>(layer_idx) * Hcb + cb_idx]);

                for (uint32_t s = 0; s < S_slice; ++s) {
                    const float * wk = codec.w_dec_k.data() +
                        (((static_cast<size_t>(layer_idx) * S_slice + s) * Hkv + g) * D);
                    double acc = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        acc += static_cast<double>(qr[d]) * static_cast<double>(wk[d]);
                    }
                    // Match FP32 folded q_tilde passed into CUDA kernel
                    q_tilde[s] = static_cast<double>(static_cast<float>(acc));
                }

                double m_max = -1e300;
                for (int32_t t = 0; t < T; ++t) {
                    const uint8_t * z_row = z_packed + static_cast<size_t>(t) * r_bytes;
                    const double sc_t = static_cast<double>(z_scale[t]);
                    double dot = 0.0;
                    for (uint32_t j = 0; j < S_slice; ++j) {
                        const uint32_t coord = (j < G_slice)
                            ? j
                            : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                        const int32_t qv = unpack_s4_ref(z_row[coord >> 1], coord & 1);
                        dot += (static_cast<double>(qv) * sc_t) * q_tilde[j];
                    }
                    for (uint32_t p = 0; p < d_half; ++p) {
                        const double ang  = static_cast<double>(t) * static_cast<double>(codec.inv_freq[p]);
                        const double s    = std::sin(ang);
                        const double c    = std::cos(ang);
                        const double mu0  = static_cast<double>(mu_lg[2 * p]);
                        const double mu1  = static_cast<double>(mu_lg[2 * p + 1]);
                        const double rmu0 = mu0 * c - mu1 * s;
                        const double rmu1 = mu0 * s + mu1 * c;
                        dot += static_cast<double>(qr[2 * p]) * rmu0 + static_cast<double>(qr[2 * p + 1]) * rmu1;
                    }
                    const double score = attn_scale * (dot + cb);
                    scores[static_cast<size_t>(t)] = score;
                    if (score > m_max) m_max = score;
                }

                double l_sum = 0.0;
                for (int32_t t = 0; t < T; ++t) {
                    scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - m_max);
                    l_sum += scores[static_cast<size_t>(t)];
                }
                std::fill(z_bar.begin(), z_bar.end(), 0.0);
                for (int32_t t = 0; t < T; ++t) {
                    const double pw = scores[static_cast<size_t>(t)] / l_sum;
                    const uint8_t * z_row = z_packed + static_cast<size_t>(t) * r_bytes;
                    const double sc_t = static_cast<double>(z_scale[t]);
                    for (uint32_t j = 0; j < S_slice; ++j) {
                        const uint32_t coord = (j < G_slice)
                            ? j
                            : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                        const int32_t qv = unpack_s4_ref(z_row[coord >> 1], coord & 1);
                        z_bar[j] += pw * (static_cast<double>(qv) * sc_t);
                    }
                }

                double * dst = out_ref.data() + ((static_cast<size_t>(b) * Hq + h_full) * D);
                for (uint32_t dv = 0; dv < D; ++dv) {
                    double acc = 0.0;
                    for (uint32_t s = 0; s < S_slice; ++s) {
                        const float * wv = codec.w_dec_v.data() +
                            (((static_cast<size_t>(layer_idx) * S_slice + s) * Hkv + g) * D);
                        acc += z_bar[s] * static_cast<double>(wv[dv]);
                    }
                    dst[dv] = acc;
                }
            }
        }
    }
}

static llama_kvbits_codec make_synthetic_codec(uint32_t L, uint32_t Hq, uint32_t Hkv, uint32_t D) {
    llama_kvbits_codec codec;
    codec.header.n_layer    = L;
    codec.header.n_head_q   = Hq;
    codec.header.n_head_kv  = Hkv;
    codec.header.head_dim   = D;
    codec.header.R          = GGML_KVBITS_DEFAULT_R;
    codec.header.G_slice    = GGML_KVBITS_DEFAULT_G_SLICE;
    codec.header.B_slice    = GGML_KVBITS_DEFAULT_B_SLICE;
    codec.header.S_slice    = GGML_KVBITS_DEFAULT_S_SLICE;
    codec.header.rope_theta = 100000.0f;

    const uint32_t ring_len = codec.ring_len(); // 3840
    const uint32_t stride   = ring_len / L;     // 960 for L=4 (layer 3 wraps: 2880+1280 > 3840)
    codec.layer_offset.resize(L);
    for (uint32_t l = 0; l < L; ++l) {
        codec.layer_offset[l] = static_cast<int32_t>((l * stride) % ring_len);
    }

    std::mt19937 rng(20261227);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    codec.mu.resize(static_cast<size_t>(L) * Hkv * D);
    codec.c_bias.resize(static_cast<size_t>(L) * Hq);
    codec.w_enc.resize(static_cast<size_t>(L) * codec.kv_dim_per_layer() * codec.header.S_slice);
    codec.w_dec_k.resize(static_cast<size_t>(L) * codec.header.S_slice * Hkv * D);
    codec.w_dec_v.resize(static_cast<size_t>(L) * codec.header.S_slice * Hkv * D);

    for (float & v : codec.mu)      v = dist(rng);
    for (float & v : codec.c_bias)  v = dist(rng) * 0.5f;
    for (float & v : codec.w_enc)   v = dist(rng) * 0.12f;
    for (float & v : codec.w_dec_k) v = dist(rng) * 0.08f;
    for (float & v : codec.w_dec_v) v = dist(rng) * 0.08f;
    codec.rebuild_inv_freq();
    return codec;
}

static void test_sidecar_validation_and_auto_resolve(const std::filesystem::path & tmp_dir) {
    // 1. Reject bad magic
    {
        const auto bad_path = tmp_dir / "bad_magic.kvbits";
        llama_kvbits_header hdr;
        std::memcpy(hdr.magic, "NOPE", 4);
        std::ofstream os(bad_path, std::ios::binary);
        os.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        os.close();
        llama_kvbits_codec out;
        std::string err;
        CHECK(!llama_kvbits_codec::load_from_file(bad_path.string(), out, &err));
        CHECK(err.find("magic") != std::string::npos);
    }

    // 2. Reject S_slice == 0
    {
        const auto zero_s_path = tmp_dir / "zero_s.kvbits";
        llama_kvbits_header hdr;
        hdr.n_layer = 2; hdr.n_head_q = 4; hdr.n_head_kv = 2; hdr.head_dim = 64;
        hdr.R = 4096; hdr.G_slice = 0; hdr.B_slice = 0; hdr.S_slice = 0;
        std::ofstream os(zero_s_path, std::ios::binary);
        os.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        os.close();
        llama_kvbits_codec out;
        std::string err;
        CHECK(!llama_kvbits_codec::load_from_file(zero_s_path.string(), out, &err));
        CHECK(!err.empty());
    }

    // 3. Verify auto sidecar path discovery
    {
        const auto fake_model = tmp_dir / "demo_model.gguf";
        const auto sidecar    = tmp_dir / "demo_model.gguf.kvbits";
        std::ofstream(fake_model.string()).put('\0');
        std::ofstream(sidecar.string()).put('\0');
        CHECK(llama_kvbits_codec::resolve_auto_path(fake_model.string()) == sidecar.string());
        std::filesystem::remove(sidecar);

        const auto fallback_sidecar = tmp_dir / "codec.kvbits";
        std::ofstream(fallback_sidecar.string()).put('\0');
        CHECK(llama_kvbits_codec::resolve_auto_path(fake_model.string()) == fallback_sidecar.string());
        std::filesystem::remove(fallback_sidecar);
        std::filesystem::remove(fake_model);
    }

    std::printf("PASS kvbits_sidecar_validation_and_auto_resolve\n");
}

static void test_end_to_end_runtime(const std::filesystem::path & tmp_dir, bool weights_f16) {
    const uint32_t L   = 4u;
    const uint32_t Hq  = 16u;
    const uint32_t Hkv = 4u;
    const uint32_t D   = 64u;
    const uint32_t T_small = 128u;
    const uint32_t T_splitk = 2048u;

    llama_kvbits_codec orig = make_synthetic_codec(L, Hq, Hkv, D);
    std::string err;
    CHECK(orig.validate(&err));
    CHECK(orig.bytes_per_token() == 2052u); // 4096/2 + 4 = 2052 B/tok exact!
    CHECK(orig.fp16_kv_bytes_per_token() == static_cast<uint64_t>(L) * 2u * Hkv * D * 2u);

    const auto codec_path = tmp_dir / (weights_f16 ? "codec_f16.kvbits" : "codec_f32.kvbits");
    CHECK(orig.save_to_file(codec_path.string(), weights_f16, &err));

    // Load sidecar into runtime on GPU 0 (falls back to CPU if built without CUDA)
    auto rt = llama_kvbits_runtime::load_and_init(codec_path.string(), T_splitk, /*preferred_cuda_device=*/0, &err);
    CHECK(rt != nullptr);
    CHECK(rt->bytes_per_token() == 2052u);
    CHECK(rt->kv_ring_bytes() == static_cast<uint64_t>(T_splitk) * 2052ull);
    CHECK(rt->check_model_compat(L, Hq, Hkv, D, &err));
    CHECK(!rt->check_model_compat(L + 1u, Hq, Hkv, D, &err));

    // Encode T_small tokens via raw RoPE K/V -> W_enc -> ggml_cuda_kvbits_pack_int4
    std::mt19937 rng(weights_f16 ? 7001 : 7002);
    std::normal_distribution<float> dist(0.0f, 0.30f);
    const uint32_t half = Hkv * D;
    std::vector<float> k_rope(static_cast<size_t>(T_small) * L * half);
    std::vector<float> v_vals(static_cast<size_t>(T_small) * L * half);
    for (float & x : k_rope) x = dist(rng);
    for (float & x : v_vals) x = dist(rng);

    CHECK(rt->encode_raw_kv(0, static_cast<int32_t>(T_small), k_rope.data(), v_vals.data(), &err));
    CHECK(rt->n_tokens == T_small);

    std::vector<uint8_t> zp_ring;
    std::vector<float>   zs_ring;
    CHECK(rt->readback_ring(zp_ring, zs_ring));
    CHECK(zp_ring.size() == static_cast<size_t>(T_small) * (orig.header.R >> 1));
    CHECK(zs_ring.size() == T_small);
    for (float sc : zs_ring) {
        CHECK(sc > 0.0f && std::isfinite(sc));
    }

    // Run multi-layer cyclic decode attention across ALL layers (including cyclic wrap-around L=3!)
    const int32_t B = 2;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> q_rope(static_cast<size_t>(B) * Hq * D);
    for (float & x : q_rope) x = dist(rng);

    std::vector<float>  out_rt(static_cast<size_t>(B) * Hq * D);
    std::vector<double> out_ref;
    double max_err_all_layers = 0.0;
    for (uint32_t l = 0; l < L; ++l) {
        CHECK(rt->decode_layer_attn(static_cast<int32_t>(l), q_rope.data(), B, static_cast<int32_t>(Hq), attn_scale, out_rt.data(), &err));
        kvbits_layer_attn_fp64_ref(rt->codec, static_cast<int32_t>(l), q_rope.data(), zp_ring.data(), zs_ring.data(),
                B, static_cast<int32_t>(Hq), static_cast<int32_t>(T_small), attn_scale, out_ref);
        for (size_t i = 0; i < out_rt.size(); ++i) {
            CHECK(std::isfinite(out_rt[i]));
            max_err_all_layers = std::max(max_err_all_layers, std::fabs(static_cast<double>(out_rt[i]) - out_ref[i]));
        }
    }
    CHECK(max_err_all_layers < 1e-4);

    // Extend ring to T=2048 (Split-K path!) via encode_codes_fp32 and verify parity on wrap-around layer L-1
    std::vector<float> z_tail(static_cast<size_t>(T_splitk - T_small) * orig.header.R);
    for (float & x : z_tail) x = dist(rng);
    CHECK(rt->encode_codes_fp32(static_cast<int32_t>(T_small), static_cast<int32_t>(T_splitk - T_small), z_tail.data(), &err));
    CHECK(rt->n_tokens == T_splitk);

    CHECK(rt->readback_ring(zp_ring, zs_ring));
    CHECK(rt->decode_layer_attn(static_cast<int32_t>(L - 1u), q_rope.data(), 1, static_cast<int32_t>(Hq), attn_scale, out_rt.data(), &err));
    kvbits_layer_attn_fp64_ref(rt->codec, static_cast<int32_t>(L - 1u), q_rope.data(), zp_ring.data(), zs_ring.data(),
            1, static_cast<int32_t>(Hq), static_cast<int32_t>(T_splitk), attn_scale, out_ref);
    double max_err_splitk = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(Hq) * D; ++i) {
        CHECK(std::isfinite(out_rt[i]));
        max_err_splitk = std::max(max_err_splitk, std::fabs(static_cast<double>(out_rt[i]) - out_ref[i]));
    }
    CHECK(max_err_splitk < 1e-4);

    // Verify truncate & clear lifecycle
    rt->truncate(64u);
    CHECK(rt->n_tokens == 64u);
    rt->clear();
    CHECK(rt->n_tokens == 0u);

    std::printf("PASS kvbits_runtime_e2e_%s | backend=%s | %u B/tok (%.2f MiB @ %u ctx) | 4L_max_err=%.2e | splitk_2k_err=%.2e\n",
            weights_f16 ? "fp16" : "fp32",
            rt->cuda_active ? "CUDA" : "CPU",
            rt->bytes_per_token(),
            static_cast<double>(rt->kv_ring_bytes()) / (1024.0 * 1024.0),
            rt->capacity_tokens,
            max_err_all_layers,
            max_err_splitk);
    std::filesystem::remove(codec_path);
}

static void test_cli_and_speculative_flags() {
    // 1. Default params: KVBits is completely disabled
    {
        gpt_params params;
        CHECK(!params.kvbits_enabled);
        CHECK(params.kvbits_path.empty());
        llama_context_params cparams = common_context_params_to_llama(params);
        CHECK(!cparams.kvbits_enabled);
        CHECK(cparams.kvbits_path == nullptr);
    }

    // 2. --kvbits <path> and --kvbits auto
    {
        gpt_params params;
        const char * argv[] = { "test-kvbits-runtime", "--kvbits", "/tmp/demo.kvbits" };
        CHECK(gpt_params_parse(3, const_cast<char **>(argv), params));
        CHECK(params.kvbits_enabled);
        CHECK(params.kvbits_path == "/tmp/demo.kvbits");
        llama_context_params cparams = common_context_params_to_llama(params);
        CHECK(cparams.kvbits_enabled);
        CHECK(cparams.kvbits_path != nullptr && std::strcmp(cparams.kvbits_path, "/tmp/demo.kvbits") == 0);
    }

    // 3. P2 #9: Verify explicit --spec-type vram-draft:n_max=16 sets n_max_user_set=true while default keeps false
    {
        gpt_params p_default;
        const char * argv_def[] = { "test-kvbits-runtime", "--spec-type", "vram-draft" };
        CHECK(gpt_params_parse(3, const_cast<char **>(argv_def), p_default));
        const auto stages_def = p_default.speculative.get_resolved_stages();
        CHECK(stages_def.size() == 1u);
        const auto eff_def = p_default.speculative.with_stage_overrides(stages_def[0]);
        CHECK(eff_def.n_max == 16);
        CHECK(!eff_def.n_max_user_set);

        gpt_params p_explicit;
        const char * argv_exp[] = { "test-kvbits-runtime", "--spec-type", "vram-draft:n_max=16" };
        CHECK(gpt_params_parse(3, const_cast<char **>(argv_exp), p_explicit));
        const auto stages_exp = p_explicit.speculative.get_resolved_stages();
        CHECK(stages_exp.size() == 1u);
        const auto eff_exp = p_explicit.speculative.with_stage_overrides(stages_exp[0]);
        CHECK(eff_exp.n_max == 16);
        CHECK(eff_exp.n_max_user_set);
    }

    std::printf("PASS kvbits_cli_and_vram_draft_n_max_flags\n");
}

} // namespace

int main() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "ese_test_kvbits_runtime";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    CHECK(!ec);

    test_sidecar_validation_and_auto_resolve(tmp_dir);
    test_end_to_end_runtime(tmp_dir, /*weights_f16=*/false);
    test_end_to_end_runtime(tmp_dir, /*weights_f16=*/true);
    test_cli_and_speculative_flags();

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("ALL test-kvbits-runtime checks PASSED!\n");
    return 0;
}
