// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Apache-2.0 KVBits (2,052 B/tok) binary sidecar codec & runtime manager.

#include "llama-kvbits.h"

#include "ggml-kvbits.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace {

static void set_err(std::string * out, const std::string & msg) {
    if (out) {
        *out = msg;
    }
}

static bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

static bool add_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

static bool write_weights(std::ofstream & os, const std::vector<float> & data, bool as_f16) {
    if (data.empty()) {
        return true;
    }
    if (!as_f16) {
        os.write(reinterpret_cast<const char *>(data.data()),
                 static_cast<std::streamsize>(data.size() * sizeof(float)));
        return os.good();
    }
    std::vector<ggml_fp16_t> tmp(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        tmp[i] = ggml_fp32_to_fp16(data[i]);
    }
    os.write(reinterpret_cast<const char *>(tmp.data()),
             static_cast<std::streamsize>(tmp.size() * sizeof(ggml_fp16_t)));
    return os.good();
}

static bool read_weights(std::ifstream & is, std::vector<float> & data, size_t count, bool is_f16) {
    data.resize(count);
    if (count == 0u) {
        return true;
    }
    if (!is_f16) {
        is.read(reinterpret_cast<char *>(data.data()),
                static_cast<std::streamsize>(count * sizeof(float)));
        return is.good();
    }
    std::vector<ggml_fp16_t> tmp(count);
    is.read(reinterpret_cast<char *>(tmp.data()),
            static_cast<std::streamsize>(count * sizeof(ggml_fp16_t)));
    if (!is.good()) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        data[i] = ggml_fp16_to_fp32(tmp[i]);
    }
    return true;
}

static inline int32_t unpack_s4_cpu(uint8_t packed, int32_t is_hi) {
    const int32_t n = static_cast<int32_t>((packed >> (is_hi ? 4 : 0)) & 0xFu);
    return (n >= 8) ? (n - 16) : n;
}

static void pack_int4_cpu(
        const float * z_fp32,
        uint8_t     * z_packed,
        float       * z_scale,
        int32_t       n_tok,
        int32_t       R) {
    const int32_t r_bytes = R >> 1;
    for (int32_t t = 0; t < n_tok; ++t) {
        const float * row = z_fp32 + static_cast<size_t>(t) * R;
        float gmax = 0.0f;
        for (int32_t j = 0; j < R; ++j) {
            gmax = std::max(gmax, std::fabs(row[j]));
        }
        const float sc     = (gmax > 0.0f) ? (gmax / 7.0f) : 1.0f;
        const float inv_sc = (gmax > 0.0f) ? (7.0f / gmax) : 0.0f;
        z_scale[t] = sc;
        uint8_t * dst = z_packed + static_cast<size_t>(t) * r_bytes;
        for (int32_t b = 0; b < r_bytes; ++b) {
            const float v0 = std::clamp(row[2 * b] * inv_sc, -7.0f, 7.0f);
            const float v1 = std::clamp(row[2 * b + 1] * inv_sc, -7.0f, 7.0f);
            const int32_t q0 = static_cast<int32_t>(std::nearbyintf(v0));
            const int32_t q1 = static_cast<int32_t>(std::nearbyintf(v1));
            dst[b] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

static void cyclic_attn_cpu(
        const float   * q_tilde,      // [B, Hq_g, S_slice]
        const float   * q_raw,        // [B, Hq_g, D]
        const float   * mu_g,         // [D]
        const float   * c_bias_g,     // [Hq_g]
        const uint8_t * z_packed,     // [T, R / 2]
        const float   * z_scale,      // [T]
        const float   * w_v_g,        // [S_slice, D]
        const float   * inv_freq,     // [D / 2]
        float         * out_g,        // [B, Hq_g, D]
        int32_t         B,
        int32_t         Hq_g,
        int32_t         T,
        int32_t         R,
        int32_t         G_slice,
        int32_t         S_slice,
        int32_t         D,
        int32_t         layer_offset,
        float           attn_scale) {
    const int32_t r_bytes  = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t norm_off = (ring_len > 0) ? ((layer_offset % ring_len + ring_len) % ring_len) : 0;
    const int32_t d_half   = D >> 1;

    std::vector<double> scores(static_cast<size_t>(T));
    std::vector<double> z_bar(static_cast<size_t>(S_slice));

    for (int32_t bh = 0; bh < B * Hq_g; ++bh) {
        const int32_t h = bh % Hq_g;
        const float * qt = q_tilde + static_cast<size_t>(bh) * S_slice;
        const float * qr = q_raw + static_cast<size_t>(bh) * D;
        double m_max = -1e300;
        for (int32_t t = 0; t < T; ++t) {
            const uint8_t * z_row = z_packed + static_cast<size_t>(t) * r_bytes;
            const double sc_t = static_cast<double>(z_scale[t]);
            double dot = 0.0;
            for (int32_t j = 0; j < S_slice; ++j) {
                const int32_t coord = (j < G_slice)
                    ? j
                    : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                const int32_t qv = unpack_s4_cpu(z_row[coord >> 1], coord & 1);
                dot += (static_cast<double>(qv) * sc_t) * static_cast<double>(qt[j]);
            }
            for (int32_t p = 0; p < d_half; ++p) {
                const double ang  = static_cast<double>(t) * static_cast<double>(inv_freq[p]);
                const double s    = std::sin(ang);
                const double c    = std::cos(ang);
                const double mu0  = static_cast<double>(mu_g[2 * p]);
                const double mu1  = static_cast<double>(mu_g[2 * p + 1]);
                const double rmu0 = mu0 * c - mu1 * s;
                const double rmu1 = mu0 * s + mu1 * c;
                dot += static_cast<double>(qr[2 * p]) * rmu0 + static_cast<double>(qr[2 * p + 1]) * rmu1;
            }
            const double score = static_cast<double>(attn_scale) * (dot + static_cast<double>(c_bias_g[h]));
            scores[static_cast<size_t>(t)] = score;
            if (score > m_max) {
                m_max = score;
            }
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
            for (int32_t j = 0; j < S_slice; ++j) {
                const int32_t coord = (j < G_slice)
                    ? j
                    : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                const int32_t qv = unpack_s4_cpu(z_row[coord >> 1], coord & 1);
                z_bar[static_cast<size_t>(j)] += pw * (static_cast<double>(qv) * sc_t);
            }
        }
        float * dst = out_g + static_cast<size_t>(bh) * D;
        for (int32_t dv = 0; dv < D; ++dv) {
            double acc = 0.0;
            for (int32_t j = 0; j < S_slice; ++j) {
                acc += z_bar[static_cast<size_t>(j)] * static_cast<double>(w_v_g[static_cast<size_t>(j) * D + dv]);
            }
            dst[dv] = static_cast<float>(acc);
        }
    }
}

} // namespace

void llama_kvbits_codec::rebuild_inv_freq() {
    const uint32_t d_half = header.head_dim >> 1;
    inv_freq.resize(d_half);
    const double theta = (header.rope_theta > 0.0f && std::isfinite(header.rope_theta))
        ? static_cast<double>(header.rope_theta)
        : 10000.0;
    for (uint32_t p = 0; p < d_half; ++p) {
        inv_freq[p] = static_cast<float>(std::pow(theta, -2.0 * static_cast<double>(p) / static_cast<double>(header.head_dim)));
    }
}

bool llama_kvbits_codec::validate(std::string * err_out) const {
    if (std::memcmp(header.magic, LLAMA_KVBITS_MAGIC, sizeof(LLAMA_KVBITS_MAGIC)) != 0) {
        set_err(err_out, "invalid .kvbits magic (expected 'KVBT')");
        return false;
    }
    if (header.version != LLAMA_KVBITS_VERSION) {
        set_err(err_out, "unsupported .kvbits format version");
        return false;
    }
    if ((header.flags & ~LLAMA_KVBITS_FLAG_WEIGHTS_F16) != 0u) {
        set_err(err_out, "unsupported .kvbits header flags");
        return false;
    }
    if (header.n_layer == 0u || header.n_head_kv == 0u || header.head_dim == 0u || (header.head_dim & 1u) != 0u) {
        set_err(err_out, "invalid .kvbits model geometry (n_layer/n_head_kv/head_dim)");
        return false;
    }
    if (header.n_head_q > 0u && (header.n_head_q % header.n_head_kv) != 0u) {
        set_err(err_out, "invalid .kvbits GQA head ratio (n_head_q must be a multiple of n_head_kv)");
        return false;
    }
    if (header.R == 0u || (header.R & 1u) != 0u) {
        set_err(err_out, "invalid .kvbits shared code width R (must be even and > 0)");
        return false;
    }
    if (header.S_slice == 0u || header.G_slice + header.B_slice != header.S_slice || header.S_slice > header.R) {
        set_err(err_out, "invalid .kvbits slice geometry (require S_slice > 0, G_slice + B_slice == S_slice <= R)");
        return false;
    }
    if (!std::isfinite(header.rope_theta) || header.rope_theta <= 0.0f) {
        set_err(err_out, "invalid .kvbits rope_theta (must be finite and > 0)");
        return false;
    }

    uint64_t expected_mu = 0u, expected_cb = 0u, expected_wenc = 0u, expected_wdec = 0u;
    const uint64_t L   = header.n_layer;
    const uint64_t Hkv = header.n_head_kv;
    const uint64_t D   = header.head_dim;
    const uint64_t S   = header.S_slice;
    const uint64_t Hcb = c_bias_heads();
    uint64_t hkv_d = 0u, kv_dim = 0u, l_s = 0u;
    if (!mul_u64_checked(Hkv, D, hkv_d) ||
        !mul_u64_checked(2u, hkv_d, kv_dim) ||
        !mul_u64_checked(L, hkv_d, expected_mu) ||
        !mul_u64_checked(L, Hcb, expected_cb) ||
        !mul_u64_checked(L, S, l_s) ||
        !mul_u64_checked(l_s, kv_dim, expected_wenc) ||
        !mul_u64_checked(l_s, hkv_d, expected_wdec)) {
        set_err(err_out, ".kvbits tensor dimensions overflow 64-bit size");
        return false;
    }

    if (layer_offset.size() != L) {
        set_err(err_out, ".kvbits layer_offset length mismatch");
        return false;
    }
    if (mu.size() != expected_mu) {
        set_err(err_out, ".kvbits mu element count mismatch");
        return false;
    }
    if (c_bias.size() != expected_cb) {
        set_err(err_out, ".kvbits c_bias element count mismatch");
        return false;
    }
    if (w_enc.size() != expected_wenc) {
        set_err(err_out, ".kvbits w_enc element count mismatch");
        return false;
    }
    if (w_dec_k.size() != expected_wdec || w_dec_v.size() != expected_wdec) {
        set_err(err_out, ".kvbits w_dec_k / w_dec_v element count mismatch");
        return false;
    }
    return true;
}

bool llama_kvbits_codec::save_to_file(
        const std::string & path,
        bool                weights_f16,
        std::string       * err_out) const {
    llama_kvbits_header hdr = header;
    std::memcpy(hdr.magic, LLAMA_KVBITS_MAGIC, sizeof(LLAMA_KVBITS_MAGIC));
    hdr.version = LLAMA_KVBITS_VERSION;
    hdr.flags   = weights_f16 ? LLAMA_KVBITS_FLAG_WEIGHTS_F16 : 0u;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

    // Validate dimensions with canonicalized header flags
    llama_kvbits_codec check_copy = *this;
    check_copy.header = hdr;
    if (!check_copy.validate(err_out)) {
        return false;
    }

    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os) {
        set_err(err_out, "failed to open .kvbits output file: " + path);
        return false;
    }

    os.write(reinterpret_cast<const char *>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    os.write(reinterpret_cast<const char *>(layer_offset.data()),
             static_cast<std::streamsize>(layer_offset.size() * sizeof(int32_t)));
    os.write(reinterpret_cast<const char *>(mu.data()),
             static_cast<std::streamsize>(mu.size() * sizeof(float)));
    os.write(reinterpret_cast<const char *>(c_bias.data()),
             static_cast<std::streamsize>(c_bias.size() * sizeof(float)));

    if (!os.good() ||
        !write_weights(os, w_enc, weights_f16) ||
        !write_weights(os, w_dec_k, weights_f16) ||
        !write_weights(os, w_dec_v, weights_f16)) {
        set_err(err_out, "failed while writing .kvbits file: " + path);
        return false;
    }
    os.flush();
    if (!os.good()) {
        set_err(err_out, "failed to flush .kvbits file: " + path);
        return false;
    }
    return true;
}

bool llama_kvbits_codec::load_from_file(
        const std::string  & path,
        llama_kvbits_codec & out,
        std::string        * err_out) {
    out = llama_kvbits_codec{};

    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        set_err(err_out, "cannot stat .kvbits codec file '" + path + "': " + ec.message());
        return false;
    }
    if (file_size < sizeof(llama_kvbits_header)) {
        set_err(err_out, "truncated .kvbits header in '" + path + "'");
        return false;
    }

    std::ifstream is(path, std::ios::binary);
    if (!is) {
        set_err(err_out, "cannot open .kvbits codec file: " + path);
        return false;
    }

    is.read(reinterpret_cast<char *>(&out.header), static_cast<std::streamsize>(sizeof(out.header)));
    if (!is.good()) {
        set_err(err_out, "failed reading .kvbits header from: " + path);
        return false;
    }

    if (std::memcmp(out.header.magic, LLAMA_KVBITS_MAGIC, sizeof(LLAMA_KVBITS_MAGIC)) != 0) {
        set_err(err_out, "invalid .kvbits magic in '" + path + "' (expected 'KVBT')");
        return false;
    }
    if (out.header.version != LLAMA_KVBITS_VERSION) {
        set_err(err_out, "unsupported .kvbits version in '" + path + "'");
        return false;
    }
    if ((out.header.flags & ~LLAMA_KVBITS_FLAG_WEIGHTS_F16) != 0u) {
        set_err(err_out, "unsupported .kvbits flags in '" + path + "'");
        return false;
    }
    if (out.header.n_layer == 0u || out.header.n_head_kv == 0u ||
        out.header.head_dim == 0u || (out.header.head_dim & 1u) != 0u ||
        (out.header.n_head_q > 0u && (out.header.n_head_q % out.header.n_head_kv) != 0u) ||
        out.header.R == 0u || (out.header.R & 1u) != 0u ||
        out.header.S_slice == 0u ||
        out.header.G_slice + out.header.B_slice != out.header.S_slice ||
        out.header.S_slice > out.header.R ||
        !std::isfinite(out.header.rope_theta) || out.header.rope_theta <= 0.0f) {
        set_err(err_out, "invalid .kvbits geometry in header of '" + path + "'");
        return false;
    }

    const bool is_f16 = (out.header.flags & LLAMA_KVBITS_FLAG_WEIGHTS_F16) != 0u;
    const uint64_t w_elem_bytes = is_f16 ? sizeof(ggml_fp16_t) : sizeof(float);

    const uint64_t L   = out.header.n_layer;
    const uint64_t Hkv = out.header.n_head_kv;
    const uint64_t D   = out.header.head_dim;
    const uint64_t S   = out.header.S_slice;
    const uint64_t Hcb = out.c_bias_heads();

    uint64_t hkv_d = 0u, kv_dim = 0u, l_s = 0u;
    uint64_t n_mu = 0u, n_cb = 0u, n_wenc = 0u, n_wdec = 0u;
    uint64_t b_off = 0u, b_mu = 0u, b_cb = 0u, b_wenc = 0u, b_wdec = 0u;
    uint64_t expected_bytes = sizeof(llama_kvbits_header);
    if (!mul_u64_checked(Hkv, D, hkv_d) ||
        !mul_u64_checked(2u, hkv_d, kv_dim) ||
        !mul_u64_checked(L, hkv_d, n_mu) ||
        !mul_u64_checked(L, Hcb, n_cb) ||
        !mul_u64_checked(L, S, l_s) ||
        !mul_u64_checked(l_s, kv_dim, n_wenc) ||
        !mul_u64_checked(l_s, hkv_d, n_wdec) ||
        !mul_u64_checked(L, sizeof(int32_t), b_off) ||
        !mul_u64_checked(n_mu, sizeof(float), b_mu) ||
        !mul_u64_checked(n_cb, sizeof(float), b_cb) ||
        !mul_u64_checked(n_wenc, w_elem_bytes, b_wenc) ||
        !mul_u64_checked(n_wdec, w_elem_bytes, b_wdec) ||
        !add_u64_checked(expected_bytes, b_off, expected_bytes) ||
        !add_u64_checked(expected_bytes, b_mu, expected_bytes) ||
        !add_u64_checked(expected_bytes, b_cb, expected_bytes) ||
        !add_u64_checked(expected_bytes, b_wenc, expected_bytes) ||
        !add_u64_checked(expected_bytes, b_wdec, expected_bytes) ||
        !add_u64_checked(expected_bytes, b_wdec, expected_bytes)) {
        set_err(err_out, ".kvbits file payload size overflow in '" + path + "'");
        return false;
    }

    if (file_size != expected_bytes) {
        set_err(err_out, "unexpected .kvbits file size for '" + path + "' (got " +
                std::to_string(file_size) + " bytes, expected " + std::to_string(expected_bytes) + ")");
        return false;
    }

    out.layer_offset.resize(static_cast<size_t>(L));
    out.mu.resize(static_cast<size_t>(n_mu));
    out.c_bias.resize(static_cast<size_t>(n_cb));

    is.read(reinterpret_cast<char *>(out.layer_offset.data()), static_cast<std::streamsize>(b_off));
    is.read(reinterpret_cast<char *>(out.mu.data()), static_cast<std::streamsize>(b_mu));
    is.read(reinterpret_cast<char *>(out.c_bias.data()), static_cast<std::streamsize>(b_cb));

    if (!is.good() ||
        !read_weights(is, out.w_enc, static_cast<size_t>(n_wenc), is_f16) ||
        !read_weights(is, out.w_dec_k, static_cast<size_t>(n_wdec), is_f16) ||
        !read_weights(is, out.w_dec_v, static_cast<size_t>(n_wdec), is_f16)) {
        set_err(err_out, "truncated or unreadable .kvbits payload in '" + path + "'");
        return false;
    }

    out.rebuild_inv_freq();
    return out.validate(err_out);
}

std::string llama_kvbits_codec::resolve_auto_path(const std::string & model_path) {
    if (model_path.empty()) {
        return {};
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path mp(model_path);

    const fs::path cand1 = fs::path(model_path + ".kvbits");
    if (fs::is_regular_file(cand1, ec)) {
        return cand1.string();
    }

    fs::path cand2 = mp;
    cand2.replace_extension(".kvbits");
    if (cand2 != mp && fs::is_regular_file(cand2, ec)) {
        return cand2.string();
    }

    const fs::path cand3 = mp.parent_path() / "codec.kvbits";
    if (fs::is_regular_file(cand3, ec)) {
        return cand3.string();
    }
    return {};
}

llama_kvbits_runtime::~llama_kvbits_runtime() {
    free_device_resources();
}

void llama_kvbits_runtime::free_device_resources() noexcept {
    if (dev_scratch_buf) {
        ggml_backend_buffer_free(dev_scratch_buf);
        dev_scratch_buf = nullptr;
    }
    if (dev_scratch_ctx) {
        ggml_free(dev_scratch_ctx);
        dev_scratch_ctx = nullptr;
    }
    t_scratch_z_fp32  = nullptr;
    t_scratch_q_tilde = nullptr;
    t_scratch_q_raw   = nullptr;
    t_scratch_out     = nullptr;
    scratch_enc_tokens = 0u;
    scratch_q_bh       = 0u;

    if (dev_codec_buf) {
        ggml_backend_buffer_free(dev_codec_buf);
        dev_codec_buf = nullptr;
    }
    if (dev_codec_ctx) {
        ggml_free(dev_codec_ctx);
        dev_codec_ctx = nullptr;
    }
    t_w_v      = nullptr;
    t_mu_gqa   = nullptr;
    t_c_bias   = nullptr;
    t_inv_freq = nullptr;

    if (dev_ring_buf) {
        ggml_backend_buffer_free(dev_ring_buf);
        dev_ring_buf = nullptr;
    }
    if (dev_ring_ctx) {
        ggml_free(dev_ring_ctx);
        dev_ring_ctx = nullptr;
    }
    t_z_packed  = nullptr;
    t_z_scale   = nullptr;
    cuda_active = false;
}

bool llama_kvbits_runtime::init(
        llama_kvbits_codec && codec_in,
        uint32_t              max_tokens,
        int32_t               preferred_cuda_device,
        const std::string   & path,
        std::string         * err_out) {
    free_device_resources();
    n_tokens     = 0u;
    encode_calls = 0u;
    attn_calls   = 0u;

    if (max_tokens == 0u) {
        set_err(err_out, "KVBits runtime capacity max_tokens must be > 0");
        return false;
    }
    if (!codec_in.validate(err_out)) {
        return false;
    }
    codec_in.rebuild_inv_freq();
    codec           = std::move(codec_in);
    source_path     = path;
    capacity_tokens = max_tokens;
    cuda_device     = preferred_cuda_device;

    const uint32_t L   = codec.header.n_layer;
    const uint32_t Hkv = codec.header.n_head_kv;
    const uint32_t D   = codec.header.head_dim;
    const uint32_t S   = codec.header.S_slice;
    const uint32_t R   = codec.header.R;
    const uint32_t Hq_eff = codec.c_bias_heads();
    const uint32_t G_gqa  = Hq_eff / Hkv;

    // Pre-transpose W_dec_k [L, S, Hkv, D] -> [L, Hkv, S, D] for contiguous query folding
    w_dec_k_by_head.resize(static_cast<size_t>(L) * Hkv * S * D);
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t g = 0; g < Hkv; ++g) {
                const float * src = codec.w_dec_k.data() +
                    (((static_cast<size_t>(l) * S + s) * Hkv + g) * D);
                float * dst = w_dec_k_by_head.data() +
                    (((static_cast<size_t>(l) * Hkv + g) * S + s) * D);
                std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
            }
        }
    }

#ifdef GGML_USE_CUDA
    const int n_cuda = ggml_backend_cuda_get_device_count();
    if (preferred_cuda_device >= 0 && preferred_cuda_device < n_cuda) {
        if (ggml_cuda_kvbits_set_device(preferred_cuda_device) == 0) {
            ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(preferred_cuda_device);

            // 1. Allocate single shared INT4 cyclic ring pool [T_max, R/2] + scales [T_max] -> 2,052 B/tok
            {
                struct ggml_init_params p = { ggml_tensor_overhead() * 4u, nullptr, true };
                dev_ring_ctx = ggml_init(p);
                if (!dev_ring_ctx) {
                    set_err(err_out, "failed to allocate GGML context for KVBits GPU ring");
                    return false;
                }
                t_z_packed = ggml_new_tensor_2d(dev_ring_ctx, GGML_TYPE_I8, static_cast<int64_t>(R >> 1), static_cast<int64_t>(max_tokens));
                t_z_scale  = ggml_new_tensor_1d(dev_ring_ctx, GGML_TYPE_F32, static_cast<int64_t>(max_tokens));
                ggml_set_name(t_z_packed, "kvbits.z_packed");
                ggml_set_name(t_z_scale,  "kvbits.z_scale");

                dev_ring_buf = ggml_backend_alloc_ctx_tensors_from_buft(dev_ring_ctx, buft);
                if (!dev_ring_buf) {
                    free_device_resources();
                    set_err(err_out, "failed to allocate CUDA VRAM for KVBits shared INT4 ring");
                    return false;
                }
                ggml_backend_buffer_clear(dev_ring_buf, 0);
            }

            // 2. Allocate & upload per-layer decode tables once (zero per-step weight H2D copies)
            {
                struct ggml_init_params p = { ggml_tensor_overhead() * 8u, nullptr, true };
                dev_codec_ctx = ggml_init(p);
                if (!dev_codec_ctx) {
                    free_device_resources();
                    set_err(err_out, "failed to allocate GGML context for KVBits codec tables");
                    return false;
                }
                gpu_hq_eff    = Hq_eff;
                gpu_gqa_group = G_gqa;
                t_w_v      = ggml_new_tensor_4d(dev_codec_ctx, GGML_TYPE_F32, D, S, Hkv, L);
                t_mu_gqa   = ggml_new_tensor_4d(dev_codec_ctx, GGML_TYPE_F32, D, G_gqa, Hkv, L);
                t_c_bias   = ggml_new_tensor_2d(dev_codec_ctx, GGML_TYPE_F32, Hq_eff, L);
                t_inv_freq = ggml_new_tensor_1d(dev_codec_ctx, GGML_TYPE_F32, D >> 1);
                ggml_set_name(t_w_v,      "kvbits.w_dec_v");
                ggml_set_name(t_mu_gqa,   "kvbits.mu_gqa");
                ggml_set_name(t_c_bias,   "kvbits.c_bias");
                ggml_set_name(t_inv_freq, "kvbits.inv_freq");

                dev_codec_buf = ggml_backend_alloc_ctx_tensors_from_buft(dev_codec_ctx, buft);
                if (!dev_codec_buf) {
                    free_device_resources();
                    set_err(err_out, "failed to allocate CUDA VRAM for KVBits codec decode tables");
                    return false;
                }

                // Transpose W_dec_v [L, S, Hkv, D] -> [L, Hkv, S, D] so each (l, g) is contiguous [S, D]
                std::vector<float> wv_by_head(static_cast<size_t>(L) * Hkv * S * D);
                for (uint32_t l = 0; l < L; ++l) {
                    for (uint32_t s = 0; s < S; ++s) {
                        for (uint32_t g = 0; g < Hkv; ++g) {
                            const float * src = codec.w_dec_v.data() +
                                (((static_cast<size_t>(l) * S + s) * Hkv + g) * D);
                            float * dst = wv_by_head.data() +
                                (((static_cast<size_t>(l) * Hkv + g) * S + s) * D);
                            std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
                        }
                    }
                }
                std::vector<float> mu_expanded(static_cast<size_t>(L) * Hkv * G_gqa * D);
                for (uint32_t l = 0; l < L; ++l) {
                    for (uint32_t g = 0; g < Hkv; ++g) {
                        const float * src = codec.mu.data() + ((static_cast<size_t>(l) * Hkv + g) * D);
                        for (uint32_t qh = 0; qh < G_gqa; ++qh) {
                            float * dst = mu_expanded.data() +
                                (((static_cast<size_t>(l) * Hkv + g) * G_gqa + qh) * D);
                            std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
                        }
                    }
                }

                ggml_backend_tensor_set(t_w_v,      wv_by_head.data(),     0, wv_by_head.size() * sizeof(float));
                ggml_backend_tensor_set(t_mu_gqa,   mu_expanded.data(),    0, mu_expanded.size() * sizeof(float));
                ggml_backend_tensor_set(t_c_bias,   codec.c_bias.data(),   0, codec.c_bias.size() * sizeof(float));
                ggml_backend_tensor_set(t_inv_freq, codec.inv_freq.data(), 0, codec.inv_freq.size() * sizeof(float));
            }

            cuda_active = true;
            if (!ensure_device_scratch(1u, std::max<uint32_t>(1u, G_gqa), err_out)) {
                free_device_resources();
                return false;
            }
            return true;
        }
    }
#endif

    // CPU fallback ring storage (exact same 2,052 B/tok packed layout)
    h_z_packed.assign(static_cast<size_t>(max_tokens) * (R >> 1), 0u);
    h_z_scale.assign(static_cast<size_t>(max_tokens), 1.0f);
    cuda_active = false;
    return true;
}

std::unique_ptr<llama_kvbits_runtime> llama_kvbits_runtime::load_and_init(
        const std::string & path,
        uint32_t            max_tokens,
        int32_t             preferred_cuda_device,
        std::string       * err_out) {
    llama_kvbits_codec loaded;
    if (!llama_kvbits_codec::load_from_file(path, loaded, err_out)) {
        return nullptr;
    }
    auto rt = std::make_unique<llama_kvbits_runtime>();
    if (!rt->init(std::move(loaded), max_tokens, preferred_cuda_device, path, err_out)) {
        return nullptr;
    }
    return rt;
}

bool llama_kvbits_runtime::check_model_compat(
        uint32_t      model_n_layer,
        uint32_t      model_n_head_q,
        uint32_t      model_n_head_kv,
        uint32_t      model_head_dim,
        std::string * err_out) const {
    if (codec.header.n_layer != model_n_layer) {
        set_err(err_out, "KVBits codec n_layer=" + std::to_string(codec.header.n_layer) +
                " does not match model n_layer=" + std::to_string(model_n_layer));
        return false;
    }
    if (codec.header.n_head_kv != model_n_head_kv) {
        set_err(err_out, "KVBits codec n_head_kv=" + std::to_string(codec.header.n_head_kv) +
                " does not match model n_head_kv=" + std::to_string(model_n_head_kv));
        return false;
    }
    if (codec.header.head_dim != model_head_dim) {
        set_err(err_out, "KVBits codec head_dim=" + std::to_string(codec.header.head_dim) +
                " does not match model head_dim=" + std::to_string(model_head_dim));
        return false;
    }
    if (codec.header.n_head_q > 0u && model_n_head_q > 0u && codec.header.n_head_q != model_n_head_q) {
        set_err(err_out, "KVBits codec n_head_q=" + std::to_string(codec.header.n_head_q) +
                " does not match model n_head_q=" + std::to_string(model_n_head_q));
        return false;
    }
    return true;
}

void llama_kvbits_runtime::clear() noexcept {
    n_tokens = 0u;
}

void llama_kvbits_runtime::truncate(uint32_t new_n_tokens) noexcept {
    if (new_n_tokens < n_tokens) {
        n_tokens = new_n_tokens;
    }
}

bool llama_kvbits_runtime::ensure_device_scratch(uint32_t need_enc_tokens, uint32_t need_q_bh, std::string * err_out) {
#ifdef GGML_USE_CUDA
    if (!cuda_active) {
        return true;
    }
    if (dev_scratch_buf && need_enc_tokens <= scratch_enc_tokens && need_q_bh <= scratch_q_bh) {
        return true;
    }
    const uint32_t new_enc = std::max(need_enc_tokens, scratch_enc_tokens);
    const uint32_t new_bh  = std::max(need_q_bh, scratch_q_bh);
    if (dev_scratch_buf) {
        ggml_backend_buffer_free(dev_scratch_buf);
        dev_scratch_buf = nullptr;
    }
    if (dev_scratch_ctx) {
        ggml_free(dev_scratch_ctx);
        dev_scratch_ctx = nullptr;
    }
    struct ggml_init_params p = { ggml_tensor_overhead() * 8u, nullptr, true };
    dev_scratch_ctx = ggml_init(p);
    if (!dev_scratch_ctx) {
        set_err(err_out, "failed to allocate GGML context for KVBits GPU scratch");
        return false;
    }
    const uint32_t R = codec.header.R;
    const uint32_t S = codec.header.S_slice;
    const uint32_t D = codec.header.head_dim;
    t_scratch_z_fp32  = ggml_new_tensor_2d(dev_scratch_ctx, GGML_TYPE_F32, R, new_enc);
    t_scratch_q_tilde = ggml_new_tensor_2d(dev_scratch_ctx, GGML_TYPE_F32, S, new_bh);
    t_scratch_q_raw   = ggml_new_tensor_2d(dev_scratch_ctx, GGML_TYPE_F32, D, new_bh);
    t_scratch_out     = ggml_new_tensor_2d(dev_scratch_ctx, GGML_TYPE_F32, D, new_bh);
    dev_scratch_buf   = ggml_backend_alloc_ctx_tensors_from_buft(
            dev_scratch_ctx, ggml_backend_cuda_buffer_type(cuda_device));
    if (!dev_scratch_buf) {
        ggml_free(dev_scratch_ctx);
        dev_scratch_ctx = nullptr;
        t_scratch_z_fp32 = t_scratch_q_tilde = t_scratch_q_raw = t_scratch_out = nullptr;
        set_err(err_out, "failed to allocate CUDA VRAM for KVBits runtime scratch");
        return false;
    }
    scratch_enc_tokens = new_enc;
    scratch_q_bh       = new_bh;
    return true;
#else
    (void) need_enc_tokens;
    (void) need_q_bh;
    (void) err_out;
    return true;
#endif
}

bool llama_kvbits_runtime::encode_codes_fp32(
        int32_t       pos_start,
        int32_t       n_tok,
        const float * z_fp32,
        std::string * err_out) {
    if (n_tok == 0) {
        return true;
    }
    if (!z_fp32 || pos_start < 0 || n_tok < 0 ||
        static_cast<uint64_t>(pos_start) + static_cast<uint64_t>(n_tok) > capacity_tokens) {
        set_err(err_out, "KVBits encode_codes_fp32 out of ring capacity bounds");
        return false;
    }
    const uint32_t R = codec.header.R;
    const size_t r_bytes = static_cast<size_t>(R >> 1);

#ifdef GGML_USE_CUDA
    if (cuda_active) {
        if (ggml_cuda_kvbits_set_device(cuda_device) != 0) {
            set_err(err_out, "KVBits failed to set CUDA device for pack_int4");
            return false;
        }
        if (!ensure_device_scratch(static_cast<uint32_t>(n_tok), std::max<uint32_t>(1u, scratch_q_bh), err_out)) {
            return false;
        }
        const size_t z_bytes = static_cast<size_t>(n_tok) * R * sizeof(float);
        ggml_backend_tensor_set(t_scratch_z_fp32, z_fp32, 0, z_bytes);

        uint8_t * dst_packed = static_cast<uint8_t *>(t_z_packed->data) + static_cast<size_t>(pos_start) * r_bytes;
        float   * dst_scale  = static_cast<float *>(t_z_scale->data) + static_cast<size_t>(pos_start);
        const int rc = ggml_cuda_kvbits_pack_int4(
                static_cast<const float *>(t_scratch_z_fp32->data),
                dst_packed,
                dst_scale,
                n_tok,
                static_cast<int32_t>(R),
                nullptr);
        if (rc != 0) {
            set_err(err_out, "ggml_cuda_kvbits_pack_int4 failed with rc=" + std::to_string(rc));
            return false;
        }
        if (ggml_cuda_kvbits_device_sync(cuda_device) != 0) {
            set_err(err_out, "KVBits CUDA sync failed after pack_int4");
            return false;
        }
        n_tokens = std::max(n_tokens, static_cast<uint32_t>(pos_start + n_tok));
        encode_calls++;
        return true;
    }
#endif

    pack_int4_cpu(
            z_fp32,
            h_z_packed.data() + static_cast<size_t>(pos_start) * r_bytes,
            h_z_scale.data() + static_cast<size_t>(pos_start),
            n_tok,
            static_cast<int32_t>(R));
    n_tokens = std::max(n_tokens, static_cast<uint32_t>(pos_start + n_tok));
    encode_calls++;
    return true;
}

bool llama_kvbits_runtime::encode_centered_kv(
        int32_t       pos_start,
        int32_t       n_tok,
        const float * kv_layers_f32,
        std::string * err_out) {
    if (n_tok == 0) {
        return true;
    }
    if (!kv_layers_f32 || pos_start < 0 || n_tok < 0 ||
        static_cast<uint64_t>(pos_start) + static_cast<uint64_t>(n_tok) > capacity_tokens) {
        set_err(err_out, "KVBits encode_centered_kv invalid range or null input");
        return false;
    }

    const uint32_t L        = codec.header.n_layer;
    const uint32_t kv_dim   = codec.kv_dim_per_layer();
    const uint32_t R        = codec.header.R;
    const uint32_t G_slice  = codec.header.G_slice;
    const uint32_t B_slice  = codec.header.B_slice;
    const uint32_t S_slice  = codec.header.S_slice;
    const uint32_t ring_len = codec.ring_len();

    std::vector<float> z_fp32(static_cast<size_t>(n_tok) * R, 0.0f);
    std::vector<float> proj_l(static_cast<size_t>(S_slice));

    for (int32_t t = 0; t < n_tok; ++t) {
        float * z_row = z_fp32.data() + static_cast<size_t>(t) * R;
        for (uint32_t l = 0; l < L; ++l) {
            const float * y_l = kv_layers_f32 + ((static_cast<size_t>(t) * L + l) * kv_dim);
            const float * w_l = codec.w_enc.data() + (static_cast<size_t>(l) * kv_dim * S_slice);
            std::fill(proj_l.begin(), proj_l.end(), 0.0f);
            for (uint32_t i = 0; i < kv_dim; ++i) {
                const float yi = y_l[i];
                if (yi == 0.0f) continue;
                const float * w_row = w_l + static_cast<size_t>(i) * S_slice;
                for (uint32_t s = 0; s < S_slice; ++s) {
                    proj_l[s] += yi * w_row[s];
                }
            }
            for (uint32_t g = 0; g < G_slice; ++g) {
                z_row[g] += proj_l[g];
            }
            if (ring_len > 0u) {
                const int32_t raw_off = codec.layer_offset[l];
                const uint32_t norm_off = static_cast<uint32_t>(
                        ((raw_off % static_cast<int32_t>(ring_len)) + static_cast<int32_t>(ring_len)) %
                        static_cast<int32_t>(ring_len));
                for (uint32_t k = 0; k < B_slice; ++k) {
                    const uint32_t coord = G_slice + ((norm_off + k) % ring_len);
                    z_row[coord] += proj_l[G_slice + k];
                }
            }
        }
    }

    return encode_codes_fp32(pos_start, n_tok, z_fp32.data(), err_out);
}

bool llama_kvbits_runtime::encode_raw_kv(
        int32_t       pos_start,
        int32_t       n_tok,
        const float * k_rope_layers_f32,
        const float * v_layers_f32,
        std::string * err_out) {
    if (n_tok == 0) {
        return true;
    }
    if (!k_rope_layers_f32 || !v_layers_f32 || pos_start < 0 || n_tok < 0 ||
        static_cast<uint64_t>(pos_start) + static_cast<uint64_t>(n_tok) > capacity_tokens) {
        set_err(err_out, "KVBits encode_raw_kv invalid range or null input");
        return false;
    }

    const uint32_t L      = codec.header.n_layer;
    const uint32_t Hkv    = codec.header.n_head_kv;
    const uint32_t D      = codec.header.head_dim;
    const uint32_t d_half = D >> 1;
    const uint32_t half   = Hkv * D;
    const uint32_t kv_dim = 2u * half;

    std::vector<float> centered(static_cast<size_t>(n_tok) * L * kv_dim);
    std::vector<float> sin_pos(d_half);
    std::vector<float> cos_pos(d_half);

    for (int32_t t = 0; t < n_tok; ++t) {
        const double pos = static_cast<double>(pos_start + t);
        for (uint32_t p = 0; p < d_half; ++p) {
            const double ang = pos * static_cast<double>(codec.inv_freq[p]);
            sin_pos[p] = static_cast<float>(std::sin(ang));
            cos_pos[p] = static_cast<float>(std::cos(ang));
        }
        for (uint32_t l = 0; l < L; ++l) {
            const float * kr = k_rope_layers_f32 + ((static_cast<size_t>(t) * L + l) * half);
            const float * vv = v_layers_f32 + ((static_cast<size_t>(t) * L + l) * half);
            float * dst_dk   = centered.data() + ((static_cast<size_t>(t) * L + l) * kv_dim);
            float * dst_v    = dst_dk + half;
            for (uint32_t g = 0; g < Hkv; ++g) {
                const float * mu_lg = codec.mu.data() + ((static_cast<size_t>(l) * Hkv + g) * D);
                const float * kr_g  = kr + static_cast<size_t>(g) * D;
                float * dk_g        = dst_dk + static_cast<size_t>(g) * D;
                for (uint32_t p = 0; p < d_half; ++p) {
                    const float mu0 = mu_lg[2 * p];
                    const float mu1 = mu_lg[2 * p + 1];
                    const float rmu0 = mu0 * cos_pos[p] - mu1 * sin_pos[p];
                    const float rmu1 = mu0 * sin_pos[p] + mu1 * cos_pos[p];
                    dk_g[2 * p]     = kr_g[2 * p]     - rmu0;
                    dk_g[2 * p + 1] = kr_g[2 * p + 1] - rmu1;
                }
            }
            std::memcpy(dst_v, vv, static_cast<size_t>(half) * sizeof(float));
        }
    }

    return encode_centered_kv(pos_start, n_tok, centered.data(), err_out);
}

bool llama_kvbits_runtime::decode_layer_attn(
        int32_t       layer_idx,
        const float * q_rope,
        int32_t       B,
        int32_t       Hq,
        float         attn_scale,
        float       * out,
        std::string * err_out) {
    if (!q_rope || !out || B <= 0 || Hq <= 0 ||
        layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= codec.header.n_layer) {
        set_err(err_out, "KVBits decode_layer_attn invalid arguments");
        return false;
    }
    const uint32_t Hkv = codec.header.n_head_kv;
    const uint32_t D   = codec.header.head_dim;
    const uint32_t S   = codec.header.S_slice;
    const uint32_t R   = codec.header.R;
    const uint32_t G_s = codec.header.G_slice;

    if (static_cast<uint32_t>(Hq) % Hkv != 0u) {
        set_err(err_out, "KVBits decode_layer_attn Hq must be a multiple of codec n_head_kv");
        return false;
    }
    if (n_tokens == 0u) {
        std::memset(out, 0, static_cast<size_t>(B) * Hq * D * sizeof(float));
        return true;
    }

    const uint32_t G_gqa = static_cast<uint32_t>(Hq) / Hkv;
    const int32_t  off_l = codec.layer_offset[static_cast<size_t>(layer_idx)];
    const uint32_t Hcb   = codec.c_bias_heads();

    std::vector<float> q_raw_g(static_cast<size_t>(B) * G_gqa * D);
    std::vector<float> q_tilde_g(static_cast<size_t>(B) * G_gqa * S);
    std::vector<float> out_g(static_cast<size_t>(B) * G_gqa * D);

#ifdef GGML_USE_CUDA
    const bool can_use_preloaded_gqa = cuda_active && (G_gqa == gpu_gqa_group) && (static_cast<uint32_t>(Hq) == gpu_hq_eff);
    if (cuda_active) {
        if (ggml_cuda_kvbits_set_device(cuda_device) != 0) {
            set_err(err_out, "KVBits failed to set CUDA device for cyclic_attn");
            return false;
        }
        if (!ensure_device_scratch(std::max<uint32_t>(1u, scratch_enc_tokens), static_cast<uint32_t>(B) * G_gqa, err_out)) {
            return false;
        }
    }
#endif

    // Optional per-call device buffer only when runtime Hq differs from codec's pre-expanded GQA group
    for (uint32_t g = 0; g < Hkv; ++g) {
        const float * wk_lg = w_dec_k_by_head.data() +
            ((static_cast<size_t>(layer_idx) * Hkv + g) * S * D);

        // Gather q_raw_g [B, G_gqa, D] and fold q_tilde_g = q_raw_g @ W_dec_k[l, g]^T [B, G_gqa, S]
        for (int32_t b = 0; b < B; ++b) {
            for (uint32_t qh = 0; qh < G_gqa; ++qh) {
                const uint32_t h_full = g * G_gqa + qh;
                const float * q_src = q_rope + ((static_cast<size_t>(b) * Hq + h_full) * D);
                float * qr_dst      = q_raw_g.data() + ((static_cast<size_t>(b) * G_gqa + qh) * D);
                float * qt_dst      = q_tilde_g.data() + ((static_cast<size_t>(b) * G_gqa + qh) * S);
                std::memcpy(qr_dst, q_src, static_cast<size_t>(D) * sizeof(float));

                for (uint32_t s = 0; s < S; ++s) {
                    const float * wk_row = wk_lg + static_cast<size_t>(s) * D;
                    double acc = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        acc += static_cast<double>(q_src[d]) * static_cast<double>(wk_row[d]);
                    }
                    qt_dst[s] = static_cast<float>(acc);
                }
            }
        }

#ifdef GGML_USE_CUDA
        if (can_use_preloaded_gqa) {
            ggml_backend_tensor_set(t_scratch_q_tilde, q_tilde_g.data(), 0, q_tilde_g.size() * sizeof(float));
            ggml_backend_tensor_set(t_scratch_q_raw,   q_raw_g.data(),   0, q_raw_g.size() * sizeof(float));

            const float * d_wv_lg = static_cast<const float *>(t_w_v->data) +
                ((static_cast<size_t>(layer_idx) * Hkv + g) * S * D);
            const float * d_mu_lg = static_cast<const float *>(t_mu_gqa->data) +
                ((static_cast<size_t>(layer_idx) * Hkv + g) * G_gqa * D);
            const float * d_cb_lg = static_cast<const float *>(t_c_bias->data) +
                (static_cast<size_t>(layer_idx) * gpu_hq_eff + g * G_gqa);

            const int rc = ggml_cuda_kvbits_cyclic_attn(
                    static_cast<const float *>(t_scratch_q_tilde->data),
                    static_cast<const float *>(t_scratch_q_raw->data),
                    d_mu_lg,
                    d_cb_lg,
                    static_cast<const uint8_t *>(t_z_packed->data),
                    static_cast<const float *>(t_z_scale->data),
                    d_wv_lg,
                    static_cast<const float *>(t_inv_freq->data),
                    static_cast<float *>(t_scratch_out->data),
                    B,
                    static_cast<int32_t>(G_gqa),
                    static_cast<int32_t>(n_tokens),
                    static_cast<int32_t>(R),
                    static_cast<int32_t>(G_s),
                    static_cast<int32_t>(S),
                    static_cast<int32_t>(D),
                    static_cast<int32_t>(D),
                    off_l,
                    attn_scale,
                    nullptr);
            if (rc != 0) {
                set_err(err_out, "ggml_cuda_kvbits_cyclic_attn failed with rc=" + std::to_string(rc));
                return false;
            }
            if (ggml_cuda_kvbits_device_sync(cuda_device) != 0) {
                set_err(err_out, "KVBits CUDA sync failed after cyclic_attn");
                return false;
            }
            ggml_backend_tensor_get(t_scratch_out, out_g.data(), 0, out_g.size() * sizeof(float));
        } else
#endif
        {
            // CPU fallback (or mismatched runtime GQA multiplicity vs pre-expanded CUDA table)
            std::vector<uint8_t> zp_host;
            std::vector<float>   zs_host;
            const uint8_t * zp_ptr = h_z_packed.data();
            const float   * zs_ptr = h_z_scale.data();
            if (cuda_active) {
                if (!readback_ring(zp_host, zs_host)) {
                    set_err(err_out, "KVBits failed to read back GPU ring for fallback decode");
                    return false;
                }
                zp_ptr = zp_host.data();
                zs_ptr = zs_host.data();
            }

            std::vector<float> wv_lg(static_cast<size_t>(S) * D);
            for (uint32_t s = 0; s < S; ++s) {
                const float * src = codec.w_dec_v.data() +
                    (((static_cast<size_t>(layer_idx) * S + s) * Hkv + g) * D);
                std::memcpy(wv_lg.data() + static_cast<size_t>(s) * D, src, static_cast<size_t>(D) * sizeof(float));
            }
            std::vector<float> cb_lg(G_gqa);
            for (uint32_t qh = 0; qh < G_gqa; ++qh) {
                const uint32_t cb_idx = (Hcb == static_cast<uint32_t>(Hq)) ? (g * G_gqa + qh) : (g % Hcb);
                cb_lg[qh] = codec.c_bias[static_cast<size_t>(layer_idx) * Hcb + cb_idx];
            }
            const float * mu_lg = codec.mu.data() + ((static_cast<size_t>(layer_idx) * Hkv + g) * D);

            cyclic_attn_cpu(
                    q_tilde_g.data(), q_raw_g.data(), mu_lg, cb_lg.data(),
                    zp_ptr, zs_ptr, wv_lg.data(), codec.inv_freq.data(), out_g.data(),
                    B, static_cast<int32_t>(G_gqa), static_cast<int32_t>(n_tokens),
                    static_cast<int32_t>(R), static_cast<int32_t>(G_s), static_cast<int32_t>(S),
                    static_cast<int32_t>(D), off_l, attn_scale);
        }

        // Scatter out_g [B, G_gqa, D] -> out [B, Hq, D]
        for (int32_t b = 0; b < B; ++b) {
            for (uint32_t qh = 0; qh < G_gqa; ++qh) {
                const uint32_t h_full = g * G_gqa + qh;
                const float * src = out_g.data() + ((static_cast<size_t>(b) * G_gqa + qh) * D);
                float * dst       = out + ((static_cast<size_t>(b) * Hq + h_full) * D);
                std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
            }
        }
    }

    attn_calls++;
    return true;
}

bool llama_kvbits_runtime::readback_ring(
        std::vector<uint8_t> & z_packed_out,
        std::vector<float>   & z_scale_out) const {
    const size_t r_bytes = static_cast<size_t>(codec.header.R >> 1);
    const size_t zp_bytes = static_cast<size_t>(n_tokens) * r_bytes;
    const size_t zs_bytes = static_cast<size_t>(n_tokens) * sizeof(float);
    z_packed_out.resize(zp_bytes);
    z_scale_out.resize(static_cast<size_t>(n_tokens));
    if (n_tokens == 0u) {
        return true;
    }
#ifdef GGML_USE_CUDA
    if (cuda_active) {
        if (!t_z_packed || !t_z_scale) {
            return false;
        }
        ggml_backend_tensor_get(t_z_packed, z_packed_out.data(), 0, zp_bytes);
        ggml_backend_tensor_get(t_z_scale,  z_scale_out.data(),  0, zs_bytes);
        return true;
    }
#endif
    std::memcpy(z_packed_out.data(), h_z_packed.data(), zp_bytes);
    std::memcpy(z_scale_out.data(),  h_z_scale.data(),  zs_bytes);
    return true;
}

uint64_t llama_kvbits_runtime::codec_bytes() const noexcept {
    return static_cast<uint64_t>(codec.layer_offset.size() * sizeof(int32_t)) +
           static_cast<uint64_t>(codec.mu.size() * sizeof(float)) +
           static_cast<uint64_t>(codec.c_bias.size() * sizeof(float)) +
           static_cast<uint64_t>(codec.w_enc.size() * sizeof(float)) +
           static_cast<uint64_t>(codec.w_dec_k.size() * sizeof(float)) +
           static_cast<uint64_t>(codec.w_dec_v.size() * sizeof(float));
}
