// Copyright 2026 Expert Streaming Engine (ESE) Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Numerical parity & throughput verification for clean-room Apache-2.0 KVBits
// Direct Code-Space Attention (arXiv:2612.40502, 2 KB/token shared INT4 KV).

#include "ggml-kvbits.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static inline int32_t unpack_s4_ref(uint8_t packed, int32_t is_hi) {
    int32_t n = static_cast<int32_t>((packed >> (is_hi ? 4 : 0)) & 0xFu);
    return (n >= 8) ? (n - 16) : n;
}

static void kvbits_cyclic_attn_cpu_fp64(
        const float   * q_tilde,
        const float   * q_raw,
        const float   * mu,
        const float   * c_bias,
        const uint8_t * z_packed,
        const float   * z_scale,
        const float   * w_v,
        const float   * inv_freq,
        double        * out,
        int32_t B, int32_t Hq, int32_t T,
        int32_t R, int32_t G_slice, int32_t S_slice,
        int32_t D_head, int32_t D_val, int32_t layer_offset,
        double attn_scale) {
    const int32_t r_bytes  = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t norm_off = (ring_len > 0) ? ((layer_offset % ring_len + ring_len) % ring_len) : 0;
    const int32_t d_half   = D_head >> 1;

    std::vector<double> scores(T);
    std::vector<double> z_bar(S_slice);

    for (int32_t bh = 0; bh < B * Hq; ++bh) {
        const int32_t h = bh % Hq;
        double m_max = -1e300;
        for (int32_t t = 0; t < T; ++t) {
            const uint8_t * z_row = z_packed + static_cast<size_t>(t) * r_bytes;
            const double sc_t = static_cast<double>(z_scale[t]);
            double dot = 0.0;
            for (int32_t j = 0; j < S_slice; ++j) {
                const int32_t coord = (j < G_slice)
                    ? j
                    : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                const int32_t qv = unpack_s4_ref(z_row[coord >> 1], coord & 1);
                dot += (static_cast<double>(qv) * sc_t) * static_cast<double>(q_tilde[static_cast<size_t>(bh) * S_slice + j]);
            }
            for (int32_t p = 0; p < d_half; ++p) {
                const double ang  = static_cast<double>(t) * static_cast<double>(inv_freq[p]);
                const double s    = std::sin(ang);
                const double c    = std::cos(ang);
                const double mu0  = static_cast<double>(mu[static_cast<size_t>(h) * D_head + 2 * p]);
                const double mu1  = static_cast<double>(mu[static_cast<size_t>(h) * D_head + 2 * p + 1]);
                const double rmu0 = mu0 * c - mu1 * s;
                const double rmu1 = mu0 * s + mu1 * c;
                dot += static_cast<double>(q_raw[static_cast<size_t>(bh) * D_head + 2 * p]) * rmu0;
                dot += static_cast<double>(q_raw[static_cast<size_t>(bh) * D_head + 2 * p + 1]) * rmu1;
            }
            const double score = attn_scale * (dot + static_cast<double>(c_bias[h]));
            scores[t] = score;
            if (score > m_max) m_max = score;
        }

        double l_sum = 0.0;
        for (int32_t t = 0; t < T; ++t) {
            scores[t] = std::exp(scores[t] - m_max);
            l_sum += scores[t];
        }
        std::fill(z_bar.begin(), z_bar.end(), 0.0);
        for (int32_t t = 0; t < T; ++t) {
            const double p_w = scores[t] / l_sum;
            const uint8_t * z_row = z_packed + static_cast<size_t>(t) * r_bytes;
            const double sc_t = static_cast<double>(z_scale[t]);
            for (int32_t j = 0; j < S_slice; ++j) {
                const int32_t coord = (j < G_slice)
                    ? j
                    : (G_slice + ((norm_off + (j - G_slice)) % ring_len));
                const int32_t qv = unpack_s4_ref(z_row[coord >> 1], coord & 1);
                z_bar[j] += p_w * (static_cast<double>(qv) * sc_t);
            }
        }
        for (int32_t dv = 0; dv < D_val; ++dv) {
            double acc = 0.0;
            for (int32_t j = 0; j < S_slice; ++j) {
                acc += z_bar[j] * static_cast<double>(w_v[static_cast<size_t>(j) * D_val + dv]);
            }
            out[static_cast<size_t>(bh) * D_val + dv] = acc;
        }
    }
}

struct kvbits_case {
    const char * name;
    int32_t B, Hq, T, R, G_slice, S_slice, D_head, D_val, layer_offset;
    int bench_iters;
};

static bool run_case(const kvbits_case & tc) {
    std::mt19937 rng(42 + tc.layer_offset + tc.T);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> q_tilde(static_cast<size_t>(tc.B) * tc.Hq * tc.S_slice);
    std::vector<float> q_raw  (static_cast<size_t>(tc.B) * tc.Hq * tc.D_head);
    std::vector<float> mu     (static_cast<size_t>(tc.Hq) * tc.D_head);
    std::vector<float> c_bias (static_cast<size_t>(tc.Hq));
    std::vector<float> z_fp32 (static_cast<size_t>(tc.T) * tc.R);
    std::vector<float> w_v    (static_cast<size_t>(tc.S_slice) * tc.D_val);
    std::vector<float> inv_freq(static_cast<size_t>(tc.D_head >> 1));

    for (float & v : q_tilde) v = dist(rng) * 0.2f;
    for (float & v : q_raw)   v = dist(rng);
    for (float & v : mu)      v = dist(rng);
    for (float & v : c_bias)  v = dist(rng);
    for (float & v : z_fp32)  v = dist(rng);
    for (float & v : w_v)     v = dist(rng) * 0.1f;
    for (int32_t p = 0; p < (tc.D_head >> 1); ++p) {
        inv_freq[p] = std::pow(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(tc.D_head));
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(tc.D_head));
    std::vector<uint8_t> z_packed(static_cast<size_t>(tc.T) * (tc.R >> 1));
    std::vector<float>   z_scale (static_cast<size_t>(tc.T));
    std::vector<float>   out_gpu (static_cast<size_t>(tc.B) * tc.Hq * tc.D_val);
    double kernel_us = 0.0;

    const int rc = ggml_cuda_kvbits_run_device_test(
            0, tc.B, tc.Hq, tc.T, tc.R, tc.G_slice, tc.S_slice, tc.D_head, tc.D_val, tc.layer_offset, attn_scale,
            q_tilde.data(), q_raw.data(), mu.data(), c_bias.data(), z_fp32.data(), w_v.data(), inv_freq.data(),
            z_packed.data(), z_scale.data(), out_gpu.data(),
            tc.bench_iters > 0 ? &kernel_us : nullptr, tc.bench_iters);

    if (rc == 1) {
        std::printf("SKIP %s: no CUDA device visible\n", tc.name);
        return false;
    }
    CHECK(rc == 0);

    // 1. Verify symmetric INT4 pack bound: |dequant(pack(z)) - z| <= 0.5001 * scale
    double max_q_ratio = 0.0;
    for (int32_t t = 0; t < tc.T; ++t) {
        const float sc = z_scale[t];
        CHECK(sc > 0.0f && std::isfinite(sc));
        for (int32_t j = 0; j < tc.R; ++j) {
            const int32_t qv = unpack_s4_ref(z_packed[static_cast<size_t>(t) * (tc.R >> 1) + (j >> 1)], j & 1);
            CHECK(qv >= -7 && qv <= 7);
            const double err = std::fabs(static_cast<double>(qv) * sc - static_cast<double>(z_fp32[static_cast<size_t>(t) * tc.R + j]));
            max_q_ratio = std::max(max_q_ratio, err / sc);
        }
    }
    CHECK(max_q_ratio <= 0.501);

    // 2. Verify direct code-space attention parity vs FP64 CPU reference (on T <= 2048 so CPU ref stays instant)
    double max_abs_err = 0.0;
    if (tc.T <= 2048) {
        std::vector<double> out_ref(out_gpu.size(), 0.0);
        kvbits_cyclic_attn_cpu_fp64(
                q_tilde.data(), q_raw.data(), mu.data(), c_bias.data(),
                z_packed.data(), z_scale.data(), w_v.data(), inv_freq.data(),
                out_ref.data(),
                tc.B, tc.Hq, tc.T, tc.R, tc.G_slice, tc.S_slice, tc.D_head, tc.D_val, tc.layer_offset, attn_scale);
        for (size_t i = 0; i < out_gpu.size(); ++i) {
            CHECK(std::isfinite(out_gpu[i]));
            max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(out_gpu[i]) - out_ref[i]));
        }
        CHECK(max_abs_err <= 1e-4);
    } else {
        for (float v : out_gpu) CHECK(std::isfinite(v));
    }

    const double kv_bytes_per_tok = static_cast<double>(tc.R >> 1) + sizeof(float);
    const double total_kv_mib = (kv_bytes_per_tok * tc.T) / (1024.0 * 1024.0);
    if (tc.bench_iters > 0 && kernel_us > 0.0) {
        // Effective slice traffic per head: S_slice/2 packed bytes * T tokens * Hq heads (approx; L2 shares across heads)
        const double slice_mb = (static_cast<double>(tc.T) * (tc.S_slice >> 1)) / 1e6;
        std::printf("PASS %-24s | T=%5d R=%4d S=%4d off=%4d | pack_ratio=%.3f | fp64_max_err=%.2e | kv=%.2f MiB (%.0f B/tok) | gpu=%.1f us (%.1f GB/s unique)\n",
                tc.name, tc.T, tc.R, tc.S_slice, tc.layer_offset, max_q_ratio, max_abs_err,
                total_kv_mib, kv_bytes_per_tok, kernel_us, (slice_mb / (kernel_us * 1e-6)) / 1000.0);
    } else {
        std::printf("PASS %-24s | T=%5d R=%4d S=%4d off=%4d | pack_ratio=%.3f | fp64_max_err=%.2e | kv=%.2f MiB (%.0f B/tok)\n",
                tc.name, tc.T, tc.R, tc.S_slice, tc.layer_offset, max_q_ratio, max_abs_err,
                total_kv_mib, kv_bytes_per_tok);
    }
    return true;
}

} // namespace

int main() {
#ifndef GGML_USE_CUDA
    std::printf("SKIP test-kvbits-attn: built without CUDA\n");
    return 0;
#else
    const kvbits_case cases[] = {
        { "parity_small_l0",      1,  8,   128, 4096, 256, 1536, 64, 64,    0,  0 },
        { "parity_wrap_cyclic",   2, 16,   256, 4096, 256, 1536, 64, 64, 3200,  0 },
        { "parity_2k_paper_dims", 1, 32,  2048, 4096, 256, 1536, 64, 64, 1536, 20 },
        { "bench_8k_2kb_tok",     1, 32,  8192, 4096, 256, 1536, 64, 64, 2560, 15 },
        { "bench_16k_2kb_tok",    1, 32, 16384, 4096, 256, 1536, 64, 64, 3072, 10 },
    };

    bool any_ran = false;
    for (const auto & tc : cases) {
        any_ran |= run_case(tc);
    }

    // P3 #10: Verify S_slice == 0 (and invalid slice bounds) are strictly rejected before kernel launch.
    {
        float dummy_f = 0.0f;
        uint8_t dummy_u8 = 0u;
        const int rc_zero_s = ggml_cuda_kvbits_cyclic_attn(
                &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_u8, &dummy_f, &dummy_f, &dummy_f, &dummy_f,
                1, 1, 16, 4096, 0, 0, 64, 64, 0, 0.125f, nullptr);
        CHECK(rc_zero_s == -1);
        const int rc_neg_s = ggml_cuda_kvbits_cyclic_attn(
                &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_u8, &dummy_f, &dummy_f, &dummy_f, &dummy_f,
                1, 1, 16, 4096, 0, -4, 64, 64, 0, 0.125f, nullptr);
        CHECK(rc_neg_s == -1);
        const int rc_gt_s = ggml_cuda_kvbits_cyclic_attn(
                &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_u8, &dummy_f, &dummy_f, &dummy_f, &dummy_f,
                1, 1, 16, 4096, 256, 128, 64, 64, 0, 0.125f, nullptr);
        CHECK(rc_gt_s == -1);
        std::printf("PASS %-24s | S_slice==0 -> %d, S_slice<0 -> %d, G_slice>S_slice -> %d\n",
                "arg_validation_s_slice", rc_zero_s, rc_neg_s, rc_gt_s);
    }

    // P1 #3: Verify concurrent multi-stream Split-K (T=1024 <-> 2048 <-> 4096 on 4 concurrent streams)
    // has ZERO data race, ZERO resize UAF, and matches isolated single-stream references.
    if (any_ran) {
        double stress_max_err = 0.0;
        const int rc_stress = ggml_cuda_kvbits_run_multistream_stress_test(
                0, /*n_streams=*/4, /*iters_per_stream=*/12,
                /*B=*/1, /*Hq=*/8, /*R=*/4096, /*G_slice=*/256, /*S_slice=*/1536,
                /*D_head=*/64, /*D_val=*/64, &stress_max_err);
        CHECK(rc_stress == 0);
        CHECK(stress_max_err <= 1e-5);
        std::printf("PASS %-24s | 4 concurrent streams x 12 iters (T=1024/2048/4096) | max_err=%.2e\n",
                "multistream_splitk_race", stress_max_err);
        std::printf("ALL test-kvbits-attn CUDA checks PASSED!\n");
    }
    return 0;
#endif
}
