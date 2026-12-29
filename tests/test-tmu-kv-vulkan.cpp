// SPDX-License-Identifier: MIT
/*
 * Unit & parity verification for ESE Vulkan custom laptop matvec kernels and
 * hardware TMU block-compressed KV cache (GGML_TYPE_BC5_TMU):
 *   - Custom coalesced uvec4 no-DP4A laptop matvec (Q4_0, Q4_K, IQ4_XS; MUL_MAT & MUL_MAT_ID)
 *   - GGML_TYPE_BC5_TMU (FWHT-128 + FP16 scale + 4x BC5_SNORM, 4.125 b/e):
 *       * set_tensor / get_tensor byte-exact roundtrip
 *       * GPU GET_ROWS & CPY (BC5->F32) hardware TMU texelFetch vs CPU exact parity
 *       * GPU CPY (F32->BC5) & SET_ROWS (I32/I64) -> immediate TMU read + overwrite coherency
 *       * Fused Hardware-TMU FlashAttention (Decode, Split-K, Prefill, Mixed K/V, Softcap)
 */

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-tmu-kv.h"
#include "../src/llama-kv-padding.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static_assert(GGML_TYPE_BC5_TMU == 53, "GGML_TYPE_BC5_TMU ID changed");

std::vector<float> make_outlier_kv(int64_t rows, int64_t dim, uint64_t seed) {
    std::vector<float> out(static_cast<size_t>(rows * dim));
    uint64_t st = seed;
    auto next_u = [&]() -> float {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        const uint64_t m = st * UINT64_C(2685821657736338717);
        return static_cast<float>((m >> 40) / double(UINT64_C(1) << 24) * 2.0 - 1.0);
    };
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t d = 0; d < dim; ++d) {
            const float cs = (d % 19 == 0) ? 14.0f : ((d % 7 == 0) ? 3.5f : 1.0f);
            out[static_cast<size_t>(r * dim + d)] =
                (next_u() + 0.4f * std::sin(float(r * 13 + d) * 0.057f)) * cs;
        }
    }
    return out;
}

std::vector<float> make_uniform_data(int64_t n, uint64_t seed, float amp = 1.0f) {
    std::vector<float> out(static_cast<size_t>(n));
    uint64_t st = seed;
    for (int64_t i = 0; i < n; ++i) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        const uint64_t m = st * UINT64_C(2685821657736338717);
        out[static_cast<size_t>(i)] = static_cast<float>(((m >> 40) / double(UINT64_C(1) << 24) * 2.0 - 1.0) * amp);
    }
    return out;
}

double compute_snr_db(const std::vector<float> & ref, const std::vector<float> & dec, double * out_cos = nullptr) {
    double dot = 0, nr = 0, nd = 0, mse = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], d = dec[i];
        dot += r * d; nr += r * r; nd += d * d;
        const double e = r - d;
        mse += e * e;
    }
    if (out_cos) *out_cos = dot / (std::sqrt(nr * nd) + 1e-12);
    return 10.0 * std::log10((nr + 1e-12) / (mse + 1e-12));
}

void decode_any_cpu(ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_BC5_TMU) {
        ggml_bc5_tmu_to_float(src, dst, n);
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(src), dst, n);
    } else {
        ggml_internal_get_type_traits(type).to_float(src, dst, n);
    }
}

void encode_any_cpu(ggml_type type, const float * src, void * dst, int64_t n) {
    if (type == GGML_TYPE_BC5_TMU) {
        ggml_bc5_tmu_from_float(src, dst, n);
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, static_cast<ggml_fp16_t *>(dst), n);
    } else if (type == GGML_TYPE_IQ4_XS) {
        ggml_quantize_chunk(type, src, dst, 0, 1, n, nullptr, nullptr);
    } else {
        ggml_internal_get_type_traits(type).from_float(src, dst, n);
    }
}

// 1. Custom Laptop Matvec parity (Q4_0, Q4_K, IQ4_XS): MUL_MAT (m=1,2,4) & MUL_MAT_ID
void check_laptop_matvec_parity(size_t device, ggml_type qtype, int64_t k, int64_t n, int64_t m) {
    const char * tname = ggml_type_name(qtype);
    const std::vector<float> w_f32 = make_uniform_data(n * k, 0xA100ULL + uint64_t(qtype) * 31 + uint64_t(m), 0.75f);
    const std::vector<float> x_f32 = make_uniform_data(m * k, 0xB200ULL + uint64_t(qtype) * 17 + uint64_t(m), 1.25f);

    const size_t w_bytes = ggml_row_size(qtype, k) * static_cast<size_t>(n);
    std::vector<uint8_t> w_q(w_bytes);
    for (int64_t row = 0; row < n; ++row) {
        encode_any_cpu(qtype, w_f32.data() + row * k, w_q.data() + row * ggml_row_size(qtype, k), k);
    }
    std::vector<float> w_deq(static_cast<size_t>(n * k));
    for (int64_t row = 0; row < n; ++row) {
        decode_any_cpu(qtype, w_q.data() + row * ggml_row_size(qtype, k), w_deq.data() + row * k, k);
    }

    // Exact CPU F32 reference: out[col * n + row] = dot(w_deq[row], x[col])
    std::vector<float> ref(static_cast<size_t>(m * n), 0.0f);
    for (int64_t col = 0; col < m; ++col) {
        for (int64_t row = 0; row < n; ++row) {
            double acc = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                acc += double(w_deq[static_cast<size_t>(row * k + i)]) * double(x_f32[static_cast<size_t>(col * k + i)]);
            }
            ref[static_cast<size_t>(col * n + row)] = static_cast<float>(acc);
        }
    }

    ggml_backend_t backend = ggml_backend_vk_init(device);
    require(backend != nullptr, "Vulkan backend init");

    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_tensor * w_t = ggml_new_tensor_2d(ctx, qtype, k, n);
    ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * out = ggml_mul_mat(ctx, w_t, x_t);
    require(ggml_backend_supports_op(backend, out), std::string(tname) + ": Vulkan MUL_MAT support");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, std::string(tname) + ": MUL_MAT alloc");
    ggml_backend_tensor_set(w_t, w_q.data(), 0, w_q.size());
    ggml_backend_tensor_set(x_t, x_f32.data(), 0, x_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(tname) + ": MUL_MAT compute");

    std::vector<float> actual(ref.size());
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));

    double dot = 0, nr = 0, nd = 0;
    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(std::isfinite(actual[i]), std::string(tname) + ": MUL_MAT non-finite");
        max_err = std::max(max_err, std::fabs(actual[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        dot += double(actual[i]) * double(ref[i]);
        nr  += double(ref[i]) * double(ref[i]);
        nd  += double(actual[i]) * double(actual[i]);
    }
    const double cos_sim = dot / (std::sqrt(nr * nd) + 1e-12);
    const float rel_err = max_err / std::max(max_ref, 1e-6f);
    require(cos_sim > 0.99995 && rel_err < 2.0e-3f,
            std::string(tname) + " MUL_MAT m=" + std::to_string(m) + " parity failed: max_err=" +
            std::to_string(max_err) + " rel_err=" + std::to_string(rel_err) + " cos=" + std::to_string(cos_sim));

    std::printf("  PASS MUL_MAT    %-7s K=%4lld N=%3lld M=%lld | max_err=%.4e (rel=%.3e) | cos=%.7f\n",
                tname, (long long)k, (long long)n, (long long)m, max_err, rel_err, cos_sim);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

void check_laptop_matvec_id_parity(size_t device, ggml_type qtype, int64_t k, int64_t n, int64_t n_exp, int64_t n_used) {
    const char * tname = ggml_type_name(qtype);
    const std::vector<float> w_f32 = make_uniform_data(n_exp * n * k, 0xC300ULL + uint64_t(qtype) * 19, 0.7f);
    const std::vector<float> x_f32 = make_uniform_data(n_used * k, 0xD400ULL + uint64_t(qtype) * 23, 1.1f);
    std::vector<int32_t> ids(static_cast<size_t>(n_used));
    for (int64_t u = 0; u < n_used; ++u) ids[static_cast<size_t>(u)] = static_cast<int32_t>((u * 2 + 1) % n_exp);

    const size_t row_bytes = ggml_row_size(qtype, k);
    std::vector<uint8_t> w_q(row_bytes * static_cast<size_t>(n_exp * n));
    std::vector<float> w_deq(static_cast<size_t>(n_exp * n * k));
    for (int64_t r = 0; r < n_exp * n; ++r) {
        encode_any_cpu(qtype, w_f32.data() + r * k, w_q.data() + r * row_bytes, k);
        decode_any_cpu(qtype, w_q.data() + r * row_bytes, w_deq.data() + r * k, k);
    }

    std::vector<float> ref(static_cast<size_t>(n_used * n), 0.0f);
    for (int64_t u = 0; u < n_used; ++u) {
        const int64_t e = ids[static_cast<size_t>(u)];
        for (int64_t row = 0; row < n; ++row) {
            double acc = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                acc += double(w_deq[static_cast<size_t>((e * n + row) * k + i)]) *
                       double(x_f32[static_cast<size_t>(u * k + i)]);
            }
            ref[static_cast<size_t>(u * n + row)] = static_cast<float>(acc);
        }
    }

    ggml_backend_t backend = ggml_backend_vk_init(device);
    require(backend != nullptr, "Vulkan backend init");

    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_tensor * w_t = ggml_new_tensor_3d(ctx, qtype, k, n, n_exp);
    ggml_tensor * x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, 1);
    ggml_tensor * i_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
    ggml_tensor * out = ggml_mul_mat_id(ctx, w_t, x_t, i_t);
    require(ggml_backend_supports_op(backend, out), std::string(tname) + ": Vulkan MUL_MAT_ID support");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, std::string(tname) + ": MUL_MAT_ID alloc");
    ggml_backend_tensor_set(w_t, w_q.data(), 0, w_q.size());
    ggml_backend_tensor_set(x_t, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(i_t, ids.data(), 0, ids.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(tname) + ": MUL_MAT_ID compute");

    std::vector<float> actual(ref.size());
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));

    double dot = 0, nr = 0, nd = 0;
    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(std::isfinite(actual[i]), std::string(tname) + ": MUL_MAT_ID non-finite");
        max_err = std::max(max_err, std::fabs(actual[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        dot += double(actual[i]) * double(ref[i]);
        nr  += double(ref[i]) * double(ref[i]);
        nd  += double(actual[i]) * double(actual[i]);
    }
    const double cos_sim = dot / (std::sqrt(nr * nd) + 1e-12);
    const float rel_err = max_err / std::max(max_ref, 1e-6f);
    require(cos_sim > 0.99995 && rel_err < 2.0e-3f,
            std::string(tname) + " MUL_MAT_ID parity failed: max_err=" + std::to_string(max_err));

    std::printf("  PASS MUL_MAT_ID %-7s K=%4lld N=%3lld E=%lld/%lld | max_err=%.4e (rel=%.3e) | cos=%.7f\n",
                tname, (long long)k, (long long)n, (long long)n_used, (long long)n_exp, max_err, rel_err, cos_sim);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// 2. Verify CPU <-> Vulkan Hardware TMU BC5_TMU exact parity, CPY, GET_ROWS, SET_ROWS, overwrite coherency
void check_bc5_tmu_codec_and_coherency(size_t device, int64_t dim) {
    const int64_t rows = 64;
    const int64_t storage_dim = llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, static_cast<uint32_t>(dim));
    const std::vector<float> src_logical = make_outlier_kv(rows, dim, 0x1111ULL + uint64_t(dim));
    std::vector<float> src(static_cast<size_t>(rows * storage_dim), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        std::copy_n(src_logical.data() + r * dim, dim, src.data() + r * storage_dim);
    }

    const size_t enc_bytes = ggml_row_size(GGML_TYPE_BC5_TMU, storage_dim) * static_cast<size_t>(rows);
    std::vector<uint8_t> cpu_enc(enc_bytes);
    encode_any_cpu(GGML_TYPE_BC5_TMU, src.data(), cpu_enc.data(), static_cast<int64_t>(src.size()));
    std::vector<float> cpu_dec(src.size());
    decode_any_cpu(GGML_TYPE_BC5_TMU, cpu_enc.data(), cpu_dec.data(), static_cast<int64_t>(src.size()));

    double cos_cpu = 0.0;
    const double snr_cpu = compute_snr_db(src, cpu_dec, &cos_cpu);

    ggml_backend_t backend = ggml_backend_vk_init(device);
    require(backend != nullptr, "Vulkan backend init");

    ggml_context * cache_ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * cache = ggml_new_tensor_2d(cache_ctx, GGML_TYPE_BC5_TMU, storage_dim, rows);
    ggml_backend_buffer_t cache_buf = ggml_backend_alloc_ctx_tensors(cache_ctx, backend);
    require(cache_buf != nullptr, "bc5_tmu Vulkan alloc");

    // (A) Host CPU encoded blocks -> GPU set_tensor -> GPU get_tensor byte-exact roundtrip
    ggml_backend_tensor_set(cache, cpu_enc.data(), 0, enc_bytes);
    std::vector<uint8_t> rt_enc(enc_bytes, 0);
    ggml_backend_tensor_get(cache, rt_enc.data(), 0, enc_bytes);
    require(std::memcmp(cpu_enc.data(), rt_enc.data(), enc_bytes) == 0,
            "bc5_tmu: set_tensor -> get_tensor byte-exact roundtrip");

    // (B) GPU GET_ROWS (hardware TMU texelFetch!) & CPY (BC5->F32) vs CPU decoder parity
    ggml_context * op_ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    ggml_tensor * row_ids = ggml_new_tensor_1d(op_ctx, GGML_TYPE_I32, rows);
    ggml_tensor * gathered = ggml_get_rows(op_ctx, cache, row_ids);
    ggml_tensor * cpy_dst = ggml_new_tensor_2d(op_ctx, GGML_TYPE_F32, storage_dim, rows);
    ggml_tensor * copied = ggml_cpy(op_ctx, cache, cpy_dst);
    ggml_cgraph * gf = ggml_new_graph(op_ctx);
    ggml_build_forward_expand(gf, gathered);
    ggml_build_forward_expand(gf, copied);
    require(ggml_backend_supports_op(backend, gathered), "bc5_tmu: Vulkan GET_ROWS support");
    require(ggml_backend_supports_op(backend, copied), "bc5_tmu: Vulkan CPY BC5->F32 support");
    ggml_backend_buffer_t op_buf = ggml_backend_alloc_ctx_tensors(op_ctx, backend);
    std::vector<int32_t> ids(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) ids[static_cast<size_t>(r)] = static_cast<int32_t>(r);
    ggml_backend_tensor_set(row_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "bc5_tmu: GET_ROWS + CPY compute");

    std::vector<float> gpu_dec(src.size()), gpu_cpy_dec(src.size());
    ggml_backend_tensor_get(gathered, gpu_dec.data(), 0, gpu_dec.size() * sizeof(float));
    ggml_backend_tensor_get(cpy_dst, gpu_cpy_dec.data(), 0, gpu_cpy_dec.size() * sizeof(float));

    float max_dec_err = 0.0f, max_cpy_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_dec_err = std::max(max_dec_err, std::fabs(gpu_dec[i] - cpu_dec[i]));
        max_cpy_err = std::max(max_cpy_err, std::fabs(gpu_cpy_dec[i] - cpu_dec[i]));
    }
    require(max_dec_err <= 2.0e-4f && max_cpy_err <= 2.0e-4f,
            "bc5_tmu: CPU vs Vulkan TMU decode mismatch get_rows=" + std::to_string(max_dec_err) +
            " cpy=" + std::to_string(max_cpy_err));

    // (C) GPU CPY (F32->BC5) -> immediate GPU GET_ROWS (hardware TMU!) + overwrite coherency
    ggml_context * wr_ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    ggml_tensor * src_t = ggml_new_tensor_2d(wr_ctx, GGML_TYPE_F32, storage_dim, rows);
    ggml_tensor * cpy_op = ggml_cpy(wr_ctx, src_t, cache);
    ggml_tensor * ids_t = ggml_new_tensor_1d(wr_ctx, GGML_TYPE_I32, rows);
    ggml_tensor * rd_op = ggml_get_rows(wr_ctx, cpy_op, ids_t);
    ggml_cgraph * gf_wr = ggml_new_graph(wr_ctx);
    ggml_build_forward_expand(gf_wr, cpy_op);
    ggml_build_forward_expand(gf_wr, rd_op);
    require(ggml_backend_supports_op(backend, cpy_op), "bc5_tmu: Vulkan CPY F32->BC5 support");
    ggml_backend_buffer_t wr_buf = ggml_backend_alloc_ctx_tensors(wr_ctx, backend);
    ggml_backend_tensor_set(src_t, src.data(), 0, src.size() * sizeof(float));
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(int32_t));
    require(ggml_backend_graph_compute(backend, gf_wr) == GGML_STATUS_SUCCESS, "bc5_tmu: CPY+GET_ROWS compute");

    std::vector<float> gpu_enc_dec(src.size());
    ggml_backend_tensor_get(rd_op, gpu_enc_dec.data(), 0, gpu_enc_dec.size() * sizeof(float));
    double cos_gpu = 0.0;
    const double snr_gpu = compute_snr_db(src, gpu_enc_dec, &cos_gpu);
    require(cos_gpu > 0.985 && std::fabs(snr_gpu - snr_cpu) < 0.25,
            "bc5_tmu: GPU encode quality mismatch vs CPU: gpu_snr=" + std::to_string(snr_gpu) +
            " cpu_snr=" + std::to_string(snr_cpu) + " cos=" + std::to_string(cos_gpu));

    // Overwrite SAME slots with negated data to verify ZERO stale TMU texture cache
    std::vector<float> src_neg(src.size());
    for (size_t i = 0; i < src.size(); ++i) src_neg[i] = -src[i];
    ggml_backend_tensor_set(src_t, src_neg.data(), 0, src_neg.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, gf_wr) == GGML_STATUS_SUCCESS, "bc5_tmu: overwrite compute");
    std::vector<float> gpu_neg_dec(src.size());
    ggml_backend_tensor_get(rd_op, gpu_neg_dec.data(), 0, gpu_neg_dec.size() * sizeof(float));
    double cos_neg = 0.0;
    (void) compute_snr_db(src_neg, gpu_neg_dec, &cos_neg);
    require(cos_neg > 0.985, "bc5_tmu: TMU cache overwrite stale read! cos=" + std::to_string(cos_neg));

    // Verify GPU-encoded raw blocks read back via get_tensor match GPU TMU decode on CPU
    std::vector<uint8_t> gpu_raw(enc_bytes);
    ggml_backend_tensor_get(cache, gpu_raw.data(), 0, enc_bytes);
    std::vector<float> cpu_of_gpu_raw(src.size());
    decode_any_cpu(GGML_TYPE_BC5_TMU, gpu_raw.data(), cpu_of_gpu_raw.data(), static_cast<int64_t>(src.size()));
    float max_rt_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_rt_err = std::max(max_rt_err, std::fabs(gpu_neg_dec[i] - cpu_of_gpu_raw[i]));
    }
    require(max_rt_err <= 2.0e-4f,
            "bc5_tmu: GPU encode -> CPU decode vs GPU TMU mismatch=" + std::to_string(max_rt_err));

    // (D) GPU SET_ROWS (I64 indices, scattered write into partial rows) -> immediate GET_ROWS parity
    {
        const int64_t n_scatter = 8;
        std::vector<int64_t> scatter_ids(static_cast<size_t>(n_scatter));
        std::vector<float> scatter_src(static_cast<size_t>(n_scatter * storage_dim));
        for (int64_t s = 0; s < n_scatter; ++s) {
            scatter_ids[static_cast<size_t>(s)] = (s * 7 + 3) % rows;
            std::copy_n(src.data() + s * storage_dim, storage_dim, scatter_src.data() + s * storage_dim);
        }

        ggml_context * sr_ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
        ggml_tensor * sr_src = ggml_new_tensor_2d(sr_ctx, GGML_TYPE_F32, storage_dim, n_scatter);
        ggml_tensor * sr_idx = ggml_new_tensor_1d(sr_ctx, GGML_TYPE_I64, n_scatter);
        ggml_tensor * sr_op  = ggml_set_rows(sr_ctx, cache, sr_src, sr_idx);
        ggml_tensor * rd_idx = ggml_new_tensor_1d(sr_ctx, GGML_TYPE_I32, n_scatter);
        ggml_tensor * sr_rd  = ggml_get_rows(sr_ctx, sr_op, rd_idx);
        require(ggml_backend_supports_op(backend, sr_op), "bc5_tmu: Vulkan SET_ROWS I64 support");

        ggml_backend_buffer_t sr_buf = ggml_backend_alloc_ctx_tensors(sr_ctx, backend);
        std::vector<int32_t> rd_ids32(static_cast<size_t>(n_scatter));
        for (int64_t s = 0; s < n_scatter; ++s) rd_ids32[static_cast<size_t>(s)] = static_cast<int32_t>(scatter_ids[static_cast<size_t>(s)]);
        ggml_backend_tensor_set(sr_src, scatter_src.data(), 0, scatter_src.size() * sizeof(float));
        ggml_backend_tensor_set(sr_idx, scatter_ids.data(), 0, scatter_ids.size() * sizeof(int64_t));
        ggml_backend_tensor_set(rd_idx, rd_ids32.data(), 0, rd_ids32.size() * sizeof(int32_t));

        ggml_cgraph * gf_sr = ggml_new_graph(sr_ctx);
        ggml_build_forward_expand(gf_sr, sr_op);
        ggml_build_forward_expand(gf_sr, sr_rd);
        require(ggml_backend_graph_compute(backend, gf_sr) == GGML_STATUS_SUCCESS, "bc5_tmu: SET_ROWS compute");

        std::vector<float> sr_dec(scatter_src.size());
        ggml_backend_tensor_get(sr_rd, sr_dec.data(), 0, sr_dec.size() * sizeof(float));
        double cos_sr = 0.0;
        (void) compute_snr_db(scatter_src, sr_dec, &cos_sr);
        require(cos_sr > 0.985, "bc5_tmu: SET_ROWS scattered write readback failed! cos=" + std::to_string(cos_sr));

        ggml_backend_buffer_free(sr_buf);
        ggml_free(sr_ctx);
    }

    std::printf("  PASS bc5_tmu D=%3lld->%3lld | CPU-vs-TMU max_err=%.4e | CPU SNR=%5.2fdB (cos=%.5f) | GPU SNR=%5.2fdB (cos=%.5f)\n",
                (long long)dim, (long long)storage_dim, max_dec_err, snr_cpu, cos_cpu, snr_gpu, cos_gpu);

    ggml_backend_buffer_free(wr_buf);    ggml_free(wr_ctx);
    ggml_backend_buffer_free(op_buf);    ggml_free(op_ctx);
    ggml_backend_buffer_free(cache_buf); ggml_free(cache_ctx);
    ggml_backend_free(backend);
}

// 3. Verify Fused Vulkan TMU FlashAttention (Decode, Split-K, Prefill, Mixed K/V, Softcap) vs F32 reference
void check_flash_attn_case(
        size_t device,
        ggml_type type_k,
        ggml_type type_v,
        int64_t logical_dim,
        int64_t n_kv,
        int64_t n_head_q,
        int64_t n_head_kv,
        int64_t n_q,
        float softcap,
        const char * label) {
    const int64_t k_dim = llama_kv_head_dim_for_type(type_k, static_cast<uint32_t>(logical_dim));
    const int64_t v_dim = llama_kv_head_dim_for_type(type_v, static_cast<uint32_t>(logical_dim));
    const int64_t mask_rows = GGML_PAD(n_q, GGML_KQ_MASK_PAD);
    const float scale = 1.0f / std::sqrt(static_cast<float>(logical_dim));

    const std::vector<float> k_log = make_outlier_kv(n_kv * n_head_kv, logical_dim, 0x3333ULL);
    const std::vector<float> v_log = make_outlier_kv(n_kv * n_head_kv, logical_dim, 0x4444ULL);
    const std::vector<float> q_log = make_outlier_kv(n_q  * n_head_q,  logical_dim, 0x5555ULL);

    std::vector<float> k_f32(static_cast<size_t>(n_kv * n_head_kv * k_dim), 0.0f);
    std::vector<float> v_f32(static_cast<size_t>(n_kv * n_head_kv * v_dim), 0.0f);
    std::vector<float> q_f32(static_cast<size_t>(n_q  * n_head_q  * k_dim), 0.0f);
    for (int64_t r = 0; r < n_kv * n_head_kv; ++r) {
        std::copy_n(k_log.data() + r * logical_dim, logical_dim, k_f32.data() + r * k_dim);
        std::copy_n(v_log.data() + r * logical_dim, logical_dim, v_f32.data() + r * v_dim);
    }
    for (int64_t r = 0; r < n_q * n_head_q; ++r) {
        std::copy_n(q_log.data() + r * logical_dim, logical_dim, q_f32.data() + r * k_dim);
    }

    std::vector<uint8_t> k_enc(ggml_row_size(type_k, k_dim) * static_cast<size_t>(n_kv * n_head_kv));
    std::vector<uint8_t> v_enc(ggml_row_size(type_v, v_dim) * static_cast<size_t>(n_kv * n_head_kv));
    encode_any_cpu(type_k, k_f32.data(), k_enc.data(), static_cast<int64_t>(k_f32.size()));
    encode_any_cpu(type_v, v_f32.data(), v_enc.data(), static_cast<int64_t>(v_f32.size()));

    std::vector<float> k_dec(k_f32.size()), v_dec(v_f32.size());
    decode_any_cpu(type_k, k_enc.data(), k_dec.data(), static_cast<int64_t>(k_f32.size()));
    decode_any_cpu(type_v, v_enc.data(), v_dec.data(), static_cast<int64_t>(v_f32.size()));

    std::vector<float> mask_f32(static_cast<size_t>(n_kv * mask_rows), 0.0f);
    for (int64_t q = 0; q < n_q; ++q) {
        const int64_t valid_end = n_kv - (n_q - 1 - q);
        for (int64_t k = 0; k < n_kv; ++k) {
            mask_f32[static_cast<size_t>(q * n_kv + k)] = (k < valid_end) ? 0.0f : -INFINITY;
        }
    }
    std::vector<ggml_fp16_t> mask_f16(mask_f32.size());
    ggml_fp32_to_fp16_row(mask_f32.data(), mask_f16.data(), static_cast<int64_t>(mask_f32.size()));

    const int64_t gqa = n_head_q / n_head_kv;
    std::vector<float> expected(static_cast<size_t>(n_q * n_head_q * v_dim), 0.0f);
    for (int64_t h = 0; h < n_head_q; ++h) {
        const int64_t kh = h / gqa;
        for (int64_t qi = 0; qi < n_q; ++qi) {
            const float * qp = q_f32.data() + (h * n_q + qi) * k_dim;
            std::vector<double> scores(static_cast<size_t>(n_kv), -1e30);
            double max_s = -1e30;
            for (int64_t ki = 0; ki < n_kv; ++ki) {
                const float mv = ggml_fp16_to_fp32(mask_f16[static_cast<size_t>(qi * n_kv + ki)]);
                if (std::isinf(mv) && mv < 0.0f) continue;
                const float * kp = k_dec.data() + (kh * n_kv + ki) * k_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < k_dim; ++d) dot += double(qp[d]) * double(kp[d]);
                double s = dot * scale;
                if (softcap > 0.0f) {
                    s = double(softcap) * std::tanh(s / double(softcap));
                }
                s += double(mv);
                scores[static_cast<size_t>(ki)] = s;
                if (s > max_s) max_s = s;
            }
            double lsum = 0.0;
            for (double & s : scores) {
                s = (s > -1e20) ? std::exp(s - max_s) : 0.0;
                lsum += s;
            }
            float * op = expected.data() + (qi * n_head_q + h) * v_dim;
            for (int64_t d = 0; d < v_dim; ++d) {
                double acc = 0.0;
                for (int64_t ki = 0; ki < n_kv; ++ki) {
                    if (scores[static_cast<size_t>(ki)] == 0.0) continue;
                    const float * vp = v_dec.data() + (kh * n_kv + ki) * v_dim;
                    acc += (scores[static_cast<size_t>(ki)] / lsum) * double(vp[d]);
                }
                op[d] = static_cast<float>(acc);
            }
        }
    }

    ggml_backend_t backend = ggml_backend_vk_init(device);
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_tensor * q_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k_dim, n_q, n_head_q, 1);
    ggml_tensor * k_t = ggml_new_tensor_4d(ctx, type_k, k_dim, n_kv, n_head_kv, 1);
    ggml_tensor * v_t = ggml_new_tensor_4d(ctx, type_v, v_dim, n_kv, n_head_kv, 1);
    ggml_tensor * m_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, mask_rows, 1, 1);

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q_t, k_t, v_t, m_t, scale, 0.0f, softcap);
    require(ggml_backend_supports_op(backend, fa), std::string(label) + ": Vulkan FA support");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, std::string(label) + ": alloc");
    ggml_backend_tensor_set(q_t, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(k_t, k_enc.data(), 0, k_enc.size());
    ggml_backend_tensor_set(v_t, v_enc.data(), 0, v_enc.size());
    ggml_backend_tensor_set(m_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(label) + ": FA compute");

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(fa, actual.data(), 0, actual.size() * sizeof(float));

    double dot = 0, nr = 0, nd = 0;
    float max_err = 0.0f, max_ref = 0.0f;
    for (int64_t r = 0; r < n_q * n_head_q; ++r) {
        for (int64_t d = 0; d < logical_dim; ++d) {
            const float a = actual[static_cast<size_t>(r * v_dim + d)];
            const float e = expected[static_cast<size_t>(r * v_dim + d)];
            require(std::isfinite(a), std::string(label) + ": non-finite output");
            max_err = std::max(max_err, std::fabs(a - e));
            max_ref = std::max(max_ref, std::fabs(e));
            dot += double(a) * double(e);
            nr  += double(e) * double(e);
            nd  += double(a) * double(a);
        }
    }
    const double cos_sim = dot / (std::sqrt(nr * nd) + 1e-12);
    const float rel_err = max_err / std::max(max_ref, 1e-6f);
    require(cos_sim > 0.9999 && rel_err < 1.0e-3f,
            std::string(label) + ": FA parity failed! max_err=" + std::to_string(max_err) +
            " rel_err=" + std::to_string(rel_err) + " cos=" + std::to_string(cos_sim));

    std::printf("  PASS FA %-34s | max_err=%.4e (rel=%.3e) | cos=%.7f\n", label, max_err, rel_err, cos_sim);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void check_llama_server_graph_parity(size_t device, int64_t logical_dim, int64_t n_head_q, int64_t n_head_kv, int64_t n_prompt, const char * label) {
    const int64_t cache_dim = llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, static_cast<uint32_t>(logical_dim));
    const int64_t n_ctx = 512;
    const int64_t n_kv_view = 256; // >= 256 triggers Split-K on decode (n_q == 1)
    const size_t  row_bytes = ggml_row_size(GGML_TYPE_BC5_TMU, cache_dim);
    const size_t  step_bytes = row_bytes * static_cast<size_t>(n_head_kv);
    const float   scale = 1.0f / std::sqrt(static_cast<float>(logical_dim));

    // Deterministic prompt + 2 sequential decode tokens (mimicking prefill + decode + graph_reuse)
    const int64_t total_toks = n_prompt + 2;
    const std::vector<float> q_all = make_outlier_kv(total_toks * n_head_q,  logical_dim, 0x7101ULL);
    const std::vector<float> k_all = make_outlier_kv(total_toks * n_head_kv, logical_dim, 0x7202ULL);
    const std::vector<float> v_all = make_outlier_kv(total_toks * n_head_kv, logical_dim, 0x7303ULL);

    // Helper: run exact llama-build-context KV store + llm_build_kqv on a given backend
    auto run_on_backend = [&](ggml_backend_t backend) -> std::vector<std::vector<float>> {
        // Persistent KV cache buffer (2D k_cache, 1D v_cache — exact llama_kv_cache_init layout!)
        ggml_context * kv_ctx = ggml_init({ 1024 * 1024, nullptr, true });
        ggml_tensor * k_cache = ggml_new_tensor_2d(kv_ctx, GGML_TYPE_BC5_TMU, cache_dim, n_head_kv * n_ctx);
        ggml_tensor * v_cache = ggml_new_tensor_1d(kv_ctx, GGML_TYPE_BC5_TMU, cache_dim * n_head_kv * n_ctx);
        ggml_backend_buffer_t kv_buf = ggml_backend_alloc_ctx_tensors(kv_ctx, backend);
        require(kv_buf != nullptr, std::string(label) + ": kv_buf alloc");

        // Mimic warmup + llama_kv_cache_clear() before real prompt!
        ggml_backend_buffer_clear(kv_buf, 0);

        std::vector<std::vector<float>> step_outputs;

        auto build_and_run_step = [&](int64_t n_tok, int64_t kv_head, int64_t tok_start) -> std::vector<float> {
            const int64_t mask_rows = GGML_PAD(n_tok, GGML_KQ_MASK_PAD);
            ggml_context * gctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
            ggml_tensor * q_in = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, logical_dim, n_head_q,  n_tok);
            ggml_tensor * k_in = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, logical_dim, n_head_kv, n_tok);
            ggml_tensor * v_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, logical_dim * n_head_kv, n_tok);
            ggml_tensor * mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv_view, mask_rows);

            // llm_build_kv_store exact ops:
            ggml_tensor * k_cur = k_in;
            if (cache_dim > logical_dim) {
                k_cur = ggml_reshape_3d(gctx, k_cur, logical_dim, n_head_kv, n_tok);
                k_cur = ggml_pad(gctx, k_cur, static_cast<int>(cache_dim - logical_dim), 0, 0, 0);
            }
            k_cur = ggml_reshape_2d(gctx, k_cur, cache_dim, n_tok * n_head_kv);
            ggml_tensor * k_wr = ggml_view_2d(gctx, k_cache, cache_dim, n_tok * n_head_kv, row_bytes, step_bytes * static_cast<size_t>(kv_head));
            ggml_tensor * k_cpy = ggml_cpy(gctx, k_cur, k_wr);

            ggml_tensor * v_cur = v_in;
            if (cache_dim > logical_dim) {
                v_cur = ggml_reshape_3d(gctx, v_cur, logical_dim, n_head_kv, n_tok);
                v_cur = ggml_pad(gctx, v_cur, static_cast<int>(cache_dim - logical_dim), 0, 0, 0);
            }
            v_cur = ggml_reshape_2d(gctx, v_cur, cache_dim, n_tok * n_head_kv);
            ggml_tensor * v_wr = ggml_view_2d(gctx, v_cache, cache_dim, n_tok * n_head_kv, row_bytes, step_bytes * static_cast<size_t>(kv_head));
            ggml_tensor * v_cpy = ggml_cpy(gctx, v_cur, v_wr);

            // llm_build_kqv exact ops:
            ggml_tensor * q = ggml_permute(gctx, q_in, 0, 2, 1, 3);
            if (cache_dim > logical_dim) {
                q = ggml_pad(gctx, q, static_cast<int>(cache_dim - logical_dim), 0, 0, 0);
            }
            ggml_tensor * k_rd = ggml_view_3d(gctx, k_cache, cache_dim, n_kv_view, n_head_kv, step_bytes, row_bytes, 0);
            ggml_tensor * v_rd = ggml_view_3d(gctx, v_cache, cache_dim, n_kv_view, n_head_kv, step_bytes, row_bytes, 0);
            ggml_tensor * cur = ggml_flash_attn_ext(gctx, q, k_rd, v_rd, mask, scale, 0.0f, 0.0f);
            if (cur->ne[0] > logical_dim) {
                cur = ggml_view_4d(gctx, cur, logical_dim, cur->ne[1], cur->ne[2], cur->ne[3], cur->nb[1], cur->nb[2], cur->nb[3], 0);
                cur = ggml_cont(gctx, cur);
            }
            cur = ggml_reshape_2d(gctx, cur, logical_dim * n_head_q, n_tok);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, k_cpy);
            ggml_build_forward_expand(gf, v_cpy);
            ggml_build_forward_expand(gf, cur);

            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            require(gbuf != nullptr, std::string(label) + ": gbuf alloc");

            std::vector<float> q_slice(static_cast<size_t>(n_tok * n_head_q * logical_dim));
            std::vector<float> k_slice(static_cast<size_t>(n_tok * n_head_kv * logical_dim));
            std::vector<float> v_slice(static_cast<size_t>(n_tok * n_head_kv * logical_dim));
            std::copy_n(q_all.data() + tok_start * n_head_q  * logical_dim, q_slice.size(), q_slice.data());
            std::copy_n(k_all.data() + tok_start * n_head_kv * logical_dim, k_slice.size(), k_slice.data());
            std::copy_n(v_all.data() + tok_start * n_head_kv * logical_dim, v_slice.size(), v_slice.data());

            std::vector<float> mask_f32(static_cast<size_t>(n_kv_view * mask_rows), -INFINITY);
            for (int64_t qi = 0; qi < n_tok; ++qi) {
                for (int64_t ki = 0; ki <= kv_head + qi; ++ki) {
                    mask_f32[static_cast<size_t>(qi * n_kv_view + ki)] = 0.0f;
                }
            }
            std::vector<ggml_fp16_t> mask_f16(mask_f32.size());
            ggml_fp32_to_fp16_row(mask_f32.data(), mask_f16.data(), static_cast<int64_t>(mask_f32.size()));

            ggml_backend_tensor_set(q_in, q_slice.data(), 0, q_slice.size() * sizeof(float));
            ggml_backend_tensor_set(k_in, k_slice.data(), 0, k_slice.size() * sizeof(float));
            ggml_backend_tensor_set(v_in, v_slice.data(), 0, v_slice.size() * sizeof(float));
            ggml_backend_tensor_set(mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(label) + ": compute");
            std::vector<float> out(static_cast<size_t>(n_tok * n_head_q * logical_dim));
            ggml_backend_tensor_get(cur, out.data(), 0, out.size() * sizeof(float));

            // If this is the first decode step (n_tok == 1 && kv_head == n_prompt), ALSO test graph_reuse
            // by patching k_cpy/v_cpy view_offs in-place for token n_prompt+1 (exact update_cache_copies!)
            if (n_tok == 1 && kv_head == n_prompt) {
                step_outputs.push_back(out);
                const int64_t next_head = n_prompt + 1;
                k_cpy->view_offs    = static_cast<size_t>(next_head) * step_bytes;
                k_cpy->src[1]->data = static_cast<char *>(k_cache->data) + k_cpy->view_offs;
                k_cpy->data         = k_cpy->src[1]->data;
                v_cpy->view_offs    = static_cast<size_t>(next_head) * step_bytes;
                v_cpy->src[1]->data = static_cast<char *>(v_cache->data) + v_cpy->view_offs;
                v_cpy->data         = v_cpy->src[1]->data;

                std::copy_n(q_all.data() + next_head * n_head_q  * logical_dim, q_slice.size(), q_slice.data());
                std::copy_n(k_all.data() + next_head * n_head_kv * logical_dim, k_slice.size(), k_slice.data());
                std::copy_n(v_all.data() + next_head * n_head_kv * logical_dim, v_slice.size(), v_slice.data());
                for (int64_t ki = 0; ki <= next_head; ++ki) {
                    mask_f32[static_cast<size_t>(ki)] = 0.0f;
                }
                ggml_fp32_to_fp16_row(mask_f32.data(), mask_f16.data(), static_cast<int64_t>(mask_f32.size()));
                ggml_backend_tensor_set(q_in, q_slice.data(), 0, q_slice.size() * sizeof(float));
                ggml_backend_tensor_set(k_in, k_slice.data(), 0, k_slice.size() * sizeof(float));
                ggml_backend_tensor_set(v_in, v_slice.data(), 0, v_slice.size() * sizeof(float));
                ggml_backend_tensor_set(mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

                require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(label) + ": reuse compute");
                std::vector<float> out2(static_cast<size_t>(n_tok * n_head_q * logical_dim));
                ggml_backend_tensor_get(cur, out2.data(), 0, out2.size() * sizeof(float));
                step_outputs.push_back(out2);
            } else {
                step_outputs.push_back(out);
            }

            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
            return out;
        };

        // Step 0: Warmup token + buffer_clear (exact llama-server startup!)
        build_and_run_step(1, 0, 0);
        step_outputs.clear();
        ggml_backend_buffer_clear(kv_buf, 0);

        // Step 1: Prefill prompt (n_prompt tokens)
        build_and_run_step(n_prompt, 0, 0);
        // Step 2 & 3: Decode token n_prompt + graph-reused token n_prompt+1
        build_and_run_step(1, n_prompt, n_prompt);

        ggml_backend_buffer_free(kv_buf);
        ggml_free(kv_ctx);
        return step_outputs;
    };

    ggml_backend_t cpu_b = ggml_backend_cpu_init();
    ggml_backend_t vk_b  = ggml_backend_vk_init(device);
    auto cpu_out = run_on_backend(cpu_b);
    auto vk_out  = run_on_backend(vk_b);
    ggml_backend_free(vk_b);
    ggml_backend_free(cpu_b);

    const char * step_names[3] = { "prefill", "decode1", "decode2_reuse" };
    for (int s = 0; s < 3; ++s) {
        double dot = 0, nr = 0, nd = 0;
        float max_err = 0.0f, max_ref = 0.0f;
        for (size_t i = 0; i < cpu_out[s].size(); ++i) {
            const float a = vk_out[s][i];
            const float e = cpu_out[s][i];
            require(std::isfinite(a), std::string(label) + " " + step_names[s] + ": non-finite");
            max_err = std::max(max_err, std::fabs(a - e));
            max_ref = std::max(max_ref, std::fabs(e));
            dot += double(a) * double(e);
            nr  += double(e) * double(e);
            nd  += double(a) * double(a);
        }
        const double cos_sim = dot / (std::sqrt(nr * nd) + 1e-12);
        const float rel_err = max_err / std::max(max_ref, 1e-6f);
        require(cos_sim > 0.9999 && rel_err < 1.0e-3f,
                std::string(label) + " " + step_names[s] + " FAILED: max_err=" + std::to_string(max_err) +
                " rel=" + std::to_string(rel_err) + " cos=" + std::to_string(cos_sim));
        std::printf("  PASS GRAPH %-22s %-14s | max_err=%.4e (rel=%.3e) | cos=%.7f\n",
                    label, step_names[s], max_err, rel_err, cos_sim);
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    // Initialize ggml FP16 lookup tables before any CPU encode/decode reference calls.
    ggml_free(ggml_init({ 0, nullptr, true }));

    size_t dev = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0) {
            dev = static_cast<size_t>(std::atoi(argv[i + 1]));
        }
    }

    const int n_dev = ggml_backend_vk_get_device_count();
    if (n_dev <= 0) {
        std::printf("SKIP: no Vulkan devices found\n");
        return 77;
    }
    require(static_cast<int>(dev) < n_dev, "requested Vulkan device index out of range");

    char desc[256] = {};
    ggml_backend_vk_get_device_description(static_cast<int>(dev), desc, sizeof(desc));
    std::printf("=== ESE Vulkan Laptop Matvec & Hardware TMU BC5_TMU Parity Suite (Vulkan%zu: %s) ===\n", dev, desc);

    // 0. Core GGML type trait checks
    require(std::strcmp(ggml_type_name(GGML_TYPE_BC5_TMU), "bc5_tmu") == 0, "bc5_tmu name");
    require(ggml_blck_size(GGML_TYPE_BC5_TMU) == 128 && ggml_type_size(GGML_TYPE_BC5_TMU) == 66, "bc5_tmu geometry");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, 64)  == 128, "bc5 pad 64->128");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, 128) == 128, "bc5 pad 128");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, 256) == 256, "bc5 pad 256");

    // 1. Custom laptop matvec parity (Q4_0, Q4_K, IQ4_XS)
    std::printf("\n[1] Custom Laptop Matvec Kernel Parity vs CPU F32 Reference:\n");
    for (ggml_type qt : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS }) {
        check_laptop_matvec_parity(dev, qt,  512, 256, 1);
        check_laptop_matvec_parity(dev, qt, 1024, 128, 2);
        check_laptop_matvec_parity(dev, qt,  512, 128, 4);
        check_laptop_matvec_id_parity(dev, qt, 512, 128, 4, 2);
    }

    // 2. Vulkan Hardware TMU BC5_TMU codec, CPY, GET_ROWS, SET_ROWS & overwrite coherency
    std::printf("\n[2] Vulkan Hardware TMU BC5_TMU Codec, GET_ROWS, CPY, SET_ROWS & Coherency:\n");
    check_bc5_tmu_codec_and_coherency(dev,  64);
    check_bc5_tmu_codec_and_coherency(dev, 128);
    check_bc5_tmu_codec_and_coherency(dev, 256);

    // 3. Fused Vulkan TMU FlashAttention parity (Decode, Split-K, Prefill, Mixed K/V, Softcap)
    std::printf("\n[3] Fused Vulkan Hardware-TMU FlashAttention Parity vs F32 Reference:\n");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU,  64,  256, 14, 2,  1,  0.0f, "BC5+BC5 D64->128 decode GQA7");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1,  0.0f, "BC5+BC5 D128 decode GQA8");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 256, 1024, 16, 2,  1,  0.0f, "BC5+BC5 D256 SplitK GQA8");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 128,  256, 16, 2, 16,  0.0f, "BC5+BC5 D128 prefill causal");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1, 30.0f, "BC5+BC5 D128 softcap=30");
    check_flash_attn_case(dev, GGML_TYPE_F16,     GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1,  0.0f, "F16+BC5 D128 mixed decode");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_F16,     128,  256, 16, 2,  1,  0.0f, "BC5+F16 D128 mixed decode");
    check_flash_attn_case(dev, GGML_TYPE_Q4_0,    GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1,  0.0f, "Q4_0+BC5 D128 mixed decode");
    check_flash_attn_case(dev, GGML_TYPE_Q8_0,    GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1,  0.0f, "Q8_0+BC5 D128 mixed decode");
    check_flash_attn_case(dev, GGML_TYPE_F16,     GGML_TYPE_BC5_TMU,  64,  256, 14, 2,  1,  0.0f, "F16(64)+BC5(128) mixed decode");
    check_flash_attn_case(dev, GGML_TYPE_F16,     GGML_TYPE_BC5_TMU,  64,  256, 14, 2, 16,  0.0f, "F16(64)+BC5(128) mixed prefill");
    check_flash_attn_case(dev, GGML_TYPE_BC5_TMU, GGML_TYPE_F16,      64,  256, 14, 2,  1,  0.0f, "BC5(128)+F16(64) mixed decode");

    // 4. End-to-end llama-server attention graph parity (warmup+clear, interleaved KV, pad, Split-K, graph_reuse)
    std::printf("\n[4] End-to-End llama-server KV Graph Parity (Vulkan vs CPU):\n");
    check_llama_server_graph_parity(dev,  64, 14, 2, 35, "Qwen2.5 D64->128");
    check_llama_server_graph_parity(dev, 128, 16, 2, 35, "LFM3    D128");

    std::printf("\nALL VULKAN LAPTOP MATVEC & HARDWARE TMU BC5_TMU TESTS PASSED!\n");
    return 0;
}
