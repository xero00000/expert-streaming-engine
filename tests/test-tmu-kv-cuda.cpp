// SPDX-License-Identifier: MIT
/*
 * Unit & micro-benchmark verification for ESE hardware TMU block-compressed KV caches:
 *   - GGML_TYPE_BC5_TMU (FWHT-128 + FP16 scale + 4x BC5_SNORM, 4.125 b/e)
 *   - GGML_TYPE_BC6H    (Mode-11 PCA BC6H_SF16 HDR, 2.667 b/e raw / 3.00 b/e padded)
 */

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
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
static_assert(GGML_TYPE_BC6H    == 54, "GGML_TYPE_BC6H ID changed");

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
    } else if (type == GGML_TYPE_BC6H) {
        ggml_bc6h_to_float(src, dst, n);
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(src), dst, n);
    } else {
        ggml_internal_get_type_traits(type).to_float(src, dst, n);
    }
}

void encode_any_cpu(ggml_type type, const float * src, void * dst, int64_t n) {
    if (type == GGML_TYPE_BC5_TMU) {
        ggml_bc5_tmu_from_float(src, dst, n);
    } else if (type == GGML_TYPE_BC6H) {
        ggml_bc6h_from_float(src, dst, n);
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, static_cast<ggml_fp16_t *>(dst), n);
    } else {
        ggml_internal_get_type_traits(type).from_float(src, dst, n);
    }
}

// 1. Verify CPU <-> GPU Hardware TMU exact parity, virtual single-copy VMM buffer,
//    surf2Dwrite -> immediate tex2D coherency (including in-place slot overwrite!).
void check_codec_and_tmu_parity(int device, ggml_type type, int64_t dim, bool use_virtual_vmm) {
    const char * tname = ggml_type_name(type);
    const int64_t rows = 64;
    const int64_t storage_dim = llama_kv_head_dim_for_type(type, static_cast<uint32_t>(dim));
    const std::vector<float> src_logical = make_outlier_kv(rows, dim, type == GGML_TYPE_BC5_TMU ? 0x1111ULL : 0x2222ULL);
    std::vector<float> src(static_cast<size_t>(rows * storage_dim), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        std::copy_n(src_logical.data() + r * dim, dim, src.data() + r * storage_dim);
    }

    const size_t enc_bytes = ggml_row_size(type, storage_dim) * static_cast<size_t>(rows);
    std::vector<uint8_t> cpu_enc(enc_bytes);
    encode_any_cpu(type, src.data(), cpu_enc.data(), static_cast<int64_t>(src.size()));
    std::vector<float> cpu_dec(src.size());
    decode_any_cpu(type, cpu_enc.data(), cpu_dec.data(), static_cast<int64_t>(src.size()));

    double cos_cpu = 0.0;
    const double snr_cpu = compute_snr_db(src, cpu_dec, &cos_cpu);

    ggml_backend_t backend = ggml_backend_cuda_init(device, nullptr, nullptr);
    require(backend != nullptr, "CUDA backend init");

    // Allocate cache tensor (either virtual single-copy VMM or normal linear CUDA buffer)
    ggml_context * cache_ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * cache = ggml_new_tensor_2d(cache_ctx, type, storage_dim, rows);
    ggml_backend_buffer_t cache_buf = nullptr;
    if (use_virtual_vmm) {
        ggml_cuda_tmu_alloc_stats stats = {};
        cache_buf = ggml_backend_cuda_alloc_tmu_ctx_tensors(cache_ctx, device, &stats);
        require(cache_buf != nullptr, std::string(tname) + ": virtual TMU alloc");
        require(stats.single_copy_vmm, std::string(tname) + ": expected single_copy_vmm=true on CUDA");
        require(stats.linear_dup_bytes == 0, std::string(tname) + ": expected 0 linear_dup_bytes");
    } else {
        cache_buf = ggml_backend_alloc_ctx_tensors(cache_ctx, backend);
        require(cache_buf != nullptr, std::string(tname) + ": linear CUDA alloc");
    }

    // (A) Host CPU encoded blocks -> GPU set_tensor -> GPU get_tensor byte-exact roundtrip!
    ggml_backend_tensor_set(cache, cpu_enc.data(), 0, enc_bytes);
    std::vector<uint8_t> rt_enc(enc_bytes, 0);
    ggml_backend_tensor_get(cache, rt_enc.data(), 0, enc_bytes);
    require(std::memcmp(cpu_enc.data(), rt_enc.data(), enc_bytes) == 0,
            std::string(tname) + ": set_tensor -> get_tensor byte-exact roundtrip");

    // (B) GPU GET_ROWS (reads via hardware TMU tex2D!) vs CPU decoder exact parity!
    ggml_context * op_ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    ggml_tensor * row_ids = ggml_new_tensor_1d(op_ctx, GGML_TYPE_I32, rows);
    ggml_tensor * gathered = ggml_get_rows(op_ctx, cache, row_ids);
    ggml_cgraph * gf = ggml_new_graph(op_ctx);
    ggml_build_forward_expand(gf, gathered);
    require(ggml_backend_supports_op(backend, gathered), std::string(tname) + ": CUDA GET_ROWS support");
    ggml_backend_buffer_t op_buf = ggml_backend_alloc_ctx_tensors(op_ctx, backend);
    std::vector<int32_t> ids(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) ids[static_cast<size_t>(r)] = static_cast<int32_t>(r);
    ggml_backend_tensor_set(row_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(tname) + ": GET_ROWS compute");

    std::vector<float> gpu_dec(src.size());
    ggml_backend_tensor_get(gathered, gpu_dec.data(), 0, gpu_dec.size() * sizeof(float));

    float max_dec_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_dec_err = std::max(max_dec_err, std::fabs(gpu_dec[i] - cpu_dec[i]));
    }
    const float dec_tol = (type == GGML_TYPE_BC6H) ? 0.0f : 2.0e-5f;
    require(max_dec_err <= dec_tol,
            std::string(tname) + ": CPU vs GPU TMU decode mismatch max_err=" + std::to_string(max_dec_err));

    // (C) GPU CPY (surf2Dwrite<uint4>) -> immediate GPU GET_ROWS (tex2D) coherency & quality!
    ggml_context * wr_ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    ggml_tensor * src_t = ggml_new_tensor_2d(wr_ctx, GGML_TYPE_F32, storage_dim, rows);
    ggml_tensor * cpy_op = ggml_cpy(wr_ctx, src_t, cache);
    ggml_tensor * ids_t = ggml_new_tensor_1d(wr_ctx, GGML_TYPE_I32, rows);
    ggml_tensor * rd_op = ggml_get_rows(wr_ctx, cpy_op, ids_t);
    ggml_cgraph * gf_wr = ggml_new_graph(wr_ctx);
    ggml_build_forward_expand(gf_wr, cpy_op);
    ggml_build_forward_expand(gf_wr, rd_op);
    require(ggml_backend_supports_op(backend, cpy_op), std::string(tname) + ": CUDA CPY support");
    ggml_backend_buffer_t wr_buf = ggml_backend_alloc_ctx_tensors(wr_ctx, backend);
    ggml_backend_tensor_set(src_t, src.data(), 0, src.size() * sizeof(float));
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(int32_t));
    require(ggml_backend_graph_compute(backend, gf_wr) == GGML_STATUS_SUCCESS, std::string(tname) + ": CPY+GET_ROWS compute");

    std::vector<float> gpu_enc_dec(src.size());
    ggml_backend_tensor_get(rd_op, gpu_enc_dec.data(), 0, gpu_enc_dec.size() * sizeof(float));
    double cos_gpu = 0.0;
    const double snr_gpu = compute_snr_db(src, gpu_enc_dec, &cos_gpu);

    // Overwrite with negated data in the SAME cache slots to verify ZERO stale TMU texture cache!
    std::vector<float> src_neg(src.size());
    for (size_t i = 0; i < src.size(); ++i) src_neg[i] = -src[i];
    ggml_backend_tensor_set(src_t, src_neg.data(), 0, src_neg.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, gf_wr) == GGML_STATUS_SUCCESS, std::string(tname) + ": overwrite compute");
    std::vector<float> gpu_neg_dec(src.size());
    ggml_backend_tensor_get(rd_op, gpu_neg_dec.data(), 0, gpu_neg_dec.size() * sizeof(float));
    double cos_neg = 0.0;
    (void) compute_snr_db(src_neg, gpu_neg_dec, &cos_neg);
    require(cos_neg > (type == GGML_TYPE_BC5_TMU ? 0.985 : 0.80),
            std::string(tname) + ": TMU cache overwrite stale read! cos=" + std::to_string(cos_neg));

    // Verify GPU-encoded raw blocks read back via get_tensor match GPU tex2D decode BIT-EXACT on CPU!
    std::vector<uint8_t> gpu_raw(enc_bytes);
    ggml_backend_tensor_get(cache, gpu_raw.data(), 0, enc_bytes);
    std::vector<float> cpu_of_gpu_raw(src.size());
    decode_any_cpu(type, gpu_raw.data(), cpu_of_gpu_raw.data(), static_cast<int64_t>(src.size()));
    float max_rt_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_rt_err = std::max(max_rt_err, std::fabs(gpu_neg_dec[i] - cpu_of_gpu_raw[i]));
    }
    require(max_rt_err <= dec_tol,
            std::string(tname) + ": GPU surf2Dwrite -> CPU decode vs GPU tex2D mismatch=" + std::to_string(max_rt_err));

    std::printf("  PASS %-8s D=%3lld->%3lld (%s) | CPU-vs-TMU max_err=%.6e | CPU SNR=%5.2fdB (cos=%.5f) | GPU SNR=%5.2fdB (cos=%.5f)\n",
                tname, (long long)dim, (long long)storage_dim, use_virtual_vmm ? "VMM-1copy" : "Linear   ",
                max_dec_err, snr_cpu, cos_cpu, snr_gpu, cos_gpu);

    ggml_backend_buffer_free(wr_buf);  ggml_free(wr_ctx);
    ggml_backend_buffer_free(op_buf);  ggml_free(op_ctx);
    ggml_backend_buffer_free(cache_buf); ggml_free(cache_ctx);
    ggml_backend_free(backend);
}

// 2. Verify Fused TMU FlashAttention (Decode, Split-K, Prefill, Mixed K/V, Sparse kv_idx) vs F32 reference!
void check_flash_attn_case(
        int device,
        ggml_type type_k,
        ggml_type type_v,
        int64_t logical_dim,
        int64_t n_kv,
        int64_t n_head_q,
        int64_t n_head_kv,
        int64_t n_q,
        bool sparse_idx,
        const char * label) {
    const int64_t storage_dim = std::max(
        llama_kv_head_dim_for_type(type_k, static_cast<uint32_t>(logical_dim)),
        llama_kv_head_dim_for_type(type_v, static_cast<uint32_t>(logical_dim)));
    const int64_t mask_rows = GGML_PAD(n_q, GGML_KQ_MASK_PAD);
    const float scale   = 1.0f / std::sqrt(static_cast<float>(logical_dim));
    const float softcap = 0.0f;

    const std::vector<float> k_log = make_outlier_kv(n_kv * n_head_kv, logical_dim, 0x3333ULL);
    const std::vector<float> v_log = make_outlier_kv(n_kv * n_head_kv, logical_dim, 0x4444ULL);
    const std::vector<float> q_log = make_outlier_kv(n_q * n_head_q, logical_dim, 0x5555ULL);

    std::vector<float> k_f32(static_cast<size_t>(n_kv * n_head_kv * storage_dim), 0.0f);
    std::vector<float> v_f32(static_cast<size_t>(n_kv * n_head_kv * storage_dim), 0.0f);
    std::vector<float> q_f32(static_cast<size_t>(n_q  * n_head_q  * storage_dim), 0.0f);
    for (int64_t r = 0; r < n_kv * n_head_kv; ++r) {
        std::copy_n(k_log.data() + r * logical_dim, logical_dim, k_f32.data() + r * storage_dim);
        std::copy_n(v_log.data() + r * logical_dim, logical_dim, v_f32.data() + r * storage_dim);
    }
    for (int64_t r = 0; r < n_q * n_head_q; ++r) {
        std::copy_n(q_log.data() + r * logical_dim, logical_dim, q_f32.data() + r * storage_dim);
    }

    std::vector<uint8_t> k_enc(ggml_row_size(type_k, storage_dim) * static_cast<size_t>(n_kv * n_head_kv));
    std::vector<uint8_t> v_enc(ggml_row_size(type_v, storage_dim) * static_cast<size_t>(n_kv * n_head_kv));
    encode_any_cpu(type_k, k_f32.data(), k_enc.data(), static_cast<int64_t>(k_f32.size()));
    encode_any_cpu(type_v, v_f32.data(), v_enc.data(), static_cast<int64_t>(v_f32.size()));

    std::vector<float> k_dec(k_f32.size()), v_dec(v_f32.size());
    decode_any_cpu(type_k, k_enc.data(), k_dec.data(), static_cast<int64_t>(k_f32.size()));
    decode_any_cpu(type_v, v_enc.data(), v_dec.data(), static_cast<int64_t>(v_f32.size()));

    const int64_t n_idx = sparse_idx ? std::min<int64_t>(256, n_kv) : 0;
    std::vector<int32_t> kv_idx_host;
    std::vector<ggml_fp16_t> mask_f16;
    if (sparse_idx) {
        kv_idx_host.resize(static_cast<size_t>(n_idx * n_q), -1);
        for (int64_t q = 0; q < n_q; ++q) {
            for (int64_t j = 0; j < n_idx; ++j) {
                kv_idx_host[static_cast<size_t>(q * n_idx + j)] = static_cast<int32_t>((j * 7 + q * 3) % n_kv);
            }
        }
    } else {
        std::vector<float> mask_f32(static_cast<size_t>(n_kv * mask_rows), 0.0f);
        for (int64_t q = 0; q < n_q; ++q) {
            const int64_t valid_end = n_kv - (n_q - 1 - q);
            for (int64_t k = 0; k < n_kv; ++k) {
                mask_f32[static_cast<size_t>(q * n_kv + k)] = (k < valid_end) ? 0.0f : -INFINITY;
            }
        }
        mask_f16.resize(mask_f32.size());
        ggml_fp32_to_fp16_row(mask_f32.data(), mask_f16.data(), static_cast<int64_t>(mask_f32.size()));
    }

    // Exact CPU F32 reference attention on decoded KV
    // Q shape: [D, n_q, n_head_q, 1], K/V shape: [D, n_kv, n_head_kv, 1], out shape: [D, n_head_q, n_q, 1]
    const int64_t gqa = n_head_q / n_head_kv;
    std::vector<float> expected(static_cast<size_t>(n_q * n_head_q * storage_dim), 0.0f);
    for (int64_t h = 0; h < n_head_q; ++h) {
        const int64_t kh = h / gqa;
        for (int64_t qi = 0; qi < n_q; ++qi) {
            const float * qp = q_f32.data() + (h * n_q + qi) * storage_dim;
            const int64_t n_it = sparse_idx ? n_idx : n_kv;
            std::vector<double> scores(static_cast<size_t>(n_it), -1e30);
            double max_s = -1e30;
            for (int64_t it = 0; it < n_it; ++it) {
                const int64_t ki = sparse_idx ? kv_idx_host[static_cast<size_t>(qi * n_idx + it)] : it;
                if (ki < 0 || ki >= n_kv) continue;
                if (!sparse_idx) {
                    const float mv = ggml_fp16_to_fp32(mask_f16[static_cast<size_t>(qi * n_kv + ki)]);
                    if (std::isinf(mv) && mv < 0.0f) continue;
                }
                const float * kp = k_dec.data() + (kh * n_kv + ki) * storage_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < storage_dim; ++d) dot += double(qp[d]) * double(kp[d]);
                scores[static_cast<size_t>(it)] = dot * scale;
                if (scores[static_cast<size_t>(it)] > max_s) max_s = scores[static_cast<size_t>(it)];
            }
            double lsum = 0.0;
            for (double & s : scores) {
                s = (s > -1e20) ? std::exp(s - max_s) : 0.0;
                lsum += s;
            }
            float * op = expected.data() + (qi * n_head_q + h) * storage_dim;
            for (int64_t d = 0; d < storage_dim; ++d) {
                double acc = 0.0;
                for (int64_t it = 0; it < n_it; ++it) {
                    if (scores[static_cast<size_t>(it)] == 0.0) continue;
                    const int64_t ki = sparse_idx ? kv_idx_host[static_cast<size_t>(qi * n_idx + it)] : it;
                    const float * vp = v_dec.data() + (kh * n_kv + ki) * storage_dim;
                    acc += (scores[static_cast<size_t>(it)] / lsum) * double(vp[d]);
                }
                op[d] = static_cast<float>(acc);
            }
        }
    }

    ggml_backend_t backend = ggml_backend_cuda_init(device, nullptr, nullptr);
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    ggml_tensor * q_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, storage_dim, n_q, n_head_q, 1);
    ggml_tensor * k_t = ggml_new_tensor_4d(ctx, type_k, storage_dim, n_kv, n_head_kv, 1);
    ggml_tensor * v_t = ggml_new_tensor_4d(ctx, type_v, storage_dim, n_kv, n_head_kv, 1);
    ggml_tensor * m_t = sparse_idx ? nullptr : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, mask_rows, 1, 1);
    ggml_tensor * idx_t = sparse_idx ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_idx, n_q) : nullptr;

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q_t, k_t, v_t, m_t, scale, 0.0f, softcap);
    if (idx_t) fa->src[5] = idx_t;
    require(ggml_backend_supports_op(backend, fa), std::string(label) + ": CUDA FA support");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, std::string(label) + ": alloc");
    ggml_backend_tensor_set(q_t, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(k_t, k_enc.data(), 0, k_enc.size());
    ggml_backend_tensor_set(v_t, v_enc.data(), 0, v_enc.size());
    if (m_t)   ggml_backend_tensor_set(m_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
    if (idx_t) ggml_backend_tensor_set(idx_t, kv_idx_host.data(), 0, kv_idx_host.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, std::string(label) + ": FA compute");

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(fa, actual.data(), 0, actual.size() * sizeof(float));

    // Compare logical dimensions only (or all storage dims)
    double dot = 0, nr = 0, nd = 0;
    float max_err = 0.0f;
    float max_ref = 0.0f;
    for (int64_t r = 0; r < n_q * n_head_q; ++r) {
        for (int64_t d = 0; d < logical_dim; ++d) {
            const float a = actual[static_cast<size_t>(r * storage_dim + d)];
            const float e = expected[static_cast<size_t>(r * storage_dim + d)];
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
    const float rel_tol = (n_q > 8) ? 5.0e-3f : 1.0e-3f; // FP16 MMA prefill has ~0.3% FP16 rounding on outlier scale ~14x
    require(cos_sim > 0.9999 && rel_err < rel_tol,
            std::string(label) + ": FA parity failed! max_err=" + std::to_string(max_err) +
            " rel_err=" + std::to_string(rel_err) + " cos=" + std::to_string(cos_sim));

    std::printf("  PASS FA %-34s | max_err=%.4e (rel=%.3e) | cos=%.7f\n", label, max_err, rel_err, cos_sim);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

} // namespace

int main() {
    const int n_dev = ggml_backend_cuda_get_device_count();
    require(n_dev > 0, "at least one CUDA device required");

    // Pick RTX 3080 if present (otherwise device 0)
    int best_dev = 0;
    char desc[256] = {};
    for (int d = 0; d < n_dev; ++d) {
        ggml_backend_cuda_get_device_description(d, desc, sizeof(desc));
        if (std::string(desc).find("3080") != std::string::npos) {
            best_dev = d;
        }
    }
    ggml_backend_cuda_get_device_description(best_dev, desc, sizeof(desc));
    std::printf("=== ESE Hardware TMU KV Cache Unit & Parity Suite (GPU %d: %s) ===\n", best_dev, desc);

    // 0. Core GGML type trait checks
    require(std::strcmp(ggml_type_name(GGML_TYPE_BC5_TMU), "bc5_tmu") == 0, "bc5_tmu name");
    require(ggml_blck_size(GGML_TYPE_BC5_TMU) == 128 && ggml_type_size(GGML_TYPE_BC5_TMU) == 66, "bc5_tmu geometry");
    require(std::strcmp(ggml_type_name(GGML_TYPE_BC6H), "bc6h") == 0, "bc6h name");
    require(ggml_blck_size(GGML_TYPE_BC6H) == 48 && ggml_type_size(GGML_TYPE_BC6H) == 16, "bc6h geometry");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, 128) == 128, "bc5 pad 128");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC5_TMU, 256) == 256, "bc5 pad 256");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC6H, 128) == 144, "bc6h pad 128->144");
    require(llama_kv_head_dim_for_type(GGML_TYPE_BC6H, 256) == 288, "bc6h pad 256->288");

    // 1. CPU <-> GPU Hardware TMU exact parity (both Single-Copy VMM and Linear shadow)
    std::printf("\n[1] Codec & Hardware TMU tex2D Exact Parity + Single-Copy VMM Check:\n");
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC5_TMU, 128, true);
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC5_TMU, 256, true);
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC5_TMU, 256, false);
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC6H,    128, true);
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC6H,    256, true);
    check_codec_and_tmu_parity(best_dev, GGML_TYPE_BC6H,    256, false);

    // 2. Fused TMU FlashAttention parity (Decode, Split-K, Prefill, Mixed K/V, Sparse kv_idx)
    std::printf("\n[2] Fused Hardware-TMU FlashAttention Parity vs F32 Reference:\n");
    check_flash_attn_case(best_dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 128,  256, 16, 2,  1, false, "BC5+BC5 D128 decode GQA8");
    check_flash_attn_case(best_dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 256, 2048, 16, 2,  1, false, "BC5+BC5 D256 SplitK GQA8");
    check_flash_attn_case(best_dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 256,  512, 16, 2, 32, false, "BC5+BC5 D256 prefill MMA");
    check_flash_attn_case(best_dev, GGML_TYPE_BC5_TMU, GGML_TYPE_BC5_TMU, 256, 2048, 16, 2,  1, true,  "BC5+BC5 D256 sparse kv_idx");
    check_flash_attn_case(best_dev, GGML_TYPE_F16,     GGML_TYPE_BC5_TMU, 256,  512, 16, 2,  1, false, "F16+BC5 D256 mixed decode");
    check_flash_attn_case(best_dev, GGML_TYPE_BC5_TMU, GGML_TYPE_F16,     256,  512, 16, 2,  1, false, "BC5+F16 D256 mixed decode");
    check_flash_attn_case(best_dev, GGML_TYPE_Q4_0,    GGML_TYPE_BC5_TMU, 256,  512, 16, 2,  1, false, "Q4_0+BC5 D256 mixed decode");
    check_flash_attn_case(best_dev, GGML_TYPE_BC6H,    GGML_TYPE_BC6H,    128,  256, 16, 2,  1, false, "BC6H+BC6H D128(144) decode");
    check_flash_attn_case(best_dev, GGML_TYPE_BC6H,    GGML_TYPE_BC6H,    256, 2048, 16, 2,  1, false, "BC6H+BC6H D256(288) SplitK");
    check_flash_attn_case(best_dev, GGML_TYPE_BC6H,    GGML_TYPE_BC6H,    256,  512, 16, 2, 32, false, "BC6H+BC6H D256(288) MMA prefill");
    check_flash_attn_case(best_dev, GGML_TYPE_BC6H,    GGML_TYPE_BC6H,    256, 2048, 16, 2,  1, true,  "BC6H+BC6H D256(288) sparse idx");
    check_flash_attn_case(best_dev, GGML_TYPE_F16,     GGML_TYPE_BC6H,    256,  512, 16, 2,  1, false, "F16+BC6H D256(288) mixed");

    // 3. ptxas "cutlass" Kernel-Name A/B Micro-Benchmark on RTX 3080
    std::printf("\n[3] ptxas \"cutlass\" Kernel-Name A/B Micro-Benchmark (GPU %d: %s, n_kv=16384, GQA 16/2):\n", best_dev, desc);
    for (int d : { 128, 256 }) {
        int r_std = 0, r_cut = 0;
        size_t l_std = 0, l_cut = 0;
        float us_std = 0.0f, us_cut = 0.0f;
        ggml_cuda_tmu_kv_bench_cutlass_ab(best_dev, d, 16384, 16, 2, 50,
                &r_std, &l_std, &us_std, &r_cut, &l_cut, &us_cut);
        const double fp16_bytes = 2.0 * 16384.0 * 2.0 * double(d) * 2.0; // K+V equivalent FP16 bytes
        const double gbps_std = fp16_bytes / (us_std * 1e3);
        const double gbps_cut = fp16_bytes / (us_cut * 1e3);
        std::printf("  D=%d | std:     regs=%3d local=%4zuB | %7.2f us | %7.1f GB/s eff FP16\n",
                    d, r_std, l_std, us_std, gbps_std);
        std::printf("  D=%d | cutlass: regs=%3d local=%4zuB | %7.2f us | %7.1f GB/s eff FP16 (delta=%+.2f%%)\n",
                    d, r_cut, l_cut, us_cut, gbps_cut, (us_std - us_cut) / us_std * 100.0);
    }

    std::printf("\nALL TMU-KV CUDA TESTS PASSED!\n");
    return 0;
}
