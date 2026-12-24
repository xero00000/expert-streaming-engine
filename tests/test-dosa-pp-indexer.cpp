// CUDA unit test & benchmark for DoSA++ sparse attention indexer acceleration
// (Query Folding + 4-Query Group Pooling + 1 Shared Candidate Gather & Exact Multi-Head ReLU Rerank)
// Validates recall, causal visibility safety, duplicate-free top-K output, and kernel speedup
// against the exact ggml_indexer_topk CUDA oracle across DeepSeek-V3.2/V4.1 (H=64), GLM-5 (H=32),
// and Qwen4 QSA (H=4) shapes on both F16 and Q8_0 keys!

#include <cstdio>

#ifdef GGML_USE_CUDA
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

static void set_env_str(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

static void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct CaseSpec {
    const char * name;
    ggml_type    k_type;
    bool         use_i32_mask;
    int          n_kv;
    int          n_head;
    int          n_rows;
    int          n_top_k;
    int          n_visible_base; // for I32 causal visibility testing
    double       min_recall;
};

static void run_case(int dev, const CaseSpec & cs) {
    constexpr int D = 128;

    // Generate realistic structured transformer key/query distributions:
    // low-rank semantic subspace + needle spikes + slight per-head rotation & query drift!
    std::mt19937 rng(42 + cs.n_head * 7 + cs.n_rows);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    constexpr int R = 16; // shared latent semantic subspace rank
    std::vector<float> basis(R * D);
    for (float & v : basis) v = ndist(rng) / std::sqrt(float(D));

    // Keys: background + 4-query shared semantic needles + sink tokens
    std::vector<float> k_f32((size_t)cs.n_kv * D);
    for (int col = 0; col < cs.n_kv; ++col) {
        const float amp = (col % 31 == 0) ? 1.8f : 0.45f;
        float coeff[R];
        for (int r = 0; r < R; ++r) coeff[r] = ndist(rng) * amp;
        float * row = k_f32.data() + (size_t)col * D;
        for (int d = 0; d < D; ++d) {
            float v = 0.25f * ndist(rng);
            for (int r = 0; r < R; ++r) v += coeff[r] * basis[r * D + d];
            row[d] = v;
        }
    }

    // Queries: consecutive 4-token groups share strong contextual subspace with per-head projections
    std::vector<float> q_f32((size_t)cs.n_rows * cs.n_head * D);
    std::vector<float> w_f32((size_t)cs.n_rows * cs.n_head);
    std::vector<float> grp_dir(R);
    for (int r = 0; r < cs.n_rows; ++r) {
        if (r % 4 == 0) {
            for (int j = 0; j < R; ++j) grp_dir[j] = ndist(rng);
        }
        for (int h = 0; h < cs.n_head; ++h) {
            w_f32[(size_t)r * cs.n_head + h] = (1.0f / std::sqrt(float(D))) * (0.5f + 0.5f * ((h % 7) / 6.0f));
            float * qrow = q_f32.data() + ((size_t)r * cs.n_head + h) * D;
            const float h_bias = (h % 4 == 0) ? 1.2f : 0.7f;
            float h_coeff[R];
            for (int j = 0; j < R; ++j) {
                h_coeff[j] = h_bias * grp_dir[j] + 0.25f * ndist(rng);
            }
            for (int d = 0; d < D; ++d) {
                float v = 0.15f * ndist(rng);
                for (int j = 0; j < R; ++j) v += h_coeff[j] * basis[j * D + d];
                qrow[d] = v;
            }
        }
    }

    std::vector<int32_t> vis_vec(cs.n_rows);
    std::vector<float> m_f32;
    if (cs.use_i32_mask) {
        for (int r = 0; r < cs.n_rows; ++r) {
            vis_vec[r] = std::min(cs.n_kv, cs.n_visible_base + r);
        }
    } else {
        m_f32.resize((size_t)cs.n_rows * cs.n_kv);
        for (int r = 0; r < cs.n_rows; ++r) {
            const int vis = std::min(cs.n_kv, cs.n_visible_base + r);
            vis_vec[r] = vis;
            float * mrow = m_f32.data() + (size_t)r * cs.n_kv;
            for (int c = 0; c < cs.n_kv; ++c) {
                mrow[c] = (c < vis) ? (c < 4 ? 10.0f : 0.0f) : -INFINITY;
            }
        }
    }

    auto bench_mode = [&](int mode, std::vector<int32_t> & out_ids, int iters) -> double {
        // mode: 0 = exact, 1 = --dosa-pp (2-cluster float32), 2 = --dosa-pp-fast (1-vector 1-bit bitmap)
        set_env_str("ESE_INDEXER_DOSA_PP",      mode > 0  ? "1" : "0");
        set_env_str("ESE_INDEXER_DOSA_PP_FAST", mode == 2 ? "1" : "0");
        ggml_backend_t cuda = ggml_backend_cuda_init(dev, nullptr, nullptr);
        require(cuda != nullptr, "ggml_backend_cuda_init failed");

        ggml_context * ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
        require(ctx != nullptr, "ggml_init failed");

        ggml_tensor * k = ggml_new_tensor_2d(ctx, cs.k_type, D, cs.n_kv);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, cs.n_head, cs.n_rows);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cs.n_head, cs.n_rows);
        ggml_tensor * m = cs.use_i32_mask
            ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, cs.n_rows)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cs.n_kv, cs.n_rows);
        ggml_set_input(k);
        ggml_set_input(q);
        ggml_set_input(w);
        ggml_set_input(m);

        ggml_tensor * topk = ggml_indexer_topk(ctx, k, q, w, m, nullptr, GGML_UNARY_OP_RELU, cs.n_top_k, 0, false, nullptr);
        ggml_set_output(topk);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, topk);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        require(buf != nullptr, "CUDA alloc failed");

        if (cs.k_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> k_f16((size_t)cs.n_kv * D);
            ggml_fp32_to_fp16_row(k_f32.data(), k_f16.data(), (int64_t)k_f32.size());
            ggml_backend_tensor_set(k, k_f16.data(), 0, k_f16.size() * sizeof(ggml_fp16_t));
        } else {
            const size_t nb = ggml_nbytes(k);
            std::vector<uint8_t> k_q8(nb);
            ggml_quantize_chunk(cs.k_type, k_f32.data(), k_q8.data(), 0, cs.n_kv, D, nullptr, nullptr);
            ggml_backend_tensor_set(k, k_q8.data(), 0, nb);
        }
        ggml_backend_tensor_set(q, q_f32.data(), 0, q_f32.size() * sizeof(float));
        ggml_backend_tensor_set(w, w_f32.data(), 0, w_f32.size() * sizeof(float));
        if (cs.use_i32_mask) {
            ggml_backend_tensor_set(m, vis_vec.data(), 0, vis_vec.size() * sizeof(int32_t));
        } else {
            ggml_backend_tensor_set(m, m_f32.data(), 0, m_f32.size() * sizeof(float));
        }

        // Warmup (2 runs so CUDA Graph captures cleanly on this mode!)
        require(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS, "graph compute warmup 1 failed");
        require(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS, "graph compute warmup 2 failed");
        ggml_backend_synchronize(cuda);

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            require(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS, "graph compute failed");
        }
        ggml_backend_synchronize(cuda);
        const auto t1 = std::chrono::steady_clock::now();

        out_ids.resize((size_t)cs.n_rows * cs.n_top_k);
        ggml_backend_tensor_get(topk, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(cuda);
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
    };

    const int iters = (cs.n_rows == 1) ? 40 : 12;
    std::vector<int32_t> exact_ids, dosa_ids, fast_ids;
    const double ms_exact = bench_mode(0, exact_ids, iters);
    const double ms_dosa  = bench_mode(1, dosa_ids,  iters);
    const double ms_fast  = bench_mode(2, fast_ids,  iters);

    auto eval_recall = [&](const std::vector<int32_t> & cand_ids, const char * tag, double & out_min) -> double {
        double recall_sum = 0.0;
        double min_row_recall = 1.0;
        for (int r = 0; r < cs.n_rows; ++r) {
            const int vis = vis_vec[r];
            std::unordered_set<int32_t> exact_set, cand_set;
            exact_set.reserve(cs.n_top_k * 2);
            cand_set.reserve(cs.n_top_k * 2);
            for (int j = 0; j < cs.n_top_k; ++j) {
                const int32_t e = exact_ids[(size_t)r * cs.n_top_k + j];
                const int32_t d = cand_ids[(size_t)r * cs.n_top_k + j];
                require(d >= 0 && d < cs.n_kv, "DoSA++ emitted out-of-range index");
                if (vis >= cs.n_top_k) {
                    require(d < vis, "DoSA++ violated causal visibility mask!");
                }
                if (!cand_set.insert(d).second) {
                    std::fprintf(stderr, "FAIL (%s): duplicate top-K index %d on row %d\n", tag, d, r);
                    require(false, "DoSA++ emitted duplicate top-K index!");
                }
                exact_set.insert(e);
            }
            int hits = 0;
            for (int32_t d : cand_set) {
                if (exact_set.count(d)) ++hits;
            }
            const double rec = double(hits) / double(cs.n_top_k);
            recall_sum += rec;
            min_row_recall = std::min(min_row_recall, rec);
        }
        out_min = min_row_recall;
        return recall_sum / double(cs.n_rows);
    };

    double min_rec_dosa = 1.0, min_rec_fast = 1.0;
    const double mean_rec_dosa = eval_recall(dosa_ids, "dosa-pp",      min_rec_dosa);
    const double mean_rec_fast = eval_recall(fast_ids, "dosa-pp-fast", min_rec_fast);
    const double spd_dosa = ms_exact / std::max(1e-6, ms_dosa);
    const double spd_fast = ms_exact / std::max(1e-6, ms_fast);
    std::printf(
        "  [%-28s] K=%-4s n_kv=%-6d H=%-2d Q=%-3d topK=%-4d | exact=%6.3f ms | v1=%6.3f ms (%5.2fx, rec=%.4f) | fast=%6.3f ms (%5.2fx, rec=%.4f)\n",
        cs.name, ggml_type_name(cs.k_type), cs.n_kv, cs.n_head, cs.n_rows, cs.n_top_k,
        ms_exact, ms_dosa, spd_dosa, mean_rec_dosa, ms_fast, spd_fast, mean_rec_fast);
    if (mean_rec_dosa < cs.min_recall) {
        std::fprintf(stderr, "FAIL (dosa-pp): %s mean_recall %.4f < %.4f\n", cs.name, mean_rec_dosa, cs.min_recall);
        require(false, "DoSA++ Top-K recall below threshold");
    }
    const double min_fast = (cs.min_recall >= 1.0) ? 1.0 : std::max(0.985, cs.min_recall - 0.005);
    if (mean_rec_fast < min_fast) {
        std::fprintf(stderr, "FAIL (dosa-pp-fast): %s mean_recall %.4f < %.4f\n", cs.name, mean_rec_fast, min_fast);
        require(false, "DoSA++ Fast Top-K recall below threshold");
    }
}
#endif

int main() {
#ifndef GGML_USE_CUDA
    std::puts("DoSA++ indexer test: skipped (built without GGML_USE_CUDA)");
    return 0;
#else
    try {
        const int n_dev = ggml_backend_cuda_get_device_count();
        if (n_dev <= 0) {
            std::puts("DoSA++ indexer test: skipped (no CUDA device)");
            return 0;
        }
        int dev = 0;
        if (const char * e = std::getenv("ESE_TEST_CUDA_DEV")) {
            dev = std::atoi(e);
        }
        char dev_desc[256] = {};
        ggml_backend_cuda_get_device_description(dev, dev_desc, sizeof(dev_desc));
        std::printf("=== DoSA++ Sparse Indexer CUDA Test & Benchmark (CUDA%d: %s) ===\n",
                dev, dev_desc);

        set_env_str("ESE_INDEXER_DOSA_PP_MIN_KV", "16384");
        set_env_str("ESE_INDEXER_DOSA_PP_CAND_MULT", "3");
        set_env_str("ESE_INDEXER_DOSA_PP_DECODE", "0");

        const std::vector<CaseSpec> cases = {
            // DeepSeek-V3.2 / V4.1 (H=64, topK=2048): prefill Q=64 & Q=512 (-ub 512) + decode Q=1 safety!
            {"DSV3.2/V4.1 64K Q=64 Q8",    GGML_TYPE_Q8_0, false, 65536, 64,  64, 2048, 65472, 0.990},
            {"DSV3.2/V4.1 64K Q=512 Q8",   GGML_TYPE_Q8_0, true,  65536, 64, 512, 2048, 65024, 0.990},
            {"DSV3.2/V4.1 128K Q=64 Q8",   GGML_TYPE_Q8_0, true, 131072, 64,  64, 2048, 131008, 0.990},
            {"DSV3.2/V4.1 128K Q=512 Q8",  GGML_TYPE_Q8_0, true, 131072, 64, 512, 2048, 130560, 0.990},
            {"DSV3.2/V4.1 128K Q=512 F16", GGML_TYPE_F16,  true, 131072, 64, 512, 2048, 130560, 0.990},
            {"DSV3.2/V4.1 128K decode Q1", GGML_TYPE_Q8_0, true, 131072, 64,   1, 2048, 131072, 1.000},
            // GLM-5 (H=32, topK=2048)
            {"GLM-5 64K Q=512 Q8",         GGML_TYPE_Q8_0, true,  65536, 32, 512, 2048, 65024, 0.990},
            {"GLM-5 128K Q=512 Q8",        GGML_TYPE_Q8_0, true, 131072, 32, 512, 2048, 130560, 0.990},
            // Qwen4 QSA (H=4, block keys, 512K->32768 blocks, 1M->65536 blocks, topK=512)
            {"Qwen4 QSA 512K Q=512 Q8",    GGML_TYPE_Q8_0, true,  32768,  4, 512,  512, 32256, 0.990},
            {"Qwen4 QSA 1M Q=512 Q8",      GGML_TYPE_Q8_0, true,  65536,  4, 512,  512, 65024, 0.990},
            {"Qwen4 QSA 512K decode Q1",   GGML_TYPE_F16,  true,  32768,  4,   1,  512, 32768, 1.000},
        };

        for (const auto & cs : cases) {
            run_case(dev, cs);
        }
        set_env_str("ESE_INDEXER_DOSA_PP", "0");
        set_env_str("ESE_INDEXER_DOSA_PP_FAST", "0");
        std::puts("ALL DoSA++ SPARSE INDEXER TESTS PASSED!");
        return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "test-dosa-pp-indexer failed: %s\n", ex.what());
        return 1;
    }
#endif
}
