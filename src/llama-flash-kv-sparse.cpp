#include "llama-flash-kv-sparse.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ESE_SPARSE_HAS_X86_SIMD_DISPATCH 1
#else
#define ESE_SPARSE_HAS_X86_SIMD_DISPATCH 0
#endif

namespace llama_flash_kv {

namespace {

inline uint64_t now_us() {
    using namespace std::chrono;
    return (uint64_t) duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

#if ESE_SPARSE_HAS_X86_SIMD_DISPATCH
static bool cpu_supports_avx2_fma_f16c() {
    static const bool ok = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c");
    }();
    return ok;
}

__attribute__((target("avx2,fma,f16c")))
static void update_f16_minmax_avx2(
        const ggml_fp16_t * __restrict__ src16,
        ggml_fp16_t * __restrict__ h_min,
        ggml_fp16_t * __restrict__ h_max,
        uint32_t D) {
    uint32_t d = 0;
    for (; d + 7u < D; d += 8u) {
        const __m256 v  = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src16 + d)));
        const __m256 mn = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h_min + d)));
        const __m256 mx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h_max + d)));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(h_min + d), _mm256_cvtps_ph(_mm256_min_ps(v, mn), _MM_FROUND_TO_NEAREST_INT));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(h_max + d), _mm256_cvtps_ph(_mm256_max_ps(v, mx), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; d < D; ++d) {
        const float v  = ggml_fp16_to_fp32(src16[d]);
        const float mn = ggml_fp16_to_fp32(h_min[d]);
        const float mx = ggml_fp16_to_fp32(h_max[d]);
        if (v < mn) h_min[d] = src16[d];
        if (v > mx) h_max[d] = src16[d];
    }
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline float hsum8_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    return _mm_cvtss_f32(sum4);
}

__attribute__((target("avx2,fma,f16c")))
static void score_pages_avx2_range(
        const ggml_fp16_t * k_min_all,
        const ggml_fp16_t * k_max_all,
        const uint8_t * page_valid,
        size_t page_elems,
        uint32_t mid_begin,
        uint32_t mi_begin,
        uint32_t mi_end,
        uint32_t n_mid,
        uint32_t n_hq,
        uint32_t n_hkv,
        uint32_t gqa,
        uint32_t D,
        const float * q_pos,
        const float * q_neg,
        float * head_scores,
        float * local_head_max) {
    const uint32_t d_cap = D & ~7u;

    for (uint32_t mi = mi_begin; mi < mi_end; ++mi) {
        const uint32_t p = mid_begin + mi;
        if (!page_valid[p]) {
            for (uint32_t hq = 0; hq < n_hq; ++hq) {
                head_scores[(size_t) hq * n_mid + mi] = -std::numeric_limits<float>::infinity();
            }
            continue;
        }
        const ggml_fp16_t * pmin16 = k_min_all + (size_t) p * page_elems;
        const ggml_fp16_t * pmax16 = k_max_all + (size_t) p * page_elems;

        for (uint32_t hkv = 0; hkv < n_hkv; ++hkv) {
            const ggml_fp16_t * kmn16 = pmin16 + (size_t) hkv * D;
            const ggml_fp16_t * kmx16 = pmax16 + (size_t) hkv * D;
            const uint32_t hq_begin = hkv * gqa;
            const uint32_t hq_end   = std::min<uint32_t>(n_hq, hq_begin + gqa);

            // Process 4 GQA query heads simultaneously per FP16->FP32 descriptor load
            // (eliminates stack kmn_f/kmx_f spill & cuts K descriptor bandwidth 4x).
            uint32_t hq = hq_begin;
            for (; hq + 3u < hq_end; hq += 4u) {
                const float * qp0 = q_pos + (size_t) (hq + 0u) * D;
                const float * qn0 = q_neg + (size_t) (hq + 0u) * D;
                const float * qp1 = q_pos + (size_t) (hq + 1u) * D;
                const float * qn1 = q_neg + (size_t) (hq + 1u) * D;
                const float * qp2 = q_pos + (size_t) (hq + 2u) * D;
                const float * qn2 = q_neg + (size_t) (hq + 2u) * D;
                const float * qp3 = q_pos + (size_t) (hq + 3u) * D;
                const float * qn3 = q_neg + (size_t) (hq + 3u) * D;

                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();

                for (uint32_t d = 0; d < d_cap; d += 8u) {
                    const __m256 kmn = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kmn16 + d)));
                    const __m256 kmx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kmx16 + d)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0 + d), kmx, acc0);
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qn0 + d), kmn, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1 + d), kmx, acc1);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qn1 + d), kmn, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2 + d), kmx, acc2);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(qn2 + d), kmn, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3 + d), kmx, acc3);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(qn3 + d), kmn, acc3);
                }

                float d0 = hsum8_avx2(acc0);
                float d1 = hsum8_avx2(acc1);
                float d2 = hsum8_avx2(acc2);
                float d3 = hsum8_avx2(acc3);
                for (uint32_t dr = d_cap; dr < D; ++dr) {
                    const float kmx_s = ggml_fp16_to_fp32(kmx16[dr]);
                    const float kmn_s = ggml_fp16_to_fp32(kmn16[dr]);
                    d0 += qp0[dr] * kmx_s + qn0[dr] * kmn_s;
                    d1 += qp1[dr] * kmx_s + qn1[dr] * kmn_s;
                    d2 += qp2[dr] * kmx_s + qn2[dr] * kmn_s;
                    d3 += qp3[dr] * kmx_s + qn3[dr] * kmn_s;
                }
                head_scores[(size_t) (hq + 0u) * n_mid + mi] = d0;
                head_scores[(size_t) (hq + 1u) * n_mid + mi] = d1;
                head_scores[(size_t) (hq + 2u) * n_mid + mi] = d2;
                head_scores[(size_t) (hq + 3u) * n_mid + mi] = d3;
                if (d0 > local_head_max[hq + 0u]) local_head_max[hq + 0u] = d0;
                if (d1 > local_head_max[hq + 1u]) local_head_max[hq + 1u] = d1;
                if (d2 > local_head_max[hq + 2u]) local_head_max[hq + 2u] = d2;
                if (d3 > local_head_max[hq + 3u]) local_head_max[hq + 3u] = d3;
            }
            for (; hq < hq_end; ++hq) {
                const float * qp = q_pos + (size_t) hq * D;
                const float * qn = q_neg + (size_t) hq * D;
                __m256 acc0 = _mm256_setzero_ps();
                for (uint32_t d = 0; d < d_cap; d += 8u) {
                    const __m256 kmn = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kmn16 + d)));
                    const __m256 kmx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kmx16 + d)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d), kmx, acc0);
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qn + d), kmn, acc0);
                }
                float dot = hsum8_avx2(acc0);
                for (uint32_t dr = d_cap; dr < D; ++dr) {
                    dot += qp[dr] * ggml_fp16_to_fp32(kmx16[dr]) + qn[dr] * ggml_fp16_to_fp32(kmn16[dr]);
                }
                head_scores[(size_t) hq * n_mid + mi] = dot;
                if (dot > local_head_max[hq]) local_head_max[hq] = dot;
            }
        }
    }
}
#endif

} // namespace

struct sparse_page_index::score_pool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    const std::function<void(uint32_t, uint32_t)> * cur_fn = nullptr;
    uint32_t cur_n = 0;
    uint64_t gen = 0;
    uint32_t done_workers = 0;
    bool stop = false;

    explicit score_pool(uint32_t n_workers) {
        workers.reserve(n_workers);
        const uint32_t total = n_workers + 1u; // +1 for caller thread (index 0)
        for (uint32_t w = 0; w < n_workers; ++w) {
            workers.emplace_back([this, w, total]() {
                uint64_t my_gen = 0;
                while (true) {
                    const std::function<void(uint32_t, uint32_t)> * fn = nullptr;
                    uint32_t n = 0;
                    {
                        std::unique_lock<std::mutex> lock(mtx);
                        cv_start.wait(lock, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn     = cur_fn;
                        n      = cur_n;
                    }
                    const uint32_t tid   = w + 1u;
                    const uint32_t begin = (uint32_t) (((uint64_t) n * tid) / total);
                    const uint32_t end   = (uint32_t) (((uint64_t) n * (tid + 1u)) / total);
                    if (begin < end && fn != nullptr) {
                        (*fn)(begin, end);
                    }
                    {
                        std::lock_guard<std::mutex> lock(mtx);
                        ++done_workers;
                        if (done_workers == workers.size()) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    ~score_pool() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv_start.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run(uint32_t n_items, const std::function<void(uint32_t, uint32_t)> & fn) {
        if (n_items == 0) return;
        const uint32_t total = (uint32_t) workers.size() + 1u;
        if (workers.empty() || n_items < 2u) {
            fn(0u, n_items);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            cur_fn       = &fn;
            cur_n        = n_items;
            done_workers = 0;
            ++gen;
        }
        cv_start.notify_all();
        const uint32_t end0 = (uint32_t) (((uint64_t) n_items) / total);
        if (end0 > 0u) {
            fn(0u, end0);
        }
        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [&]() { return done_workers == workers.size(); });
    }
};

void sparse_page_index::ensure_score_pool() {
    if (pool_ != nullptr) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t n_threads = std::min<uint32_t>(8u, std::max<uint32_t>(1u, hw > 2u ? hw / 2u : hw));
    if (n_threads > 1u) {
        pool_ = new score_pool(n_threads - 1u);
    }
}

void sparse_page_index::parallel_for(uint32_t n_items, const std::function<void(uint32_t, uint32_t)> & fn) {
    if (n_items == 0) return;
    ensure_score_pool();
    if (pool_ != nullptr && n_items >= 4u) {
        pool_->run(n_items, fn);
    } else {
        fn(0u, n_items);
    }
}

void sparse_page_index::compute_page_partition(
        uint32_t top_k_pages,
        uint32_t & out_sink_pages,
        uint32_t & out_recent_pages) {
    if (top_k_pages <= 2u) {
        out_sink_pages   = top_k_pages >= 2u ? 1u : 0u;
        out_recent_pages = 1u;
        return;
    }
    out_sink_pages   = std::min<uint32_t>(4u, std::max<uint32_t>(1u, top_k_pages / 8u));
    out_recent_pages = std::min<uint32_t>(16u, std::max<uint32_t>(2u, top_k_pages / 4u));
    if (out_sink_pages + out_recent_pages >= top_k_pages) {
        out_sink_pages   = 1u;
        out_recent_pages = std::max<uint32_t>(1u, top_k_pages - 2u);
    }
}

sparse_page_index::sparse_page_index(
        uint32_t page_tokens,
        uint32_t default_top_k_pages,
        const std::vector<sparse_layer_config> & layers)
    : page_tokens_(std::max<uint32_t>(1u, page_tokens)),
      default_top_k_pages_(default_top_k_pages) {
    static std::once_flag ggml_tables_once;
    std::call_once(ggml_tables_once, []() {
        ggml_init_params p = { 0, nullptr, true };
        if (ggml_context * c = ggml_init(p)) {
            ggml_free(c);
        }
    });
    int32_t max_il = -1;
    for (const auto & cfg : layers) {
        max_il = std::max(max_il, cfg.layer_idx);
    }
    if (max_il >= 0) {
        layer_to_entry_.assign((size_t) max_il + 1u, -1);
    }
    layers_.reserve(layers.size());
    for (const auto & cfg : layers) {
        if (cfg.layer_idx < 0 || cfg.n_head_kv == 0 || cfg.head_dim_k == 0 || cfg.n_rows == 0) {
            continue;
        }
        layer_index li;
        li.cfg          = cfg;
        li.n_pages      = (cfg.n_rows + page_tokens_ - 1u) / page_tokens_;
        li.page_elems   = (size_t) cfg.n_head_kv * (size_t) cfg.head_dim_k;
        li.k_head_bytes = ggml_row_size(cfg.k_type, cfg.head_dim_k_alloc);
        const size_t total_elems = (size_t) li.n_pages * li.page_elems;
        li.k_min.assign(total_elems, ggml_fp32_to_fp16(0.0f));
        li.k_max.assign(total_elems, ggml_fp32_to_fp16(0.0f));
        li.page_valid.assign(li.n_pages, 0);
        descriptor_bytes_ += 2u * total_elems * sizeof(ggml_fp16_t) + li.n_pages;
        layer_to_entry_[(size_t) cfg.layer_idx] = (int32_t) layers_.size();
        layers_.push_back(std::move(li));
    }
}

sparse_page_index::~sparse_page_index() {
    wait_pending_updates();
    delete pool_;
    pool_ = nullptr;
}

int32_t sparse_page_index::find_entry(int32_t layer_idx) const {
    if (layer_idx < 0 || (size_t) layer_idx >= layer_to_entry_.size()) {
        return -1;
    }
    return layer_to_entry_[(size_t) layer_idx];
}

bool sparse_page_index::has_layer(int32_t layer_idx) const {
    return find_entry(layer_idx) >= 0;
}

void sparse_page_index::begin_pass(std::vector<sparse_step_plan> steps) {
    wait_pending_updates();
    std::lock_guard<std::mutex> lock(mtx_);
    pass_steps_ = std::move(steps);
    int32_t n_pending = 0;
    for (const auto & st : pass_steps_) {
        if (st.write_n_rows > 0 && st.host_k != nullptr && find_entry(st.layer_idx) >= 0) {
            ++n_pending;
        }
    }
    pending_updates_ = n_pending;
}

void sparse_page_index::wait_pending_updates() {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_done_.wait(lock, [this]() { return pending_updates_ <= 0; });
}

void sparse_page_index::abort_pass() {
    std::lock_guard<std::mutex> lock(mtx_);
    pending_updates_ = 0;
    pass_steps_.clear();
    cv_done_.notify_all();
}

void sparse_page_index::clear_all() {
    wait_pending_updates();
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto & li : layers_) {
        std::fill(li.page_valid.begin(), li.page_valid.end(), 0);
    }
}

void sparse_page_index::update_layer_rows(
        layer_index & li,
        const void * host_k,
        uint32_t row_start,
        uint32_t n_rows,
        uint32_t base_row_offset) {
    if (!host_k || n_rows == 0) {
        return;
    }
    const uint64_t t0 = now_us();
    const auto & cfg = li.cfg;
    const uint32_t row_end = std::min<uint32_t>(cfg.n_rows, row_start + n_rows);
    const ggml_type_traits_t traits = ggml_internal_get_type_traits(cfg.k_type);
    const bool is_f16 = (cfg.k_type == GGML_TYPE_F16);
    const bool is_f32 = (cfg.k_type == GGML_TYPE_F32);
    if (!is_f16 && !is_f32 && !traits.to_float) {
        return;
    }

    if (scratch_dequant_.size() < cfg.head_dim_k_alloc) {
        scratch_dequant_.resize(cfg.head_dim_k_alloc);
    }

    const uint8_t * base = static_cast<const uint8_t *>(host_k);
    for (uint32_t r = row_start; r < row_end; ++r) {
        const uint32_t p = r / page_tokens_;
        const bool reset_page = (li.page_valid[p] == 0) || ((r % page_tokens_) == 0);
        ggml_fp16_t * p_min = li.k_min.data() + (size_t) p * li.page_elems;
        ggml_fp16_t * p_max = li.k_max.data() + (size_t) p * li.page_elems;
        const uint8_t * row_ptr = base + (size_t) (r - base_row_offset) * cfg.k_row_bytes;

        for (uint32_t h = 0; h < cfg.n_head_kv; ++h) {
            const uint8_t * head_ptr = row_ptr + (size_t) h * li.k_head_bytes;
            ggml_fp16_t * h_min = p_min + (size_t) h * cfg.head_dim_k;
            ggml_fp16_t * h_max = p_max + (size_t) h * cfg.head_dim_k;

            if (is_f16) {
                const ggml_fp16_t * src16 = reinterpret_cast<const ggml_fp16_t *>(head_ptr);
                if (reset_page) {
                    std::memcpy(h_min, src16, (size_t) cfg.head_dim_k * sizeof(ggml_fp16_t));
                    std::memcpy(h_max, src16, (size_t) cfg.head_dim_k * sizeof(ggml_fp16_t));
                } else {
#if ESE_SPARSE_HAS_X86_SIMD_DISPATCH
                    if (cpu_supports_avx2_fma_f16c()) {
                        update_f16_minmax_avx2(src16, h_min, h_max, cfg.head_dim_k);
                    } else
#endif
                    {
                        for (uint32_t d = 0; d < cfg.head_dim_k; ++d) {
                            const float v  = ggml_fp16_to_fp32(src16[d]);
                            const float mn = ggml_fp16_to_fp32(h_min[d]);
                            const float mx = ggml_fp16_to_fp32(h_max[d]);
                            if (v < mn) h_min[d] = src16[d];
                            if (v > mx) h_max[d] = src16[d];
                        }
                    }
                }
            } else {
                const float * vals = nullptr;
                if (is_f32) {
                    vals = reinterpret_cast<const float *>(head_ptr);
                } else {
                    traits.to_float(head_ptr, scratch_dequant_.data(), (int64_t) cfg.head_dim_k_alloc);
                    vals = scratch_dequant_.data();
                }
                if (reset_page) {
                    for (uint32_t d = 0; d < cfg.head_dim_k; ++d) {
                        const ggml_fp16_t hval = ggml_fp32_to_fp16(vals[d]);
                        h_min[d] = hval;
                        h_max[d] = hval;
                    }
                } else {
                    for (uint32_t d = 0; d < cfg.head_dim_k; ++d) {
                        const float v  = vals[d];
                        const float mn = ggml_fp16_to_fp32(h_min[d]);
                        const float mx = ggml_fp16_to_fp32(h_max[d]);
                        if (v < mn) h_min[d] = ggml_fp32_to_fp16(v);
                        if (v > mx) h_max[d] = ggml_fp32_to_fp16(v);
                    }
                }
            }
        }
        li.page_valid[p] = 1;
    }
    stat_update_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
}

void sparse_page_index::rebuild_rows(int32_t layer_idx, const void * host_k, uint32_t row_start, uint32_t n_rows) {
    wait_pending_updates();
    const int32_t entry = find_entry(layer_idx);
    if (entry < 0 || !host_k || n_rows == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    layer_index & li = layers_[(size_t) entry];
    // Mark full pages overlapped from their first row cleanly.
    const uint32_t first_p = row_start / page_tokens_;
    const uint32_t last_p  = std::min<uint32_t>(li.n_pages - 1u, (row_start + n_rows - 1u) / page_tokens_);
    const uint32_t aligned_start = first_p * page_tokens_;
    const uint32_t aligned_end   = std::min<uint32_t>(li.cfg.n_rows, std::max<uint32_t>(row_start + n_rows, (last_p + 1u) * page_tokens_));
    for (uint32_t p = first_p; p <= last_p; ++p) {
        li.page_valid[p] = 0;
    }
    update_layer_rows(li, host_k, aligned_start, std::min<uint32_t>(row_start + n_rows, aligned_end) - aligned_start, 0u);
}

void sparse_page_index::invalidate_pages(int32_t layer_idx, uint32_t first_page, uint32_t last_page) {
    const int32_t entry = find_entry(layer_idx);
    if (entry < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    layer_index & li = layers_[(size_t) entry];
    if (li.n_pages == 0 || first_page >= li.n_pages) {
        return;
    }
    const uint32_t p_end = std::min<uint32_t>(li.n_pages - 1u, last_page);
    for (uint32_t p = first_page; p <= p_end; ++p) {
        li.page_valid[p] = 0;
    }
}

void sparse_page_index::update_rows_external(
        int32_t layer_idx,
        const void * k_ptr,
        uint32_t row_start,
        uint32_t n_rows,
        uint32_t base_row_offset) {
    const int32_t entry = find_entry(layer_idx);
    if (entry < 0 || !k_ptr || n_rows == 0 || row_start < base_row_offset) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    update_layer_rows(layers_[(size_t) entry], k_ptr, row_start, n_rows, base_row_offset);
}

bool sparse_page_index::get_layer_descriptors(
        int32_t layer_idx,
        const ggml_fp16_t ** out_k_min,
        const ggml_fp16_t ** out_k_max,
        const uint8_t ** out_page_valid,
        uint32_t * out_n_pages) const {
    const int32_t entry = find_entry(layer_idx);
    if (entry < 0) {
        return false;
    }
    const layer_index & li = layers_[(size_t) entry];
    if (out_k_min)      *out_k_min      = li.k_min.data();
    if (out_k_max)      *out_k_max      = li.k_max.data();
    if (out_page_valid) *out_page_valid = li.page_valid.data();
    if (out_n_pages)    *out_n_pages    = li.n_pages;
    return true;
}

void sparse_page_index::on_d2h_done(int32_t step_idx) {
    sparse_step_plan st;
    int32_t entry = -1;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (step_idx < 0 || (size_t) step_idx >= pass_steps_.size()) {
            return;
        }
        st = pass_steps_[(size_t) step_idx];
        entry = find_entry(st.layer_idx);
    }
    if (entry >= 0 && st.write_n_rows > 0 && st.host_k != nullptr) {
        update_layer_rows(layers_[(size_t) entry], st.host_k, st.write_row, st.write_n_rows);
    }
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (pending_updates_ > 0) {
            --pending_updates_;
        }
        if (pending_updates_ <= 0) {
            cv_done_.notify_all();
        }
    }
}

void sparse_page_index::select_pages_for_query(
        int32_t layer_idx,
        const void * q_host,
        size_t q_nbytes,
        uint32_t total_pages,
        uint32_t top_k_pages,
        uint32_t sink_pages,
        uint32_t recent_pages,
        std::vector<uint32_t> & out_selected_pages) {
    const uint64_t t0 = now_us();
    const int32_t entry = find_entry(layer_idx);
    out_selected_pages.clear();
    if (entry < 0) {
        return;
    }
    const layer_index & li = layers_[(size_t) entry];
    const auto & cfg = li.cfg;

    const uint32_t D        = cfg.head_dim_k;
    const uint32_t n_hq     = cfg.n_head_q;
    const uint32_t n_hkv    = cfg.n_head_kv;
    const uint32_t gqa      = std::max<uint32_t>(1u, n_hq / n_hkv);
    const size_t   q_elems  = (size_t) n_hq * (size_t) D;
    const float *  q_ptr    = static_cast<const float *>(q_host);

    const uint32_t k_budget = top_k_pages;
    const uint32_t mid_begin = sink_pages;
    const uint32_t mid_end   = total_pages > recent_pages ? (total_pages - recent_pages) : mid_begin;
    const uint32_t k_mid     = (k_budget > sink_pages + recent_pages) ? (k_budget - sink_pages - recent_pages) : 0u;

    out_selected_pages.reserve(k_budget);

    for (uint32_t p = 0; p < sink_pages && p < total_pages; ++p) {
        out_selected_pages.push_back(p);
    }

    if (k_mid > 0 && mid_end > mid_begin && q_ptr != nullptr && q_nbytes >= q_elems * sizeof(float)) {
        // Variance-damped Quest bounding-box scoring:
        //   score(q, page) = <q, (k_max+k_min)/2> + beta * <|q|, (k_max-k_min)/2>
        //                  = q_hi * k_max + q_lo * k_min
        // Pure Quest (beta=1.0) over-weights high-variance filler pages across D=256 dims;
        // beta=0.5 preserves single-token needle recall while halving box-width false positives,
        // using the exact same FMA kernel with zero extra memory or compute.
        constexpr float k_quest_beta = 0.5f;
        constexpr float k_w_hi = 0.5f + 0.5f * k_quest_beta;
        constexpr float k_w_lo = 0.5f - 0.5f * k_quest_beta;
        scratch_q_pos_.resize(q_elems);
        scratch_q_neg_.resize(q_elems);
        for (size_t i = 0; i < q_elems; ++i) {
            const float v = q_ptr[i];
            scratch_q_pos_[i] = v >= 0.0f ? (k_w_hi * v) : (k_w_lo * v);
            scratch_q_neg_[i] = v >= 0.0f ? (k_w_lo * v) : (k_w_hi * v);
        }

        const uint32_t n_mid = mid_end - mid_begin;
        scratch_kmin_.resize((size_t) n_hq * (size_t) n_mid);
        scratch_kmax_.assign(n_hq, -std::numeric_limits<float>::infinity());
        float * head_scores = scratch_kmin_.data();
        float * head_max    = scratch_kmax_.data();

        std::mutex max_mtx;
        auto score_range = [&](uint32_t mi_begin, uint32_t mi_end) {
            std::vector<float> local_max(n_hq, -std::numeric_limits<float>::infinity());
#if ESE_SPARSE_HAS_X86_SIMD_DISPATCH
            if (cpu_supports_avx2_fma_f16c()) {
                score_pages_avx2_range(
                        li.k_min.data(), li.k_max.data(), li.page_valid.data(),
                        li.page_elems, mid_begin, mi_begin, mi_end, n_mid, n_hq, n_hkv, gqa, D,
                        scratch_q_pos_.data(), scratch_q_neg_.data(),
                        head_scores, local_max.data());
            } else
#endif
            {
                float kmn_s[1024];
                float kmx_s[1024];
                const uint32_t d_cap = D <= 1024u ? D : 1024u;
                for (uint32_t mi = mi_begin; mi < mi_end; ++mi) {
                    const uint32_t p = mid_begin + mi;
                    if (!li.page_valid[p]) {
                        for (uint32_t hq = 0; hq < n_hq; ++hq) {
                            head_scores[(size_t) hq * n_mid + mi] = -std::numeric_limits<float>::infinity();
                        }
                        continue;
                    }
                    const ggml_fp16_t * pmin16 = li.k_min.data() + (size_t) p * li.page_elems;
                    const ggml_fp16_t * pmax16 = li.k_max.data() + (size_t) p * li.page_elems;

                    for (uint32_t hkv = 0; hkv < n_hkv; ++hkv) {
                        const ggml_fp16_t * kmn16 = pmin16 + (size_t) hkv * D;
                        const ggml_fp16_t * kmx16 = pmax16 + (size_t) hkv * D;
                        const uint32_t hq_begin = hkv * gqa;
                        const uint32_t hq_end   = std::min<uint32_t>(n_hq, hq_begin + gqa);
                        ggml_fp16_to_fp32_row(kmn16, kmn_s, (int64_t) d_cap);
                        ggml_fp16_to_fp32_row(kmx16, kmx_s, (int64_t) d_cap);
                        for (uint32_t hq = hq_begin; hq < hq_end; ++hq) {
                            const float * qp = scratch_q_pos_.data() + (size_t) hq * D;
                            const float * qn = scratch_q_neg_.data() + (size_t) hq * D;
                            float dot = 0.0f;
                            for (uint32_t d = 0; d < d_cap; ++d) {
                                dot += qp[d] * kmx_s[d] + qn[d] * kmn_s[d];
                            }
                            for (uint32_t d = d_cap; d < D; ++d) {
                                dot += qp[d] * ggml_fp16_to_fp32(kmx16[d]) + qn[d] * ggml_fp16_to_fp32(kmn16[d]);
                            }
                            head_scores[(size_t) hq * n_mid + mi] = dot;
                            if (dot > local_max[hq]) local_max[hq] = dot;
                        }
                    }
                }
            }
            std::lock_guard<std::mutex> lock(max_mtx);
            for (uint32_t hq = 0; hq < n_hq; ++hq) {
                if (local_max[hq] > head_max[hq]) head_max[hq] = local_max[hq];
            }
        };

        if (n_mid >= 256u) {
            parallel_for(n_mid, score_range);
        } else {
            score_range(0u, n_mid);
        }

        const uint32_t take = std::min<uint32_t>(k_mid, n_mid);
        if (take >= n_mid) {
            for (uint32_t mi = 0; mi < n_mid; ++mi) {
                out_selected_pages.push_back(mid_begin + mi);
            }
        } else {
            const uint32_t per_head_r = std::min<uint32_t>(
                    n_mid,
                    std::min<uint32_t>(take, std::max<uint32_t>(8u, 3u * ((take + n_hq - 1u) / n_hq) + 4u)));
            scratch_head_top_.resize((size_t) n_hq * (size_t) per_head_r);
            scratch_head_order_.resize(n_hq);
            std::vector<float> head_sharp(n_hq, -std::numeric_limits<float>::infinity());

            auto rank_heads = [&](uint32_t hq_begin, uint32_t hq_end) {
                std::vector<std::pair<float, uint32_t>> local_scores(n_mid);
                auto cmp = [](const auto & a, const auto & b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                };
                for (uint32_t hq = hq_begin; hq < hq_end; ++hq) {
                    scratch_head_order_[hq] = hq;
                    const float m_h = head_max[hq];
                    const float * hs = head_scores + (size_t) hq * n_mid;
                    double sum_valid = 0.0;
                    uint32_t n_valid = 0;
                    for (uint32_t mi = 0; mi < n_mid; ++mi) {
                        const float v = hs[mi];
                        local_scores[mi] = { v, mi };
                        if (std::isfinite(v)) {
                            sum_valid += v;
                            ++n_valid;
                        }
                    }
                    if (n_valid > 0 && std::isfinite(m_h)) {
                        head_sharp[hq] = m_h - (float) (sum_valid / (double) n_valid);
                    }
                    if (per_head_r < n_mid) {
                        std::nth_element(local_scores.begin(), local_scores.begin() + per_head_r,
                                         local_scores.end(), cmp);
                    }
                    std::sort(local_scores.begin(), local_scores.begin() + per_head_r, cmp);
                    uint32_t * dst_top = scratch_head_top_.data() + (size_t) hq * per_head_r;
                    for (uint32_t r = 0; r < per_head_r; ++r) {
                        dst_top[r] = local_scores[r].second;
                    }
                }
            };

            if (n_mid >= 256u && n_hq >= 4u) {
                parallel_for(n_hq, rank_heads);
            } else {
                rank_heads(0u, n_hq);
            }

            std::sort(scratch_head_order_.begin(), scratch_head_order_.end(),
                      [&head_sharp](uint32_t a, uint32_t b) {
                          return head_sharp[a] > head_sharp[b] || (head_sharp[a] == head_sharp[b] && a < b);
                      });

            scratch_chosen_.assign(n_mid, 0);
            uint32_t picked = 0;
            for (uint32_t r = 0; r < per_head_r && picked < take; ++r) {
                for (uint32_t hi = 0; hi < n_hq && picked < take; ++hi) {
                    const uint32_t hq = scratch_head_order_[hi];
                    const uint32_t mi = scratch_head_top_[(size_t) hq * per_head_r + r];
                    if (!scratch_chosen_[mi]) {
                        scratch_chosen_[mi] = 1;
                        out_selected_pages.push_back(mid_begin + mi);
                        ++picked;
                    }
                }
            }

            if (picked < take) {
                const uint32_t rem = take - picked;
                scratch_scores_.clear();
                scratch_scores_.reserve(n_mid - picked);
                for (uint32_t mi = 0; mi < n_mid; ++mi) {
                    if (scratch_chosen_[mi]) continue;
                    float best = -std::numeric_limits<float>::infinity();
                    for (uint32_t hq = 0; hq < n_hq; ++hq) {
                        const float m_h = head_max[hq];
                        if (!std::isfinite(m_h)) continue;
                        const float diff = head_scores[(size_t) hq * n_mid + mi] - m_h;
                        if (diff > best) best = diff;
                    }
                    scratch_scores_.push_back({ best, mi });
                }
                if (rem < scratch_scores_.size()) {
                    std::nth_element(scratch_scores_.begin(), scratch_scores_.begin() + rem,
                                     scratch_scores_.end(),
                                     [](const auto & a, const auto & b) {
                                         return a.first > b.first || (a.first == b.first && a.second < b.second);
                                     });
                }
                const uint32_t n_fill = std::min<uint32_t>(rem, (uint32_t) scratch_scores_.size());
                for (uint32_t i = 0; i < n_fill; ++i) {
                    out_selected_pages.push_back(mid_begin + scratch_scores_[i].second);
                }
            }
        }
    }

    for (uint32_t p = mid_end; p < total_pages; ++p) {
        out_selected_pages.push_back(p);
    }

    std::sort(out_selected_pages.begin(), out_selected_pages.end());

    stat_sparse_steps_.fetch_add(1, std::memory_order_relaxed);
    stat_pages_possible_.fetch_add(total_pages, std::memory_order_relaxed);
    stat_pages_selected_.fetch_add(out_selected_pages.size(), std::memory_order_relaxed);
    stat_score_us_.fetch_add(now_us() - t0, std::memory_order_relaxed);
}

void sparse_page_index::select_sparse(
        int32_t step_idx,
        const void * q_host,
        size_t q_nbytes,
        void ** out_host_k,
        void ** out_host_v,
        struct ggml_flash_kv_copy_span * out_k_spans,
        int32_t * out_n_k_spans,
        struct ggml_flash_kv_copy_span * out_v_spans,
        int32_t * out_n_v_spans,
        int32_t max_spans) {
    const sparse_step_plan & st = pass_steps_[(size_t) step_idx];
    const int32_t entry = find_entry(st.layer_idx);
    const layer_index & li = layers_[(size_t) entry];
    const auto & cfg = li.cfg;

    if (out_host_k) *out_host_k = st.host_k;
    if (out_host_v) *out_host_v = st.host_v;

    select_pages_for_query(
            st.layer_idx, q_host, q_nbytes,
            st.total_pages, st.top_k_pages, st.sink_pages, st.recent_pages,
            scratch_selected_);

    // Emit coalesced H2D spans for all prior rows in the selected pages (strictly excluding write_row
    // in the final page, which k_cpy/v_cpy writes directly into compact_store_head!).
    int32_t nk = 0;
    int32_t nv = 0;
    const uint32_t n_sel = (uint32_t) scratch_selected_.size();
    const uint32_t last_page_prior_rows = st.write_row % page_tokens_;

    uint32_t i = 0;
    while (i < n_sel) {
        const uint32_t dst_start_page = i;
        const uint32_t src_start_page = scratch_selected_[i];
        uint32_t run_end = i + 1;
        while (run_end < n_sel && scratch_selected_[run_end] == src_start_page + (run_end - i)) {
            ++run_end;
        }
        uint32_t n_rows = (run_end - i) * page_tokens_;
        if (run_end == n_sel) {
            // Final page holds `last_page_prior_rows` prior rows before `write_row`.
            n_rows = (run_end - i - 1u) * page_tokens_ + last_page_prior_rows;
        }
        if (n_rows > 0) {
            const size_t dst_row = (size_t) dst_start_page * page_tokens_;
            const size_t src_row = (size_t) src_start_page * page_tokens_;
            if (cfg.k_row_bytes > 0 && nk < max_spans) {
                out_k_spans[nk++] = { dst_row * cfg.k_row_bytes, src_row * cfg.k_row_bytes, (size_t) n_rows * cfg.k_row_bytes };
            }
            if (cfg.v_row_bytes > 0 && nv < max_spans) {
                out_v_spans[nv++] = { dst_row * cfg.v_row_bytes, src_row * cfg.v_row_bytes, (size_t) n_rows * cfg.v_row_bytes };
            }
        }
        i = run_end;
    }

    if (out_n_k_spans) *out_n_k_spans = nk;
    if (out_n_v_spans) *out_n_v_spans = nv;

    stat_spans_emitted_.fetch_add((uint64_t) nk, std::memory_order_relaxed);
}

void sparse_page_index::c_on_d2h_done(void * user_data, int32_t step_idx) {
    static_cast<sparse_page_index *>(user_data)->on_d2h_done(step_idx);
}

void sparse_page_index::c_select_sparse(
        void * user_data,
        int32_t step_idx,
        const void * q_host,
        size_t q_nbytes,
        void ** out_host_k,
        void ** out_host_v,
        struct ggml_flash_kv_copy_span * out_k_spans,
        int32_t * out_n_k_spans,
        struct ggml_flash_kv_copy_span * out_v_spans,
        int32_t * out_n_v_spans,
        int32_t max_spans) {
    static_cast<sparse_page_index *>(user_data)->select_sparse(
            step_idx, q_host, q_nbytes, out_host_k, out_host_v,
            out_k_spans, out_n_k_spans, out_v_spans, out_n_v_spans, max_spans);
}

sparse_stats sparse_page_index::stats() const {
    sparse_stats out;
    out.sparse_steps         = stat_sparse_steps_.load(std::memory_order_relaxed);
    out.total_pages_possible = stat_pages_possible_.load(std::memory_order_relaxed);
    out.total_pages_selected = stat_pages_selected_.load(std::memory_order_relaxed);
    out.total_spans_emitted  = stat_spans_emitted_.load(std::memory_order_relaxed);
    out.score_us             = stat_score_us_.load(std::memory_order_relaxed);
    out.update_us            = stat_update_us_.load(std::memory_order_relaxed);
    out.descriptor_bytes     = descriptor_bytes_;
    return out;
}

} // namespace llama_flash_kv
