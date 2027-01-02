#include "server-context.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"

#include "common.h"
#include "resource-planner.h"
#include "llama.h"
#include "llama-spec-features.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <iostream>
#include <regex>
#include <exception>
#include <cstdlib>
#include <map>
#include <set>
#include <string_view>
#include <thread>

static bool server_read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

static bool server_resource_rebalance_fail_at(std::string_view boundary) noexcept {
    const char * requested = std::getenv("ESE_RESOURCE_REBALANCE_FAIL_STAGE");
    static std::atomic<bool> consumed{false};
    if (requested == nullptr || requested[0] == '\0') {
        consumed.store(false, std::memory_order_relaxed);
        return false;
    }
    if (std::string_view(requested) != boundary) {
        return false;
    }
    bool expected = false;
    return consumed.compare_exchange_strong(
            expected, true, std::memory_order_relaxed);
}

// The HTTP calculation precedes task dispatch. Recheck its tracked fixed
// allocation floors on the owner thread before any replacement is prepared.
static bool server_resource_memory_within_limits(
        const llama_context * ctx, const json & limits, const json & host_limits) {
    std::map<int32_t, common_resource_device_memory> observed;
    common_resource_host_memory host;
    for (const auto & limit : limits) {
        const int32_t id = limit.at("id").get<int32_t>();
        if (id < 0 || !observed.emplace(id, common_resource_device_memory{id, 0, 0}).second) return false;
    }
    uint32_t count = 0;
    if (!llama_resource_get_memory_pools(ctx, nullptr, 0, &count)) return false;
    std::vector<llama_resource_memory_pool> pools(count);
    if (!llama_resource_get_memory_pools(ctx, pools.data(), count, &count)) return false;
    for (const auto & pool : pools) {
        int32_t id = -2;
        if (!llama_resource_backend_device_id(ctx, pool.backend_id, &id)) return false;
        if (id < 0) {
            uint64_t * total = nullptr;
            switch (pool.category) {
                case LLAMA_RESOURCE_MEMORY_WEIGHTS: total = &host.weights_bytes; break;
                case LLAMA_RESOURCE_MEMORY_PLE_CACHE: total = &host.ple_cache_bytes; break;
                case LLAMA_RESOURCE_MEMORY_GRAPH:
                case LLAMA_RESOURCE_MEMORY_CHECKPOINT:
                case LLAMA_RESOURCE_MEMORY_OUTPUT:
                case LLAMA_RESOURCE_MEMORY_HOST_METADATA:
                case LLAMA_RESOURCE_MEMORY_HOST_JOURNAL:
                case LLAMA_RESOURCE_MEMORY_HANDOFF:
                case LLAMA_RESOURCE_MEMORY_PLE_STAGING: total = &host.fixed_bytes; break;
                default: break;
            }
            if (total && pool.bytes > UINT64_MAX - *total) return false;
            if (total) *total += pool.bytes;
            continue;
        }
        const auto device = observed.find(id);
        if (device == observed.end()) return false;
        uint64_t * total = nullptr;
        switch (pool.category) {
            case LLAMA_RESOURCE_MEMORY_WEIGHTS: total = &device->second.weights_bytes; break;
            case LLAMA_RESOURCE_MEMORY_GRAPH:
            case LLAMA_RESOURCE_MEMORY_CUDA_POOL:
            case LLAMA_RESOURCE_MEMORY_CHECKPOINT:
            case LLAMA_RESOURCE_MEMORY_OUTPUT:
            case LLAMA_RESOURCE_MEMORY_HANDOFF: total = &device->second.fixed_bytes; break;
            default: break;
        }
        if (total && pool.bytes > UINT64_MAX - *total) return false;
        if (total) *total += pool.bytes;
    }
    for (const auto & limit : limits) {
        const auto & actual = observed.at(limit.at("id").get<int32_t>());
        if (actual.weights_bytes > limit.at("weights_bytes").get<uint64_t>() ||
            actual.fixed_bytes > limit.at("fixed_bytes").get<uint64_t>()) return false;
    }
    return host.weights_bytes <= host_limits.at("weights_bytes").get<uint64_t>() &&
        host.fixed_bytes <= host_limits.at("fixed_bytes").get<uint64_t>() &&
        host.ple_cache_bytes <= host_limits.at("ple_cache_bytes").get<uint64_t>();
}

struct server_mmproj_residency_transaction {
    mtmd_context * offside = nullptr;
    bool published = false;
    bool finalized = false;
};

static json server_kv_preparation_memory(const llama_context * ctx, uint32_t target) {
    llama_kv_preparation_memory memory = {};
    if (!llama_kv_cache_resize_memory(ctx, target, &memory, nullptr, 0)) return nullptr;
    std::vector<llama_kv_preparation_device> devices(memory.device_count);
    if (!llama_kv_cache_resize_memory(ctx, target, &memory, devices.data(), devices.size())) return nullptr;
    json rows = json::array();
    for (const auto & device : devices) rows.push_back({{"id", device.device_id}, {"kv_bytes", device.kv_bytes}});
    return {{"context", target}, {"host_metadata_bytes", memory.host_metadata_bytes},
            {"host_staging_bytes", memory.host_staging_bytes}, {"devices", std::move(rows)}};
}

static json server_kv_current_memory(const llama_context * ctx) {
    uint32_t count = 0;
    if (!llama_resource_get_memory_pools(ctx, nullptr, 0, &count)) return nullptr;
    std::vector<llama_resource_memory_pool> pools(count);
    if (!llama_resource_get_memory_pools(ctx, pools.data(), count, &count)) return nullptr;
    std::map<int32_t, uint64_t> bytes;
    for (const auto & pool : pools) {
        if (pool.category != LLAMA_RESOURCE_MEMORY_KV) continue;
        int32_t id = -2;
        if (!llama_resource_backend_device_id(ctx, pool.backend_id, &id) || pool.bytes > UINT64_MAX-bytes[id]) return nullptr;
        bytes[id] += pool.bytes;
    }
    json rows = json::array();
    for (const auto & item : bytes) rows.push_back({{"id", item.first}, {"kv_bytes", item.second}});
    return rows;
}

struct server_mtp_residency_transaction {
    std::vector<common_speculative_mtp_transaction_t> slots;
    bool published = false;
    bool finalized = false;

    ~server_mtp_residency_transaction() noexcept {
        for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
            common_speculative_mtp_transaction_free(*it);
        }
    }
};

static void server_complete_transient_lease_group(
        common_transient_module_manager * manager,
        const std::shared_ptr<server_transient_lease_group> & group,
        bool commit) noexcept;

static void server_send_transient_rpc_error(
        server_response & responses,
        const server_task & task,
        const std::string & message) {
    server_task_result result;
    result.id = task.id;
    result.id_multi = task.id_multi;
    result.stop = true;
    result.error = true;
    result.data = {{"message", message}};
    responses.send(std::move(result));
}
#include <unordered_map>

// Lightweight persistent C++17 worker pool for parallel multi-slot sampling and logprobs.
// Eliminates the O(B * V log V) single-threaded CPU sampling bottleneck at -np 8..64 while
// keeping every slot's RNG/seed state 100% private and bit-exact deterministic.
class server_sampling_pool {
public:
    explicit server_sampling_pool(size_t n_workers) {
        workers_.reserve(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~server_sampling_pool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    void parallel_for(size_t n_items, const std::function<void(size_t)> & fn) {
        if (n_items <= 1 || workers_.empty()) {
            for (size_t idx = 0; idx < n_items; ++idx) {
                fn(idx);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            fn_               = &fn;
            n_items_          = n_items;
            workers_finished_ = 0;
            next_idx_.store(0, std::memory_order_relaxed);
            ++generation_;
        }
        cv_work_.notify_all();

        // Owner thread participates as a worker so there is zero idle-wait latency.
        run_tasks(fn, n_items);

        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this]() {
            return workers_finished_ == workers_.size();
        });
        fn_ = nullptr;
    }

private:
    void run_tasks(const std::function<void(size_t)> & fn, size_t n_items) {
        while (true) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_items) {
                break;
            }
            fn(idx);
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            const std::function<void(size_t)> * fn = nullptr;
            size_t n_items = 0;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [this, my_gen]() {
                    return stop_ || generation_ != my_gen;
                });
                if (stop_) {
                    return;
                }
                my_gen  = generation_;
                fn      = fn_;
                n_items = n_items_;
            }
            if (fn != nullptr) {
                run_tasks(*fn, n_items);
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                ++workers_finished_;
                if (workers_finished_ == workers_.size()) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread>            workers_;
    std::mutex                          mu_;
    std::condition_variable             cv_work_;
    std::condition_variable             cv_done_;
    bool                                stop_             = false;
    uint64_t                            generation_       = 0;
    size_t                              workers_finished_ = 0;
    size_t                              n_items_          = 0;
    std::atomic<size_t>                 next_idx_{0};
    const std::function<void(size_t)> * fn_               = nullptr;
};

static server_sampling_pool & server_get_sampling_pool() {
    static server_sampling_pool pool([]() -> size_t {
        size_t n = 0;
        if (const char * ev = std::getenv("ESE_SAMPLING_THREADS"); ev != nullptr && ev[0] != '\0') {
            char * end = nullptr;
            const long v = std::strtol(ev, &end, 10);
            if (end != ev && *end == '\0' && v >= 1) {
                n = (size_t) v;
            }
        }
        if (n == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            n = hw > 0 ? (size_t) hw : 4u;
            n = std::min<size_t>(n, 16u);
        }
        return n > 1 ? (n - 1) : 0u;
    }());
    return pool;
}

static bool server_slot_can_parallel_sample(const server_slot & slot) {
    if (slot.ctx_sampling == nullptr) {
        return false;
    }
    const common_sampler * smpl = slot.ctx_sampling;
    const common_params_sampling & sp = smpl->params;
    if (smpl->grammar != nullptr ||
        smpl->rbudget != nullptr ||
        smpl->adapt_p_ctx != nullptr ||
        (int64_t) smpl->elb_states.size() > (int64_t) smpl->elb_idx ||
        sp.mirostat != 0 ||
        sp.dry_multiplier != 0.0f) {
        return false;
    }
    for (auto st : sp.samplers_sequence) {
        // XTC uses shared ctx->sampling.rng; keep sequential for bit-exact determinism.
        if (st == llama_sampler_type::XTC && sp.xtc_probability > 0.0f && sp.xtc_threshold <= 0.5f) {
            return false;
        }
        if (st == llama_sampler_type::DRY && smpl->smpl != nullptr) {
            return false;
        }
    }
    return true;
}

// Thread-safe per-slot sampling + optional pre-sampling top-K/sampled probability extraction.
// Matches common_sampler_sample() + get_token_probabilities() bit-for-bit using only private
// per-slot state (ctx_sampling->cur/cur_p/rng) and this slot's disjoint logits slice.
static void server_sample_slot_parallel(
        common_sampler * ctx_sampling,
        float * logits,
        int n_vocab,
        llama_token nl_token,
        size_t slot_n_probs,
        bool do_pre_probs,
        bool do_post_sort,
        llama_token & out_tok,
        float & out_sampled_prob,
        std::vector<llama_token_data> & out_pre_probs) {
    const common_params_sampling & params = ctx_sampling->params;
    const float temp = params.temp;

    for (const auto & kv : params.logit_bias) {
        logits[kv.first] += kv.second;
    }

    const int32_t penalty_last_n = params.penalty_last_n < 0 ? params.n_prev : params.penalty_last_n;
    const auto & penalty_tokens  = params.use_penalty_prompt_tokens ? params.penalty_prompt_tokens : ctx_sampling->prev;
    const int penalty_tokens_used_size = std::min((int) penalty_tokens.size(), penalty_last_n);
    const bool has_penalties = penalty_tokens_used_size > 0 &&
        (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f);
    const bool has_server_biases = ctx_sampling->server_biases != nullptr &&
        (int) ctx_sampling->server_biases->size() == n_vocab;

    llama_token id = 0;
    if (temp == 0.0f && params.n_probs == 0 && !do_post_sort && !has_penalties && !has_server_biases) {
        int best_id = 0;
        float max_val = logits[0];
        for (int k = 1; k < n_vocab; ++k) {
            if (logits[k] > max_val) {
                max_val = logits[k];
                best_id = k;
            }
        }
        id = best_id;
        ctx_sampling->n_valid = 0;
    } else {
        auto & cur = ctx_sampling->cur;
        cur.resize(n_vocab);
        if (has_server_biases) {
            const auto & sb = *ctx_sampling->server_biases;
            for (llama_token token_id = 0; token_id < n_vocab; ++token_id) {
                cur[token_id] = llama_token_data{ token_id, logits[token_id] + sb[token_id], 0.0f };
            }
        } else {
            for (llama_token token_id = 0; token_id < n_vocab; ++token_id) {
                cur[token_id] = llama_token_data{ token_id, logits[token_id], 0.0f };
            }
        }
        ctx_sampling->cur_p = { cur.data(), cur.size(), 0, false };
        llama_token_data_array & cur_p = ctx_sampling->cur_p;

        if (has_penalties) {
            const float nl_logit = nl_token != LLAMA_TOKEN_NULL ? logits[nl_token] : 0.0f;
            llama_sample_repetition_penalties(nullptr, &cur_p,
                    penalty_tokens.data() + penalty_tokens.size() - penalty_tokens_used_size,
                    penalty_tokens_used_size,
                    params.penalty_repeat, params.penalty_freq, params.penalty_present);
            if (!params.penalize_nl && nl_token != LLAMA_TOKEN_NULL) {
                for (size_t k = 0; k < cur_p.size; ++k) {
                    if (cur_p.data[k].id == nl_token) {
                        cur_p.data[k].logit = nl_logit;
                        break;
                    }
                }
            }
        }

        if (temp < 0.0f) {
            llama_sample_softmax(nullptr, &cur_p);
            id = cur_p.data[0].id;
            cur_p.selected = 0;
        } else if (temp == 0.0f) {
            id = llama_sample_token_greedy(nullptr, &cur_p);
        } else {
            const size_t min_keep = std::max(1, params.min_keep);
            for (auto sampler_type : params.samplers_sequence) {
                switch (sampler_type) {
                    case llama_sampler_type::TOP_K       : llama_sample_top_k    (nullptr, &cur_p, params.top_k,       min_keep); break;
                    case llama_sampler_type::TFS_Z       : llama_sample_tail_free(nullptr, &cur_p, params.tfs_z,       min_keep); break;
                    case llama_sampler_type::TYPICAL_P   : llama_sample_typical  (nullptr, &cur_p, params.typical_p,   min_keep); break;
                    case llama_sampler_type::TOP_P       : llama_sample_top_p    (nullptr, &cur_p, params.top_p,       min_keep); break;
                    case llama_sampler_type::MIN_P       : llama_sample_min_p    (nullptr, &cur_p, params.min_p,       min_keep); break;
                    case llama_sampler_type::TOP_N_SIGMA : llama_sample_top_n_sigma(nullptr, &cur_p, params.top_n_sigma); break;
                    case llama_sampler_type::DIST        : llama_sample_dist     (nullptr, &cur_p); break;
                    case llama_sampler_type::TEMPERATURE :
                        if (params.dynatemp_range > 0) {
                            const float dynatemp_min = std::max(0.0f, temp - params.dynatemp_range);
                            const float dynatemp_max = std::max(0.0f, temp + params.dynatemp_range);
                            llama_sample_entropy(nullptr, &cur_p, dynatemp_min, dynatemp_max, params.dynatemp_exponent);
                        } else {
                            llama_sample_temp(nullptr, &cur_p, temp);
                        }
                        break;
                    default: break;
                }
            }

            if (cur_p.size < 2) {
                id = cur_p.data[0].id;
                cur_p.selected = 0;
            } else {
                std::vector<float> probs(cur_p.size);
                probs[0] = cur_p.data[0].logit;
                float max_l = probs[0];
                for (size_t j = 1; j < cur_p.size; ++j) {
                    probs[j] = cur_p.data[j].logit;
                    max_l = std::max(max_l, probs[j]);
                }
                float sump = 0.0f;
                for (size_t j = 0; j < cur_p.size; ++j) {
                    const float p = std::exp(probs[j] - max_l);
                    sump += p;
                    probs[j] = sump;
                }
                probs.back() += sump;

                auto & rng = ctx_sampling->rng;
                const auto r = rng();
                const auto p = sump * r / rng.max();
                const auto iter = std::upper_bound(probs.begin(), probs.end(), p);
                if (iter == probs.end()) {
                    throw std::runtime_error("failed to sample token from non-finite logits");
                }
                const auto chosen_idx = std::distance(probs.begin(), iter);
                id = cur_p.data[chosen_idx].id;
                cur_p.selected = (int64_t) chosen_idx;
            }
        }
        ctx_sampling->n_valid = temp == 0.0f ? 0 : cur_p.size;
        if (do_post_sort && cur_p.size > 0) {
            (void) common_sampler_get_candidates(ctx_sampling);
        }
    }

    out_tok = id;

    if (do_pre_probs && slot_n_probs > 0) {
        const int n_sorted = std::min<int>((int) slot_n_probs, n_vocab);
        std::vector<std::pair<float, llama_token>> sorted(n_vocab);
        for (llama_token token_id = 0; token_id < n_vocab; ++token_id) {
            sorted[token_id] = { logits[token_id], token_id };
        }
        std::partial_sort(sorted.begin(), sorted.begin() + n_sorted, sorted.end(),
                std::greater<std::pair<float, llama_token>>{});

        const float max_l = sorted.front().first;
        float cum_sum = 0.0f;
        float sampled_token_p = 0.0f;
        bool sampled_token_found = false;
        out_pre_probs.resize(n_sorted);
        for (int k = 0; k < n_vocab; ++k) {
            const float p = std::exp(sorted[k].first - max_l);
            cum_sum += p;
            if (k < n_sorted) {
                out_pre_probs[k] = { sorted[k].second, sorted[k].first, p };
            }
            if (!sampled_token_found && sorted[k].second == id) {
                sampled_token_p = p;
                sampled_token_found = true;
            }
        }
        const float inv_cum_sum = 1.0f / cum_sum;
        for (int k = 0; k < n_sorted; ++k) {
            out_pre_probs[k].p *= inv_cum_sum;
        }
        out_sampled_prob = sampled_token_p * inv_cum_sum;
    }
}

// Lightweight per-server_context cohort scheduling state (cleaned up in ~server_context).
struct server_cohort_state {
    std::vector<uint32_t> slot_wait_ticks;
};

static std::mutex g_server_cohort_mutex;
static std::unordered_map<const server_context *, server_cohort_state> g_server_cohort_states;

static server_cohort_state & server_get_cohort_state(const server_context * sctx, size_t n_slots) {
    std::lock_guard<std::mutex> lock(g_server_cohort_mutex);
    auto & st = g_server_cohort_states[sctx];
    if (st.slot_wait_ticks.size() < n_slots) {
        st.slot_wait_ticks.resize(n_slots, 0u);
    }
    return st;
}

static void server_erase_cohort_state(const server_context * sctx) {
    std::lock_guard<std::mutex> lock(g_server_cohort_mutex);
    g_server_cohort_states.erase(sctx);
}

static inline uint64_t server_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int server_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) {
        x &= (x - 1);
        ++c;
    }
    return c;
#endif
}

// 64-bit hash over the leading prompt/cache tokens (up to 64) for prefix-cohort grouping.
static uint64_t server_slot_prefix_hash(const server_slot & slot) {
    const server_tokens & src = !slot.prompt_tokens.empty() ? slot.prompt_tokens : slot.cache_tokens;
    const size_t n = std::min<size_t>(src.size(), 64u);
    if (n == 0) {
        return 0ULL;
    }
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; ++i) {
        const llama_token tok = src[i];
        const uint64_t v = server_splitmix64((uint64_t) (uint32_t) tok ^ ((uint64_t) i << 32));
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h == 0ULL ? 1ULL : h;
}

// 64-bit recent-token neighborhood bitmask (last 32 tokens) for expert-locality cohort clustering.
static uint64_t server_slot_recent_mask(const server_slot & slot) {
    const server_tokens & src = !slot.cache_tokens.empty() ? slot.cache_tokens : slot.prompt_tokens;
    const size_t n = src.size();
    if (n == 0) {
        return 0ULL;
    }
    const size_t start = n > 32u ? (n - 32u) : 0u;
    uint64_t mask = 0ULL;
    for (size_t i = start; i < n; ++i) {
        const llama_token tok = src[i];
        if (tok == LLAMA_TOKEN_NULL) {
            continue;
        }
        const uint64_t h = server_splitmix64((uint64_t) (uint32_t) tok);
        mask |= (1ULL << (h & 63u));
        mask |= (1ULL << ((h >> 8) & 63u));
    }
    return mask;
}

static int32_t server_max_decode_cohort() {
    static const int32_t cap = []() -> int32_t {
        const char * ev = std::getenv("ESE_MAX_DECODE_COHORT");
        if (ev == nullptr || ev[0] == '\0') {
            return 0;
        }
        char * end = nullptr;
        const long val = std::strtol(ev, &end, 10);
        if (end == ev || *end != '\0' || val <= 0) {
            return 0;
        }
        return (int32_t) val;
    }();
    return cap;
}

// DFlash/DSpark (draft model family) and MTP stages work with multimodal
static bool server_speculative_multimodal_supported(const common_params_speculative & params) {
    const auto stages = params.get_resolved_stages();
    if (stages.empty()) {
        return true;
    }
    for (const auto & stage : stages) {
        if (stage.type != COMMON_SPECULATIVE_TYPE_MTP &&
                !common_speculative_type_is_dflash_family(stage.type)) {
            return false;
        }
    }
    return true;
}

// ---- context-checkpoint disk spill (NVMe offload for checkpoint RAM) ----
// A spilled entry keeps positions + spill_path with empty data; restore
// reloads from disk (slot-checkpoint file format), failures fall back to
// full reprocessing (status quo). Spill victims are picked by the same
// variance-eviction rule create_checkpoint uses for cap eviction.
#include <cstdio>
#include <filesystem>

static std::list<server_prompt_checkpoint>::iterator drop_checkpoint_entry(
        std::list<server_prompt_checkpoint> & ckpts,
        std::list<server_prompt_checkpoint>::iterator it) {
    if (!it->spill_path.empty()) {
        remove(it->spill_path.c_str());
    }
    return ckpts.erase(it);
}

static void clear_checkpoints_and_spill(std::list<server_prompt_checkpoint> & ckpts) {
    for (auto & c : ckpts) {
        if (!c.spill_path.empty()) {
            remove(c.spill_path.c_str());
        }
    }
    ckpts.clear();
}

static void server_prompt_checkpoint_update(server_prompt_checkpoint & ckpt, llama_context * ctx, int id, int64_t n_tokens, llama_pos pos_min, llama_pos pos_max) {
    ckpt.pos_min = pos_min;
    ckpt.pos_max = pos_max;
    ckpt.n_tokens = n_tokens;

    const size_t checkpoint_size = llama_state_seq_get_size(ctx, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ckpt.data.resize(checkpoint_size);

    const size_t n = llama_state_seq_get_data(ctx, ckpt.data.data(), ckpt.data.size(), id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (n != checkpoint_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", checkpoint_size, n);
    }
}

static void log_text(const gpt_params & params_base, const std::string & text) {
    if (params_base.minilog) {
        LOG_TEE("%s\n", text.c_str());
    }
}

static bool server_slot_prompt_batch_overlaps(
        const server_slot & slot,
        int32_t batch_i0,
        int32_t batch_i1) {
    if (slot.prompt_batch_i0 < 0 || slot.prompt_batch_i1 <= slot.prompt_batch_i0) {
        return false;
    }

    return slot.prompt_batch_i0 < batch_i1 && batch_i0 < slot.prompt_batch_i1;
}
struct server_mtp_warmup {
    llama_context * ctx_tgt;
    server_slot   * slot;
};

static int32_t server_mtp_media_warmup_callback(void * user_data, const llama_batch * batch) {
    auto * data = static_cast<server_mtp_warmup *>(user_data);
    if (data == nullptr || data->slot == nullptr) {
        return 0;
    }

    return batch != nullptr
        ? common_speculative_on_target_seq_batch(data->slot->spec, data->ctx_tgt, *batch, data->slot->id, true)
        : 0;
}

static bool server_response_needs_chat_parse(oaicompat_type oaicompat) {
    return oaicompat == OAICOMPAT_TYPE_CHAT ||
        oaicompat == OAICOMPAT_TYPE_ANTHROPIC ||
        oaicompat == OAICOMPAT_TYPE_RESP;
}

static bool server_speculative_uses_target_features(const common_params_speculative & spec) {
    return spec.uses_target_features();
}

static bool server_speculative_requires_single_slot(
        const common_params_speculative & spec,
        const llama_model * model = nullptr) {
    // Pure self-speculative chains (SAM / suffix / ngram*) maintain lightweight per-slot state
    // and share a single read-only workspace corpus across slots, so they run safely across
    // parallel slots. Native embedded Qwen4Exp MTP also shares one ctx_mtp across -np 2..64
    // with batched GPU drafting, batched accept, and zero-replay deferred SSM rollback.
    if (!spec.has_stage_chain()) {
        return false;
    }
    if (model != nullptr && llama_model_is_qwen4exp(model) &&
        spec.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) &&
        !spec.needs_dft_model() &&
        !spec.has_dflash_family_stage()) {
        return false;
    }
    return spec.uses_target_features() || spec.needs_dft_model();
}

static bool server_speculative_same_stage_types(
        const common_params_speculative & lhs,
        const common_params_speculative & rhs) {
    const auto lhs_stages = lhs.get_resolved_stages();
    const auto rhs_stages = rhs.get_resolved_stages();

    if (lhs_stages.size() != rhs_stages.size()) {
        return false;
    }

    for (size_t i = 0; i < lhs_stages.size(); ++i) {
        if (lhs_stages[i].type != rhs_stages[i].type) {
            return false;
        }
    }

    return true;
}

static void server_reject_dead_speculative_request_overrides(const json & data) {
    if (json_value_ptr(data, "speculative.type") != nullptr) {
        throw std::runtime_error("Error: speculative.type request override is not supported; keep the startup stage types and use speculative.stages or speculative.n_max/n_min/p_min");
    }

    if (json_value_ptr(data, "speculative.ngram_size_n") != nullptr ||
        json_value_ptr(data, "speculative.ngram_size_m") != nullptr ||
        json_value_ptr(data, "speculative.ngram_min_hits") != nullptr ||
        json_value_ptr(data, "speculative.suffix_min_match_len") != nullptr ||
        json_value_ptr(data, "speculative.suffix_max_depth") != nullptr ||
        json_value_ptr(data, "speculative.suffix_corpus") != nullptr) {
        throw std::runtime_error("Error: structural speculative overrides are startup-only; per-request overrides only support speculative.n_max, speculative.n_min, speculative.p_min, and speculative.stages");
    }
}

static common_speculative_stage_params server_parse_speculative_stage_json(const json & stage_json) {
    if (!stage_json.is_object()) {
        throw std::runtime_error("Error: speculative.stages entries must be objects");
    }
    if (!stage_json.contains("type") || !stage_json["type"].is_string()) {
        throw std::runtime_error("Error: speculative.stages entries must include a string 'type'");
    }

    common_speculative_stage_params stage;
    stage.type = common_speculative_type_from_name(stage_json["type"].get<std::string>());
    if (stage.type == COMMON_SPECULATIVE_TYPE_COUNT) {
        throw std::runtime_error("Error: unknown speculative stage type in speculative.stages");
    }

    for (const auto & item : stage_json.items()) {
        if (item.key() == "type") {
            continue;
        }

        if (item.key() == "n_max") {
            stage.n_max = item.value().get<int32_t>();
            if (stage.n_max < 0) {
                throw std::runtime_error("Error: speculative.stages[].n_max must be >= 0");
            }
            continue;
        }

        if (item.key() == "n_min") {
            stage.n_min = item.value().get<int32_t>();
            if (stage.n_min < 0) {
                throw std::runtime_error("Error: speculative.stages[].n_min must be >= 0");
            }
            continue;
        }

        if (item.key() == "p_min") {
            stage.p_min = item.value().get<float>();
            if (stage.p_min < 0.0f) {
                throw std::runtime_error("Error: speculative.stages[].p_min must be >= 0");
            }
            continue;
        }

        if (item.key() == "heads" || item.key() == "mtp_heads") {
            stage.mtp_heads = item.value().get<int32_t>();
            if (stage.mtp_heads < 0) {
                throw std::runtime_error("Error: speculative.stages[].heads must be >= 0");
            }
            continue;
        }

        throw std::runtime_error("Error: per-request speculative.stages only support type, n_max, n_min, p_min, and heads; structural stage overrides are startup-only");
    }

    return stage;
}

server_context::~server_context() {
    server_erase_cohort_state(this);
    // Exact transient transactions hold MTP/mmproj owners that reference slot
    // speculative state and the live projector pointer. Destroy those handles
    // while every referenced server owner is still valid.
    shutdown_transient_residency();
    transient_manager.reset();

    // Speculative state may reference the live target context during teardown.
    // Free slots in reverse order so borrowers of a shared ctx_mtp (slots[1..N-1])
    // are destroyed before slot 0 frees the owned ctx_mtp.
    for (size_t si = slots.size(); si-- > 0; ) {
        server_slot & slot = slots[si];
        if (slot.ctx_sampling != nullptr) {
            common_sampler_free(slot.ctx_sampling);
        }
        common_speculative_free(slot.spec);
        slot.spec = nullptr;
    }

    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }

    if (model) {
        llama_free_model(model);
        model = nullptr;
    }
    // Free multimodal
    mtmd_free(mctx);
    params_base.speculative.clear_dft();
    llama_batch_free(batch);
}

bool server_context::load_model(const gpt_params& params_) {
    params_base = params_;

    llama_init_result llama_init = llama_init_from_gpt_params(params_base);

    model = llama_init.model;
    ctx = llama_init.context;
    lora_adapters = llama_init.lora_adapters;

    if (model == nullptr) {
        LOG_ERROR("unable to load model", { {"model", params_base.model} });
        return false;
    }

    try {
        decision.init(model);
    } catch (const std::exception & e) {
        SRV_ERR("failed to init decision model: %s\n", e.what());
        return false;
    }

    n_ctx = llama_n_ctx(ctx);
    n_ctx_max = n_ctx;
    n_ctx_published.store(n_ctx, std::memory_order_release);

    add_bos_token = llama_should_add_bos_token(model);
    has_eos_token = llama_add_eos_token(model) != 1;

    const bool allow_parallel_mtp =
        llama_model_is_qwen4exp(model) &&
        !params_base.speculative.needs_dft_model() &&
        !params_base.speculative.has_dflash_family_stage();
    if (!common_speculative_prepare_startup(params_base, allow_parallel_mtp)) {
        return false;
    }

    if (server_speculative_requires_single_slot(params_base.speculative, model) && params_base.n_parallel > 1) {
        LOG_ERROR("Speculative decoding is currently limited to a single server slot: restart with -np 1, or drop the --spec-type stage(s) to keep parallel slots.\n", {
            {"n_parallel", params_base.n_parallel},
            {"stage_chain", common_speculative_stage_chain_to_str(params_base.speculative)},
        });
        return false;
    }
    if (params_base.n_parallel > 1 && params_base.speculative.has_stage_chain() &&
            common_speculative_needs_checkpoint(model) &&
            !llama_model_is_qwen4exp(model) &&
            (params_base.speculative.spec_ckpt_mode == LLAMA_SPEC_CKPT_AUTO ||
             params_base.speculative.spec_ckpt_mode == LLAMA_SPEC_CKPT_PER_STEP)) {
        params_base.speculative.spec_ckpt_mode = LLAMA_SPEC_CKPT_GPU_FALLBACK;
        SRV_INF("%s: multi-slot recurrent speculative mode (-np %d): selecting gpu-fallback checkpoints for safe parallel rollback\n",
                __func__, params_base.n_parallel);
    }
    const bool has_draft_model = params_base.speculative.has_dft();
    std::string & mmproj_path = params_base.mmproj.path;
    if (!mmproj_path.empty()) {
        mctx_params = mtmd_context_params_default();
        mctx_params.use_gpu = params_base.mmproj_use_gpu;
        mctx_params.print_timings = false;
        mctx_params.n_threads = params_base.n_threads_mtmd != -1 ? params_base.n_threads_mtmd
                             : params_base.n_threads_batch != -1 ? params_base.n_threads_batch
                                                                 : params_base.n_threads;
        mctx_params.flash_attn_type = params_base.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        mctx_params.verbosity = params_base.verbosity > 0 ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_INFO;
        mctx_params.image_min_tokens = params_base.image_min_tokens;
        mctx_params.image_max_tokens = params_base.image_max_tokens;
        mctx_params.media_marker = get_media_marker();
        if (params_base.transient_vram_budget_mib == 0) {
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mctx_params);
            if (mctx == nullptr) {
                LOG_ERROR("failed to load multimodal model, %s\n", mmproj_path.c_str());
                return false;
            }
            // non-causal: whole image must fit in one ubatch
            if (mtmd_decode_use_non_causal(mctx) && mtmd_get_image_max_tokens(mctx) > params_base.n_ubatch) {
                SRV_WRN("%s\n", "capping image tokens to n_ubatch for non-causal projector");
                mtmd_set_image_max_tokens(mctx, params_base.n_ubatch);
            }
            LOG_INFO("loaded multimodal model, %s\n", mmproj_path.c_str());
        }

        //if (params.n_cache_reuse) {
        //    params_base.n_cache_reuse = 0;
        //    SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
        //}

        if (has_draft_model) {
            SRV_WRN("%s\n", "draft-model speculative decode requested with multimodal; validated below");
        }

        if (!server_speculative_multimodal_supported(params_base.speculative)) {
            params_base.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
            params_base.speculative.stages.clear();
            params_base.has_mtp = false;
            SRV_WRN("%s\n", "speculative decoding is not supported by multimodal, it will be disabled");
        }
    }

    if (!common_speculative_finalize_startup(params_base, model)) {
        return false;
    }

    return true;
}

std::string server_context::resource_plan_json() const {
    std::lock_guard<std::mutex> lock(resource_plan_mutex);
    return params_base.resolved_resource_plan_json;
}

std::pair<int32_t, std::string> server_context::published_resource_state() const {
    std::lock_guard<std::mutex> lock(resource_plan_mutex);
    return {
        n_ctx_published.load(std::memory_order_relaxed),
        params_base.resolved_resource_plan_json,
    };
}

void server_context::init() {
    const int32_t n_ctx_slot = n_ctx / params_base.n_parallel;

    const char * model_arch = llama_model_arch_string(model);
    if (!params_base.use_jinja && !params_base.no_jinja && model_arch != nullptr) {
        const std::string arch_str(model_arch);
        if (arch_str == "lfm2" || arch_str == "lfm2moe" || arch_str == "gemma4") {
            params_base.use_jinja = true;
            SRV_WRN("%s model detected: enabling Jinja chat templates automatically\n", arch_str.c_str());
        }
    }

    if (!system_prompt.empty() &&
        (llama_model_is_deepseek4(model) || llama_model_is_openpangu(model))) {
        throw std::runtime_error("server system prompts are unsupported for openPangu and DeepSeek4 because seq_cp does not copy private cache state");
    }

    LOG_INFO("initializing slots", { {"n_slots", params_base.n_parallel} });

    if (params_base.has_mtp) {
        SRV_INF("%s\n", "MTP needs embeddings on decode, enabling");
        llama_set_embeddings(ctx, true);
    }

    const bool requested_spec = params_base.speculative.has_stage_chain();
    bool can_spec = true;
    if (requested_spec && !params_base.dry_run) {
        can_spec = common_speculative_is_compat(ctx);
    }
    if (!can_spec && requested_spec) {
        SRV_WRN("%s", "speculative decoding not supported by this context\n");
    }

    params_base.speculative.shared_ctx_mtp = nullptr;
    for (int i = 0; i < params_base.n_parallel; i++) {
        server_slot slot;

        slot.id = i;
        slot.ctx = ctx;
        slot.n_ctx = n_ctx_slot;
        slot.n_predict = params_base.n_predict;
        slot.mctx = mctx;
        slot.transient_manager = transient_manager.get();
        slot.cache_tokens.has_mtmd = mctx != nullptr;
        slot.params.think_tokens = params_base.think_tokens;
        if (params_base.think_tokens.exclude) {
            SRV_WRN("Exclude reasoning tokens when selecting slot based on similarity: start: %s, end: %s\nuse `--reasoning-tokens none` to disable.\n", params_base.think_tokens.begin.c_str(), params_base.think_tokens.end.c_str() );
        }
        else {
            SRV_WRN("%s", "Include reasoning tokens when selecting slot based on similarity\nuse `--reasoning-tokens auto` to exclude reasoning tokens.\n");
        }
        LOG_INFO("new slot", {
            {"id_slot",    slot.id},
            {"n_ctx_slot", slot.n_ctx}
            });

        int ga_n = params_base.grp_attn_n;
        int ga_w = params_base.grp_attn_w;

        if (ga_n != 1 && !llama_supports_ctx_shift(slot.ctx)) {
            // self-extend re-positions cached rows, which a compacted layer cannot represent
            LOG_WARNING("%s\n", "self-extend is not supported by this context's KV cache, it will be disabled");
            ga_n = 1;
            ga_w = 512;
        }

        if (ga_n != 1) {
            GGML_ASSERT(ga_n > 0 && "ga_n must be positive");                       // NOLINT
            GGML_ASSERT(ga_w % ga_n == 0 && "ga_w must be a multiple of ga_n");             // NOLINT
            //GGML_ASSERT(n_ctx_train % ga_w == 0     && "n_ctx_train must be a multiple of ga_w");    // NOLINT
            //GGML_ASSERT(n_ctx >= n_ctx_train * ga_n && "n_ctx must be at least n_ctx_train * ga_n"); // NOLINT

            LOG_INFO("slot self-extend", {
                {"id_slot", slot.id},
                {"ga_n",    ga_n},
                {"ga_w",    ga_w}
                });
        }

        slot.ga_i = 0;
        slot.ga_n = ga_n;
        slot.ga_w = ga_w;

        slot.params.speculative = params_base.speculative;
        slot.sparams = params_base.sparams;
        // try speculative decoding
        if (can_spec && requested_spec) {
            switch (common_speculative_try_init(params_base.speculative, slot.ctx, &slot.spec)) {
            case COMMON_SPECULATIVE_INIT_READY:
                if (mctx && !server_speculative_multimodal_supported(slot.params.speculative)) {
                    common_speculative_free(slot.spec);
                    slot.spec = nullptr;
                    SRV_ERR("%s\n", "speculative decoding is not supported with multimodal");
                    throw std::runtime_error("speculative decoding is not supported with multimodal");
                }
                SLT_INF(slot, "%s", "speculative decoding context initialized\n");
                if (i == 0 && params_base.n_parallel > 1 && slot.uses_mtp() &&
                    !params_base.speculative.needs_dft_model() &&
                    !params_base.speculative.has_dflash_family_stage()) {
                    llama_context * shared_mtp = common_speculative_get_companion_ctx(slot.spec);
                    if (shared_mtp != nullptr) {
                        params_base.speculative.shared_ctx_mtp = shared_mtp;
                        SRV_INF("%s: sharing single native GPU MTP context across %d parallel slots\n",
                                __func__, params_base.n_parallel);
                    }
                }
                break;
            case COMMON_SPECULATIVE_INIT_ERR_RECURRENT:
                SRV_ERR("%s", "failed to initialize recurrent speculative context\n");
                throw std::runtime_error("recurrent speculative context initialization failed");
            case COMMON_SPECULATIVE_INIT_ERR_MTP:
                SRV_ERR("%s", "failed to initialize MTP speculative context\n");
                throw std::runtime_error("MTP speculative context initialization failed");
            case COMMON_SPECULATIVE_INIT_ERR_GENERIC:
                SRV_ERR("%s", "failed to initialize speculative decoding context\n");
                throw std::runtime_error("speculative decoding context initialization failed");
            case COMMON_SPECULATIVE_INIT_SKIPPED:
                break;
            }
        }

        slot.reset();

        slots.push_back(std::move(slot));
    }
    params_base.speculative.shared_ctx_mtp = nullptr;

    if (!params_base.gdn_cartridge.empty()) {
        std::vector<uint8_t> cart_bytes;
        if (!server_read_file_bytes(params_base.gdn_cartridge, cart_bytes)) {
            SRV_ERR("failed to read --gdn-cartridge file: %s\n", params_base.gdn_cartridge.c_str());
            throw std::runtime_error("failed to read --gdn-cartridge file");
        }
        std::string cart_name = params_base.gdn_cartridge;
        const auto slash = cart_name.find_last_of("/\\");
        if (slash != std::string::npos) {
            cart_name = cart_name.substr(slash + 1);
        }
        for (auto & slot : slots) {
            uint64_t n_ingested = 0;
            const size_t nread = llama_state_seq_set_gdn_cartridge_data(
                    ctx, cart_bytes.data(), cart_bytes.size(), slot.id, &n_ingested);
            if (nread == 0) {
                SRV_ERR("failed to mount --gdn-cartridge '%s' onto slot %d\n",
                        params_base.gdn_cartridge.c_str(), slot.id);
                throw std::runtime_error("failed to mount --gdn-cartridge");
            }
            slot.gdn_cartridge_data   = cart_bytes;
            slot.gdn_cartridge_name   = cart_name;
            slot.gdn_cartridge_tokens = n_ingested;
        }
        SRV_INF("mounted GDN cartridge '%s' (%.2f MiB, %" PRIu64 " ingested tokens) onto %zu slot(s) at n_past=0\n",
                cart_name.c_str(), double(cart_bytes.size()) / (1024.0 * 1024.0),
                slots.empty() ? 0ull : slots.front().gdn_cartridge_tokens, slots.size());
    }

    default_generation_settings_for_props = get_formatted_generation(slots.front());
    default_generation_settings_for_props["seed"] = -1;

    // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
    // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
    {
        const int32_t n_batch = llama_n_batch(ctx);

        // only a single seq_id per token is needed
        batch = llama_batch_init(std::max(n_batch, params_base.n_parallel), 0, 1);
    }

    metrics.init();

    if (params_base.transient_vram_budget_mib > 0) {
        const int64_t budget_mib = params_base.transient_vram_budget_mib;
        const int64_t reserve_mib = params_base.transient_vram_reserve_mib;
        const int64_t mtp_mib = params_base.transient_mtp_mib;
        const int64_t mmproj_mib = params_base.transient_mmproj_mib;
        if (!params_base.has_mtp || params_base.mmproj.path.empty() || mtp_mib <= 0 || mmproj_mib <= 0 ||
                reserve_mib < 0 || reserve_mib >= budget_mib) {
            throw std::runtime_error("transient VRAM mode requires MTP, --mmproj, positive --transient-mtp-mib/--transient-mmproj-mib, and 0 <= reserve < budget");
        }

        for (auto & slot : slots) {
            if (!common_speculative_suspend_mtp(slot.spec)) {
                throw std::runtime_error("failed to suspend MTP while initializing transient residency");
            }
        }
        llama_synchronize(ctx);

        mctx = mtmd_init_from_file(params_base.mmproj.path.c_str(), model, mctx_params);
        if (mctx == nullptr) {
            for (auto & slot : slots) {
                (void) common_speculative_resume_mtp(slot.spec);
            }
            throw std::runtime_error("failed to load multimodal model for transient residency");
        }
        if (mtmd_decode_use_non_causal(mctx) && mtmd_get_image_max_tokens(mctx) > params_base.n_ubatch) {
            SRV_WRN("%s\n", "capping image tokens to n_ubatch for non-causal projector");
            mtmd_set_image_max_tokens(mctx, params_base.n_ubatch);
        }
        for (auto & slot : slots) {
            slot.mctx = mctx;
            slot.cache_tokens.has_mtmd = true;
        }

        constexpr size_t mib = 1024ULL * 1024ULL;
        transient_manager = std::make_unique<common_transient_module_manager>(
            std::map<int, common_transient_device_budget>{{params_base.main_gpu, {
                (size_t) budget_mib * mib,
                (size_t) reserve_mib * mib,
            }}});

        common_transient_module_desc mtp_desc;
        mtp_desc.id = "mtp";
        mtp_desc.kind = COMMON_TRANSIENT_MODULE_MTP;
        mtp_desc.device = params_base.main_gpu;
        mtp_desc.bytes = (size_t) mtp_mib * mib;
        mtp_desc.initially_resident = false;
        mtp_desc.streams = {"server-decode"};
        mtp_desc.quiesce = [this]() {
            llama_synchronize(ctx);
            for (auto & slot : slots) {
                if (auto * companion = common_speculative_get_companion_ctx(slot.spec)) {
                    llama_synchronize(companion);
                }
            }
            return true;
        };
        mtp_desc.deactivate = [this]() {
            std::vector<server_slot *> suspended;
            for (auto & slot : slots) {
                if (!common_speculative_suspend_mtp(slot.spec)) {
                    for (auto * prior : suspended) {
                        (void) common_speculative_resume_mtp(prior->spec);
                    }
                    return false;
                }
                suspended.push_back(&slot);
            }
            return true;
        };
        mtp_desc.activate = [this]() {
            std::vector<server_slot *> resumed;
            for (auto & slot : slots) {
                if (!common_speculative_resume_mtp(slot.spec)) {
                    for (auto * prior : resumed) {
                        (void) common_speculative_suspend_mtp(prior->spec);
                    }
                    return false;
                }
                resumed.push_back(&slot);
            }
            return true;
        };
        mtp_desc.prepare_residency = [this](bool target_resident, std::string * error) -> void * {
            try {
                auto transaction = std::make_unique<server_mtp_residency_transaction>();
                transaction->slots.reserve(slots.size());
                for (auto & slot : slots) {
                    auto * prepared = common_speculative_mtp_prepare_residency(
                        slot.spec, target_resident);
                    if (prepared == nullptr) {
                        if (error != nullptr) {
                            *error = "failed to prepare an MTP slot owner";
                        }
                        return nullptr;
                    }
                    transaction->slots.push_back(prepared);
                }
                return transaction.release();
            } catch (const std::exception & exception) {
                if (error != nullptr) {
                    *error = std::string("failed to prepare aggregate MTP ownership: ") +
                        exception.what();
                }
                return nullptr;
            } catch (...) {
                if (error != nullptr) {
                    *error = "unexpected failure while preparing aggregate MTP ownership";
                }
                return nullptr;
            }
        };
        mtp_desc.publish_residency = [](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mtp_residency_transaction *>(opaque);
            if (transaction == nullptr || transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid prepared aggregate MTP owner";
                return false;
            }
            size_t published = 0;
            for (; published < transaction->slots.size(); ++published) {
                if (!common_speculative_mtp_transaction_publish(transaction->slots[published])) {
                    bool restored = true;
                    while (published > 0) {
                        --published;
                        restored &= common_speculative_mtp_transaction_rollback(
                            transaction->slots[published]);
                    }
                    if (!restored) {
                        GGML_ABORT(
                            "partial aggregate MTP publication could not restore prior owners\n");
                    }
                    if (error != nullptr) {
                        *error = "failed to publish an MTP slot owner";
                    }
                    return false;
                }
            }
            transaction->published = true;
            return true;
        };
        mtp_desc.rollback_residency = [](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mtp_residency_transaction *>(opaque);
            if (transaction == nullptr || !transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid published aggregate MTP owner";
                return false;
            }
            bool restored = true;
            for (auto it = transaction->slots.rbegin(); it != transaction->slots.rend(); ++it) {
                restored &= common_speculative_mtp_transaction_rollback(*it);
            }
            if (!restored) {
                if (error != nullptr) *error = "failed to restore an MTP slot owner";
                return false;
            }
            transaction->published = false;
            return true;
        };
        mtp_desc.finalize_residency = [](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mtp_residency_transaction *>(opaque);
            if (transaction == nullptr || !transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid aggregate MTP owner finalization";
                return false;
            }
            for (auto * slot_transaction : transaction->slots) {
                if (!common_speculative_mtp_transaction_finalize(slot_transaction)) {
                    if (error != nullptr) *error = "failed to finalize an MTP slot owner";
                    return false;
                }
            }
            transaction->published = false;
            transaction->finalized = true;
            return true;
        };
        mtp_desc.free_residency = [](void * opaque) {
            delete static_cast<server_mtp_residency_transaction *>(opaque);
        };

        common_transient_module_desc mmproj_desc;
        mmproj_desc.id = "multimodal";
        mmproj_desc.kind = COMMON_TRANSIENT_MODULE_VISION;
        mmproj_desc.device = params_base.main_gpu;
        mmproj_desc.bytes = (size_t) mmproj_mib * mib;
        mmproj_desc.initially_resident = true;
        mmproj_desc.streams = {"server-multimodal"};
        mmproj_desc.quiesce = [this]() { llama_synchronize(ctx); return true; };
        mmproj_desc.deactivate = [this]() {
            if (mctx != nullptr) {
                mtmd_free(mctx);
                mctx = nullptr;
                for (auto & slot : slots) {
                    slot.mctx = nullptr;
                }
            }
            return true;
        };
        mmproj_desc.activate = [this]() {
            mtmd_context * next = mtmd_init_from_file(params_base.mmproj.path.c_str(), model, mctx_params);
            if (next == nullptr) {
                return false;
            }
            mctx = next;
            for (auto & slot : slots) {
                slot.mctx = mctx;
            }
            return true;
        };
        mmproj_desc.prepare_residency = [this](bool target_resident, std::string * error) -> void * {
            try {
                auto transaction = std::make_unique<server_mmproj_residency_transaction>();
                if (target_resident) {
                    transaction->offside = mtmd_init_from_file(
                        params_base.mmproj.path.c_str(), model, mctx_params);
                    if (transaction->offside == nullptr) {
                        if (error != nullptr) {
                            *error = "failed to prepare the multimodal projector owner";
                        }
                        return nullptr;
                    }
                }
                return transaction.release();
            } catch (const std::exception & exception) {
                if (error != nullptr) {
                    *error = std::string("failed to prepare multimodal ownership: ") +
                        exception.what();
                }
                return nullptr;
            } catch (...) {
                if (error != nullptr) {
                    *error = "unexpected failure while preparing multimodal ownership";
                }
                return nullptr;
            }
        };
        mmproj_desc.publish_residency = [this](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mmproj_residency_transaction *>(opaque);
            if (transaction == nullptr || transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid prepared multimodal owner";
                return false;
            }
            std::swap(mctx, transaction->offside);
            for (auto & slot : slots) slot.mctx = mctx;
            transaction->published = true;
            return true;
        };
        mmproj_desc.rollback_residency = [this](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mmproj_residency_transaction *>(opaque);
            if (transaction == nullptr || !transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid published multimodal owner";
                return false;
            }
            std::swap(mctx, transaction->offside);
            for (auto & slot : slots) slot.mctx = mctx;
            transaction->published = false;
            return true;
        };
        mmproj_desc.finalize_residency = [](void * opaque, std::string * error) {
            auto * transaction = static_cast<server_mmproj_residency_transaction *>(opaque);
            if (transaction == nullptr || !transaction->published || transaction->finalized) {
                if (error != nullptr) *error = "invalid multimodal owner finalization";
                return false;
            }
            if (transaction->offside != nullptr) {
                mtmd_free(transaction->offside);
                transaction->offside = nullptr;
            }
            transaction->published = false;
            transaction->finalized = true;
            return true;
        };
        mmproj_desc.free_residency = [this](void * opaque) {
            auto * transaction = static_cast<server_mmproj_residency_transaction *>(opaque);
            if (transaction == nullptr) return;
            if (transaction->published && !transaction->finalized) {
                std::swap(mctx, transaction->offside);
                for (auto & slot : slots) slot.mctx = mctx;
                transaction->published = false;
            }
            if (transaction->offside != nullptr) mtmd_free(transaction->offside);
            delete transaction;
        };

        std::string error;
        if (!transient_manager->register_module(std::move(mtp_desc), &error) ||
                !transient_manager->register_module(std::move(mmproj_desc), &error)) {
            throw std::runtime_error("failed to configure transient residency: " + error);
        }
        for (auto & slot : slots) {
            slot.transient_manager = transient_manager.get();
        }
        SRV_INF("transient VRAM residency enabled: budget=%lld MiB, reserve=%lld MiB, MTP=%lld MiB, multimodal=%lld MiB\n",
            (long long) budget_mib, (long long) reserve_mib, (long long) mtp_mib, (long long) mmproj_mib);
    }

    bool reuse_forced_off = false;
    if (llama_model_is_openpangu(model) && params_base.has_mtp &&
        (params_base.ctx_checkpoints_n > 0 || params_base.cache_ram_mib != 0)) {
        LLAMA_LOG_WARN("context checkpoints and prompt cache are disabled for openPangu while MTP is enabled: the MTP companion keeps its own conv slot, which no saved target state carries\n");
        params_base.ctx_checkpoints_n = 0;
        params_base.cache_ram_mib    = 0;
        reuse_forced_off = true;
    }

    bool flash_kv_active = false;
    if (!params_base.flash_kv_dir.empty() || params_base.flash_kv_ram_explicit) {
        llama_flash_kv_params fkv = llama_flash_kv_default_params();
        fkv.dir           = params_base.flash_kv_dir.empty() ? nullptr : params_base.flash_kv_dir.c_str();
        fkv.ram_mib       = params_base.flash_kv_ram_explicit ? params_base.flash_kv_ram_mib : 2048ULL;
        fkv.disk_mib      = params_base.flash_kv_disk_mib;
        fkv.page_tokens   = params_base.flash_kv_page_tokens;
        fkv.queue_depth   = params_base.flash_kv_queue_depth;
        fkv.persist_index = params_base.flash_kv_persist;
        fkv.use_direct_io = params_base.flash_kv_direct_io;
        flash_kv_active   = llama_flash_kv_init(ctx, fkv);
    }

    if (!flash_kv_active && params_base.cache_ram_mib != 0 && llama_model_supports_partial_kv_reuse(model)) {
        if (params_base.cache_ram_mib < 0) {
            LLAMA_LOG_INFO("prompt cache is enabled, size limit: %s\n", "no limit");
        }
        else {
            LLAMA_LOG_INFO("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
        }
        LLAMA_LOG_INFO("%s", "use `--cache-ram 0` to disable the prompt cache\n");
        // only apply ram size limit. No token limit for now.
        prompt_cache = std::make_unique<server_prompt_cache>(ctx, params_base.cache_ram_mib, 0);
    }
    else {
        if (params_base.cache_ram_mib != 0) {
            LLAMA_LOG_WARN("prompt cache is disabled because this model has private state outside the generic KV cache\n");
        } else if (!reuse_forced_off) {
            LLAMA_LOG_INFO("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
    }

    if (!params_base.ctx_checkpoint_spill_dir.empty()) {
        // checkpoint spill: fresh session owns the dir; drop stale files
        // from crashed runs so orphans can never accumulate
        fs_create_directory_with_parents(params_base.ctx_checkpoint_spill_dir);
        int wiped = 0;
        for (const auto & entry : std::filesystem::directory_iterator(params_base.ctx_checkpoint_spill_dir)) {
            if (entry.path().filename().string().rfind("ckpt-s", 0) == 0 && std::filesystem::remove(entry.path())) {
                wiped++;
            }
        }
        LLAMA_LOG_INFO("checkpoint spill dir %s ready (%d stale files wiped)\n",
            params_base.ctx_checkpoint_spill_dir.c_str(), wiped);
    }

    // populate chat template params
    {
        common_chat_templates_ptr chat_templates;

        try {
            chat_templates = common_chat_templates_init(model, params_base.chat_template);

            LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

        }
        catch (const std::exception & e) {
            SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
            SRV_ERR("%s: please consider enabling jinja via --jinja, or use a custom chat template via --chat-template\n", __func__);
            SRV_ERR("%s: for example:  --chat-template chatml\n", __func__);
        }

        // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
        const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
        const bool enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;

        chat_params = {
            /* use_jinja             */ params_base.use_jinja,
            /* prefill_assistant     */ params_base.prefill_assistant,
            /* reasoning_format      */ params_base.reasoning_format,
            /* chat_template_kwargs  */ params_base.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
            /* allow_audio           */ mctx ? mtmd_support_audio(mctx) : false,
            /* enable_thinking       */ enable_thinking,
            /* parallel_tool_calls  */ params_base.parallel_tool_calls,
            /* reasoning_budget      */ params_base.reasoning_budget,
            /* reasoning_budget_msg  */ params_base.reasoning_budget_message,
            /* force_pure_content    */ params_base.force_pure_content_parser
           // /* media_path            */ params_base.media_path,
        };
    }

}


bool server_context::transient_enabled() const {
    return transient_manager != nullptr;
}

bool server_context::transient_supports(bool multimodal) const {
    return transient_manager == nullptr || transient_manager->module_enabled(
        multimodal ? "multimodal" : "mtp");
}

uint64_t server_context::acquire_transient(
        bool multimodal,
        std::string & error,
        bool restore_prior) {
    if (!transient_manager) {
        return 0;
    }
    return transient_manager->acquire(
        {multimodal ? "multimodal" : "mtp"}, restore_prior, &error);
}

void server_context::release_transient(uint64_t lease, bool success) {
    if (lease == 0 || !transient_manager) {
        return;
    }
    std::string error;
    if (!transient_manager->release(lease, success, &error)) {
        GGML_ABORT("failed to retire hidden transient residency lease: %s\n",
            error.c_str());
    }
    queue_tasks.notify_slot_changed();
}

uint64_t server_context::acquire_transient_on_owner(
        bool multimodal,
        bool restore_prior,
        std::string & error) {
    if (!transient_manager) {
        error = "transient modules are not configured";
        return 0;
    }

    server_task task;
    task.id = queue_tasks.get_new_id();
    task.id_multi = -1;
    task.type = SERVER_TASK_TYPE_TRANSIENT_ACQUIRE;
    task.data = {
        {"multimodal", multimodal},
        {"restore_prior", restore_prior},
    };

    queue_results.add_waiting_task_id(task.id);
    struct waiting_guard {
        server_response & responses;
        int id;
        ~waiting_guard() { responses.remove_waiting_task_id(id); }
    } waiting{queue_results, task.id};

    queue_tasks.post(std::move(task));
    server_task_result result = queue_results.recv(waiting.id);
    if (result.error) {
        error = result.data.value("message", "transient owner-thread acquisition failed");
        return 0;
    }
    return result.data.value("lease", uint64_t(0));
}

bool server_context::release_transient_on_owner(
        uint64_t lease,
        bool success,
        std::string & error) {
    if (lease == 0) {
        return true;
    }
    if (!transient_manager) {
        error = "transient modules are not configured";
        return false;
    }

    server_task task;
    task.id = queue_tasks.get_new_id();
    task.id_multi = -1;
    task.type = SERVER_TASK_TYPE_TRANSIENT_RELEASE;
    task.data = {{"lease", lease}, {"success", success}};

    queue_results.add_waiting_task_id(task.id);
    struct waiting_guard {
        server_response & responses;
        int id;
        ~waiting_guard() { responses.remove_waiting_task_id(id); }
    } waiting{queue_results, task.id};

    queue_tasks.post(std::move(task));
    server_task_result result = queue_results.recv(waiting.id);
    if (result.error) {
        error = result.data.value("message", "transient owner-thread release failed");
        return false;
    }
    return true;
}

void server_context::shutdown_transient_residency() {
    if (!transient_manager) return;

    // The task loop can stop with deferred requests still queued. Resolve every
    // pre-acquired lease on the owner thread before speculative/projector
    // owners or backend state are torn down.
    auto pending = queue_tasks.take_all_pending_tasks();
    for (auto & task : pending) {
        if (task.transient_lease_group != nullptr) {
            server_complete_transient_lease_group(
                transient_manager.get(), task.transient_lease_group, false);
            task.transient_lease_group.reset();
        } else if (task.transient_lease != 0) {
            release_transient(task.transient_lease, false);
            task.transient_lease = 0;
        }
    }
    for (auto & slot : slots) {
        if (slot.state == SLOT_STATE_PROCESSING) {
            slot.release();
        }
    }

    std::string shutdown_error;
    if (!transient_manager->resolve_all_leases_for_shutdown(&shutdown_error)) {
        GGML_ABORT("failed to resolve transient leases at server shutdown: %s\n",
            shutdown_error.c_str());
    }

    const auto telemetry = transient_manager->snapshot();
    uint64_t pins = 0;
    for (const auto & module : telemetry.modules) pins += module.pins;
    if (telemetry.active_leases != 0 || telemetry.pending_restores != 0 ||
            telemetry.reconfiguration_open || pins != 0) {
        GGML_ABORT("transient residency remained live at server shutdown\n");
    }
}

void server_slot::prompt_save(server_prompt_cache& prompt_cache) const {
    assert(server_cached_prompt.data.size() == 0);

    const size_t cur_size = llama_state_seq_get_size(ctx, id, 0);

    LLAMA_LOG_INFO(" - saving prompt with length %d, total state size = %.3f MiB\n",
        (int)server_cached_prompt.tokens.size(), cur_size / (1024.0 * 1024.0));

    auto* cur = prompt_cache.alloc(server_cached_prompt, cur_size);
    if (cur == nullptr) {
        return;
    }

    llama_state_seq_get_data(ctx, cur->data.data(), cur_size, id, 0);
}

void server_slot::prompt_load(server_prompt_cache& prompt_cache, const server_tokens& tokens, float min_reusable_fraction) {
    bool res = prompt_cache.load(server_cached_prompt, tokens, ctx, id, min_reusable_fraction);
    if (!res) {
        LLAMA_LOG_INFO("failed to load prompt from cache\n");
    }
}

void server_slot::reset() {
    n_prompt_tokens = 0;
    last_gentxt_len = 0;
    generated_text = "";
    truncated = false;
    stopped_eos = false;
    stopped_word = false;
    stopped_limit = false;
    stopping_word = "";
    n_past = 0;
    n_past_prompt = 0;
    n_discarded_prompt = 0;
    n_kept_prompt = 0;
    flash_kv_saved_pages = 0;
    radix_shared_tokens = 0;
    radix_break_target = 0;
    prompt_batch_i0 = -1;
    prompt_batch_i1 = -1;
    n_sent_text = 0;
    drafted.clear();
    draft_proposal_dists.clear();
    spec_target_only = false;
    i_batch_dft.clear();
    spec_prompt_warmup_failed = false;
    n_sent_token_probs = 0;
    infill = false;
    ga_i = 0;
    n_past_se = 0;
    chat_format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    llama_spec_ckpt_discard_seq(ctx, id);
    logit_bias.clear();
    token_buffer.clear();
    rewind_count = 0;
    n_buffer = 0;
    rewind_status = false;

    generated_token_probs.clear();
    checkpoint_pos = -1;
    image_just_processed = false;
    do_checkpoint = false;
    do_rewind_chekpoint = false;
    if (spec != nullptr) {
        common_speculative_clear_sequence(spec, id);
    }
    positional_bans.clear();
    ban_phrases.clear();
    ban_regex.clear();
    ban_regex_ci.clear();

    allow_rules.clear();
    allow_pieces.clear();
    allow_kws.clear();
    allow_kw_delay = 0;
    allow_idx = 0;

    // Reset speculative decoding stats
    n_draft_total = 0;
    n_draft_accepted = 0;
    n_draft_by_depth.clear();
    n_draft_accepted_by_depth.clear();
    chat_msg = {};
    json_schema = json();
    generated_tool_call_ids.clear();

    anthropic_thinking_block_started = false;
    anthropic_text_block_started = false;

    oai_resp_thinking_block_started = false;
    oai_resp_text_block_started = false;
    oai_resp_id.clear();
    oai_resp_reasoning_id.clear();
    oai_resp_message_id.clear();
    oai_resp_fc_id.clear();

    task.reset();
}

bool server_slot::need_embd() const {
    if (embedding) {
        return true;
    }
    // stateless MTP assistants only need the last prompt hidden row; architectures
    // whose graphs always emit full result_mtp_embd independent of batch.logits
    // do not need per-token logits enabled during prompt prefill.
    if (uses_mtp() && common_speculative_needs_all_target_hidden(spec)) {
        const char * arch = ctx ? llama_model_arch_string(llama_get_model(ctx)) : nullptr;
        if (arch && (std::strcmp(arch, "qwen4exp") == 0 ||
                     std::strcmp(arch, "qwen35") == 0 ||
                     std::strcmp(arch, "qwen35moe") == 0 ||
                     std::strcmp(arch, "glm5next") == 0 ||
                     std::strcmp(arch, "raon1") == 0)) {
            return false;
        }
        return true;
    }
    return false;
}

bool server_slot::uses_mtp() const {
    return params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
}

bool server_slot::has_budget(gpt_params& global_params) {
    if (params.n_predict == -1 && global_params.n_predict == -1) {
        return true; // limitless
    }

    n_remaining = -1;

    if (params.n_predict != -1) {
        n_remaining = params.n_predict - n_decoded;
    }
    else if (global_params.n_predict != -1) {
        n_remaining = global_params.n_predict - n_decoded;
    }

    return n_remaining > 0; // no budget
}

bool server_slot::available() const {
    return state == SLOT_STATE_IDLE && command == SLOT_COMMAND_NONE;
}

bool server_slot::is_processing() const {
    return (state == SLOT_STATE_IDLE && command == SLOT_COMMAND_LOAD_PROMPT) || state == SLOT_STATE_PROCESSING;
}

void server_slot::add_token_string(const completion_token_output& token) {
    if (command == SLOT_COMMAND_RELEASE) {
        return;
    }
    generated_token_probs.push_back(token);
}

bool server_slot::can_speculate() const {
    if (uses_mtp() && !common_speculative_mtp_resident(spec)) {
        return false;
    }
    return !spec_prompt_warmup_failed && (!!spec || uses_mtp());
}

int server_slot::get_n_draft_max() const {
    if (!can_speculate()) {
        return 0;
    }

    // determine the max draft that fits the current slot state
    int n_draft_max = params.speculative.get_max_stage_n_max();
    const int configured_dflash_n_max = common_speculative_get_configured_n_max(spec);
    if (configured_dflash_n_max > 0) {
        n_draft_max = configured_dflash_n_max;
    }

    // note: slot.prompt is not yet expanded with the `id` token sampled above
    //       also, need to leave space for 1 extra token to allow context shifts
    n_draft_max = std::min(n_draft_max, n_ctx - n_past - 2);

    if (n_remaining > 0) {
        n_draft_max = std::min(n_draft_max, n_remaining - 1);
    }

    SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

    const int min_usable_draft = params.speculative.get_min_usable_stage_n_min();
    if (n_draft_max < min_usable_draft) {
        SLT_DBG(*this, "the max possible draft is too small: %d < %d - skipping speculative decoding\n", n_draft_max, min_usable_draft);
        n_draft_max = 0;
    }
    return n_draft_max;
}

static void server_complete_transient_lease_group(
        common_transient_module_manager * manager,
        const std::shared_ptr<server_transient_lease_group> & group,
        bool commit) noexcept {
    if (manager == nullptr || !group) return;
    if (group->remaining == 0 || group->remaining > group->leases.size()) {
        GGML_ABORT("invalid transient request lease-group accounting\n");
    }

    group->commit = group->commit || commit;
    group->remaining--;
    if (group->remaining != 0) return;

    std::string error;
    for (size_t i = group->leases.size(); i > 1; --i) {
        if (!manager->release(group->leases[i - 1], group->commit, &error)) {
            GGML_ABORT("failed to release transient request pin: %s\n", error.c_str());
        }
    }
    if (!group->leases.empty() &&
            !manager->release(group->leases.front(), group->commit, &error)) {
        GGML_ABORT("failed to resolve transient request owner: %s\n", error.c_str());
    }
    group->leases.clear();
}

void server_slot::release() {
    if (state == SLOT_STATE_PROCESSING) {
        t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;
        command = SLOT_COMMAND_RELEASE;
        state = SLOT_STATE_IDLE;
        if (task != nullptr && task->transient_lease_group != nullptr) {
            server_complete_transient_lease_group(
                transient_manager, task->transient_lease_group, true);
        } else if (task != nullptr && task->transient_lease != 0 && transient_manager != nullptr) {
            std::string error;
            if (!transient_manager->release(task->transient_lease, true, &error)) {
                GGML_ABORT("slot could not retire hidden transient residency lease: %s\n",
                    error.c_str());
            }
        }
        task.reset();
    }
    spec_target_only = false;
    llama_decode_reset();
}


json server_slot::get_formatted_timings() const {
    json timings = json{
        {"prompt_n",               n_prompt_tokens_processed},
        {"prompt_ms",              t_prompt_processing},
        {"prompt_per_token_ms",    t_prompt_processing / n_prompt_tokens_processed},
        {"prompt_per_second",      1e3 / t_prompt_processing * n_prompt_tokens_processed},

        {"predicted_n",            n_decoded},
        {"predicted_ms",           t_token_generation},
        {"predicted_per_token_ms", t_token_generation / n_decoded},
        {"predicted_per_second",   1e3 / t_token_generation * n_decoded},

        {"n_ctx",           n_ctx},
        {"n_past",           n_past},
    };
    if (n_draft_total > 0) {
        timings["draft_n"]          = n_draft_total;
        timings["draft_n_accepted"] = n_draft_accepted;
        json by_depth = json::array();
        for (size_t i = 0; i < n_draft_by_depth.size(); ++i) {
            if (n_draft_by_depth[i] <= 0) {
                continue;
            }
            const int32_t accepted = i < n_draft_accepted_by_depth.size()
                ? n_draft_accepted_by_depth[i] : 0;
            by_depth.push_back({
                {"depth",            (int32_t) i + 1},
                {"draft_n",          n_draft_by_depth[i]},
                {"draft_n_accepted", accepted},
            });
        }
        if (!by_depth.empty()) {
            timings["draft_by_depth"] = by_depth;
        }
    }
    return timings;
}

result_timings server_slot::get_timings() const {
    result_timings timings;
    timings.prompt_n = n_prompt_tokens_processed;
    timings.prompt_ms = t_prompt_processing;
    timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
    timings.prompt_per_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    timings.predicted_n = n_decoded;
    timings.predicted_ms = t_token_generation;
    timings.predicted_per_token_ms = t_token_generation / n_decoded;
    timings.predicted_per_second = 1e3 / t_token_generation * n_decoded;

    timings.n_ctx = n_ctx;
    timings.n_past = n_past;


    // Add speculative metrics
    if (n_draft_total > 0) {
        timings.draft_n = n_draft_total;
        timings.draft_n_accepted = n_draft_accepted;
        timings.draft_n_by_depth = n_draft_by_depth;
        timings.draft_n_accepted_by_depth = n_draft_accepted_by_depth;
    }

    return timings;
}

const common_chat_msg& server_slot::update_chat_msg(bool is_partial, std::vector<common_chat_msg_diff>& diffs,
    bool filter_tool_calls) {
    auto msg_prv_copy = chat_msg;
    common_chat_msg new_msg;
    try {
        // text held back as a possible stop string is parsed only after the stop check releases it
        new_msg = common_chat_parse(
            is_partial ? generated_text.substr(0, n_sent_text) : generated_text,
            /* is_partial= */ is_partial,
            params.chat_parser_params);
    } catch (const std::exception & e) {
        // An output the chat parser rejects must not kill the server. Surface it as content so
        // the request still completes with what the model generated.
        LOG_ERROR("chat parse failed, returning raw text", {
            {"id_slot", id},
            {"error",   e.what()},
        });
        new_msg.role    = "assistant";
        new_msg.content = generated_text;
    }
    if (!new_msg.empty()) {
        //new_msg.ensure_tool_call_ids_set(generated_tool_call_ids, gen_tool_call_id);
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        std::vector<common_chat_msg_diff> all_diffs;
        try {
            all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);
        } catch (const std::exception & e) {
            // compute_diffs() rejects non-append-only messages; don't terminate the server.
            LOG_WRN("%s: failed to compute chat message diffs: %s\n", __func__, e.what());
        }

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index = i;
                        header.tool_call_delta.id = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index = i;
                        header.tool_call_delta.id = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}


size_t server_slot::find_stopping_strings(const std::string& text, const size_t last_token_size, bool is_full_stop) {
    size_t stop_pos = std::string::npos;

    for (const std::string& word : params.antiprompt) {
        size_t pos;

        if (is_full_stop) {
            const size_t tmp = word.size() + last_token_size;
            const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

            pos = text.find(word, from_pos);
        }
        else {
            pos = string_find_partial_stop(text, word);
        }

        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            if (is_full_stop) {
                stopped_word = true;
                stopping_word = word;
                has_next_token = false;
            }
            stop_pos = pos;
        }
    }

    return stop_pos;
}

void server_slot::print_timings() const {
    char buffer[512];
    double t_prompt = t_prompt_processing / n_prompt_tokens_processed;
    double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    double t_gen = t_token_generation / n_decoded;
    double n_gen_second = 1e3 / t_token_generation * n_decoded;

    SLT_INF(*this,
        "\n"
        "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
        "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
        "      total time = %10.2f ms / %5d tokens\n",
        t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second,
        t_token_generation, n_decoded, t_gen, n_gen_second,
        t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

    if (n_draft_total > 0) {
        const float draft_ratio = (float)n_draft_accepted / n_draft_total;
        SLT_CNT(*this,
            "draft acceptance rate = %0.5f (%5d accepted / %5d generated)\n",
            draft_ratio, n_draft_accepted, n_draft_total
        );
    }
    common_speculative_print_stats(spec, n_gen_second, n_decoded, n_past,
        const_cast<common_params_speculative *>(&params.speculative));
}

void server_metrics::init() {
    t_start = ggml_time_us();
}

void server_metrics::on_prompt_eval(const server_slot& slot) {
    n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
    n_prompt_tokens_processed += slot.n_prompt_tokens_processed;
    t_prompt_processing += slot.t_prompt_processing;
    t_prompt_processing_total += slot.t_prompt_processing;
}

void server_metrics::on_prediction(const server_slot& slot) {
    n_tokens_predicted_total += slot.n_decoded;
    n_tokens_predicted += slot.n_decoded;
    t_tokens_generation += slot.t_token_generation;
    t_tokens_generation_total += slot.t_token_generation;
}

void server_metrics::reset_bucket() {
    n_prompt_tokens_processed = 0;
    t_prompt_processing = 0;
    n_tokens_predicted = 0;
    t_tokens_generation = 0;
}

std::vector<llama_token> server_context::tokenize(const json& json_prompt, bool add_special) const {
    // TODO: currently, we tokenize using special tokens by default
    //       this is not always correct (see https://github.com/ggerganov/llama.cpp/pull/4160#issuecomment-1824826216)
    //       but it's better compared to completely ignoring ChatML and other chat templates
    const bool TMP_FORCE_SPECIAL = true;

    // If `add_bos` is true, we only add BOS, when json_prompt is a string,
    // or the first element of the json_prompt array is a string.
    std::vector<llama_token> prompt_tokens;

    if (json_prompt.is_array()) {
        bool first = true;
        for (const auto& p : json_prompt) {
            if (p.is_string()) {
                auto s = p.template get<std::string>();

                std::vector<llama_token> p;
                if (first) {
                    p = ::common_tokenize(ctx, s, add_special, TMP_FORCE_SPECIAL);
                    first = false;
                }
                else {
                    p = ::common_tokenize(ctx, s, false, TMP_FORCE_SPECIAL);
                }

                prompt_tokens.insert(prompt_tokens.end(), p.begin(), p.end());
            }
            else {
                if (first) {
                    first = false;
                }

                prompt_tokens.push_back(p.template get<llama_token>());
            }
        }
    }
    else {
        auto s = json_prompt.template get<std::string>();
        prompt_tokens = ::common_tokenize(ctx, s, add_special, TMP_FORCE_SPECIAL);
    }

    return prompt_tokens;
}

server_slot* server_context::get_slot_by_id(int id) {
    for (server_slot& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }

    return nullptr;
}

float server_context::calculate_slot_f_keep(const server_slot & slot, llama_context * ctx,const server_tokens & a, const server_tokens & b) {
    float f_keep = 0.0f;
    if (!a.empty()) {
        if (slot.ga_n == 1 && slot.n_discarded_prompt > 0 && b.size() >= slot.n_ctx) {
            f_keep = a.get_cached_tokens_similarity(slot.ctx, b, slot.params.n_keep + add_bos_token, slot.n_discarded_prompt);
        }
        else {
            f_keep = a.get_cached_tokens_similarity(slot.ctx, b, 0, 0);
        }
    }
    return f_keep;
}

std::pair<common_prefix, float> server_context::calculate_slot_similarity(const server_slot& slot, llama_context* ctx, const server_tokens& a, const server_tokens& b) {
    std::pair<common_prefix, float> sim;
    // length of the Longest Common Prefix between the current slot's prompt and the input prompt
    common_prefix lcp_len = a.get_common_prefix(slot.ctx, b);
    // fraction of the Longest Common Prefix length with respect to the input prompt and cached prompt length
    float sim_cur = a.get_tokens_similarity(slot.ctx, b, 0, 0);
    // handle context shift
    if (slot.ga_n == 1 && slot.n_discarded_prompt > 0 && b.size() >= slot.n_ctx) {
        float sim_cur_ctx_shift = a.get_tokens_similarity(slot.ctx, b, slot.n_kept_prompt, slot.n_discarded_prompt);
        if (sim_cur_ctx_shift > sim_cur) {
            sim_cur = sim_cur_ctx_shift;
        }
    }
    sim.first = lcp_len;
    sim.second = sim_cur;
    return sim;
}

void server_context::copy_data_to_cached_prompt(const server_tokens & tokens, server_slot & slot) {
    slot.server_cached_prompt.tokens = tokens.clone(); // copy cache tokens
    slot.server_cached_prompt.n_discarded_prompt = slot.n_discarded_prompt;
    slot.server_cached_prompt.n_kept_prompt = slot.n_kept_prompt;
    slot.server_cached_prompt.think_tokens = slot.params.think_tokens;
}

server_slot* server_context::get_available_slot(const server_task& task) {
    server_slot* ret = nullptr;
    bool update_cache = false;

    // find the slot that has at least n% prompt similarity
    if (ret == nullptr && slot_prompt_similarity != 0.0f) {
        int max_lcp_len = 0;
        float sim_best = 0;

        for (server_slot& slot : slots) {
            // skip the slot if it is not available
            if (!slot.available()) {
                continue;
            }
            auto& cache_tokens = slot.cache_tokens;
            // skip the slot if it does not contains prompt
            if (cache_tokens.empty()) {
                continue;
            }
            std::pair<common_prefix, float> sim;
            if (slot.params.think_tokens.exclude) {
                server_tokens cache_tokens_exclude_think = slot.cache_tokens.get_tokens_exclude_think(slot.ctx, slot.params.think_tokens);
                server_tokens prompt_tokens_exclude_think = task.tokens.get_tokens_exclude_think(slot.ctx, slot.params.think_tokens);
                sim = calculate_slot_similarity(slot, ctx, cache_tokens_exclude_think, prompt_tokens_exclude_think);
            }
            else {
                sim = calculate_slot_similarity(slot, ctx, cache_tokens, task.tokens);
            }
            common_prefix lcp_len = sim.first;
            float sim_cur = sim.second;

            // select the current slot if the criteria match
            if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                sim_best = sim_cur;
                max_lcp_len = lcp_len.first;
                ret = &slot;
            }
        }
        if (ret != nullptr) {
            LOG_VERBOSE("selected slot by lcp similarity", {
                {"id_slot", ret->id},
                {"max_lcp_len", max_lcp_len},
                {"similarity", sim_best},
                });
        }
    }

    // find the slot that has been least recently used
    if (ret == nullptr) {
        int64_t t_last = ggml_time_us();
        for (server_slot& slot : slots) {
            // skip the slot if it is not available
            if (!slot.available()) {
                continue;
            }
            // select the current slot if the criteria match
            if (slot.t_last_used < t_last) {
                t_last = slot.t_last_used;
                ret = &slot;
            }
        }

        if (ret != nullptr) {
            LOG_VERBOSE("selected slot by lru", {
                {"id_slot", ret->id},
                {"t_last", t_last},
                });
        }
    }
    if (ret) {
        auto& tokens = ret->cache_tokens;
        float f_keep = 0;
        size_t cache_token_size = tokens.size();
        if (!tokens.empty()) {
            if (ret->params.think_tokens.exclude) {
                server_tokens cache_exclude_think = tokens.get_tokens_exclude_think(ret->ctx, ret->params.think_tokens);
                server_tokens prompt_exclude_think = task.tokens.get_tokens_exclude_think(ret->ctx, ret->params.think_tokens);

                cache_token_size = cache_exclude_think.size();
                f_keep = calculate_slot_f_keep(*ret, ret->ctx, cache_exclude_think, prompt_exclude_think);
            }
            else {
                f_keep = calculate_slot_f_keep(*ret, ret->ctx, tokens, task.tokens);
            }
            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < cache_ram_similarity) {
                update_cache = true;
            }
        }

        update_cache = update_cache && prompt_cache;
        // cache prompts only for completion tasks
        update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

        // don't update the cache if the slot's context is above cache_ram_n_min
        update_cache = update_cache && cache_token_size >= cache_ram_n_min;

        LLAMA_LOG_INFO("======== Prompt cache: cache size: %d, n_keep: %d, n_discarded_prompt: %d, cache_ram_n_min: %d, f_keep: %.2f, cache_ram_similarity: %.2f\n",
            (int)tokens.size(), ret->n_kept_prompt, ret->n_discarded_prompt, cache_ram_n_min, f_keep, cache_ram_similarity);
        if (llama_flash_kv_is_enabled(ctx) &&
                task.type == SERVER_TASK_TYPE_COMPLETION &&
                !task.tokens.has_mtmd) {
            auto build_full_toks = [&](const llama_tokens & user_toks) -> llama_tokens {
                if (system_tokens.empty()) return user_toks;
                llama_tokens full;
                full.reserve(system_tokens.size() + user_toks.size());
                full.insert(full.end(), system_tokens.begin(), system_tokens.end());
                full.insert(full.end(), user_toks.begin(), user_toks.end());
                return full;
            };
            // Save the slot's existing prefix (including any generated turns) before evicting it.
            if (!tokens.empty() && !tokens.has_mtmd && ret->n_discarded_prompt == 0 &&
                    ret->ga_n == 1 && f_keep < 1.0f) {
                const llama_tokens full_slot_toks = build_full_toks(tokens.get_text_tokens());
                const int64_t t_sv = ggml_time_us();
                const size_t n_saved = llama_flash_kv_save_seq(
                        ctx, ret->id, full_slot_toks.data(), full_slot_toks.size());
                if (n_saved > 0) {
                    const uint32_t pt_sv = llama_flash_kv_page_tokens(ctx);
                    if (pt_sv > 0) {
                        ret->flash_kv_saved_pages = full_slot_toks.size() / pt_sv;
                    }
                    LLAMA_LOG_INFO("FlashKV queued %zu pages from slot %d in %.2f ms (non-blocking background ingest + NVMe write-behind)\n",
                            n_saved, ret->id, (ggml_time_us() - t_sv) / 1000.0);
                }
            }

            // Compute current live VRAM prefix match for this slot.
            const auto & task_toks = task.tokens.get_text_tokens();
            size_t vram_lcp = 0;
            if (!tokens.empty() && !tokens.has_mtmd && ret->n_discarded_prompt == 0 && ret->ga_n == 1) {
                const auto & slot_toks = tokens.get_text_tokens();
                const size_t n_cmp = std::min(slot_toks.size(), task_toks.size());
                while (vram_lcp < n_cmp && slot_toks[vram_lcp] == task_toks[vram_lcp]) {
                    ++vram_lcp;
                }
            }

            const llama_tokens full_task_toks = build_full_toks(task_toks);
            const size_t full_vram_lcp = system_tokens.size() + vram_lcp;
            const size_t max_restore = full_task_toks.size() > 0 ? full_task_toks.size() - 1 : 0;
            size_t restored_tokens = full_vram_lcp;
            const int64_t t_ld = ggml_time_us();
            if (llama_flash_kv_restore_prefix(ctx, ret->id,
                    full_task_toks.data(), full_task_toks.size(),
                    max_restore, full_vram_lcp, &restored_tokens) &&
                    restored_tokens >= system_tokens.size()) {
                const size_t restored_user = restored_tokens - system_tokens.size();
                const llama_tokens restored_vec(
                        task_toks.begin(), task_toks.begin() + restored_user);
                ret->cache_tokens = server_tokens(restored_vec, false);
                ret->n_discarded_prompt = 0;
                ret->n_kept_prompt = 0;
                {
                    const uint32_t pt_ld = llama_flash_kv_page_tokens(ctx);
                    ret->flash_kv_saved_pages = pt_ld > 0 ? (restored_tokens / pt_ld) : 0;
                }
                clear_checkpoints_and_spill(ret->server_cached_prompt.checkpoints);
                LLAMA_LOG_INFO("FlashKV restored %zu prefix tokens (delta +%zu) into slot %d in %.2f ms\n",
                        restored_tokens, restored_tokens - full_vram_lcp, ret->id,
                        (ggml_time_us() - t_ld) / 1000.0);
            }
        }
        if (update_cache) {
            const int64_t t_start = ggml_time_us();
            LLAMA_LOG_INFO("updating prompt cache\n");
            // copy cache tokens
            copy_data_to_cached_prompt(tokens, *ret);

            ret->prompt_save(*prompt_cache);
            LLAMA_LOG_INFO("prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
        // has prompts saved earlier to load
        if (prompt_cache && !prompt_cache->states.empty()) {
            const int64_t t_start = ggml_time_us();
            copy_data_to_cached_prompt(tokens, *ret);

            ret->prompt_load(*prompt_cache, task.tokens, cache_ram_similarity);
            prompt_cache->update();

            ret->cache_tokens = ret->server_cached_prompt.tokens.clone(); // recover cache tokens
            ret->n_discarded_prompt = ret->server_cached_prompt.n_discarded_prompt;
            ret->n_kept_prompt = ret->server_cached_prompt.n_kept_prompt;

            LLAMA_LOG_INFO("prompt cache load took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
    }
    return ret;
}

int32_t server_context::populate_vocab_pieces() {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab_pieces.size() == n_vocab) {
        return n_vocab;
    }
    vocab_pieces.clear();
    vocab_pieces.reserve(n_vocab);
    for (int32_t id = 0; id < n_vocab; ++id) {
        auto piece = common_token_to_piece(ctx, id, true);
        max_piece_len = std::max(piece.length(), max_piece_len);
        vocab_pieces.push_back(std::move(piece));
    }
    return n_vocab;
}

bool server_context::launch_slot_with_task(server_slot& slot, server_task& task) {
    slot_params defaults;
    defaults.speculative = params_base.speculative;

    // Sampling parameter defaults are loaded from the global server context (but individual requests can still override them)
    common_params_sampling default_sparams = params_base.sparams;
    // start each request from the defaults so per-request state that is only
    // conditionally overwritten below (logit_bias, elb_params,
    // dry_sequence_breakers, preserved_tokens, ...) cannot leak in from a
    // previous request served on this slot
    slot.sparams = default_sparams;
    auto& data = task.data;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (data.count("__oaicompat") != 0) {
        slot.oaicompat = true;
        slot.oaicompat_model = task.params.oaicompat_model;
    }
    else {
        slot.oaicompat = false;
        slot.oaicompat_model = "";
    }
    slot.params.oaicompat = task.params.oaicompat;
    slot.params.oaicompat_cmpl_id =task.params.oaicompat_cmpl_id;

    slot.oai_resp_thinking_block_started = false;
    slot.oai_resp_text_block_started = false;
    slot.oai_resp_id = "resp_" + random_string();
    slot.oai_resp_reasoning_id = "rs_" + random_string();
    slot.oai_resp_message_id = "msg_" + random_string();
    slot.oai_resp_fc_id.clear();
    slot.params.timings_per_token = json_value(data, "timings_per_token", false);
    slot.params.stream = json_value(data, "stream", false);
    auto stream_opt = json_value(data, "stream_options", json::object());
    slot.params.include_usage = json_value(stream_opt, "include_usage", false);
    slot.params.cache_prompt = json_value(data, "cache_prompt", true);
    slot.params.n_predict = json_value(data, "n_predict", json_value(data, "max_tokens", json_value(data, "max_completion_tokens", defaults.n_predict)));
    slot.saturate_predict = json_value(data, "saturate_predict", false);
    slot.sparams.top_k = json_value(data, "top_k", default_sparams.top_k);
    slot.sparams.top_p = json_value(data, "top_p", default_sparams.top_p);
    slot.sparams.min_p = json_value(data, "min_p", default_sparams.min_p);
    slot.sparams.tfs_z = json_value(data, "tfs_z", default_sparams.tfs_z);
    slot.sparams.typical_p = json_value(data, "typical_p", default_sparams.typical_p);
    slot.sparams.temp = json_value(data, "temperature", default_sparams.temp);
    slot.sparams.dynatemp_range = json_value(data, "dynatemp_range", default_sparams.dynatemp_range);
    slot.sparams.dynatemp_exponent = json_value(data, "dynatemp_exponent", default_sparams.dynatemp_exponent);
    slot.sparams.xtc_probability = json_value(data, "xtc_probability", default_sparams.xtc_probability);
    slot.sparams.xtc_threshold = json_value(data, "xtc_threshold", default_sparams.xtc_threshold);
    slot.sparams.top_n_sigma = json_value(data, "top_n_sigma", default_sparams.top_n_sigma);
    slot.sparams.penalty_last_n = json_value(data, "repeat_last_n", default_sparams.penalty_last_n);
    slot.sparams.penalty_repeat = json_value(data, "repeat_penalty", default_sparams.penalty_repeat);
    slot.sparams.penalty_freq = json_value(data, "frequency_penalty", default_sparams.penalty_freq);
    slot.sparams.penalty_present = json_value(data, "presence_penalty", default_sparams.penalty_present);
    slot.sparams.dry_multiplier = json_value(data, "dry_multiplier", default_sparams.dry_multiplier);
    slot.sparams.dry_base = json_value(data, "dry_base", default_sparams.dry_base);
    slot.sparams.dry_allowed_length = json_value(data, "dry_allowed_length", default_sparams.dry_allowed_length);
    slot.sparams.dry_penalty_last_n = json_value(data, "dry_penalty_last_n", default_sparams.dry_penalty_last_n);
    slot.sparams.mirostat = json_value(data, "mirostat", default_sparams.mirostat);
    slot.sparams.mirostat_tau = json_value(data, "mirostat_tau", default_sparams.mirostat_tau);
    slot.sparams.mirostat_eta = json_value(data, "mirostat_eta", default_sparams.mirostat_eta);
    slot.sparams.adaptive_target = json_value(data, "adaptive_target", default_sparams.adaptive_target);
    slot.sparams.adaptive_decay = json_value(data, "adaptive_decay", default_sparams.adaptive_decay);
    slot.sparams.adaptive_updt_w_cur = json_value(data, "adaptive_updt_w_cur", default_sparams.adaptive_updt_w_cur);
    slot.sparams.penalize_nl = json_value(data, "penalize_nl", default_sparams.penalize_nl);
    slot.params.n_keep = json_value(data, "n_keep", slot.params.n_keep);
    slot.params.n_discard = json_value(data, "n_discard", defaults.n_discard);
    slot.sparams.seed = json_value(data, "seed", default_sparams.seed);
    slot.sparams.n_probs = json_value(data, "n_probs", default_sparams.n_probs);
    slot.sparams.min_keep = json_value(data, "min_keep", default_sparams.min_keep);

    slot.params.post_sampling_probs = json_value(data, "post_sampling_probs", defaults.post_sampling_probs);

    // speculative decoding parameters
    try {
        slot.params.speculative = defaults.speculative;
        const bool has_flat_n_max = json_value_ptr(data, "speculative.n_max") != nullptr;
        const bool has_flat_n_min = json_value_ptr(data, "speculative.n_min") != nullptr;
        const bool has_flat_p_min = json_value_ptr(data, "speculative.p_min") != nullptr;

        slot.params.speculative.n_max = json_value(data, "speculative.n_max", params_base.speculative.n_max);
        if (has_flat_n_max) {
            slot.params.speculative.n_max_user_set = true;
        }
        slot.params.speculative.n_min = json_value(data, "speculative.n_min", params_base.speculative.n_min);
        slot.params.speculative.p_min = json_value(data, "speculative.p_min", params_base.speculative.p_min);

        server_reject_dead_speculative_request_overrides(data);

        const json stages = json_value(data, "speculative.stages", json());
        if (stages.is_null() && !slot.params.speculative.stages.empty()) {
            for (auto & stage : slot.params.speculative.stages) {
                if (has_flat_n_max) {
                    stage.n_max = -1;
                }
                if (has_flat_n_min) {
                    stage.n_min = -1;
                }
                if (has_flat_p_min) {
                    stage.p_min = -1.0f;
                }
            }
        }

        if (!stages.is_null()) {
            if (!stages.is_array()) {
                throw std::runtime_error("Error: speculative.stages must be an array");
            }

            const auto default_stages = defaults.speculative.get_resolved_stages();
            if (stages.size() != default_stages.size()) {
                throw std::runtime_error("Error: speculative.stages must provide the same number of stages configured at server startup");
            }

            slot.params.speculative.stages = default_stages;
            for (size_t i = 0; i < stages.size(); ++i) {
                const auto stage_override = server_parse_speculative_stage_json(stages[i]);
                if (stage_override.type != default_stages[i].type) {
                    throw std::runtime_error("Error: speculative.stages must preserve the stage types configured at server startup");
                }

                if (stage_override.has_n_max_override()) {
                    slot.params.speculative.stages[i].n_max = stage_override.n_max;
                }
                if (stage_override.has_n_min_override()) {
                    slot.params.speculative.stages[i].n_min = stage_override.n_min;
                }
                if (stage_override.has_p_min_override()) {
                    slot.params.speculative.stages[i].p_min = stage_override.p_min;
                }
                if (stage_override.has_mtp_heads_override()) {
                    slot.params.speculative.stages[i].mtp_heads = stage_override.mtp_heads;
                }
            }

            const auto resolved = slot.params.speculative.get_resolved_stages();
            slot.params.speculative.type = resolved.empty() ? COMMON_SPECULATIVE_TYPE_NONE : resolved.front().type;
        }

        slot.params.speculative.n_min = std::min(slot.params.speculative.n_max, slot.params.speculative.n_min);
        slot.params.speculative.n_min = std::max(slot.params.speculative.n_min, 0);
        slot.params.speculative.n_max = std::max(slot.params.speculative.n_max, 0);

        if (slot.can_speculate() &&
            llama_model_has_recurrent(model) &&
            slot.params.speculative.get_max_stage_n_max() > params_base.speculative.get_max_stage_n_max()) {
            send_error(task,
                "Error: speculative n_max=" + std::to_string(slot.params.speculative.get_max_stage_n_max()) +
                " exceeds the recurrent speculative startup limit of " + std::to_string(params_base.speculative.get_max_stage_n_max()) +
                "; restart the server with a higher n_max inside the configured --spec-type stages to reserve checkpoint capacity",
                    ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        if (!server_speculative_same_stage_types(slot.params.speculative, defaults.speculative)) {
            throw std::runtime_error("Error: per-request speculative stages must match the server startup stage types; only stage parameter overrides are supported");
        }

        if (slot.params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) && !params_base.has_mtp) {
            throw std::runtime_error("Error: MTP speculative stage requested, but the server was not started with MTP support");
        }

        if (slot.params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_DRAFT) && !params_base.speculative.has_dft()) {
            throw std::runtime_error("Error: draft speculative stage requested, but no draft model is loaded");
        }

        std::string spec_error;
        if (!common_speculative_validate_chain(slot.params.speculative, &spec_error)) {
            throw std::runtime_error("Error: invalid speculative request configuration: " + spec_error);
        }
        common_speculative_prepare_request(slot.spec, slot.params.speculative);
    } catch (const std::exception & e) {
        send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
        return false;
    }


    if (slot.sparams.penalty_last_n < -1) {
        throw std::runtime_error("Error: repeat_last_n must be >= -1");
    }

    if (slot.sparams.dry_penalty_last_n < -1) {
        throw std::runtime_error("Error: dry_penalty_last_n must be >= -1");
    }

    if (slot.sparams.penalty_last_n == -1) {
        // note: should be the slot's context and not the full context, but it's ok
        slot.sparams.penalty_last_n = llama_n_ctx(ctx);
    }

    if (slot.sparams.dry_penalty_last_n == -1) {
        slot.sparams.dry_penalty_last_n = llama_n_ctx(ctx);

    }
    if (slot.sparams.dry_base < 1.0f)
    {
        slot.sparams.dry_base = default_sparams.dry_base;
    }

    // sequence breakers for DRY
    {
        // Currently, this is not compatible with TextGen WebUI, Koboldcpp and SillyTavern format
        // Ref: https://github.com/oobabooga/text-generation-webui/blob/d1af7a41ade7bd3c3a463bfa640725edb818ebaf/extensions/openai/typing.py#L39

        if (data.contains("dry_sequence_breakers")) {
            slot.sparams.dry_sequence_breakers = json_value(data, "dry_sequence_breakers", std::vector<std::string>());
            if (slot.sparams.dry_sequence_breakers.empty()) {
                send_error(task, "Error: dry_sequence_breakers must be a non-empty array of strings", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
        }
    }

    // process "json_schema" and "grammar"
    if (data.contains("json_schema") && !data.contains("grammar")) {
        try {
            auto schema = json_value(data, "json_schema", json::object());
            LLAMA_LOG_DEBUG("JSON schema: %s\n", schema.dump(2).c_str());
            std::string grammar_str = json_schema_to_grammar(schema);
            SRV_DBG("Converted grammar: %s\n", grammar_str.c_str());
            slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, std::move(grammar_str) };
        }
        catch (const std::exception& e) {
            throw std::runtime_error(std::string("\"json_schema\": ") + e.what());
        }
    }
    else {
        slot.sparams.grammar = default_sparams.grammar;
        std::string grammar_str = json_value(data, "grammar", std::string());
        if (!grammar_str.empty()) {
            // grammar_type key is set by the server when converting chat template grammars
            std::string grammar_type = json_value(data, "grammar_type", std::string());
            if (grammar_type == "tool_calls") {
                slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, std::move(grammar_str) };
            } else {
                // explicit grammar from the user (API field "grammar")
                slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_USER, std::move(grammar_str) };
            }
            LLAMA_LOG_DEBUG("Grammar (%s): %s\n", grammar_type.c_str(), common_grammar_value(slot.sparams.grammar).c_str());
        }
        slot.sparams.grammar_lazy = json_value(data, "grammar_lazy", default_sparams.grammar_lazy);
        LLAMA_LOG_DEBUG("Grammar lazy: %s\n", slot.sparams.grammar_lazy ? "true" : "false");
    }

    if (slot.params.cache_prompt && slot.ga_n != 1) {
        LOG_WARNING("cache_prompt is not supported with group-attention", {});
        slot.params.cache_prompt = false;
    }

    if (slot.n_predict > 0 && slot.params.n_predict > slot.n_predict) {
        // Might be better to reject the request with a 400 ?
        LOG_WARNING("Max tokens to predict exceeds server configuration", {
            {"params.n_predict", slot.params.n_predict},
            {"slot.n_predict",   slot.n_predict},
            });
        slot.params.n_predict = slot.n_predict;
    }

    // infill
    slot.params.input_prefix = json_value(data, "input_prefix", defaults.input_prefix);
    slot.params.input_suffix = json_value(data, "input_suffix", defaults.input_suffix);

    // get prompt
    if (!task.infill) {
        slot.prompt_tokens = std::move(task.tokens);

        const auto & prompt = data.find("prompt");
        if (prompt != data.end()) {
            if (prompt->is_string() ||
                (prompt->is_array() && !prompt->empty() && prompt->at(0).is_number_integer())) {
                slot.prompt = *prompt;
            } else if (prompt->is_array() && prompt->size() == 1 && prompt->at(0).is_string()) {
                slot.prompt = *prompt;
            } else if (prompt->is_array() && prompt->size() == 1 && prompt->at(0).is_array()) {
                slot.prompt = prompt->at(0);
            }
        }
    }

    // penalize user-provided tokens
    {
        slot.sparams.penalty_prompt_tokens.clear();
        slot.sparams.use_penalty_prompt_tokens = false;

        const auto& penalty_prompt = data.find("penalty_prompt");

        if (penalty_prompt != data.end()) {
            if (penalty_prompt->is_string()) {
                const auto penalty_prompt_string = penalty_prompt->get<std::string>();
                slot.sparams.penalty_prompt_tokens = common_tokenize(model, penalty_prompt_string, false);

                if (slot.params.n_predict > 0) {
                    slot.sparams.penalty_prompt_tokens.reserve(slot.sparams.penalty_prompt_tokens.size() + slot.params.n_predict);
                }
                slot.sparams.use_penalty_prompt_tokens = true;

                LOG_VERBOSE("penalty_prompt_tokens", {
                    {"id_slot", slot.id},
                    {"tokens",  slot.sparams.penalty_prompt_tokens},
                    });
            }
            else if (penalty_prompt->is_array()) {
                const auto n_tokens = penalty_prompt->size();
                slot.sparams.penalty_prompt_tokens.clear();
                slot.sparams.penalty_prompt_tokens.reserve(n_tokens + std::max(0, slot.params.n_predict));

                const int n_vocab = llama_n_vocab(model);
                for (const auto& penalty_token : *penalty_prompt) {
                    if (penalty_token.is_number_integer()) {
                        const auto tok = penalty_token.get<llama_token>();
                        if (tok >= 0 && tok < n_vocab) {
                            slot.sparams.penalty_prompt_tokens.push_back(tok);
                        }
                    }
                }
                slot.sparams.use_penalty_prompt_tokens = true;

                LOG_VERBOSE("penalty_prompt_tokens", {
                    {"id_slot", slot.id},
                    {"tokens",  slot.sparams.penalty_prompt_tokens},
                    });
            }
        }
    }
    {
        auto it = data.find("chat_format");
        if (it != data.end()) {
            slot.params.chat_parser_params.format = static_cast<common_chat_format>(it->get<int>());
            LLAMA_LOG_DEBUG("Chat format: %s\n", common_chat_format_name(slot.params.chat_parser_params.format));
        }
        else {
            slot.params.chat_parser_params.format = defaults.chat_parser_params.format;
        }
        common_reasoning_format reasoning_format = params_base.reasoning_format;
        if (data.contains("reasoning_format")) {
            reasoning_format = common_reasoning_format_from_name(data.at("reasoning_format").get<std::string>());
        }
        slot.params.chat_parser_params.reasoning_format = reasoning_format;
        slot.params.chat_parser_params.reasoning_in_content = slot.params.stream && (reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY);
        slot.params.chat_parser_params.generation_prompt = json_value(data, "generation_prompt", std::string());
        slot.sparams.generation_prompt = slot.params.chat_parser_params.generation_prompt;
        LLAMA_LOG_DEBUG("Generation prompt: '%s'\n", slot.params.chat_parser_params.generation_prompt.c_str());
        slot.params.chat_parser_params.parse_tool_calls = json_value(data, "parse_tool_calls", false);
        if (data.contains("chat_parser")) {
            slot.params.chat_parser_params.parser.load(data.at("chat_parser").get<std::string>());
        } else {
            // Reset to default; otherwise a reused slot would apply the previous chat's PEG parser to non-chat outputs (e.g., /v1/completions).
            slot.params.chat_parser_params.parser = defaults.chat_parser_params.parser;
        }
    }
    {

        const auto preserved_tokens = data.find("preserved_tokens");
        if (preserved_tokens != data.end()) {
            slot.sparams.preserved_tokens.clear();
            for (const auto& t : *preserved_tokens) {
                auto ids = common_tokenize(model, t.get<std::string>(), /* add_special= */ false, /* parse_special= */ true);
                if (ids.size() == 1) {
                    LOG("Preserved token: %d\n", ids[0]);
                    slot.sparams.preserved_tokens.insert(ids[0]);
                }
                else {
                    // This may happen when using a tool call style meant for a model with special tokens to preserve on a model without said tokens.
                    LOG("Not preserved because more than 1 token: %s\n", t.get<std::string>().c_str());
                }
            }
        }
        const auto grammar_triggers = data.find("grammar_triggers");
        if (grammar_triggers != data.end()) {
            slot.sparams.grammar_triggers.clear();
            for (const auto& t : *grammar_triggers) {
                server_grammar_trigger ct(t);
                if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                    const auto& word = ct.value.value;
                    auto ids = common_tokenize(model, word, /* add_special= */ false, /* parse_special= */ true);
                    if (ids.size() == 1) {
                        auto token = ids[0];
                        if (std::find(slot.sparams.preserved_tokens.begin(), slot.sparams.preserved_tokens.end(), (llama_token)token) == slot.sparams.preserved_tokens.end()) {
                            throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                        }
                        LOG("Grammar trigger token: %d (`%s`)\n", token, word.c_str());
                        common_grammar_trigger trigger;
                        trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                        trigger.value = word;
                        trigger.token = token;
                        slot.sparams.grammar_triggers.push_back(std::move(trigger));
                    }
                    else {
                        LOG("Grammar trigger word: `%s`\n", word.c_str());
                        slot.sparams.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word });
                    }
                }
                else {
                    //slot.sparams.grammar_triggers.push_back(ct);
                    if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN) {
                        LLAMA_LOG_DEBUG("Grammar trigger pattern: `%s`\n", ct.value.value.c_str());
                    }
                    else if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL) {
                        LLAMA_LOG_DEBUG("Grammar trigger pattern full: `%s`\n", ct.value.value.c_str());
                    }
                    else {
                        throw std::runtime_error("Unknown grammar trigger type");
                    }
                    slot.sparams.grammar_triggers.emplace_back(std::move(ct.value));
                }
            }
        }

        if (slot.sparams.grammar_lazy && slot.sparams.grammar_triggers.empty()) {
            throw std::runtime_error("Error: no triggers set for lazy grammar!");
        }
    }

    // Parse reasoning budget sampler parameters
    {
        const int32_t budget = json_value(data, "reasoning_budget_tokens", (int32_t)-1);
        const auto start_tag = json_value(data, "reasoning_budget_start_tag", std::string());
        const auto end_tag = json_value(data, "reasoning_budget_end_tag", std::string());
        const auto message = json_value(data, "reasoning_budget_message", std::string());
        slot.sparams.reasoning_budget_tokens = budget;

        if (!start_tag.empty()) {
            slot.sparams.reasoning_budget_start = common_tokenize(vocab, start_tag, false, true);
        }
        if (!end_tag.empty()) {
            slot.sparams.reasoning_budget_end = common_tokenize(vocab, end_tag, false, true);
            slot.sparams.reasoning_budget_forced = common_tokenize(vocab, message + end_tag, false, true);

            SRV_DBG("reasoning budget: tokens=%d, generation_prompt='%s', start=%zu toks, end=%zu toks, forced=%zu toks\n",
                budget, slot.sparams.generation_prompt.c_str(),
                slot.sparams.reasoning_budget_start.size(),
                slot.sparams.reasoning_budget_end.size(),
                slot.sparams.reasoning_budget_forced.size());
        }
    }

    {  // apply logit bias
        for (const auto & saved : slot.ignore_eos_biases) {
            if (saved.present) slot.sparams.logit_bias[saved.token] = saved.bias;
            else slot.sparams.logit_bias.erase(saved.token);
        }
        slot.ignore_eos_biases.clear();
        const auto& logit_bias = data.find("logit_bias");
        if (logit_bias != data.end() && (logit_bias->is_object() || logit_bias->is_array())) {
            slot.sparams.logit_bias.clear(); // only clear if user sets it
        }
        if (logit_bias != data.end() && logit_bias->is_array()) {
            const int n_vocab = llama_n_vocab(model);
            for (const auto& el : *logit_bias) {
                // TODO: we may want to throw errors here, in case "el" is incorrect
                if (el.is_array() && el.size() == 2) {
                    float bias;
                    if (el[1].is_number()) {
                        bias = el[1].get<float>();
                    }
                    else if (el[1].is_boolean() && !el[1].get<bool>()) {
                        bias = -INFINITY;
                    }
                    else {
                        continue;
                    }

                    if (el[0].is_number_integer()) {
                        llama_token tok = el[0].get<llama_token>();
                        if (tok >= 0 && tok < n_vocab) {
                            slot.sparams.logit_bias[tok] = bias;
                        }
                    }
                    else if (el[0].is_string()) {
                        auto toks = common_tokenize(model, el[0].get<std::string>(), false);
                        for (auto tok : toks) {
                            slot.sparams.logit_bias[tok] = bias;
                        }
                    }
                }
            }
        }
        else if (logit_bias != data.end() && logit_bias->is_object()) {
            const int n_vocab = llama_vocab_n_tokens(vocab);
            for (const auto& el : logit_bias->items()) {
                float bias;
                const auto& key = el.key();
                const auto& value = el.value();
                if (value.is_number()) {
                    bias = value.get<float>();
                }
                else if (value.is_boolean() && !value.get<bool>()) {
                    bias = -INFINITY;
                }
                else {
                    continue;
                }

                char* end;
                llama_token tok = strtol(key.c_str(), &end, 10);
                if (*end == 0) {
                    if (tok >= 0 && tok < n_vocab) {
                        slot.sparams.logit_bias[tok] = bias;
                    }
                }
                else {
                    auto toks = common_tokenize(model, key, false);
                    for (auto tok : toks) {
                        slot.sparams.logit_bias[tok] = bias;
                    }
                }
            }
        }
        if (json_value(data, "ignore_eos", false) && has_eos_token) {
            // A model can have several terminal tokens. Ban each of them for
            // this request, then restore explicit biases at the next request.
            for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
                if (!llama_vocab_is_eog(vocab, token)) continue;
                const auto prior = slot.sparams.logit_bias.find(token);
                const bool present = prior != slot.sparams.logit_bias.end();
                slot.ignore_eos_biases.push_back({token, present, present ? prior->second : 0.0f});
                slot.sparams.logit_bias[token] = -INFINITY;
            }
        }

    }

    {
        // ban string
        int32_t banbuffer_size = json_value(data, "banbuffer_size", 0);
        slot.n_buffer = 0; // Ensure buffer calculation starts fresh for this slot
        slot.rewind_count_max = json_value(data, "rewind_count_max", -1);

        const auto& banned_strings = data.find("banned_strings");
        if (banned_strings != data.end() && banned_strings->is_array()) {
            slot.ban_phrases.clear();
            for (const auto& val : data["banned_strings"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        s = string_lower(s);
                        // Use string length instead of token count
                        if (s.length() > slot.n_buffer) {
                            slot.n_buffer = s.length();
                        }
                        slot.ban_phrases.push_back(s);
                    }
                }
            }
            std::sort(slot.ban_phrases.begin(), slot.ban_phrases.end(), [](const std::string& a, const std::string& b) {
                return a.length() > b.length();
                });
        } else if (params_base.ban_phrases.size() > 0) {
            if (params_base.n_buffer == 0) {
                slot.ban_phrases.clear();
                std::sort(params_base.ban_phrases.begin(), params_base.ban_phrases.end(), [](const std::string & a, const std::string & b) {
                    return a.length() > b.length();
                    });
                for (auto & val : params_base.ban_phrases) {
                    if (!val.empty()) {
                        val = string_lower(val);
                        // Use string length instead of token count
                        if (val.length() > slot.n_buffer) {
                            slot.n_buffer = val.length();
                        }
                        slot.ban_phrases.push_back(val);
                    }
                }
                params_base.n_buffer = slot.n_buffer;
            } else {
                slot.ban_phrases = params_base.ban_phrases;
                slot.n_buffer = params_base.n_buffer;
            }
        }

        // ban regex
        slot.ban_regex.clear();
        const auto& banned_regex = data.find("banned_regex");
        if (banned_regex != data.end() && banned_regex->is_array()) {
            for (const auto& val : data["banned_regex"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        try {
                            std::regex re(s);
                            slot.ban_regex.push_back(s);
                            if (s.length() > slot.n_buffer) {
                                slot.n_buffer = s.length();
                            }
                        } catch (const std::regex_error& e) {
                            send_error(task, "Invalid regex in banned_regex: " + s, ERROR_TYPE_INVALID_REQUEST);
                            return false;
                        }
                    }
                }
            }
        }

        // ban regex case insensitive
        slot.ban_regex_ci.clear();
        const auto& banned_regex_ci = data.find("banned_regex_case_insensitive");
        if (banned_regex_ci != data.end() && banned_regex_ci->is_array()) {
            for (const auto& val : data["banned_regex_case_insensitive"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        try {
                            std::regex re(s, std::regex_constants::icase);
                            slot.ban_regex_ci.push_back(s);
                            if (s.length() > slot.n_buffer) {
                                slot.n_buffer = s.length();
                            }
                        } catch (const std::regex_error& e) {
                            send_error(task, "Invalid regex in banned_regex_case_insensitive: " + s, ERROR_TYPE_INVALID_REQUEST);
                            return false;
                        }
                    }
                }
            }
        }
        const bool has_effective_bans = !slot.ban_regex_ci.empty() || !slot.ban_regex.empty() || !slot.ban_phrases.empty();
        if (has_effective_bans && params_base.can_ban_phrases &&
                llama_model_has_recurrent(model) && params_base.n_parallel > 1) {
            send_error(task, "recurrent ban rewind requires --parallel 1", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        if (has_effective_bans) {
            if (banbuffer_size > 0) {
                slot.n_buffer = banbuffer_size;
            } else {
                slot.n_buffer = slot.n_buffer + 1; // buffer is longest string/regex + 1
            }
        }
        slot.logit_bias = slot.sparams.logit_bias; // keep a copy to restore
        slot.ban_phrases_bias = json_value(data, "banned_bias", params_base.ban_phrases_bias);
        slot.banned_n = json_value(data, "banned_n", params_base.banned_n);
    }

    do  // populate allowlist biases
    {
        // TODO: JSON parsing for rules and keywords
        slot.allow_rules = params_base.allow_rules;
        if (slot.allow_rules.size() == 0) {
            slot.allow_biasess.clear();
            break;
        }
        slot.allow_kws = params_base.allow_kws;

        slot.allow_pieces = params_base.allow_pieces;
        const auto& allowlist_piece_array = data.find("allowlist_piece_array");
        if (allowlist_piece_array != data.end() && allowlist_piece_array->is_array()) {
            slot.allow_pieces.clear();
            for (const auto& piece: *allowlist_piece_array) {
                if (piece.is_string()) {
                    slot.allow_pieces.push_back(piece.get<std::string>());
                }
            }
        }

        slot.allow_kw_delay = json_value(data, "allowlist_keyword_delay", params_base.allow_kw_delay);
        // end of allowlist criteria update

        const int32_t n_vocab = populate_vocab_pieces();

        std::unordered_set<llama_token> allow_settoken;
        for (const auto& piece: slot.allow_pieces) {
            for (const auto token: common_tokenize(model, piece, false, true)) {
                allow_settoken.insert(token);
            }
        }

        auto n_rules = slot.allow_rules.size();
        if (n_rules > slot.allow_kws.size() + 1) {
            // one more rules than keyword, last rules do not expire
            n_rules = slot.allow_kws.size() + 1;
            slot.allow_rules.resize(n_rules);
        } else if (n_rules < slot.allow_kws.size()) {
            // every rules expire
            slot.allow_kws.resize(n_rules);
        }
        slot.allow_biasess.resize(n_rules);

        for (size_t i = 0; i < n_rules; ++i) {
            const auto& rules = slot.allow_rules[i];
            if ((i < slot.allow_rules_prev.size()) && (rules == slot.allow_rules_prev[i])) {
                continue;
            }
            LLAMA_LOG_DEBUG("%s: allowlist %zu is new\n", __func__, i);

            auto& biases = slot.allow_biasess[i];
            biases.resize(n_vocab);

            std::vector<uint32_t> cpts;
            std::vector<std::string> scripts;
            for (size_t id = 0; id < n_vocab; ++id) {
                const size_t n_cpt = llama_fill_from_utf8(&vocab_pieces[id], &cpts, &scripts);
                float bias = -INFINITY;

                // each codepoint must be found in
                for (size_t j = 0; j < n_cpt; ++j) {
                    bool in_rule = false;

                    // at least one rule
                    for (const auto& rule: rules) {
                        const bool in_range = (std::get<0>(rule) <= cpts[j]) && (cpts[j] <= std::get<1>(rule));
                        in_rule = in_range && ((std::get<2>(rule) == "*") || std::get<2>(rule) == scripts[j]);
                        if (in_rule) {
                            // earlier rule has higher priority
                            bias = std::max(bias, std::get<3>(rule));
                            break;
                        }
                    }
                    if (!in_rule) {
                        if ((scripts[j] == "common") || (scripts[j] == "inherited")) {
                            // for common or inherited codepoints (e.g. whitespace), defer to other codepoints in the token
                            continue;
                        }

                        // to shadow realm
                        bias = -INFINITY;
                        break;
                    }
                }
                biases[id] = bias;
            }

            float max_bias = -INFINITY;
            for (const auto& rule: rules) {
                max_bias = std::max(max_bias, std::get<3>(rule));
            }
            for (const auto token: allow_settoken) {
                biases[token] = max_bias;
            }
        }
    } while (false);
    slot.allow_rules_prev = slot.allow_rules;

    bool do_checkpoint = params_base.ctx_checkpoints_n > 0;
    // make checkpoints only for completion tasks
    do_checkpoint = do_checkpoint && task.type == SERVER_TASK_TYPE_COMPLETION;
    // make a checkpoint of the parts of the memory that cannot be rolled back.
    // checkpoints are created only if:
    // - the model architecture is marked as recurrent or hybrid, or has private per-position state (DSV4)
    params_base.do_checkpoint = do_checkpoint &&
        (llama_model_has_recurrent(llama_get_model(slot.ctx)) ||
         llama_kv_cache_is_compacted(slot.ctx));

    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not supported by recurrent model, it will be disabled");
        }
    }
    if (llama_model_is_split_mode_graph(llama_get_model(slot.ctx))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not implemented for split mode graph, it will be disabled");
        }
    }
    if (!llama_supports_ctx_shift(slot.ctx)) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not supported by this context's KV cache, it will be disabled");
        }
    }
    {
        const auto& stop = data.find("stop");
        if (stop != data.end() && stop->is_array()) {
            slot.params.antiprompt.clear();
            for (const auto& word : *stop) {
                if (!word.empty()) {
                    slot.params.antiprompt.push_back(word);
                }
            }
        }
    }

    {
        const auto samplers = data.find("samplers");
        if (samplers != data.end()) {
            if (samplers->is_array()) {
                slot.sparams.samplers_sequence = llama_sampling_types_from_names(*samplers, false);
            }
            else if (samplers->is_string()) {
                slot.sparams.samplers_sequence = llama_sampling_types_from_chars(samplers->get<std::string>());
            }
            else {
                slot.sparams.samplers_sequence = default_sparams.samplers_sequence;
            }
        }
    }

    {
        try
        {
            if (slot.ctx_sampling != nullptr) {
                common_sampler_free(slot.ctx_sampling);
                slot.ctx_sampling = nullptr;
            }
            slot.ctx_sampling = common_sampler_init(model, slot.sparams);
        }
        catch (std::exception & e) {
            std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
            send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        if (slot.ctx_sampling == nullptr) {
            // for now, the only error that may happen here is invalid grammar
            send_error(task, "Failed to parse grammar", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
    }

    do  // populate expiring logit bias
    {
        const auto & prev_elb_params = slot.prev_elb_params;

        const auto& expiring_logit_bias = data.find("expiring_logit_bias");
        if (expiring_logit_bias != data.end() && expiring_logit_bias->is_array()) {
            // has new params from api
            std::string content;
            for (const auto& line: data["expiring_logit_bias"]) {
                if (line.is_string()) {
                    content += line.get<std::string>() + "\n";
                }
            }
            try {
                argparse_expiring_logit_bias(content, slot.sparams);
            } catch (const std::invalid_argument& e) {
                std::cerr << e.what() << '\n';
            } catch (const std::out_of_range& e) {
                std::cerr << e.what() << '\n';
            }
        }

        const auto& elb_params = slot.sparams.elb_params;
        if (elb_params.empty()) {
            slot.ctx_sampling->elb_states.clear();
            break;
        }

        if (!slot.prev_elb_states.empty() && (elb_params == prev_elb_params)) {
            // reset and reuse previous states
            slot.ctx_sampling->elb_states = slot.prev_elb_states;
            for (auto& elb_state: slot.ctx_sampling->elb_states) {
                elb_state.countup = 0;
            }
            break;
        }

        const auto n_elb_param = elb_params.size();

        slot.ctx_sampling->elb_states.clear();
        slot.ctx_sampling->elb_states.reserve(n_elb_param);

        // 1 state <-> 1 exitword <-> 1+ entries
        for (int32_t i = 0; i < elb_params.size(); ++i) {
            const auto& [entries, exitword, op] = elb_params[i];

            if (op == ">>") {
                for (auto& elb_state: slot.ctx_sampling->elb_states) {
                    if (elb_state.jumpword.empty()) {
                        elb_state.jumpword = exitword;
                        elb_state.jump_idx = i + 1;
                        elb_state.search_word_len = std::max(elb_state.exitword.length(), elb_state.jumpword.length());
                    }
                }
            }

            slot.ctx_sampling->elb_states.push_back({ { }, { }, exitword, 0, 0, 0, "", 0, SSIZE(exitword), 0 });

            auto& first_tokens = slot.ctx_sampling->elb_states.back().first_tokens;
            auto& other_tokens = slot.ctx_sampling->elb_states.back().other_tokens;
            auto& delay = slot.ctx_sampling->elb_states.back().delay;
            auto& max_cond_len = slot.ctx_sampling->elb_states.back().max_cond_len;

            // 1 entry <-> 1 phrase <-> 1+ biases
            for (auto& entry: entries) {
                auto biases = entry.biases;
                if (biases.empty()) {
                    // expiring sampler bias
                    continue;
                }

                // expiring logit bias
                for (const auto& phrase: entry.phrases) {
                    auto duration = entry.duration;

                    const auto ids = common_tokenize(model, phrase, false, true);
                    if (!entry.is_range) {
                        // extrapolate
                        biases.resize(ids.size(), biases.back());
                    } else if (ids.size() == 1) {
                        biases[0] = biases.back();
                        biases.resize(1);
                    } else {
                        // interpolate
                        float bb = biases.back();
                        const float inc = (bb - biases.front()) / (ids.size() - 1);
                        biases.resize(ids.size());
                        for (int32_t j = ids.size() - 1; j >= 0; --j) {
                            biases[j] = bb;
                            bb -= inc;
                        }
                    }

                    if (biases[0] != 0.0f) {
                        // cond is piece for first_tokens (no match to bias)
                        first_tokens.push_back({ ids[0], biases[0], size_t(duration), common_token_to_piece(ctx, ids[0], true) });
                    }

                    int32_t m = 1;
                    if (duration < 0) {
                        // -1 is smallest infinite duration
                        duration ^= 0x7FFFFFFF;
                        m = -1;
                    }

                    std::string cond;
                    for (int32_t j = 1; j < ids.size(); ++j) {
                        // cond collects preceding string for other_tokens (match to bias)
                        cond += common_token_to_piece(ctx, ids[j - 1], true);
                        if (biases[j] == 0.0f) {
                            continue;
                        } else if (biases[j] > 0.0f) {
                            delay = std::max(size_t(duration + m * j), delay);
                        }
                        other_tokens.push_back({ ids[j], biases[j], size_t(duration + m * j), cond });
                    }
                    max_cond_len = std::max(SSIZE(cond), max_cond_len);
                }
            }
        }

        // sort by duration in descending order
        for (auto& elb_state: slot.ctx_sampling->elb_states) {
            std::sort(elb_state.first_tokens.begin(), elb_state.first_tokens.end(), [](const auto& a, const auto& b) {
                return a.duration > b.duration;
            });
            std::sort(elb_state.other_tokens.begin(), elb_state.other_tokens.end(), [](const auto& a, const auto& b) {
                return a.duration > b.duration;
            });
        }
    } while (false);
    slot.prev_elb_states = slot.ctx_sampling->elb_states;
    slot.prev_elb_params = slot.sparams.elb_params;

    slot.command = SLOT_COMMAND_LOAD_PROMPT;
    // slot.prompt_tokens.clear();

    LOG_INFO("slot is processing task", {
        {"id_slot", slot.id},
        {"id_task", slot.id_task},
        });
    slot.task = std::make_unique<const server_task>(std::move(task));
    return true;
}

void server_context::kv_cache_clear() {
    LOG_VERBOSE("clearing KV cache", {});

    // clear the entire KV cache
    llama_kv_cache_clear(ctx);
    for (auto & slot : slots) {
        if (slot.spec == nullptr) {
            continue;
        }

        common_speculative_clear_sequence(slot.spec, slot.id, true);
    }
    clean_kv_cache = false;
}

bool server_context::try_grow_elastic_kv(int32_t needed_slot_tokens, server_slot * requesting_slot) {
    if (!ctx || needed_slot_tokens <= 0) {
        return false;
    }
    const uint32_t max_ctx = llama_kv_cache_elastic_max_size(ctx);
    if (max_ctx == 0) {
        return false;
    }
    const int32_t n_slots = std::max<int32_t>(1, (int32_t) slots.size());
    int64_t used_other = 0;
    for (const auto & s : slots) {
        if (&s == requesting_slot) continue;
        used_other += std::max<int64_t>((int64_t) s.n_past, (int64_t) s.cache_tokens.size());
    }
    // Check if the requesting slot can already borrow existing unused pool headroom.
    if (requesting_slot != nullptr &&
        (int64_t) needed_slot_tokens + used_other <= (int64_t) n_ctx &&
        needed_slot_tokens > requesting_slot->n_ctx) {
        requesting_slot->n_ctx = std::min<int32_t>(n_ctx, needed_slot_tokens);
        return true;
    }
    if ((uint32_t) n_ctx >= max_ctx) {
        return false;
    }
    int64_t target_total = std::max<int64_t>(
        (int64_t) needed_slot_tokens * (int64_t) n_slots,
        (int64_t) needed_slot_tokens + used_other);
    if (target_total > (int64_t) max_ctx) {
        target_total = std::min<int64_t>((int64_t) max_ctx, std::max<int64_t>((int64_t) needed_slot_tokens + used_other, (int64_t) n_ctx + 4096));
    }
    if (target_total <= (int64_t) n_ctx) {
        return false;
    }
    if (!llama_kv_cache_elastic_grow(ctx, (uint32_t) target_total)) {
        return false;
    }
    n_ctx = (int32_t) llama_n_ctx(ctx);
    n_ctx_published.store(n_ctx, std::memory_order_release);
    const int32_t even_slot = std::max<int32_t>(1, n_ctx / n_slots);
    for (auto & s : slots) {
        s.n_ctx = std::min<int32_t>(n_ctx, std::max<int32_t>(s.n_ctx, even_slot));
    }
    if (requesting_slot != nullptr && requesting_slot->n_ctx < needed_slot_tokens &&
        (int64_t) needed_slot_tokens + used_other <= (int64_t) n_ctx) {
        requesting_slot->n_ctx = std::min<int32_t>(n_ctx, needed_slot_tokens);
    }
    LOG_INFO("elastic KV grew live", {
        {"n_ctx",      n_ctx},
        {"max_ctx",    (int32_t) max_ctx},
        {"slot_n_ctx", requesting_slot ? requesting_slot->n_ctx : even_slot},
    });
    return true;
}

static inline int server_decode(llama_context * ctx, const llama_batch & batch) {
#if 0
    static int64_t tot_time = 0;
    static int64_t ncalls   = 0;
    auto tim1 = ggml_time_us();
    int ret = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    auto tim2 = ggml_time_us();
    tot_time += tim2 - tim1;
    ++ncalls;
    LOG_INF("%s: %ld calls, %g ms, %g us/call\n", __func__, ncalls, 1e-3*tot_time, 1.*tot_time/ncalls);
    return ret;
#else
    return llama_decode(ctx, batch);
#endif
}

void server_context::invalidate_failed_decode_context() {
    // A failed graph can write part of the decode or shared KV maintenance.
    // Clearing only the current batch's sequence is therefore insufficient.
    llama_synchronize(ctx);
    llama_kv_cache_clear(ctx);
    for (auto & slot : slots) {
        if (slot.ctx != ctx) continue;
        common_speculative_clear_sequence(slot.spec, slot.id, true);
        slot.cache_tokens.clear();
        slot.n_past = 0;
        slot.n_past_prompt = 0;
        slot.n_past_se = 0;
        slot.n_discarded_prompt = 0;
        slot.n_kept_prompt = 0;
        slot.n_prompt_tokens_cache = 0;
        slot.ga_i = 0;
        clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
        slot.server_cached_prompt = server_prompt{};
        slot.checkpoint_pos = -1;
        slot.do_checkpoint = false;
        slot.sampled = LLAMA_TOKEN_NULL;
        slot.drafted.clear();
        slot.i_batch_dft.clear();
        slot.i_batch = -1;
        slot.prompt_batch_i0 = -1;
        slot.prompt_batch_i1 = -1;
        slot.token_buffer.clear();
        slot.rewind_count = 0;
        slot.n_buffer = 0;
        slot.rewind_status = false;
        if (slot.ctx_sampling != nullptr) common_sampler_reset(slot.ctx_sampling);
    }
    // A system-prefix replay clears KV again. Do not let prompt admission
    // restore a saved prefix before that replay and then reuse stale tokens.
    if (prompt_cache && prompt_cache->ctx == ctx) prompt_cache->states.clear();
    clean_kv_cache = false;
    // The shared system prefix was also removed and must be decoded again.
    system_need_update = !system_tokens.empty();
}

void server_context::system_prompt_update() {
    LOG_VERBOSE("system prompt update", {
        {"system_prompt", system_prompt},
        });

    kv_cache_clear();
    system_tokens.clear();

    if (!system_prompt.empty()) {
        system_tokens = ::common_tokenize(ctx, system_prompt, true);

        const int32_t n_batch = llama_n_batch(ctx);
        const int32_t n_tokens_prompt = system_tokens.size();

        for (int32_t i = 0; i < n_tokens_prompt; i += n_batch) {
            const int32_t n_tokens = std::min(n_batch, n_tokens_prompt - i);

            common_batch_clear(batch);

            for (int32_t j = 0; j < n_tokens; ++j) {
                common_batch_add(batch, system_tokens[i + j], i + j, { 0 }, false);
            }

            llama_set_target_argmax_only(ctx, false);
            const int ret = server_decode(ctx, batch);
            if (ret != 0) {
                LOG_ERROR("system prompt decode failed", {{"ret", ret}});
                invalidate_failed_decode_context();
                for (auto & slot : slots) {
                    if (slot.ctx != ctx || !slot.is_processing()) continue;
                    slot.state = SLOT_STATE_PROCESSING;
                    slot.command = SLOT_COMMAND_NONE;
                    slot.release();
                    send_error(slot, "Failed to decode the system prompt. Please retry the request.");
                }
                return;
            }
        }

        // assign the system KV cache to all parallel sequences (slots are 0..n_parallel-1)
        for (int32_t i = 1; i < params_base.n_parallel; ++i) {
            llama_kv_cache_seq_cp(ctx, 0, i, -1, -1);
        }
    }

    system_need_update = false;
}

bool server_context::system_prompt_set(const std::string& sys_prompt) {
    if (!sys_prompt.empty() &&
        (llama_model_is_deepseek4(model) || llama_model_is_openpangu(model))) {
        LOG_ERROR("server system prompts are unsupported for openPangu and DeepSeek4 because seq_cp does not copy private cache state", {});
        return false;
    }

    system_prompt = sys_prompt;

    LOG_VERBOSE("system prompt process", {
        {"system_prompt",  system_prompt},
        });

    // release all slots
    for (server_slot& slot : slots) {
        slot.release();
        slot.cache_tokens.clear();
        slot.n_past = 0;
        slot.n_past_prompt = 0;
        slot.n_discarded_prompt = 0;
        slot.n_kept_prompt = 0;
        slot.n_prompt_tokens_cache = 0;
        clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
        slot.checkpoint_pos = -1;
        slot.do_checkpoint = false;
        slot.do_rewind_chekpoint = false;
        if (slot.ctx_sampling != nullptr) {
            common_sampler_reset(slot.ctx_sampling);
        }
    }
    if (prompt_cache) {
        prompt_cache->states.clear();
    }

    system_need_update = true;
    return true;
}

// keep in sync with process_token(completion_token_output& result, server_slot& slot)
bool server_context::has_next_token(const completion_token_output& result,  server_slot& slot) {
    bool next = true;
    //std::string generate_text = slot.generated_text + result.text_to_send;
    //bool incomplete = validate_utf8(generate_text) < generate_text.size();
    //if (incomplete) {
    //    next = true;
    //}
    if (slot.n_decoded > 0 && !slot.has_budget(params_base)) {
        next = false;
    }
    if (llama_token_is_eog(model, result.tok)) {
        next = false;
    }
    auto n_ctx_train = llama_n_ctx_train(model);
    if (slot.params.n_predict < 1 && slot.n_predict < 1 && slot.ga_n == 1
        && slot.n_prompt_tokens + slot.n_decoded >= n_ctx_train) {
        next = false;
    }
    return next;
}


bool server_context::process_token(completion_token_output& result, server_slot& slot, bool last) {
    // remember which tokens were sampled - used for repetition penalties during sampling
    const bool is_eog = llama_token_is_eog(model, result.tok);
    // EOG is a control token, not content; keep it out even with --special.
    const std::string token_str = is_eog ? "" : result.text_to_send;
    slot.sampled = result.tok;

    // search stop word and delete it
    slot.last_gentxt_len = slot.generated_text.size();
    const std::string piece = slot.generated_text.substr(validate_utf8(slot.generated_text)) + token_str;
    slot.generated_text += token_str;
    slot.has_next_token = true;

    if (slot.ctx_sampling->params.use_penalty_prompt_tokens && result.tok != -1) {
        // we can change penalty_prompt_tokens because it is always created from scratch each request
        slot.ctx_sampling->params.penalty_prompt_tokens.push_back(result.tok);
    }

    // check if there is incomplete UTF-8 character at the end
    const size_t n_valid = validate_utf8(slot.generated_text);
    bool incomplete = n_valid < slot.generated_text.size();

    if (!incomplete) {
        size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

        const std::string str_test = slot.generated_text.substr(pos);
        bool send_text = true;

        size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
        if (stop_pos != std::string::npos) {
            slot.generated_text.erase(
                slot.generated_text.begin() + pos + stop_pos,
                slot.generated_text.end());
            pos = std::min(slot.n_sent_text, slot.generated_text.size());
        }
        else if (slot.has_next_token && !is_eog) {
            stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
            send_text = stop_pos == std::string::npos;
        }

        // check if there is any token to predict
        if (send_text) {
            // no send the stop word in the response
            result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
            slot.n_sent_text += result.text_to_send.size();
            // add the token to slot queue and cache
        }
        else {
            result.text_to_send = "";
        }

        completion_token_output sampled = result;
        sampled.text_to_send = piece;
        slot.add_token_string(sampled);
    }

    if (incomplete) {
        slot.has_next_token = true;
    }

    // check the limits
    if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
        slot.stopped_limit = true;
        slot.has_next_token = false;

        LOG_VERBOSE("stopped by limit", {
            {"id_slot",   slot.id},
            {"id_task",   slot.id_task},
            {"n_decoded", slot.n_decoded},
            {"n_predict", slot.params.n_predict},
            });
    }

    if (is_eog) {
        slot.stopped_eos = true;
        slot.has_next_token = false;
        // Preserve any previously held-back partial-stop text copied into result.text_to_send
        // above (token_str is already empty for EOG tokens).

        LOG_VERBOSE("eos token found", {});
    }

    auto n_ctx_train = llama_n_ctx_train(model);
    if (slot.params.n_predict < 1 && slot.n_predict < 1 && slot.ga_n == 1
        && slot.n_prompt_tokens + slot.n_decoded >= n_ctx_train) {
        LOG_WARNING("n_predict is not set and self-context extend is disabled."
            " Limiting generated tokens to n_ctx_train to avoid EOS-less generation infinite loop", {
        { "id_slot",              slot.id },
        { "params.n_predict",     slot.params.n_predict },
        { "slot.n_prompt_tokens", slot.n_prompt_tokens },
        { "slot.n_decoded",       slot.n_decoded },
        { "slot.n_predict",       slot.n_predict },
        { "n_slots",              params_base.n_parallel },
        { "slot.n_ctx",           slot.n_ctx },
        { "n_ctx",                n_ctx },
        { "n_ctx_train",          n_ctx_train },
        { "ga_n",                 slot.ga_n },
            });
        slot.truncated = true;
        slot.stopped_limit = true;
        slot.has_next_token = false; // stop prediction
    }
    log_text(params_base, "token:"+result.text_to_send);
    size_t n_end = incomplete ? n_valid : slot.generated_text.size();
    if (incomplete && last && !slot.has_next_token) {
        // the complete text before the incomplete character has not been checked for a stop string
        const std::string str_test = slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
        const size_t stop_pos = slot.find_stopping_strings(str_test, str_test.size(), true);
        if (stop_pos != std::string::npos) {
            n_end = slot.n_sent_text + stop_pos;
            slot.generated_text.erase(n_end);
        }
    }
    const bool release = last && !slot.has_next_token && slot.n_sent_text < n_end;
    if (slot.params.stream && (!incomplete || release)) {
        if (incomplete) {
            result.text_to_send.clear();
        }
        if (release) {
            // the generation ended without completing the stop string: send the text held back for it
            result.text_to_send += slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
            slot.n_sent_text = n_end;
        }
        send_partial_response(slot, result);
    }

    LOG_VERBOSE("next token", {
        {"id_slot",        slot.id},
        {"id_task",        slot.id_task},
        {"token",          result.tok},
        {"token_text",     tokens_to_output_formatted_string(ctx, result.tok)},
        {"has_next_token", slot.has_next_token},
        {"n_remain",       slot.n_remaining},
        {"n_decoded",      slot.n_decoded},
        {"stopped_eos",    slot.stopped_eos},
        {"stopped_word",   slot.stopped_word},
        {"stopped_limit",  slot.stopped_limit},
        {"stopping_word",  slot.stopping_word},
        });

    return slot.has_next_token; // continue
}

void server_context::populate_token_probs(const server_slot& slot, completion_token_output& result, bool post_sampling, bool special, int idx) {
    size_t n_probs = slot.sparams.n_probs;
    size_t n_vocab = llama_n_vocab(llama_get_model(ctx));

    if (post_sampling) {
        const auto* cur_p = common_sampler_get_candidates(slot.ctx_sampling);
        const size_t max_probs = cur_p->size;

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            if (cur_p->data[i].id == result.tok) {
                result.prob = cur_p->data[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(max_probs);
        for (size_t i = 0; i < std::min(max_probs, n_probs); i++) {
            result.probs.push_back({
                cur_p->data[i].id,
                common_token_to_piece(ctx, cur_p->data[i].id, special),
                cur_p->data[i].p
                });
        }
    }
    else {
        auto&& [sampled_token_p, cur] = get_token_probabilities(ctx, idx, result.tok, n_probs);

        // set probability for sampled token
        result.prob = sampled_token_p;

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < std::min(n_vocab, n_probs); i++) {
            result.probs.push_back({
                cur[i].id,
                common_token_to_piece(ctx, cur[i].id, special),
                cur[i].p
                });
        }
    }
}

json server_context::get_memory_data() const {
    std::vector<llama_memory_buft> mmproj;
    if (mctx) {
        mmproj.resize(mtmd_get_memory_usage(mctx, nullptr, 0));
        mtmd_get_memory_usage(mctx, mmproj.data(), (int32_t) mmproj.size());
    }

    // the target context, then the draft contexts of every slot
    std::vector<const llama_context *> ctxs = { ctx };
    for (const server_slot & slot : slots) {
        for (const llama_context * ctx_dft : common_speculative_get_draft_contexts(slot.spec)) {
            ctxs.push_back(ctx_dft);
        }
    }

    std::vector<llama_memory_row> rows(llama_memory_breakdown(ctxs.data(), (int32_t) ctxs.size(), mmproj.data(), (int32_t) mmproj.size(), nullptr, 0));
    llama_memory_breakdown(ctxs.data(), (int32_t) ctxs.size(), mmproj.data(), (int32_t) mmproj.size(), rows.data(), (int32_t) rows.size());

    json memory_data = json::array();
    for (size_t i = 0; i < rows.size(); ++i) {
        json entry = {
            { "name",    rows[i].name    },
            { "model",   rows[i].model   },
            { "context", rows[i].context },
            { "compute", rows[i].compute },
        };
        if (mctx) {
            entry["mmproj"] = rows[i].mmproj;
        }
        if (rows[i].is_device) {
            entry["total"] = rows[i].total;
            entry["free"]  = rows[i].free;
        }
        memory_data.push_back(entry);
    }
    return memory_data;
}

json server_context::get_formatted_generation(const server_slot& slot) const {
    const auto eos_bias = slot.sparams.logit_bias.find(llama_token_eos(model));
    const bool ignore_eos = eos_bias != slot.sparams.logit_bias.end() && eos_bias->second < 0.0f && std::isinf(eos_bias->second);

    std::vector<std::string> samplers_sequence;
    samplers_sequence.reserve(slot.sparams.samplers_sequence.size());
    for (const auto& sampler_type : slot.sparams.samplers_sequence) {
        samplers_sequence.emplace_back(llama_sampling_type_to_str(sampler_type));
    }

    auto grammar_triggers = json::array();
    for (const auto& trigger : slot.sparams.grammar_triggers) {
        grammar_triggers.push_back(trigger.to_json<json>());
    }

    return json{
        {"n_ctx",                     slot.n_ctx},
        {"n_predict",                 slot.n_predict},     // Server configured n_predict
        {"model",                     params_base.model_alias},
        {"seed",                      slot.sparams.seed},
        {"temperature",               slot.sparams.temp},
        {"dynatemp_range",            slot.sparams.dynatemp_range},
        {"dynatemp_exponent",         slot.sparams.dynatemp_exponent},
        {"top_k",                     slot.sparams.top_k},
        {"top_p",                     slot.sparams.top_p},
        {"min_p",                     slot.sparams.min_p},
        {"tfs_z",                     slot.sparams.tfs_z},
        {"typical_p",                 slot.sparams.typical_p},
        {"repeat_last_n",             slot.sparams.penalty_last_n},
        {"repeat_penalty",            slot.sparams.penalty_repeat},
        {"presence_penalty",          slot.sparams.penalty_present},
        {"frequency_penalty",         slot.sparams.penalty_freq},
        {"penalty_prompt_tokens",     slot.sparams.penalty_prompt_tokens},
        {"use_penalty_prompt_tokens", slot.sparams.use_penalty_prompt_tokens},
        {"dry_multiplier",            slot.sparams.dry_multiplier},
        {"dry_base",                  slot.sparams.dry_base},
        {"dry_allowed_length",        slot.sparams.dry_allowed_length},
        {"dry_penalty_last_n",        slot.sparams.dry_penalty_last_n},
        {"dry_sequence_breakers",     slot.sparams.dry_sequence_breakers},
        {"mirostat",                  slot.sparams.mirostat},
        {"mirostat_tau",              slot.sparams.mirostat_tau},
        {"mirostat_eta",              slot.sparams.mirostat_eta},
        {"adaptive_target",           slot.sparams.adaptive_target},
        {"adaptive_decay",            slot.sparams.adaptive_decay},
        {"adaptive_updt_w_cur",       slot.sparams.adaptive_updt_w_cur},
        {"penalize_nl",               slot.sparams.penalize_nl},
        {"stop",                      slot.params.antiprompt},
        {"max_tokens",                slot.params.n_predict}, // User configured n_predict
        {"n_keep",                    slot.params.n_keep},
        {"n_discard",                 slot.params.n_discard},
        {"ignore_eos",                ignore_eos},
        {"stream",                    slot.params.stream},
        {"logit_bias",                slot.sparams.logit_bias},
        {"n_probs",                   slot.sparams.n_probs},
        {"min_keep",                  slot.sparams.min_keep},
        {"grammar",                   slot.sparams.grammar.grammar},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          slot.sparams.preserved_tokens},
        {"chat_format",               common_chat_format_name(slot.params.chat_parser_params.format)},
        {"reasoning_format",          common_reasoning_format_name(slot.params.chat_parser_params.reasoning_format)},
        {"reasoning_in_content",      slot.params.chat_parser_params.reasoning_in_content},
        {"samplers",                  samplers_sequence}
    };
}

void server_context::send_error(const server_task& task, const std::string& error, const enum error_type type) {
    // Slot action handlers consume value results through the legacy receiver.
    // A polymorphic completion error would stay in the other response queue.
    if (task.type == SERVER_TASK_TYPE_SLOT_SAVE ||
        task.type == SERVER_TASK_TYPE_SLOT_RESTORE ||
        task.type == SERVER_TASK_TYPE_SLOT_ERASE ||
        task.type == SERVER_TASK_TYPE_SLOT_SAVE_GDN ||
        task.type == SERVER_TASK_TYPE_SLOT_RESTORE_GDN ||
        task.type == SERVER_TASK_TYPE_SLOT_CLEAR_GDN) {
        LOG_ERROR("task error", {{"id_multi", task.id_multi}, {"id_task", task.id}, {"error", error}});
        server_task_result result;
        result.id = task.id;
        result.id_multi = task.id_multi;
        result.error = true;
        result.data = format_error_response(error, type);
        queue_results.send(std::move(result));
        return;
    }
    send_error(task.id, task.id_multi, error, type);
}

void server_context::send_error(const server_slot& slot, const std::string& error, const enum error_type type) {
    send_error(slot.id_task, slot.id_multi, error, type, slot.n_prompt_tokens, slot.n_ctx);
}

void server_context::send_error(const int id_task, const int id_multi, const std::string& error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
    LOG_ERROR("task error", {
        {"id_multi", id_multi},
        {"id_task", id_task},
        {"error", error},
        });

    auto res = std::make_unique<server_task_result_error>();
    res->id = id_task;
    res->id_multi = id_multi;
    res->error = true;
    res->err_type = type;
    res->err_msg = error;
    res->n_prompt_tokens = n_prompt_tokens;
    res->n_ctx = n_ctx;
    queue_results.send(std::move(res));
}

void server_context::send_partial_response(server_slot& slot, completion_token_output tkn) {
    if (slot.task == nullptr) {
        return;
    }
    auto res = std::make_unique<server_task_result_cmpl_partial>();
    res->final_result = false;
    res->id = slot.id_task;
    res->id_multi = slot.id_multi;
    res->index = slot.task->index;
    res->error = false;
    res->stream = slot.params.stream;
    res->content = tkn.text_to_send;
    res->post_sampling_probs = slot.params.post_sampling_probs;
    res->oaicompat = slot.params.oaicompat;
    res->oaicompat_model = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.params.oaicompat_cmpl_id;
    res->oai_resp_id = slot.oai_resp_id;
    res->oai_resp_reasoning_id = slot.oai_resp_reasoning_id;
    res->oai_resp_message_id = slot.oai_resp_message_id;
    res->oai_resp_fc_id = slot.oai_resp_fc_id;
    res->n_decoded = slot.n_decoded;
    res->n_prompt_tokens = slot.n_prompt_tokens;
    res->data = json{
        {"content",    tkn.text_to_send},
        {"stop",       false},
        {"id_slot",    slot.id},
        {"multimodal", false}
    };
    if (server_response_needs_chat_parse(slot.params.oaicompat)) {
        slot.update_chat_msg(true, res->oaicompat_msg_diffs);

        res->anthropic_has_reasoning = !slot.chat_msg.reasoning_content.empty();

        res->anthropic_thinking_block_started = slot.anthropic_thinking_block_started;
        res->anthropic_text_block_started = slot.anthropic_text_block_started;

        res->oai_resp_thinking_block_started = slot.oai_resp_thinking_block_started;
        res->oai_resp_text_block_started = slot.oai_resp_text_block_started;

        for (const auto& diff : res->oaicompat_msg_diffs) {
            if (!diff.reasoning_content_delta.empty() && !slot.anthropic_thinking_block_started) {
                slot.anthropic_thinking_block_started = true;
            }
            if (!diff.content_delta.empty() && !slot.anthropic_text_block_started) {
                slot.anthropic_text_block_started = true;
            }
            if (!diff.reasoning_content_delta.empty() && !slot.oai_resp_thinking_block_started) {
                slot.oai_resp_thinking_block_started = true;
            }
            if (!diff.content_delta.empty() && !slot.oai_resp_text_block_started) {
                slot.oai_resp_text_block_started = true;
            }
            if (!diff.tool_call_delta.name.empty()) {
                slot.oai_resp_fc_id = diff.tool_call_delta.id;
            }
        }
    }

    // populate res->probs_output
    if (slot.sparams.n_probs > 0) {
        if (!server_response_needs_chat_parse(slot.params.oaicompat) || !res->oaicompat_msg_diffs.empty() || slot.n_decoded == 1) {
            res->probs_output.assign(slot.generated_token_probs.begin() + slot.n_sent_token_probs, slot.generated_token_probs.end());
            slot.n_sent_token_probs = slot.generated_token_probs.size();
        }
        res->data["completion_probabilities"] = probs_vector_to_json(ctx, res->probs_output);
    }

    if (slot.oaicompat) {
        res->data["oaicompat_token_ctr"] = slot.n_decoded;
        res->data["model"] = slot.oaicompat_model;
    }

    // populate timings if this is final response or timings_per_token is enabled
    if (slot.params.timings_per_token) {
        res->timings = slot.get_timings();
    }
    queue_results.send(std::move(res));
}

void server_context::send_final_response(server_slot& slot) {
    auto res = std::make_unique<server_task_result_cmpl_final>();
    res->final_result = true;
    res->id = slot.id_task;
    res->id_multi = slot.id_multi;
    res->index = slot.task->index;
    res->error = false;
    res->stop = true; // to do: set value
    res->termination = slot.stopped_word ? STOP_TYPE_WORD
        : slot.stopped_eos              ? STOP_TYPE_EOS
        : slot.stopped_limit            ? STOP_TYPE_LIMIT
                                        : STOP_TYPE_NONE;
    res->stream = slot.params.stream;
    res->include_usage = slot.params.include_usage;
    res->content = slot.generated_text;
    res->timings = slot.get_timings();
    res->post_sampling_probs = slot.params.post_sampling_probs;
    res->oaicompat = slot.params.oaicompat;
    res->oaicompat_cmpl_id = slot.params.oaicompat_cmpl_id;
    if (server_response_needs_chat_parse(slot.params.oaicompat)) {
        res->oaicompat_msg = slot.update_chat_msg(false, res->oaicompat_msg_diffs);
    }
    res->oai_resp_id = slot.oai_resp_id;
    res->oai_resp_reasoning_id = slot.oai_resp_reasoning_id;
    res->oai_resp_message_id = slot.oai_resp_message_id;
    res->n_decoded = slot.n_decoded;
    res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
    res->anthropic_thinking_block_started = slot.anthropic_thinking_block_started;
    res->anthropic_text_block_started = slot.anthropic_text_block_started;
    res->n_prompt_tokens = slot.n_prompt_tokens;
    res->oaicompat_model = slot.task->params.oaicompat_model;
    res->data = json{
        {"content",             !slot.params.stream ? slot.generated_text : ""},
        {"generated_text",      slot.generated_text},  // Always include full text for finish_reason logic
        {"id_slot",             slot.id},
        {"stop",                true},
        {"model",               params_base.model_alias},
        {"tokens_predicted",    slot.n_decoded},
        {"tokens_evaluated",    slot.n_prompt_tokens},
        {"generation_settings", get_formatted_generation(slot)},
        {"prompt",              slot.prompt},
        {"truncated",           slot.truncated},
        {"stopped_eos",         slot.stopped_eos},
        {"stopped_word",        slot.stopped_word},
        {"stopped_limit",       slot.stopped_limit},
        {"stopping_word",       slot.stopping_word},
        {"tokens_cached",       slot.n_past},
        {"timings",             slot.get_formatted_timings()},
        //{"oaicompat_chat_format",  slot.params.oaicompat_chat_format},
    };

    // populate res->probs_output
    if (slot.sparams.n_probs > 0) {
        res->probs_output = std::vector<completion_token_output>(
            slot.generated_token_probs.begin(),
            slot.generated_token_probs.end());
        res->data["completion_probabilities"] = probs_vector_to_json(ctx, res->probs_output);
    }

    if (slot.oaicompat) {
        res->data["oaicompat_token_ctr"] = slot.n_decoded;
        res->data["model"] = slot.oaicompat_model;
    }

    queue_results.send(std::move(res));
}

void server_context::send_embedding(const server_slot& slot, const llama_batch& batch) {
    auto res = std::make_unique<server_task_result_embd>();
    res->id = slot.task->id;
    res->index = slot.task->index;
    res->server_task_result::index = slot.task->index;
    res->n_tokens = slot.prompt_tokens.size();
    res->oaicompat = slot.task->params.oaicompat;

    const int n_embd = llama_model_n_embd(model);

    std::vector<float> embd_res(n_embd, 0.0f);

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
            continue;
        }

        const float* embd = nullptr;
        if (llama_pooling_type(slot.ctx) == LLAMA_POOLING_TYPE_NONE) {
            embd = llama_get_embeddings_ith(ctx, i);
        }
        else {
            embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
        }

        if (embd == nullptr) {
            SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

            res->embedding.push_back(std::vector<float>(n_embd, 0.0f));
            continue;
        }

        // normalize only when there is pooling
        if (llama_pooling_type(slot.ctx) != LLAMA_POOLING_TYPE_NONE) {
            common_embd_normalize(embd, embd_res.data(), n_embd, slot.task->params.embd_normalize);
            res->embedding.push_back(embd_res);
            break;
        }

        res->embedding.emplace_back(embd, embd + n_embd);
    }
    queue_results.send(std::move(res));
}

void server_context::send_decision(const server_slot& slot, int32_t i_batch) {
    auto res = std::make_unique<server_task_result_decision>();
    res->id = slot.task->id;
    res->index = slot.task->index;
    res->n_tokens = slot.n_prompt_tokens;

    const float * logits = llama_get_logits_ith(ctx, i_batch);
    if (logits == nullptr) {
        send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
        return;
    }
    const int32_t n_vocab = llama_n_vocab(model);
    for (const llama_token label : slot.task->decision.labels) {
        GGML_ASSERT(label >= 0 && label < n_vocab);
        res->scores.push_back(logits[label]);
    }
    queue_results.send(std::move(res));
}

void server_context::apply_server_biases(server_slot& slot) {
    auto& server_biases = slot.ctx_sampling->server_biases;

    if (slot.allow_idx < slot.allow_biasess.size()) {
        server_biases = &slot.allow_biasess[slot.allow_idx];
    } else {
        server_biases = nullptr;
    }
}

static size_t save_checkpoints_to_file(const std::string & filename, const std::list<server_prompt_checkpoint> & checkpoints) {
    if (checkpoints.size() == 0) {
        return 0;
    }
    std::ofstream file(filename, std::ios::binary);
    uint32_t magic = LLAMA_STATE_SEQ_MAGIC;
    file.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    uint32_t version = LLAMA_STATE_SEQ_VERSION;
    file.write(reinterpret_cast<const char *>(&version), sizeof(version));
    size_t count = checkpoints.size();
    file.write(reinterpret_cast<const char *>(&count), sizeof(count));

    for (const auto & checkpoint : checkpoints) {
        file.write(reinterpret_cast<const char *>(&checkpoint.pos_min), sizeof(checkpoint.pos_min));
        file.write(reinterpret_cast<const char *>(&checkpoint.pos_max), sizeof(checkpoint.pos_max));
        file.write(reinterpret_cast<const char *>(&checkpoint.n_tokens), sizeof(checkpoint.n_tokens));
        size_t data_len = checkpoint.data.size();
        file.write(reinterpret_cast<const char *>(&data_len), sizeof(data_len));
        if (data_len > 0) {
            file.write(reinterpret_cast<const char *>(checkpoint.data.data()), data_len * sizeof(uint8_t));
        }
    }
    size_t pos = file.tellp();
    file.close();
    return pos;
}

static size_t load_checkpoints_from_file(const std::string & filename, std::list<server_prompt_checkpoint> & checkpoints) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        return 0;
    }
    clear_checkpoints_and_spill(checkpoints);
    // version checks
    {
        uint32_t magic;
        file.read(reinterpret_cast<char *>(&magic), sizeof(magic));
        uint32_t version;
        file.read(reinterpret_cast<char *>(&version), sizeof(version));

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for checkpoint file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }
    // load the checkpoints
    {
        size_t count;
        file.read(reinterpret_cast<char *>(&count), sizeof(count));

        for (size_t i = 0; i < count; i++) {
            server_prompt_checkpoint checkpoint;
            file.read(reinterpret_cast<char *>(&checkpoint.pos_min), sizeof(checkpoint.pos_min));
            file.read(reinterpret_cast<char *>(&checkpoint.pos_max), sizeof(checkpoint.pos_max));
            // n_tokens occupies the same 8-byte slot as the old-format legacy
            // pos_min_prompt/pos_max_prompt pair; files saved before this change
            // read back n_tokens = 0
            file.read(reinterpret_cast<char *>(&checkpoint.n_tokens), sizeof(checkpoint.n_tokens));

            size_t data_len;
            file.read(reinterpret_cast<char *>(&data_len), sizeof(data_len));
            if (data_len > 0) {
                checkpoint.data.resize(data_len);
                file.read(reinterpret_cast<char *>(checkpoint.data.data()), data_len * sizeof(uint8_t));
            }
            checkpoints.push_back(checkpoint);
        }
    }
    size_t pos = file.tellg();
    file.close();
    return pos;
}

// spill one checkpoint's blob to disk as a single-checkpoint slot-file;
// the entry keeps positions and an empty data vector afterwards.
static std::string ckpt_spill_path(int slot_id, const server_prompt_checkpoint & ckpt, const std::string & dir) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/ckpt-s%d-p%d-n%lld.bin", dir.c_str(), slot_id, (int) ckpt.pos_max, (long long) ckpt.n_tokens);
    return std::string(buf);
}

static bool spill_checkpoint(int slot_id, server_prompt_checkpoint & ckpt, const std::string & dir) {
    if (ckpt.data.empty() || dir.empty()) {
        return !ckpt.data.empty();
    }
    const std::string path = ckpt_spill_path(slot_id, ckpt, dir);
    std::list<server_prompt_checkpoint> out;
    out.push_back(std::move(ckpt)); // data moves into the record, positions stay
    save_checkpoints_to_file(path, out);
    // read back with the shared loader (validates magic/version/records);
    // a corrupt blob falls back to full reprocessing right away, not on restore
    std::list<server_prompt_checkpoint> loaded;
    load_checkpoints_from_file(path, loaded);
    bool ok = loaded.size() == 1 && !loaded.front().data.empty()
        && loaded.front().pos_min == ckpt.pos_min && loaded.front().pos_max == ckpt.pos_max;
    if (!ok) {
        remove(path.c_str());
        ckpt = std::move(out.front());
        return false;
    }
    ckpt.spill_path = path;
    return true;
}

static bool load_spilled_checkpoint(server_prompt_checkpoint & ckpt) {
    if (!ckpt.data.empty()) {
        return true;
    }
    if (ckpt.spill_path.empty()) {
        return false;
    }
    std::list<server_prompt_checkpoint> loaded;
    load_checkpoints_from_file(ckpt.spill_path, loaded);
    if (loaded.size() != 1) {
        return false;
    }
    auto & e = loaded.front();
    if (e.pos_min != ckpt.pos_min || e.pos_max != ckpt.pos_max || e.data.empty()) {
        remove(ckpt.spill_path.c_str()); // stale or corrupt blob
        return false;
    }
    ckpt.data = std::move(e.data); // n_tokens/positions stay from the in-memory entry
    return true;
}

static size_t save_server_tokens_to_file(const std::string & filename, const server_tokens & tokens) {
    std::ofstream file(filename, std::ios::binary);
    json token_json = tokens.to_json();
    token_json["magic"] = LLAMA_SERVER_MAGIC;
    token_json["version"] = LLAMA_SERVER_VERSION;
    size_t pos = 0;
    if (file.is_open()) {
        file << token_json;
        pos = file.tellp();
        file.close();
    }
    return pos;
}

static size_t load_server_tokens_from_file(const std::string & filename,  server_tokens & tokens) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        return 0;
    }
    size_t pos = 0;
    json token_json;
    if (file.is_open()) {
        file >> token_json;
        pos = file.tellg();
        file.close();
    }
    uint32_t magic = token_json.value<uint32_t>("magic", 0);
    uint32_t version = token_json.value<uint32_t>("version", 0);
    if (magic != LLAMA_SERVER_MAGIC || version != LLAMA_SERVER_VERSION) {
        LLAMA_LOG_ERROR("%s: unknown (magic, version) for token file: %08x, %08x\n", __func__, magic, version);
        return 0;
    }
    tokens.from_json(token_json);

    return pos;
}

void server_context::process_single_task(server_task&& task) {
    switch (task.type) {
    case SERVER_TASK_TYPE_COMPLETION:
    case SERVER_TASK_TYPE_INFILL:
    case SERVER_TASK_TYPE_EMBEDDING:
    case SERVER_TASK_TYPE_RERANK:
    case SERVER_TASK_TYPE_DECISION:
    {
        const int id_slot = json_value(task.data, "id_slot", -1);

        server_slot* slot;

        if (id_slot != -1) {
            slot = get_slot_by_id(id_slot);
            if (slot == nullptr) {
                if (task.transient_lease_group != nullptr) {
                    server_complete_transient_lease_group(
                        transient_manager.get(), task.transient_lease_group, false);
                    task.transient_lease_group.reset();
                } else {
                    release_transient(task.transient_lease, false);
                    task.transient_lease = 0;
                }
                queue_tasks.notify_slot_changed();
                send_error(
                    task,
                    "requested slot does not exist",
                    ERROR_TYPE_INVALID_REQUEST);
                break;
            }
        }
        else {
            slot = get_available_slot(task);
        }

        if (slot == nullptr) {
            // if no slot is available, we defer this task for processing later
            LOG_VERBOSE("no slot is available", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }

        if (task.data.contains("system_prompt")) {
            std::string sys_prompt = json_value(task.data, "system_prompt", std::string());
            if (!system_prompt_set(sys_prompt)) {
                if (task.transient_lease_group != nullptr) {
                    server_complete_transient_lease_group(
                        transient_manager.get(), task.transient_lease_group, false);
                    task.transient_lease_group.reset();
                } else {
                    release_transient(task.transient_lease, false);
                    task.transient_lease = 0;
                }
                queue_tasks.notify_slot_changed();
                send_error(task, "server system prompts are unsupported for openPangu and DeepSeek4", ERROR_TYPE_INVALID_REQUEST);
                break;
            }

            for (server_slot& slot : slots) {
                slot.n_past = 0;
                slot.n_past_se = 0;
            }
            if (task.transient_lease_group != nullptr) {
                // system_prompt_set() has already cleared/changed target KV
                // and prompt caches. The prior exact MTP owner is now stale
                // even if later request parsing fails before slot launch.
                task.transient_lease_group->commit = true;
            }
        }

        if (transient_manager != nullptr) {
            const bool multimodal = task.tokens.has_mtmd_data();
            const bool module_enabled = transient_supports(multimodal);
            if (multimodal && !module_enabled) {
                if (task.transient_lease_group != nullptr) {
                    server_complete_transient_lease_group(
                        transient_manager.get(), task.transient_lease_group, false);
                    task.transient_lease_group.reset();
                } else {
                    release_transient(task.transient_lease, false);
                    task.transient_lease = 0;
                }
                queue_tasks.notify_slot_changed();
                send_error(
                    task,
                    "multimodal requests are disabled by the active transient policy",
                    ERROR_TYPE_NOT_SUPPORTED);
                break;
            }
            // A disabled MTP policy intentionally falls back to target-only
            // text generation; multimodal input has no equivalent fallback.
            if (module_enabled && task.transient_lease == 0 &&
                    task.transient_lease_group == nullptr) {
                std::string error;
                task.transient_lease = acquire_transient(multimodal, error);
                if (task.transient_lease == 0) {
                    LOG_VERBOSE("transient module is currently unavailable; deferring task", {
                        {"id_task", task.id}, {"error", error},
                    });
                    queue_tasks.defer(std::move(task));
                    break;
                }
            }
        }

        slot->reset();

        slot->id_task = task.id;
        slot->id_multi = task.id_multi;
        slot->infill = task.infill;
        slot->embedding = task.embedding;

        const auto resolve_task_transient = [&](bool success) noexcept {
            if (task.transient_lease_group != nullptr) {
                server_complete_transient_lease_group(
                    transient_manager.get(), task.transient_lease_group, success);
                task.transient_lease_group.reset();
            } else {
                release_transient(task.transient_lease, success);
                task.transient_lease = 0;
            }
            queue_tasks.notify_slot_changed();
        };

        bool launched = false;
        try {
            launched = launch_slot_with_task(*slot, task);
        } catch (const std::exception & exception) {
            // Retire exact transient ownership before formatting or publishing
            // the request error. launch_slot_with_task moves the task into the
            // slot only after all parsing/allocation work has completed.
            resolve_task_transient(false);
            send_error(task, exception.what(), ERROR_TYPE_INVALID_REQUEST);
            LOG_ERROR("exception while launching slot", {
                {"id_task", task.id}, {"error", exception.what()},
            });
            break;
        } catch (...) {
            resolve_task_transient(false);
            send_error(task, "unknown exception while launching slot", ERROR_TYPE_SERVER);
            LOG_ERROR("unknown exception while launching slot", {
                {"id_task", task.id},
            });
            break;
        }

        if (!launched) {
            resolve_task_transient(false);
            LOG_ERROR("error while launching slot", task.data);
            break;
        }
    } break;
    case SERVER_TASK_TYPE_CANCEL:
    {
        // Pending multimodal tasks can already own a pre-tokenization handoff
        // lease. Extract and release them on this owner thread before their
        // task objects are destroyed.
        auto pending = queue_tasks.take_pending_tasks(task.id_target);
        for (auto & pending_task : pending) {
            if (pending_task.transient_lease_group != nullptr) {
                server_complete_transient_lease_group(
                    transient_manager.get(), pending_task.transient_lease_group, false);
                pending_task.transient_lease_group.reset();
            } else if (pending_task.transient_lease != 0) {
                release_transient(pending_task.transient_lease, true);
                pending_task.transient_lease = 0;
            }
        }
        queue_tasks.notify_slot_changed();
        // release slot linked with the task id
        for (auto& slot : slots) {
            if (slot.id_task == task.id_target) {
                slot.release();
                break;
            }
        }
    } break;
    case SERVER_TASK_TYPE_NEXT_RESPONSE:
    {
        // do nothing
    } break;
    case SERVER_TASK_TYPE_TRANSIENT_ACQUIRE:
    {
        const bool multimodal = task.data.value("multimodal", false);
        const bool restore_prior = task.data.value("restore_prior", false);
        if (transient_manager == nullptr) {
            server_send_transient_rpc_error(
                queue_results, task, "transient modules are not configured");
            break;
        }
        if (!transient_supports(multimodal)) {
            server_send_transient_rpc_error(
                queue_results, task,
                multimodal
                    ? "multimodal requests are disabled by the active transient policy"
                    : "MTP requests are disabled by the active transient policy");
            break;
        }
        std::string error;
        const uint64_t lease = acquire_transient(multimodal, error, restore_prior);
        if (lease == 0) {
            const bool retryable =
                error.find("insufficient evictable transient capacity") != std::string::npos ||
                error.find("active residency epoch") != std::string::npos ||
                error.find("blocked by policy reconfiguration") != std::string::npos;
            if (retryable) {
                queue_tasks.defer(std::move(task));
                break;
            }
            server_send_transient_rpc_error(
                queue_results, task,
                error.empty() ? "transient module is currently unavailable" : error);
            break;
        }
        server_task_result result;
        result.id = task.id;
        result.id_multi = task.id_multi;
        result.stop = true;
        result.error = false;
        result.data = {{"lease", lease}};
        queue_results.send(std::move(result));
    } break;
    case SERVER_TASK_TYPE_TRANSIENT_RELEASE:
    {
        if (transient_manager == nullptr) {
            server_send_transient_rpc_error(
                queue_results, task, "transient modules are not configured");
            break;
        }
        const uint64_t lease = task.data.value("lease", uint64_t(0));
        const bool success = task.data.value("success", true);
        std::string error;
        if (lease != 0 && !transient_manager->release(lease, success, &error)) {
            GGML_ABORT("owner RPC could not retire transient residency lease: %s\n",
                error.c_str());
        }
        queue_tasks.notify_slot_changed();
        server_task_result result;
        result.id = task.id;
        result.id_multi = task.id_multi;
        result.stop = true;
        result.error = false;
        result.data = {{"released", true}};
        queue_results.send(std::move(result));
    } break;
    case SERVER_TASK_TYPE_METRICS:
    {
        json slots_data = json::array();

        int n_idle_slots = 0;
        int n_processing_slots = 0;

        for (server_slot& slot : slots) {
            json slot_data = get_formatted_generation(slot);
            slot_data["id"] = slot.id;
            slot_data["id_task"] = slot.id_task;
            slot_data["state"] = slot.state;
            slot_data["prompt"] = slot.prompt;
            slot_data["n_past"] = slot.n_past;
            slot_data["n_prompt_tokens"] = slot.n_prompt_tokens;
            slot_data["n_prompt_tokens_cache"] = slot.n_prompt_tokens_cache;
            slot_data["radix_shared_tokens"] = slot.radix_shared_tokens;
            slot_data["gdn_cartridge"] = slot.gdn_cartridge_name;
            slot_data["gdn_cartridge_tokens"] = slot.gdn_cartridge_tokens;
            slot_data["gdn_cartridge_bytes"] = slot.gdn_cartridge_data.size();
            slot_data["n_draft_total"] = slot.n_draft_total;
            slot_data["n_draft_accepted"] = slot.n_draft_accepted;
            slot_data["t_token_generation"] = slot.t_token_generation;
            slot_data["next_token"] = {
                {"has_next_token", slot.has_next_token},
                {"n_remain",       slot.n_remaining},
                {"n_decoded",      slot.n_decoded},
                {"stopped_eos",    slot.stopped_eos},
                {"stopped_word",   slot.stopped_word},
                {"stopped_limit",  slot.stopped_limit},
                {"stopping_word",  slot.stopping_word},
            };

            if (slot_data["state"] == SLOT_STATE_IDLE) {
                n_idle_slots++;
            }
            else {
                n_processing_slots++;
            }

            slots_data.push_back(slot_data);
        }
        LOG_INFO("slot data", {
            {"id_task",            task.id},
            {"n_idle_slots",       n_idle_slots},
            {"n_processing_slots", n_processing_slots}
            });

        LOG_VERBOSE("slot data", {
            {"id_task",            task.id},
            {"n_idle_slots",       n_idle_slots},
            {"n_processing_slots", n_processing_slots},
            {"slots",              slots_data}
            });

        server_task_result res;
        res.id = task.id;
        res.id_multi = task.id_multi;
        res.error = false;
        res.data = {
            { "idle",                            n_idle_slots       },
            { "processing",                      n_processing_slots },
            { "deferred",                        queue_tasks.queue_tasks_deferred.size() },
            { "t_start",                         metrics.t_start},

            { "n_prompt_tokens_processed_total", metrics.n_prompt_tokens_processed_total},
            { "t_tokens_generation_total",       metrics.t_tokens_generation_total},
            { "n_tokens_predicted_total",        metrics.n_tokens_predicted_total},
            { "t_prompt_processing_total",       metrics.t_prompt_processing_total},

            { "n_prompt_tokens_processed",       metrics.n_prompt_tokens_processed},
            { "t_prompt_processing",             metrics.t_prompt_processing},
            { "n_tokens_predicted",              metrics.n_tokens_predicted},
            { "t_tokens_generation",             metrics.t_tokens_generation},

            { "kv_cache_tokens_count",           llama_get_kv_cache_token_count(ctx)},
            { "kv_cache_used_cells",             llama_get_kv_cache_used_cells(ctx)},

            { "slots",                           slots_data },
        };

        {
            llama_ese_telemetry tel = {};
            llama_get_ese_telemetry(ctx, &tel);
            const uint64_t l1_tot = tel.expert_l1_hits + tel.expert_l1_misses;
            const uint64_t l2_tot = tel.expert_l2_hits + tel.expert_l2_misses;
            const uint64_t fkv_tot = tel.flash_kv_sparse_hits + tel.flash_kv_sparse_misses;
            const double l1_hr = l1_tot > 0 ? (double) tel.expert_l1_hits / (double) l1_tot : 0.0;
            const double l2_hr = l2_tot > 0 ? (double) tel.expert_l2_hits / (double) l2_tot : 0.0;
            const double fkv_hr = fkv_tot > 0 ? (double) tel.flash_kv_sparse_hits / (double) fkv_tot : 0.0;
            const double fkv_red = tel.flash_kv_sparse_misses > 0
                ? (double) tel.flash_kv_pages_possible / (double) tel.flash_kv_sparse_misses
                : (tel.flash_kv_pages_selected > 0
                    ? (double) tel.flash_kv_pages_possible / (double) tel.flash_kv_pages_selected : 1.0);
            res.data["ese"] = {
                {"process", {
                    {"rss_bytes",         tel.rss_bytes},
                    {"peak_rss_bytes",    tel.peak_rss_bytes},
                    {"vram_used_bytes",   tel.vram_used_bytes},
                    {"vram_total_bytes",  tel.vram_total_bytes},
                    {"pinned_host_bytes", tel.pinned_host_bytes},
                }},
                {"experts", {
                    {"active",            tel.expert_cache_active},
                    {"layers",            tel.expert_layers},
                    {"l1_slots",          tel.expert_l1_slots},
                    {"l1_vram_bytes",     tel.expert_l1_vram_bytes},
                    {"l1_hits",           tel.expert_l1_hits},
                    {"l1_misses",         tel.expert_l1_misses},
                    {"l1_hit_ratio",      l1_hr},
                    {"l2_capacity_bytes", tel.expert_l2_capacity_bytes},
                    {"l2_slots",          tel.expert_l2_slots},
                    {"l2_hits",           tel.expert_l2_hits},
                    {"l2_misses",         tel.expert_l2_misses},
                    {"l2_hit_ratio",      l2_hr},
                    {"l3_dio_bytes",      tel.expert_l3_dio_bytes},
                    {"l3_dio_reads",      tel.expert_l3_dio_reads},
                    {"p2p_hits",               tel.expert_p2p_hits},
                    {"p2p_bytes",              tel.expert_p2p_bytes},
                    {"l2_victim_writes",       tel.expert_l2_victim_writes},
                    {"l2_victim_bytes",        tel.expert_l2_victim_bytes},
                    {"l2_cross_prefetches",    tel.expert_l2_cross_prefetches},
                    {"l2_cross_prefetch_hits", tel.expert_l2_cross_prefetch_hits},
                    {"hybrid_cpu_experts",     tel.expert_hybrid_cpu_experts},
                    {"hybrid_cpu_routes",      tel.expert_hybrid_cpu_routes},
                    {"hybrid_cpu_bytes_saved", tel.expert_hybrid_cpu_bytes_saved},
                    {"auto_vram_active",       tel.auto_vram_active},
                    {"vmm_grow_count",    tel.vmm_grow_count},
                    {"vmm_shrink_count",  tel.vmm_shrink_count},
                    {"vmm_reclaimed_bytes", tel.vmm_reclaimed_bytes},
                }},
                {"flash_kv", {
                    {"stream_active",     tel.flash_kv_stream_active},
                    {"sparse_active",     tel.flash_kv_sparse_active},
                    {"host_bytes",        tel.flash_kv_host_bytes},
                    {"vram_bytes",        tel.flash_kv_vram_bytes},
                    {"sparse_hits",       tel.flash_kv_sparse_hits},
                    {"sparse_misses",     tel.flash_kv_sparse_misses},
                    {"sparse_hit_ratio",  fkv_hr},
                    {"pcie_reduction",    fkv_red},
                    {"nvme_read_bytes",   tel.flash_kv_nvme_read_bytes},
                    {"nvme_write_bytes",  tel.flash_kv_nvme_write_bytes},
                    {"p2p_hits",          tel.flash_kv_p2p_hits},
                    {"p2p_bytes",         tel.flash_kv_p2p_bytes},
                    {"p2p_vram_bytes",    tel.flash_kv_p2p_vram_bytes},
                }},
                {"radix", {
                    {"enabled",                     params_base.radix_prefix_sharing},
                    {"occupied_cells",              tel.kv_occupied_cells},
                    {"logical_refs",                tel.kv_logical_refs},
                    {"shared_cells",                tel.kv_shared_cells},
                    {"saved_cells",                 tel.kv_radix_saved_cells},
                    {"saved_bytes",                 tel.kv_radix_saved_bytes},
                    {"cow_hits",                    metrics.radix_cow_hits},
                    {"cow_tokens_saved",            metrics.radix_cow_tokens_saved},
                    {"chunked_prefill_tokens",      params_base.chunked_prefill_tokens},
                    {"chunked_prefill_interleaves", metrics.chunked_prefill_interleaves},
                }},
                {"kvbits", {
                    {"active",            tel.kvbits_active},
                    {"cuda_active",       tel.kvbits_cuda_active},
                    {"r",                 tel.kvbits_r},
                    {"g_slice",           tel.kvbits_g_slice},
                    {"s_slice",           tel.kvbits_s_slice},
                    {"bytes_per_token",   tel.kvbits_bytes_per_token},
                    {"n_tokens",          tel.kvbits_n_tokens},
                    {"capacity_tokens",   tel.kvbits_capacity_tokens},
                    {"vram_bytes",        tel.kvbits_vram_bytes},
                    {"fp16_equiv_bytes",  tel.kvbits_fp16_equiv_bytes},
                    {"compression_ratio", tel.kvbits_vram_bytes > 0
                        ? (double) tel.kvbits_fp16_equiv_bytes / (double) tel.kvbits_vram_bytes : 1.0},
                    {"codec_bytes",       tel.kvbits_codec_bytes},
                    {"encode_calls",      tel.kvbits_encode_calls},
                    {"attn_calls",        tel.kvbits_attn_calls},
                }},
                {"elastic_kv", {
                    {"active",            tel.elastic_kv_active},
                    {"size",              tel.elastic_kv_size},
                    {"soft_limit",        tel.elastic_kv_soft_limit},
                    {"max_size",          tel.elastic_kv_max_size},
                    {"mapped_bytes",      tel.elastic_kv_mapped_bytes},
                    {"reserved_bytes",    tel.elastic_kv_reserved_bytes},
                    {"bytes_per_token",   tel.elastic_kv_bytes_per_token},
                    {"grow_count",        tel.elastic_kv_grow_count},
                    {"grow_total_ms",     tel.elastic_kv_grow_total_ms},
                }},
            };

            llama_ple_cartridge_telemetry ple_tel = {};
            llama_ple_cartridge_entry_telemetry ple_entries[32] = {};
            llama_get_ple_cartridge_telemetry(ctx, &ple_tel, ple_entries, 32);
            json ple_list = json::array();
            const uint32_t n_carts = std::min<uint32_t>(ple_tel.num_cartridges, 32);
            for (uint32_t i = 0; i < n_carts; ++i) {
                const auto & c = ple_entries[i];
                ple_list.push_back({
                    {"name",          std::string(c.name)},
                    {"domain",        std::string(c.domain)},
                    {"num_rows",      c.num_rows},
                    {"memory_bytes",  c.memory_bytes},
                    {"total_hits",    c.total_hits},
                    {"active_tokens", c.active_tokens},
                    {"scale",         c.scale},
                    {"last_gate",     c.last_gate},
                    {"last_ema",      c.last_ema},
                    {"is_primary",    c.is_primary},
                });
            }
            const char * ple_mode_str = ple_tel.router_mode == LLAMA_PLE_CARTRIDGE_ROUTER_AUTO ? "auto"
                : (ple_tel.router_mode == LLAMA_PLE_CARTRIDGE_ROUTER_ALWAYS ? "always" : "off");
            res.data["ese"]["ple_cartridges"] = {
                {"active",         ple_tel.active},
                {"router_mode",    ple_mode_str},
                {"top_k",          ple_tel.top_k},
                {"temperature",    ple_tel.temperature},
                {"primary_index",  ple_tel.primary_index},
                {"num_cartridges", ple_tel.num_cartridges},
                {"total_tokens",   ple_tel.total_tokens},
                {"total_hits",     ple_tel.total_hits},
                {"route_switches", ple_tel.route_switches},
                {"memory_bytes",   ple_tel.memory_bytes},
                {"cartridges",     std::move(ple_list)},
            };

            llama_mhc_loop_telemetry loop_tel = {};
            llama_get_mhc_loop_telemetry(ctx, &loop_tel);
            const char * loop_gate_str =
                loop_tel.gate_mode == LLAMA_MHC_LOOP_GATE_ALWAYS  ? "always"  :
                loop_tel.gate_mode == LLAMA_MHC_LOOP_GATE_ENTROPY ? "entropy" :
                loop_tel.gate_mode == LLAMA_MHC_LOOP_GATE_AUTO    ? "auto"    : "off";
            const double avg_extra = loop_tel.total_tokens > 0
                ? double(loop_tel.total_extra_loops) / double(loop_tel.total_tokens)
                : 0.0;
            json loop_hist_json = json::array();
            for (int hi = 0; hi < 8; ++hi) {
                loop_hist_json.push_back(loop_tel.loop_hist[hi]);
            }
            res.data["ese"]["mhc_loop"] = {
                {"enabled",                loop_tel.enabled},
                {"has_adapter",            loop_tel.has_adapter},
                {"adapter_version",        loop_tel.adapter_version},
                {"start_layer",            loop_tel.start_layer},
                {"end_layer",              loop_tel.end_layer},
                {"max_loops",              loop_tel.max_loops},
                {"gate_mode",              loop_gate_str},
                {"damped_beta",            loop_tel.damped_beta},
                {"entropy_threshold",      loop_tel.entropy_threshold},
                {"gate_threshold",         loop_tel.gate_threshold},
                {"halt_threshold",         loop_tel.halt_threshold},
                {"total_tokens",           loop_tel.total_tokens},
                {"looped_tokens",          loop_tel.looped_tokens},
                {"total_extra_loops",      loop_tel.total_extra_loops},
                {"avg_extra_loops",        avg_extra},
                {"loop_tokens_total",      loop_tel.loop_tokens_total},
                {"loop_passes_total",      loop_tel.loop_passes_total},
                {"loop_hist",              std::move(loop_hist_json)},
                {"mean_loops",             loop_tel.mean_loops},
                {"split_graph_dispatches", loop_tel.split_graph_dispatches},
                {"split_early_exits",      loop_tel.split_early_exits},
                {"entropy_triggers",       loop_tel.entropy_triggers},
                {"gate_triggers",          loop_tel.gate_triggers},
                {"last_p_max",             loop_tel.last_p_max},
                {"last_gate_prob",         loop_tel.last_gate_prob},
                {"last_halt_prob",         loop_tel.last_halt_prob},
                {"memory_bytes",           loop_tel.memory_bytes},
            };
        }

        llama_resource_snapshot resource = {};
        const uint32_t device_count = llama_resource_device_count(ctx);
        std::vector<llama_resource_device_snapshot> resource_devices(device_count);
        if (!llama_resource_get_snapshot(
                ctx, &resource, resource_devices.data(), resource_devices.size())) {
            send_error(task, "failed to collect live resource snapshot", ERROR_TYPE_SERVER);
            break;
        }
        json devices = json::array();
        uint32_t pool_count = 0;
        if (!llama_resource_get_memory_pools(ctx, nullptr, 0, &pool_count)) {
            send_error(task, "failed to query tracked resource memory", ERROR_TYPE_SERVER);
            break;
        }
        std::vector<llama_resource_memory_pool> pools(pool_count);
        if (!llama_resource_get_memory_pools(ctx, pools.data(), pool_count, &pool_count)) {
            send_error(task, "failed to collect tracked resource memory", ERROR_TYPE_SERVER);
            break;
        }
        json memory_pools = json::array();
        for (const auto & pool : pools) {
            int32_t device_id = -2;
            const bool located = llama_resource_backend_device_id(ctx, pool.backend_id, &device_id);
            memory_pools.push_back({
                {"backend_id", pool.backend_id},
                {"device_id", located ? json(device_id) : json(nullptr)},
                {"category", int(pool.category)},
                {"bytes", pool.bytes},
            });
        }
        for (const auto & device : resource_devices) {
            devices.push_back({
                {"id", device.device_id},
                {"expert_cache", {
                    {"capacity_bytes", device.expert_cache_capacity_bytes},
                    {"allocated_bytes", device.expert_cache_allocated_bytes},
                    {"resident_bytes", device.expert_cache_resident_bytes},
                }},
                {"expert_prefill_staging", {
                    {"capacity_bytes", device.expert_prefill_capacity_bytes},
                    {"allocated_bytes", device.expert_prefill_allocated_bytes},
                }},
            });
        }
        common_transient_module_telemetry transient;
        const bool has_transient = transient_manager != nullptr;
        if (has_transient) {
            transient = transient_manager->snapshot();
        }
        uint64_t transient_pins = 0;
        for (const auto & module : transient.modules) {
            transient_pins += module.pins;
        }
        const bool transient_safe = !has_transient ||
            (transient.active_leases == 0 && transient_pins == 0 &&
             transient.pending_restores == 0 && !transient.reconfiguration_open);
        const bool resource_safe_point = n_processing_slots == 0 &&
            queue_tasks.queue_tasks_deferred.empty() && transient_safe;
        json mutable_pools = {"kv", "expert-cache"};
        if (has_transient) {
            mutable_pools.push_back("transient");
        }
        res.data["resources"] = {
            {"schema", 1},
            {"safe_point", resource_safe_point},
            {"slots", {
                {"idle", n_idle_slots},
                {"processing", n_processing_slots},
                {"deferred", queue_tasks.queue_tasks_deferred.size()},
            }},
            {"kv", {
                {"capacity_tokens", resource.kv_capacity_tokens},
                {"max_capacity_tokens", resource.kv_max_capacity_tokens},
                {"used_cells", resource.kv_used_cells},
                {"allocated_bytes", resource.kv_allocated_bytes},
            }},
            {"expert_ram", {
                {"capacity_bytes", resource.expert_ram_capacity_bytes},
                {"resident_bytes", resource.expert_ram_resident_bytes},
                {"active_leases", resource.expert_ram_active_leases},
            }},
            {"devices", std::move(devices)},
            {"memory_inventory", {
                {"scope", "tracked-native-capacities"},
                {"mapped_weights", "virtual-span-not-resident-ram"},
                {"pools", std::move(memory_pools)},
            }},
            {"runtime_rebalance", {
                {"mutation_enabled", true},
                {"mode", "idle-atomic-multi-pool"},
                {"mutable_pools", std::move(mutable_pools)},
                {"combined_mutation", true},
                {"dry_run_endpoint", "/v1/ese/resources/rebalance"},
            }},
        };
        const std::string plan_json = resource_plan_json();
        if (!plan_json.empty()) {
            res.data["resources"]["plan"] = json::parse(plan_json);
        }
        const uint32_t requested_context = json_value(task.data, "kv_preparation_context", uint32_t(0));
        if (requested_context != 0) {
            res.data["resources"]["kv_preparation"] = server_kv_preparation_memory(ctx, requested_context);
        }

        if (has_transient) {
            json modules = json::array();
            for (const auto & module : transient.modules) {
                modules.push_back({
                    {"id", module.id},
                    {"kind", (int) module.kind},
                    {"device", module.device},
                    {"bytes", module.bytes},
                    {"enabled", module.enabled},
                    {"resident", module.resident},
                    {"pins", module.pins},
                });
            }
            json transient_devices = json::array();
            for (const auto & pair : transient.budgets) {
                const auto resident = transient.resident_bytes.find(pair.first);
                const uint64_t resident_bound = resident == transient.resident_bytes.end()
                    ? 0 : resident->second;
                const uint64_t usable = pair.second.capacity_bytes >=
                        pair.second.safety_margin_bytes
                    ? pair.second.capacity_bytes - pair.second.safety_margin_bytes : 0;
                transient_devices.push_back({
                    {"device", pair.first},
                    {"capacity_bytes", pair.second.capacity_bytes},
                    {"reserve_bytes", pair.second.safety_margin_bytes},
                    {"usable_bytes", usable},
                    {"resident_configured_bound_bytes", resident_bound},
                });
            }
            res.data["resources"]["transient"] = {
                {"policy", common_transient_policy_name(transient.policy)},
                {"transactions", transient.transactions},
                {"swaps", transient.swaps},
                {"rollbacks", transient.rollbacks},
                {"failures", transient.failures},
                {"oom_rejections", transient.oom_rejections},
                {"bytes_moved", transient.bytes_moved},
                {"swap_latency_us", transient.swap_latency_us},
                {"last_failure", transient.last_failure},
                {"active_leases", transient.active_leases},
                {"pins", transient_pins},
                {"pending_restores", transient.pending_restores},
                {"reconfiguration_open", transient.reconfiguration_open},
                {"byte_accounting", "configured-peak-bounds-not-backend-measurement"},
                {"placement_scope", "configured-main-gpu-only"},
                {"devices", std::move(transient_devices)},
                {"modules", std::move(modules)},
            };
        }

        if (task.metrics_memory) {
            res.data["n_layer"] = llama_n_layer(model);
            res.data["memory"]  = get_memory_data();
        }

        if (json_value(task.data, "reset_bucket", false)) {
            metrics.reset_bucket();
        }
        queue_results.send(res);
    } break;
    case SERVER_TASK_TYPE_RESOURCE_REBALANCE:
    {
        const auto fail = [&](const std::string & message, enum error_type type) {
            server_task_result result;
            result.id = task.id;
            result.id_multi = task.id_multi;
            result.stop = true;
            result.error = true;
            result.data = format_error_response(message, type);
            queue_results.send(std::move(result));
        };
        const std::string expected_previous_plan =
            task.data.at("expected_previous_plan").get<std::string>();
        bool stale_previous_plan = false;
        {
            std::lock_guard<std::mutex> plan_lock(resource_plan_mutex);
            stale_previous_plan =
                params_base.resolved_resource_plan_json != expected_previous_plan;
        }
        if (stale_previous_plan) {
            fail(
                "resource plan changed before owner-thread preparation; retry from a fresh snapshot",
                ERROR_TYPE_UNAVAILABLE);
            break;
        }
        bool slots_idle = true;
        for (const server_slot & slot : slots) {
            if (!slot.available()) {
                slots_idle = false;
                fail(
                    "runtime rebalance requires every server slot to be idle",
                    ERROR_TYPE_UNAVAILABLE);
                break;
            }
        }
        if (!slots_idle) {
            break;
        }
        if (!queue_tasks.queue_tasks_deferred.empty()) {
            fail(
                "runtime rebalance requires an empty deferred task queue",
                ERROR_TYPE_UNAVAILABLE);
            break;
        }

        if (!server_resource_memory_within_limits(ctx, task.data.at("device_memory_limits"),
                task.data.at("host_memory_limits"))) {
            fail("tracked resource memory changed before preparation; retry from a fresh snapshot",
                 ERROR_TYPE_UNAVAILABLE);
            break;
        }
        const json live_kv = server_kv_current_memory(ctx);
        if (live_kv.is_null() || live_kv != task.data.at("current_kv_storage")) {
            fail("live KV storage changed before preparation; retry from a fresh snapshot", ERROR_TYPE_UNAVAILABLE);
            break;
        }

        const std::string scope = task.data.at("scope").get<std::string>();
        static const std::set<std::string> supported_scopes = {
            "kv-only", "expert-cache-only", "transient-only",
            "kv-and-expert", "kv-and-transient", "expert-and-transient",
            "kv-expert-and-transient",
        };
        if (supported_scopes.count(scope) == 0) {
            fail("unsupported runtime rebalance scope", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        const bool replace_kv = task.data.at("replace_kv").get<bool>();
        const bool replace_expert = task.data.at("replace_expert").get<bool>();
        const bool replace_transient = task.data.at("replace_transient").get<bool>();
        if (!replace_kv && !replace_expert && !replace_transient) {
            fail("runtime rebalance task has no physical operation", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (replace_kv) {
            const json actual = server_kv_preparation_memory(ctx, task.data.at("target_context").get<uint32_t>());
            if (actual.is_null() || actual != task.data.at("kv_preparation")) {
                fail("KV preparation sizing changed before allocation; retry from a fresh snapshot", ERROR_TYPE_UNAVAILABLE);
                break;
            }
        }
        const uint32_t target_context = task.data.at("target_context").get<uint32_t>();
        if (target_context == 0 || slots.empty() || target_context % slots.size() != 0) {
            fail(
                "target context must divide evenly across every server slot",
                ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        const uint32_t target_slot_context = target_context / uint32_t(slots.size());
        bool slot_too_large = false;
        for (const server_slot & slot : slots) {
            if (slot.n_past > int32_t(target_slot_context)) {
                slot_too_large = true;
                break;
            }
        }
        if (slot_too_large) {
            fail(
                "target context is smaller than a live slot continuation",
                ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        // Cache pruning happens after KV finalization, where rollback is no
        // longer possible. Resolve every multimodal-safe prefix now, while the
        // transaction is still untouched, and reject a cut that would move
        // behind a live continuation.
        std::vector<size_t> target_cache_prefixes;
        if (replace_kv) {
            target_cache_prefixes.reserve(slots.size());
            bool media_cut_precedes_live_state = false;
            for (const server_slot & slot : slots) {
                const size_t prefix = slot.cache_tokens.media_safe_prefix_size(
                    target_slot_context);
                target_cache_prefixes.push_back(prefix);
                media_cut_precedes_live_state |= size_t(slot.n_past) > prefix;
            }
            if (media_cut_precedes_live_state) {
                fail(
                    "target context would cut through cached media before a live continuation",
                    ERROR_TYPE_INVALID_REQUEST);
                break;
            }
        }

        const uint32_t previous_context = llama_kv_cache_size(ctx);
        const uint64_t target_expert_cache =
            task.data.at("target_expert_cache_bytes_per_device").get<uint64_t>();
        common_transient_policy target_transient_policy = COMMON_TRANSIENT_POLICY_OFF;
        if (!common_parse_transient_policy(
                task.data.at("target_transient_policy").get<std::string>(),
                target_transient_policy)) {
            fail("runtime rebalance task has an invalid transient policy", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        uint64_t previous_expert_cache = 0;
        const json & previous_plan = task.data.at("previous_plan");
        common_transient_policy previous_transient_policy = COMMON_TRANSIENT_POLICY_OFF;
        if (!common_parse_transient_policy(
                previous_plan.at("transient_policy").get<std::string>(),
                previous_transient_policy)) {
            fail("previous resource plan has an invalid transient policy", ERROR_TYPE_SERVER);
            break;
        }
        if (previous_plan.contains("devices") && previous_plan.at("devices").is_array()) {
            for (const auto & device : previous_plan.at("devices")) {
                if (device.value("id", -1) >= 0) {
                    previous_expert_cache = device.value("expert_cache_bytes", uint64_t(0));
                    break;
                }
            }
        }

        const bool mutated = (replace_kv && previous_context != target_context) ||
                (replace_expert && previous_expert_cache != target_expert_cache) ||
                (replace_transient && previous_transient_policy != target_transient_policy);

        // Allocate every response and logical-plan object before publication.
        // Once the old pools are finalized, the remaining logical commit is a
        // sequence of scalar writes, vector shrinks, and ownership moves.
        std::string target_plan_text = task.data.at("target_plan").dump();
        server_task_result result;
        result.id = task.id;
        result.id_multi = task.id_multi;
        result.stop = true;
        result.error = false;
        result.data = {
            {"status", "committed"},
            {"dry_run", false},
            {"mutated", mutated},
            {"transaction", "prepare-publish-finalize"},
            {"scope", scope},
            {"previous_context", previous_context},
            {"current_context", replace_kv ? target_context : previous_context},
            {"previous_expert_cache_bytes_per_device", previous_expert_cache},
            {"current_expert_cache_bytes_per_device",
                replace_expert ? target_expert_cache : previous_expert_cache},
            {"previous_transient_policy",
                common_transient_policy_name(previous_transient_policy)},
            {"current_transient_policy", common_transient_policy_name(
                replace_transient ? target_transient_policy : previous_transient_policy)},
            {"current_plan", task.data.at("target_plan")},
        };

        struct transaction_scope {
            llama_kv_cache_transaction_t kv = nullptr;
            llama_expert_cache_transaction_t expert = nullptr;
            common_transient_module_manager * transient_owner = nullptr;
            common_transient_policy_transaction * transient = nullptr;
            bool kv_published = false;
            bool expert_published = false;
            bool transient_published = false;

            ~transaction_scope() noexcept {
                clear();
            }

            bool roll_back() noexcept {
                bool restored = true;
                if (transient_published) {
                    restored &= transient_owner != nullptr &&
                        transient_owner->rollback_policy(transient, nullptr);
                    transient_published = false;
                }
                if (expert_published) {
                    restored &= llama_expert_cache_transaction_rollback(expert);
                    expert_published = false;
                }
                if (kv_published) {
                    restored &= llama_kv_cache_transaction_rollback(kv);
                    kv_published = false;
                }
                return restored;
            }

            void clear() noexcept {
                if (transient != nullptr) {
                    if (transient_owner == nullptr ||
                            !transient_owner->free_policy(transient, nullptr)) {
                        GGML_ABORT("transient policy transaction cleanup invariant failed\n");
                    }
                }
                transient = nullptr;
                transient_owner = nullptr;
                llama_expert_cache_transaction_free(expert);
                expert = nullptr;
                llama_kv_cache_transaction_free(kv);
                kv = nullptr;
            }
        } transaction;

        const auto abort_transaction = [&](const char * message) {
            const bool restored = transaction.roll_back();
            transaction.clear();
            if (!restored) {
                GGML_ABORT("resource transaction rollback invariant failed\n");
            }
            // Construct the error only after every reversible owner is gone.
            fail(message, ERROR_TYPE_SERVER);
        };

        if (replace_kv) {
            transaction.kv = llama_kv_cache_prepare_resize(ctx, target_context);
            if (transaction.kv == nullptr) {
                abort_transaction(
                    "KV preparation failed; the original resources remain active");
                break;
            }
            llama_kv_preparation_memory actual = {};
            const auto & expected = task.data.at("kv_preparation");
            if (!llama_kv_cache_transaction_memory(transaction.kv, &actual, nullptr, 0)) {
                abort_transaction("failed to audit prepared KV memory; original resources remain active");
                break;
            }
            std::vector<llama_kv_preparation_device> allocated(actual.device_count);
            if (!llama_kv_cache_transaction_memory(transaction.kv, &actual, allocated.data(), allocated.size())) {
                abort_transaction("failed to audit prepared KV placement; original resources remain active");
                break;
            }
            json actual_rows = json::array();
            for (const auto & row : allocated) actual_rows.push_back({{"id", row.device_id}, {"kv_bytes", row.kv_bytes}});
            if (actual.host_metadata_bytes > expected.at("host_metadata_bytes").get<uint64_t>() ||
                    actual.host_staging_bytes > expected.at("host_staging_bytes").get<uint64_t>() ||
                    actual_rows != expected.at("devices")) {
                abort_transaction("prepared KV memory exceeded native sizing; original resources remain active");
                break;
            }
            if (server_resource_rebalance_fail_at("after-kv-prepare")) {
                abort_transaction(
                    "injected failure after KV preparation; the original resources remain active");
                break;
            }
        }

        if (replace_expert) {
            transaction.expert = llama_expert_cache_prepare_resize(ctx, target_expert_cache);
            if (transaction.expert == nullptr) {
                abort_transaction(
                    "expert-cache preparation failed; the original resources remain active");
                break;
            }
            if (server_resource_rebalance_fail_at("after-expert-prepare")) {
                abort_transaction(
                    "injected failure after expert-cache preparation; the original resources remain active");
                break;
            }
        }

        if (replace_transient) {
            if (transient_manager == nullptr) {
                abort_transaction(
                    "transient-policy preparation requires configured runtime modules");
                break;
            }
            transaction.transient_owner = transient_manager.get();
            transaction.transient = transient_manager->prepare_policy(
                target_transient_policy, nullptr);
            if (transaction.transient == nullptr) {
                abort_transaction(
                    "transient-policy preparation failed; the original resources remain active");
                break;
            }
            if (server_resource_rebalance_fail_at("after-transient-prepare")) {
                abort_transaction(
                    "injected failure after transient preparation; the original resources remain active");
                break;
            }
        }

        if (replace_kv) {
            if (!llama_kv_cache_transaction_publish(transaction.kv)) {
                abort_transaction(
                    "KV publication failed; the original resources remain active");
                break;
            }
            transaction.kv_published = true;
            if (server_resource_rebalance_fail_at("after-kv-publish")) {
                abort_transaction(
                    "injected failure after KV publication; the original resources were restored");
                break;
            }
        }

        if (replace_expert) {
            if (!llama_expert_cache_transaction_publish(transaction.expert)) {
                abort_transaction(
                    "expert-cache publication failed; the original resources were restored");
                break;
            }
            transaction.expert_published = true;
            if (server_resource_rebalance_fail_at("after-expert-publish")) {
                abort_transaction(
                    "injected failure after expert-cache publication; the original resources were restored");
                break;
            }
        }

        if (replace_transient) {
            if (!transient_manager->publish_policy(transaction.transient, nullptr)) {
                abort_transaction(
                    "transient-policy publication failed; the original resources were restored");
                break;
            }
            transaction.transient_published = true;
            if (server_resource_rebalance_fail_at("after-transient-publish")) {
                abort_transaction(
                    "injected failure after transient publication; the original resources were restored");
                break;
            }
        }

        if (server_resource_rebalance_fail_at("before-logical-publish")) {
            abort_transaction(
                "injected failure before logical publication; the original resources were restored");
            break;
        }

        // Both physical pools are live and still reversible. Acquire the
        // logical publication lock before making either pool irreversible;
        // lock failure therefore unwinds through the scope and rolls both back.
        // Everything after finalization is a no-allocation scalar write,
        // vector shrink, or ownership move under one reader-visible snapshot.
        {
            std::lock_guard<std::mutex> logical_publish_lock(resource_plan_mutex);
            if (replace_transient &&
                    !transient_manager->finalize_policy(transaction.transient, nullptr)) {
                GGML_ABORT("transient-policy transaction reached an invalid finalization state\n");
            }
            transaction.transient_published = false;
            if (replace_expert &&
                    !llama_expert_cache_transaction_finalize(transaction.expert)) {
                GGML_ABORT("expert-cache transaction reached an invalid finalization state\n");
            }
            transaction.expert_published = false;
            if (replace_kv && !llama_kv_cache_transaction_finalize(transaction.kv)) {
                GGML_ABORT("KV transaction reached an invalid finalization state\n");
            }
            transaction.kv_published = false;

            if (replace_kv) {
                for (size_t index = 0; index < slots.size(); ++index) {
                    server_slot & slot = slots[index];
                    slot.n_ctx = int32_t(target_slot_context);
                    if (slot.cache_tokens.size() > target_cache_prefixes[index]) {
                        slot.cache_tokens.shrink_to_media_safe_prefix(
                            target_cache_prefixes[index]);
                    }
                }
                n_ctx = int32_t(target_context);
            }
            params_base.resolved_resource_plan_json = std::move(target_plan_text);
            n_ctx_published.store(n_ctx, std::memory_order_release);
            // Closing the finalized policy handle makes its capabilities
            // observable. Do it under the same publication lock as the plan so
            // readers cannot pair new capabilities with the old logical state.
            transaction.clear();
        }
        queue_tasks.notify_slot_changed();
        queue_results.send(std::move(result));
    } break;
    case SERVER_TASK_TYPE_SLOT_SAVE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }

        const size_t token_count = slot->cache_tokens.size();
        const int64_t t_start = ggml_time_us();

        std::string filename = task.data.at("filename");
        std::string filepath = task.data.at("filepath");
        save_server_tokens_to_file(filepath+".tokens.json", slot->cache_tokens);
        create_checkpoint(*slot);
        size_t saved = save_checkpoints_to_file(filepath + ".checkpoints", slot->server_cached_prompt.checkpoints);

        const size_t nwrite = llama_state_seq_save_file(ctx, filepath.c_str(), slot->id, slot->cache_tokens.data(), token_count);

        const int64_t t_end = ggml_time_us();
        const double t_save_ms = (t_end - t_start) / 1000.0;

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   token_count }, // tokens saved
            { "n_written", nwrite + saved },      // bytes written
            { "timings", {
                { "save_ms", t_save_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_RESTORE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        const int64_t t_start = ggml_time_us();

        std::string filename = task.data.at("filename");
        std::string filepath = task.data.at("filepath");

        slot->cache_tokens.resize(slot->n_ctx);
        size_t token_count = 0;
        size_t nread = llama_state_seq_load_file(ctx, filepath.c_str(), slot->id, slot->cache_tokens.data(), slot->cache_tokens.size(), &token_count);
        if (nread == 0) {
            slot->cache_tokens.resize(0);
            slot->n_past = 0;
            send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        slot->cache_tokens.resize(token_count);
        load_server_tokens_from_file(filepath+".tokens.json", slot->cache_tokens);
        slot->n_past = (int32_t) slot->cache_tokens.size();
        size_t loaded = load_checkpoints_from_file(filepath + ".checkpoints", slot->server_cached_prompt.checkpoints);

        const int64_t t_end = ggml_time_us();
        const double t_restore_ms = (t_end - t_start) / 1000.0;

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",    id_slot },
            { "filename",   filename },
            { "n_restored", token_count }, // tokens restored
            { "n_read",     nread },       // bytes read
            { "timings", {
                { "restore_ms", t_restore_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_ERASE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        // Erase token cache
        const size_t n_erased = slot->cache_tokens.size();
        llama_kv_cache_seq_rm(ctx, slot->id, -1, -1);
        slot->cache_tokens.keep_first(0);
        slot->n_past = 0;
        slot->n_past_prompt = 0;
        slot->n_past_se = 0;
        clear_checkpoints_and_spill(slot->server_cached_prompt.checkpoints);
        slot->server_cached_prompt.data.clear();
        if (!slot->gdn_cartridge_data.empty()) {
            llama_state_seq_set_gdn_cartridge_data(
                    ctx, slot->gdn_cartridge_data.data(), slot->gdn_cartridge_data.size(), slot->id, nullptr);
        }
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",  id_slot },
            { "n_erased", n_erased },
            { "gdn_cartridge", slot->gdn_cartridge_name }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_SAVE_GDN:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        const int64_t t_start = ggml_time_us();
        const std::string filename = task.data.at("filename");
        const std::string filepath = task.data.at("filepath");
        const uint64_t n_tokens_ingested = (uint64_t) slot->cache_tokens.size() + slot->gdn_cartridge_tokens;

        const size_t nwrite = llama_state_seq_save_gdn_cartridge_file(ctx, filepath.c_str(), slot->id, n_tokens_ingested);
        if (nwrite == 0) {
            send_error(task, "Unable to save GDN cartridge (model has no compatible recurrent GDN layers or file write failed)", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        const double t_save_ms = (ggml_time_us() - t_start) / 1000.0;
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",           id_slot },
            { "filename",          filename },
            { "n_tokens_ingested", n_tokens_ingested },
            { "n_written",         nwrite },
            { "timings", {
                { "save_ms", t_save_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_RESTORE_GDN:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        const int64_t t_start = ggml_time_us();
        const std::string filename = task.data.at("filename");
        const std::string filepath = task.data.at("filepath");

        std::vector<uint8_t> cart_bytes;
        if (!server_read_file_bytes(filepath, cart_bytes)) {
            send_error(task, "Unable to read GDN cartridge file", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        uint64_t n_tokens_ingested = 0;
        const size_t nread = llama_state_seq_set_gdn_cartridge_data(
                ctx, cart_bytes.data(), cart_bytes.size(), slot->id, &n_tokens_ingested);
        if (nread == 0) {
            send_error(task, "Invalid or incompatible GDN cartridge file for this model", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        // Wipe full-attention KV to n_past = 0 and re-arm the validated cartridge so the next pos == 0 turn uses it.
        common_speculative_clear_sequence_kv(slot->spec, ctx, slot->id);
        slot->cache_tokens.clear();
        slot->n_past = 0;
        slot->n_past_prompt = 0;
        slot->n_discarded_prompt = 0;
        slot->n_kept_prompt = 0;
        slot->n_past_se = 0;
        slot->n_prompt_tokens_cache = 0;
        slot->ga_i = 0;
        clear_checkpoints_and_spill(slot->server_cached_prompt.checkpoints);
        slot->server_cached_prompt.data.clear();

        if (llama_state_seq_set_gdn_cartridge_data(
                ctx, cart_bytes.data(), cart_bytes.size(), slot->id, &n_tokens_ingested) == 0) {
            send_error(task, "Failed to arm GDN cartridge after KV wipe", ERROR_TYPE_SERVER);
            break;
        }

        slot->gdn_cartridge_data   = std::move(cart_bytes);
        slot->gdn_cartridge_name   = filename;
        slot->gdn_cartridge_tokens = n_tokens_ingested;

        const double t_restore_ms = (ggml_time_us() - t_start) / 1000.0;
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",           id_slot },
            { "filename",          filename },
            { "n_past",            0 },
            { "n_tokens_ingested", n_tokens_ingested },
            { "n_read",            nread },
            { "timings", {
                { "restore_ms", t_restore_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_CLEAR_GDN:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        const bool had_cartridge = !slot->gdn_cartridge_data.empty();
        const std::string prev_name = slot->gdn_cartridge_name;
        slot->gdn_cartridge_data.clear();
        slot->gdn_cartridge_name.clear();
        slot->gdn_cartridge_tokens = 0;

        common_speculative_clear_sequence_kv(slot->spec, ctx, slot->id);
        llama_state_seq_clear_gdn_cartridge(ctx, slot->id);
        slot->cache_tokens.clear();
        slot->n_past = 0;
        slot->n_past_prompt = 0;
        slot->n_discarded_prompt = 0;
        slot->n_kept_prompt = 0;
        slot->n_past_se = 0;
        slot->n_prompt_tokens_cache = 0;
        slot->ga_i = 0;
        clear_checkpoints_and_spill(slot->server_cached_prompt.checkpoints);
        slot->server_cached_prompt.data.clear();

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",            id_slot },
            { "cleared",            had_cartridge },
            { "previous_cartridge", prev_name },
            { "n_past",             0 }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SET_LORA:
    {
        llama_lora_adapters_apply(ctx, lora_adapters);
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{ { "success", true } };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_LOAD_CONTROL_VECTOR:
    {
        // Load control vector from file
        std::string path = task.data.at("path");
        float scale = task.data.value("scale", 1.0f);
        int32_t layer_start = task.data.value("layer_start", 1);
        int32_t layer_end = task.data.value("layer_end", llama_n_layer(model));

        // Check if already loaded
        int cv_id = -1;
        for (size_t i = 0; i < control_vectors.size(); i++) {
            if (control_vectors[i].path == path) {
                control_vectors[i].scale = scale;
                control_vectors[i].layer_start = layer_start;
                control_vectors[i].layer_end = layer_end;
                cv_id = i;
                break;
            }
        }

        if (cv_id == -1) {
            control_vector_container new_cv;
            new_cv.path = path;
            new_cv.scale = scale;
            new_cv.layer_start = layer_start;
            new_cv.layer_end = layer_end;
            new_cv.applied = false;

            // Load the control vector data
            llama_control_vector_load_info load_info;
            load_info.fname = path;
            load_info.strength = 1.0f;  // Don't pre-scale here, we'll scale when applying

            std::vector<llama_control_vector_load_info> load_infos = { load_info };
            new_cv.data = llama_control_vector_load(load_infos);

            if (new_cv.data.n_embd == -1) {
                server_task_result result;
                result.id = task.id;
                result.error = true;
                result.data = json{{ "success", false }, { "error", "Failed to load control vector from " + path }};
                queue_results.send(result);
                break;
            }

            // Validate dimension to prevent heap corruption
            if (new_cv.data.n_embd != llama_model_n_embd(model)) {
                server_task_result result;
                result.id = task.id;
                result.error = true;
                result.data = json{{ "success", false },
                                   { "error", "Vector dimension mismatch" }};
                queue_results.send(result);
                break;
            }

            control_vectors.push_back(new_cv);

            cv_id = control_vectors.size() - 1;
        }

        // Auto-apply control vectors after loading
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }, { "id", cv_id }};
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_UNLOAD_CONTROL_VECTOR:
    {
        // Validate that "id" field exists and is a number
        if (!task.data.contains("id") || task.data["id"].is_null() || !task.data["id"].is_number()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Missing or invalid 'id' field" }};
            queue_results.send(result);
            break;
        }

        int id = task.data.at("id");

        if (id < 0 || id >= (int)control_vectors.size()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Invalid control vector ID" }};
            queue_results.send(result);
            break;
        }

        // Remove the control vector from the list
        control_vectors.erase(control_vectors.begin() + id);

        // Reapply remaining control vectors
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }};
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SET_CONTROL_VECTOR:
    {
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }};
        queue_results.send(result);
    } break;
    }
}

bool server_context::apply_control_vectors_internal() {
    llama_control_vector_data combined_cv = { -1, {} };

    // Check if we have anything to apply
    bool any_active = false;
    for (const auto& cv : control_vectors) {
        if (cv.scale != 0.0f) {
            any_active = true;
            break;
        }
    }

    if (!any_active) {
        // Clear control vectors if nothing is active
        llama_control_vector_apply(ctx, nullptr, 0, 0, 0, 0);
        return true;
    }

    // Aggregate control vectors with scaling
    for (auto& cv : control_vectors) {
        if (cv.scale == 0.0f) {
            cv.applied = false;
            continue;
        }

        if (combined_cv.n_embd == -1) {
            combined_cv.n_embd = cv.data.n_embd;
            combined_cv.data.resize(cv.data.data.size(), 0.0f);
        } else if (cv.data.data.size() > combined_cv.data.size()) {
            combined_cv.data.resize(cv.data.data.size(), 0.0f);
        }

        for (size_t i = 0; i < cv.data.data.size(); i++) {
            combined_cv.data[i] += cv.data.data[i] * cv.scale;
        }
        cv.applied = true;
    }

    // Apply combined control vector
    if (combined_cv.n_embd != -1 && !combined_cv.data.empty()) {
        int32_t min_layer_start = INT32_MAX;
        int32_t max_layer_end = 0;

        for (const auto& cv : control_vectors) {
            if (cv.scale != 0.0f) {
                min_layer_start = std::min(min_layer_start, cv.layer_start);
                max_layer_end = std::max(max_layer_end, cv.layer_end);
            }
        }

        int err = llama_control_vector_apply(ctx,
                                            combined_cv.data.data(),
                                            combined_cv.data.size(),
                                            combined_cv.n_embd,
                                            min_layer_start,
                                            max_layer_end);
        return (err == 0);
    }

    return true;
}

void server_context::on_finish_multitask(const server_task_multi& multitask) {
    // all subtasks done == multitask is done
    server_task_result result;
    result.id = multitask.id;
    result.error = false;

    // collect json results into one json result
    std::vector<json> result_jsons;
    for (const auto& subres : multitask.results) {
        result_jsons.push_back(subres.data);
        result.error = result.error || subres.error;
    }
    result.data = json{
        { "results", result_jsons }
    };

    queue_results.send(result);
}

void server_context::print_tokens(const server_tokens& prompt, const server_tokens& cache, size_t start1, size_t start2, size_t length) {
    if (cache.size() > start2) {
        LLAMA_LOG_INFO("cache : %s\n", cache.detokenize(ctx, true, start2, length).c_str());
    }
    if (prompt.size() > start1) {
        LLAMA_LOG_INFO("prompt: %s\n", prompt.detokenize(ctx, true, start1, length).c_str());
    }

}

void server_context::discard_n_kv_and_cache_tokens(llama_context* ctx, server_slot& slot, int32_t n_keep, int32_t n_discard) {
    auto kv_keep = slot.cache_tokens.pos_next(n_keep);
    auto kv_discard = slot.cache_tokens.pos_next(n_keep + n_discard) - kv_keep;
    auto kv_past = slot.cache_tokens.pos_next(slot.n_past);
    llama_kv_cache_seq_rm(ctx, slot.id, kv_keep, kv_keep + kv_discard);
    llama_kv_cache_seq_add(ctx, slot.id, kv_keep + kv_discard, kv_past, -kv_discard);
    if (slot.spec) {
        common_speculative_context_shift(slot.spec, slot.id, kv_keep, kv_discard, kv_past);
    }
    slot.cache_tokens.discard_n_tokens(n_keep, n_discard);
}


inline static bool tokens_support_context_shift(const server_tokens & tokens, int32_t n_keep,
    int32_t n_discard) {
    bool can_shift = !tokens.has_mtmd;
    if (tokens.has_mtmd) {
        can_shift = true;
        if (n_keep > 0 && n_keep<= tokens.n_tokens()) {
            can_shift = tokens[n_keep - 1] != LLAMA_TOKEN_NULL;
        }
        if (n_discard + n_keep > 0 && n_discard + n_keep <= tokens.n_tokens()) {
            can_shift = can_shift && tokens[n_discard + n_keep - 1] != LLAMA_TOKEN_NULL;
        }
    }
    return can_shift;
}

inline static void adjust_n_to_support_context_shift(const server_tokens & tokens, int32_t & n_keep,
    int32_t & n_discard) {
    if (!tokens.has_mtmd) {
        return;
    }
    if (n_keep > 0 && n_keep <= tokens.n_tokens()) {
        while (tokens[n_keep - 1] == LLAMA_TOKEN_NULL) {
            n_keep--;
            if (n_keep<1 || n_keep>tokens.size()) {
                break;
            }
        }
    }
    if (n_discard + n_keep > 0 && n_discard + n_keep <= tokens.n_tokens()) {
        while (tokens[n_discard + n_keep - 1] == LLAMA_TOKEN_NULL) {
            n_discard++;
            if (n_discard + n_keep<1 || n_discard + n_keep>tokens.size()) {
                break;
            }
        }
    }

}


// convert keep first few and discard next tokens in a to b
void server_context::context_shift_find_n_tokens(llama_context* ctx, const server_tokens& a, const server_tokens& b, int32_t n_keep,
    int32_t n_discard, int32_t& n_kept, int32_t& n_discarded, bool exact) {

    common_prefix ctx_keep_prefix = a.get_common_prefix_first_n(ctx, b, n_keep, exact);
    common_prefix ctx_total_discard_prefix = a.get_common_prefix_first_n(ctx, b, n_discard + n_keep, exact);
    // only if there is enough common token
    int32_t discard_offset = ctx_total_discard_prefix.first - (n_discard + n_keep);
    int32_t keep_offset = ctx_keep_prefix.first - n_keep;
    n_kept = ctx_keep_prefix.second - keep_offset;
    n_discarded = ctx_total_discard_prefix.second - ctx_keep_prefix.second - discard_offset;
    if (n_kept < 0) {
        n_kept = n_keep;
    }
    if (n_discarded < 0) {
        n_discarded = n_discard;
    }
}

void server_context::context_shift_prompt(llama_context* ctx, server_slot& slot, bool exact) {
    int n_keep = std::max(0, slot.params.n_keep + add_bos_token);
    const int n_left = slot.n_ctx - n_keep;
    int n_discard = slot.params.n_discard ? slot.params.n_discard : (n_left / 2);
    adjust_n_to_support_context_shift(slot.prompt_tokens, n_keep, n_discard);
    if (n_discard<=0 || !tokens_support_context_shift(slot.prompt_tokens, n_keep, n_discard)) {
        return;
    }
    int n_discard_prompt = 0;
    // we still need to truncate input since we have not discarded enough tokens
    while (slot.n_prompt_tokens - slot.n_discarded_prompt >= slot.n_ctx) {
        slot.n_discarded_prompt = slot.n_discarded_prompt + n_discard;
        n_discard_prompt = n_discard_prompt + n_discard;
    }

    // Handle mistokenization between prompt and cache during context shift
    //
    int32_t n_discard_cache = n_discard_prompt;
    int32_t n_kept = n_keep;
    slot.prompt_tokens.discard_n_tokens(n_keep, slot.n_discarded_prompt - n_discard_prompt);
    if (n_discard_prompt > 0) {
        context_shift_find_n_tokens(ctx, slot.prompt_tokens, slot.cache_tokens, n_keep,
            n_discard, n_kept, n_discard_cache, exact);
    }

    int n_discard_cache_max = std::max((int32_t)slot.cache_tokens.size() - n_kept, 0);
    n_discard_cache = std::min(n_discard_cache, n_discard_cache_max);
    // discard matching tokens from cache and kv cache to avoid reprocessing the prompt
    if (n_discard_cache > 0) {
        discard_n_kv_and_cache_tokens(ctx, slot, n_kept, n_discard_cache);
    }
    // discard extra tokens from prompts
    slot.n_kept_prompt = n_keep;
    slot.prompt_tokens.discard_n_tokens(n_keep, n_discard_prompt);
    slot.n_prompt_tokens = slot.prompt_tokens.size();
}

void server_context::release_slots()
{
    for (auto& slot : slots) {
        if (slot.command == SLOT_COMMAND_RELEASE) {
            slot.state = SLOT_STATE_IDLE;
            slot.command = SLOT_COMMAND_NONE;
            slot.t_last_used = ggml_time_us();

            LOG_INFO("slot released", {
                {"id_slot",         slot.id},
                {"id_task",         slot.id_task},
                {"n_ctx",           n_ctx},
                {"n_past",          slot.n_past},
                {"n_system_tokens", system_tokens.size()},
                {"n_cache_tokens",  slot.cache_tokens.size()},
                {"truncated",       slot.truncated}
                });

            queue_tasks.notify_slot_changed();
        }
    }
}

bool server_context::slots_idle(){
        bool all_idle = true;
        for (auto& slot : slots) {
            if (slot.state != SLOT_STATE_IDLE || slot.command != SLOT_COMMAND_NONE) {
                all_idle = false;
                break;
            }
        }

        if (all_idle) {
            LOG_INFO("all slots are idle", {});
            if (system_prompt.empty() && clean_kv_cache) {
                kv_cache_clear();
            }
            all_idle = true;
        }
        return all_idle;
}

void server_context::context_shift() {
    for (server_slot& slot : slots) {
        if (slot.ga_n == 1) {
            if (slot.is_processing() && (int)system_tokens.size() + slot.n_past >= slot.n_ctx - 1) {
                if (try_grow_elastic_kv((int)system_tokens.size() + slot.n_past + 4096, &slot) &&
                    (int)system_tokens.size() + slot.n_past < slot.n_ctx - 1) {
                    continue;
                }
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    slot.print_timings();
                    slot.release();
                    send_error(slot, "context_length_exceeded: the request exceeds the available context size; context shift is disabled", ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                    continue;
                }
                // Shift context
                int n_keep = slot.params.n_keep < 0 ? slot.prompt_tokens.size() : slot.params.n_keep;
                if (add_bos_token) {
                    n_keep += 1;
                }
                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int32_t n_left = (int)system_tokens.size() + slot.n_past - n_keep;
                int32_t n_discard = slot.params.n_discard ? slot.params.n_discard : (n_left / 2);
                int32_t n_kept;
                int32_t n_discard_cache;
                adjust_n_to_support_context_shift(slot.cache_tokens, n_keep, n_discard);
                if (n_discard > 0 && tokens_support_context_shift(slot.cache_tokens, n_keep, n_discard)) {
                    context_shift_find_n_tokens(ctx, slot.prompt_tokens, slot.cache_tokens, n_keep,
                        n_discard, n_kept, n_discard_cache);
                    LOG_INFO("slot context shift", {
                                         {"id_slot",         slot.id},
                                         {"id_task",         slot.id_task},
                                         {"n_keep",          n_keep},
                                         {"n_left",          n_left},
                                         {"n_discard",       n_discard},
                                         {"n_ctx",           n_ctx},
                                         {"n_past",          slot.n_past},
                                         {"n_system_tokens", system_tokens.size()},
                                         {"n_cache_tokens",  slot.cache_tokens.size()}
                        });
                    slot.n_discarded_prompt = slot.n_discarded_prompt + n_discard;
                    slot.n_kept_prompt = n_keep;
                    discard_n_kv_and_cache_tokens(ctx, slot, n_kept, n_discard_cache);
                    slot.n_past -= n_discard_cache;
                    slot.truncated = true;
                }

            }
        }
    }
}

void server_context::add_sampled_tokens() {
    struct active_decode_cand {
        size_t   slot_idx;
        uint64_t prefix_hash;
        uint64_t recent_mask;
        uint32_t wait_ticks;
    };
    std::vector<active_decode_cand> active;
    active.reserve(slots.size());
    auto & cohort_st = server_get_cohort_state(this, slots.size());

    for (size_t si = 0; si < slots.size(); ++si) {
        auto & slot = slots[si];
        slot.released = false;
        slot.i_batch = -1;
        if (slot.state == SLOT_STATE_IDLE) {
            cohort_st.slot_wait_ticks[si] = 0u;
            continue;
        }
        active.push_back({
            si,
            server_slot_prefix_hash(slot),
            server_slot_recent_mask(slot),
            cohort_st.slot_wait_ticks[si],
        });
    }

    if (active.empty()) {
        return;
    }

    const int32_t max_decode_cohort = server_max_decode_cohort();
    const size_t target_count = (max_decode_cohort > 0 && (size_t) max_decode_cohort < active.size())
        ? (size_t) max_decode_cohort
        : active.size();

    // Cluster active decode slots into high-locality cohorts (shared prompt prefix hash +
    // recent-token bitmask overlap) with starvation-free wait-tick aging when micro-batched.
    std::vector<size_t> ordered_slots;
    ordered_slots.reserve(target_count);
    std::vector<uint8_t> selected(active.size(), 0);

    if (active.size() <= 2u && target_count == active.size()) {
        for (size_t k = 0; k < active.size(); ++k) {
            ordered_slots.push_back(active[k].slot_idx);
            selected[k] = 1;
        }
    } else {
        size_t seed_k = 0;
        for (size_t k = 1; k < active.size(); ++k) {
            if (active[k].wait_ticks > active[seed_k].wait_ticks) {
                seed_k = k;
            }
        }
        const uint32_t max_wait_bound = target_count < active.size()
            ? (uint32_t) ((active.size() + target_count - 1u) / target_count)
            : UINT32_MAX;

        selected[seed_k] = 1;
        ordered_slots.push_back(active[seed_k].slot_idx);
        uint64_t cur_prefix     = active[seed_k].prefix_hash;
        uint64_t cohort_mask    = active[seed_k].recent_mask;
        size_t   cur_group_size = 1;

        while (ordered_slots.size() < target_count) {
            size_t  best_k       = active.size();
            int64_t best_score   = INT64_MIN;
            bool    best_overdue = false;
            for (size_t k = 0; k < active.size(); ++k) {
                if (selected[k]) {
                    continue;
                }
                const bool overdue = active[k].wait_ticks >= max_wait_bound;
                if (best_overdue && !overdue) {
                    continue;
                }
                const bool same_prefix = (cur_prefix != 0ULL && active[k].prefix_hash == cur_prefix);
                const int  overlap     = server_popcount64(cohort_mask & active[k].recent_mask);
                const int64_t score    = (same_prefix ? 128LL : 0LL) + (int64_t) overlap +
                                         (int64_t) active[k].wait_ticks * 4LL;
                if (best_k == active.size() ||
                    (overdue && !best_overdue) ||
                    score > best_score) {
                    best_k       = k;
                    best_score   = score;
                    best_overdue = overdue;
                }
            }
            if (best_k == active.size()) {
                break;
            }
            selected[best_k] = 1;
            ordered_slots.push_back(active[best_k].slot_idx);
            if (cur_prefix != 0ULL && active[best_k].prefix_hash == cur_prefix && cur_group_size < 8u) {
                cohort_mask |= active[best_k].recent_mask;
                ++cur_group_size;
            } else {
                cur_prefix     = active[best_k].prefix_hash;
                cohort_mask    = active[best_k].recent_mask;
                cur_group_size = 1;
            }
        }
    }

    for (size_t k = 0; k < active.size(); ++k) {
        const size_t si = active[k].slot_idx;
        if (selected[k]) {
            cohort_st.slot_wait_ticks[si] = 0u;
        } else {
            cohort_st.slot_wait_ticks[si]++;
            slots[si].i_batch = -1;
            slots[si].i_batch_dft.clear();
        }
    }

    // Batched multi-slot native GPU MTP drafting: draft all eligible standalone-MTP slots
    // in one llama_decode(ctx_mtp) per depth step instead of N serial loops.
    std::vector<common_speculative_mtp_draft_item> mtp_batch_items;
    std::vector<int32_t> slot_to_mtp_batch(slots.size(), -1);
    for (size_t si : ordered_slots) {
        auto & slot = slots[si];
        if (slot.get_n_draft_max() > 0 && slot.uses_mtp() &&
            !slot.params.speculative.has_composite_stage_chain() &&
            !(mctx && !server_speculative_multimodal_supported(slot.params.speculative))) {
            common_speculative_mtp_draft_item di;
            di.spec = slot.spec;
            di.params = &slot.params.speculative;
            di.id_last = slot.sampled;
            di.draft_base_pos = slot.cache_tokens.pos_next();
            di.seq_id = slot.id;
            di.sampling = &slot.sparams;
            slot_to_mtp_batch[si] = (int32_t) mtp_batch_items.size();
            mtp_batch_items.push_back(std::move(di));
        }
    }
    if (mtp_batch_items.size() >= 2u) {
        common_speculative_mtp_draft_batch(ctx, mtp_batch_items);
    }

    for (size_t si : ordered_slots) {
        auto & slot = slots[si];
        slot.spec_target_only = false;

        // generate draft tokens in speculative decoding mode
        const int n_draft_max_pre = slot.get_n_draft_max();
        if (n_draft_max_pre > 0) {
            if (mctx && !server_speculative_multimodal_supported(slot.params.speculative)) {
                GGML_ABORT("not supported by multimodal");
            }

            common_speculative_draft_result draft_result;
            const int32_t mtp_bi = slot_to_mtp_batch[si];
            if (mtp_bi >= 0 && mtp_batch_items[(size_t) mtp_bi].handled) {
                draft_result = std::move(mtp_batch_items[(size_t) mtp_bi].result);
            } else {
                static const llama_tokens empty_prompt;
                // Standalone DFlash/DSpark or MTP drafts ignore the text stream, so skip it when mtmd is loaded.
                // Composite two-stage chains (e.g. sam -> dflash / sam -> mtp) still need text history for Stage 1.
                const llama_tokens & cached_text_tokens =
                    (slot.params.speculative.has_dflash_family_stage() || slot.uses_mtp()) &&
                    !slot.params.speculative.has_composite_stage_chain()
                        ? empty_prompt
                        : slot.cache_tokens.get_text_tokens();

                auto & params_spec = slot.params.speculative;
                const llama_pos draft_base_pos =
                    (slot.uses_mtp() || params_spec.has_stage_type(COMMON_SPECULATIVE_TYPE_VRAM_DRAFT))
                        ? slot.cache_tokens.pos_next() : -1;
                draft_result = common_speculative_draft_ex(
                    slot.spec,
                    ctx,
                    params_spec,
                    cached_text_tokens,
                    slot.sampled,
                    draft_base_pos,
                    slot.id,
                    &slot.sparams);
            }
            llama_tokens & draft = draft_result.tokens;
            auto & proposal_dists = draft_result.proposal_dists;
            slot.spec_target_only = draft_result.target_only;

            const int n_draft_max = slot.get_n_draft_max();

            if (draft.size() > (size_t)n_draft_max) {
                if (slot.params.speculative.autotune) {
                    // expected near end-of-response when autotune shrinks n_max
                    SLT_DBG(slot, "draft size %d exceeds max %d, truncating\n", (int)draft.size(), n_draft_max);
                } else {
                    SLT_WRN(slot, "draft size %d exceeds max %d, truncating\n", (int)draft.size(), n_draft_max);
                }
                draft.resize(n_draft_max);
                if (!proposal_dists.empty()) {
                    proposal_dists.resize(n_draft_max);
                }
            }

            if (!proposal_dists.empty() && proposal_dists.size() != draft.size()) {
                SLT_WRN(slot, "discarding mismatched DFlash2 proposal distributions (%d != %d)\n",
                        (int) proposal_dists.size(), (int) draft.size());
                proposal_dists.clear();
            }

            // add the sampled token to the batch
            slot.i_batch_dft.push_back(batch.n_tokens);
            common_batch_add(batch, slot.sampled, slot.cache_tokens.pos_next(), { slot.id }, true);
            slot.cache_tokens.push_back(slot.sampled);

            const int min_usable_draft = slot.params.speculative.get_min_usable_stage_n_min();
            if (!slot.spec_target_only && (draft.empty() || min_usable_draft > (int)draft.size())) {
                SLT_DBG(slot, "ignoring small draft: %d < %d\n", (int)draft.size(), min_usable_draft);
                // fallback to normal decoding
                slot.i_batch = slot.i_batch_dft[0];
                slot.drafted.clear();
                slot.draft_proposal_dists.clear();
                slot.i_batch_dft.clear();
            } else {
                if (slot.spec_target_only) {
                    SLT_DBG(slot, "%s\n", "selected target-only autotune arm: root-only target batch");
                }
                // keep track of total number of drafted tokens tested
                slot.n_draft_total += draft.size();
                if (slot.n_draft_by_depth.size() < draft.size()) {
                    slot.n_draft_by_depth.resize(draft.size(), 0);
                }
                for (size_t i = 0; i < draft.size(); ++i) {
                    slot.n_draft_by_depth[i]++;
                }

                // add all drafted tokens to the batch
                for (size_t i = 0; i < draft.size(); i++) {
                    slot.i_batch_dft.push_back(batch.n_tokens);
                    common_batch_add(batch, draft[i], slot.cache_tokens.pos_next(), { slot.id }, true);
                    slot.cache_tokens.push_back(draft[i]);
                }
                slot.drafted = std::move(draft);
                slot.draft_proposal_dists = std::move(proposal_dists);
            }
        }
        else {
            // no speculative decoding
            slot.i_batch = batch.n_tokens;

            common_batch_add(batch, slot.sampled, slot.cache_tokens.pos_next(), { slot.id }, true);

            slot.cache_tokens.push_back(slot.sampled);

            SLT_DBG(slot, "slot decode token, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                (int)slot.n_ctx, (int)slot.cache_tokens.size(), (int)slot.truncated);
        }
        slot.n_past = slot.cache_tokens.n_tokens();
    }
}

// Verifies that a restored checkpoint reaches the expected cache position.
// Logs via SLT_ERR with an optional label prefix (e.g. "DSV4 ").
// Returns true if the position matches.
static bool verify_restored_checkpoint(
    const server_prompt_checkpoint & ckpt,
    server_slot & slot,
    const char * label)
{
    const llama_pos check_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
    if (check_pos != ckpt.pos_max) {
        SLT_ERR(slot, "%srestore position mismatch: cache pos_max=%d != checkpoint pos_max=%d — state corrupted\n",
            label, check_pos, ckpt.pos_max);
        return false;
    }
    return true;
}

void server_context::create_checkpoint_at_interval(server_slot & slot) {
    if (!this->params_base.do_checkpoint) {
        return;
    }
    if (this->params_base.ctx_checkpoints_interval <= 0) {
        return;
    }
    // Single prompt-end checkpoint mode (--ctx-checkpoints 1): do not create redundant
    // mid-prompt or mid-generation interval checkpoints that evict the prompt-end snapshot
    // and cause 143+ MiB D2H freeze storms on recurrent/KDA models.
    if (this->params_base.ctx_checkpoints_n <= 1) {
        return;
    }
    // a token is given the next position of cache_tokens when it is cached (after the system prompt's,
    // if there is one), so the cache holds no position past pos_last: while pos_last is short of the
    // next checkpoint none can be due, and the scan of the cache is skipped
    const llama_pos pos_last = (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next() - 1;
    if (pos_last < slot.checkpoint_pos + this->params_base.ctx_checkpoints_interval) {
        return;
    }
    auto pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
    if (slot.checkpoint_pos + this->params_base.ctx_checkpoints_interval <= pos) {
        create_checkpoint(slot);
    }
}

void server_context::apply_checkpoint(server_slot & slot) {
    llama_pos pos_next = slot.cache_tokens.pos_next(slot.n_past);
    const bool has_new_tokens = (slot.n_past < slot.prompt_tokens.size());
    const auto pos_min_thold = std::max(0, pos_next - (has_new_tokens ? 0 : 1) - llama_kv_cache_n_swa(ctx));
    const bool is_openpangu = llama_model_is_openpangu(model);
    if (slot.n_past > 0 && slot.n_past < slot.cache_tokens.n_tokens()) {
        int32_t pos_min = llama_kv_cache_seq_pos_min(slot.ctx, slot.id);
        if (pos_min >= pos_min_thold) {
            SLT_WRN(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", slot.n_past, (int)slot.cache_tokens.size(), slot.id, pos_min);
            // Drop checkpoints invalidated by the rewind.
            for (auto ck = slot.server_cached_prompt.checkpoints.begin(); ck != slot.server_cached_prompt.checkpoints.end();) {
                bool drop = ck->pos_max > pos_next || !(ck->pos_min < pos_min_thold || ck->pos_min == 0);
                if (!drop && llama_model_has_recurrent(model)) {
                    // Recurrent state cannot be rewound: keep aligned checkpoints only.
                    const llama_pos pos_c = std::min(pos_next, std::max(ck->pos_min + 1, ck->pos_max));
                    const int32_t n_c = slot.cache_tokens.size_up_to_pos(pos_c);
                    const auto pfx = slot.cache_tokens.get_common_prefix_first_n(ctx, slot.prompt_tokens, n_c, true);
                    drop = (int32_t) pfx.first != n_c;
                }
                if (drop) {
                    SLT_WRN(slot, "dropping invalid context checkpoint (pos_min = %d, pos_max = %d)\n", ck->pos_min, ck->pos_max);
                    ck = drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, ck);
                } else {
                    ++ck;
                }
            }

            const auto it = std::find_if(
                slot.server_cached_prompt.checkpoints.rbegin(),
                slot.server_cached_prompt.checkpoints.rend(),
                [&](const auto & cur) {
                    return cur.pos_max <= pos_next && (cur.pos_min < pos_min_thold || cur.pos_min == 0);
                }
            );

            bool do_reset = it == slot.server_cached_prompt.checkpoints.rend();

            if (!do_reset && it->data.empty()) {
                // spilled entry: reload from disk, else fall back to full reprocessing
                const int64_t t_load = ggml_time_us();
                if (!load_spilled_checkpoint(*it)) {
                    do_reset = true;
                } else {
                    SLT_WRN(slot, "restored context checkpoint from spill disk took %.2f ms (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ")\n",
                        (ggml_time_us() - t_load) / 1000.0, it->pos_min, it->pos_max, it->n_tokens);
                }
            }

            if (!do_reset) {
                // restore the context checkpoint
                const int64_t t_start = ggml_time_us();
                const size_t checkpoint_size = it->data.size();
                const bool rewound = !is_openpangu ||
                    llama_kv_cache_seq_rm(slot.ctx, slot.id, it->pos_max + 1, -1);
                const size_t n = rewound
                    ? llama_state_seq_set_data(ctx, it->data.data(), checkpoint_size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
                    : 0;

                if (!rewound) {
                    SLT_ERR(slot, "checkpoint rewind to %d was refused; reprocessing from scratch\n", it->pos_max + 1);
                    do_reset = true;
                } else if (n != checkpoint_size) {
                    SLT_ERR(slot, "failed to restore context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, (float)checkpoint_size / 1024 / 1024);
                    do_reset = true;
                    //printf("[DEBUG] `do_reset` was set to `true` after failing to restore a checkpoint");
                } else if (!verify_restored_checkpoint(*it, slot, "")) {
                    do_reset = true;
                }

                if (!do_reset) {
                    pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                    slot.n_past = slot.cache_tokens.size_up_to_pos(pos_next);
                    auto prefix = slot.cache_tokens.get_common_prefix_first_n(ctx, slot.prompt_tokens, slot.n_past, true);
                    slot.n_past_prompt = prefix.second;

                    if ((int32_t) prefix.first != slot.n_past) {
                        if (llama_model_has_recurrent(model)) {
                            SLT_ERR(slot, "checkpoint boundary mismatch (n_past = %d, matched = %d); reprocessing from scratch\n",
                                slot.n_past, (int) prefix.first);
                            do_reset = true;
                        } else {
                            SLT_WRN(slot, "checkpoint boundary mismatch, rewinding n_past from %d to %d\n",
                                slot.n_past, (int) prefix.first);
                            slot.n_past = (int32_t) prefix.first;
                            slot.checkpoint_pos = slot.n_past;
                            pos_next = slot.cache_tokens.pos_next(slot.n_past);
                        }
                    } else {
                        slot.checkpoint_pos = it->pos_max;
                        pos_next = slot.cache_tokens.pos_next(slot.n_past);

                        SLT_WRN(slot, "restored context checkpoint took  %.2f ms (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", (ggml_time_us() - t_start) / 1000.0, it->pos_min, it->pos_max, it->n_tokens, slot.n_past, (float)checkpoint_size / 1024 / 1024);
                    }
                }
            }

            if (do_reset) {
                if (is_openpangu) {
                    common_speculative_clear_sequence_kv(slot.spec, ctx, slot.id);
                }
                clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
                slot.checkpoint_pos = -1;
                SLT_WRN(slot, "forcing full prompt re-processing due to lack of cache data.%s\n","");
                slot.n_past = 0;
                slot.n_past_prompt = 0;
                slot.n_past_se = 0;
                slot.ga_i = 0;
                slot.cache_tokens.keep_first(0);
                pos_next = 0;
                common_sampler_reset(slot.ctx_sampling);
            }
        }
    }

    {
        // Never spill invalidated checkpoints.
        for (auto it = slot.server_cached_prompt.checkpoints.begin(); it != slot.server_cached_prompt.checkpoints.end();) {
            if (it->pos_max >= pos_next) {
                SLT_WRN(slot, "dropping invalidated context checkpoint (pos_min = %d, pos_max = %d)\n", it->pos_min, it->pos_max);
                it = drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, it);
            } else {
                ++it;
            }
        }
    }
}

static std::list<server_prompt_checkpoint>::iterator evict_checkpoint_by_variance(server_slot & slot, std::list<server_prompt_checkpoint> & ckpts) {
    auto it = ckpts.begin();
    if (ckpts.size() < 3) {
        return it;
    } else if (ckpts.size() == 3) {
        std::advance(it, 1);
        return it;
    }
    std::vector<int64_t> tokens;
    tokens.reserve(ckpts.size());
    size_t pinned = ckpts.size();
    for (const auto & ckpt : ckpts) {
        if (ckpt.prompt_end) {
            pinned = tokens.size();
        }
        tokens.push_back(int64_t(ckpt.pos_max));
    }
    // Remove the checkpoint that makes the distribution most even after removal.
    // For each interior checkpoint, compute the variance of gaps that would result
    // if it were removed. Pick the one with the lowest variance (most uniform spacing).
    size_t best_idx = 1;
    const size_t n = tokens.size();
    const size_t start = 1;     // never remove the first
    const size_t end = n - 1; // never remove the last
    double max_pos =  tokens[n - 1];
    // ESE v3.0 R7b (FlashStates Quadratic-Cost Eviction):
    // Prefill attention recompute cost across a checkpoint gap of length g scales super-linearly
    // (prefill FLOPs ~ O(g * (pos + g/2))). Removing interior checkpoint i merges gaps d1, d2
    // into (d1 + d2), increasing quadratic recompute penalty by (d1 + d2)^2 - d1^2 - d2^2 = 2*d1*d2
    // weighted by normalized position factor (1 + pos_i / max_pos) so late-context gaps are
    // protected even more strongly than early-context gaps!
    double best_cost = INFINITY;
    for (size_t i = start; i < end; i++) {
        if (i == pinned) {
            continue;
        }
        double diff  = (double) (tokens[i] - tokens[i - 1]);
        double diff2 = (double) (tokens[i + 1] - tokens[i]);
        double pos_w = max_pos > 0.0 ? (1.0 + 0.5 * ((double) tokens[i] / max_pos)) : 1.0;
        double cost  = (diff * diff2 / std::max(1.0, max_pos)) * pos_w;
        if (cost < best_cost) {
            best_cost = cost;
            best_idx  = i;
        }
    }
    std::advance(it, best_idx);
    return it;
}

// FIFO and lists under four entries: keep the prompt-end checkpoint while another entry exists
static std::list<server_prompt_checkpoint>::iterator skip_prompt_end(
        std::list<server_prompt_checkpoint> & ckpts,
        std::list<server_prompt_checkpoint>::iterator it) {
    if (it->prompt_end && std::next(it) != ckpts.end()) {
        ++it;
    }
    return it;
}

static size_t count_resident_ckpts(const std::list<server_prompt_checkpoint> & ckpts) {
    size_t n = 0;
    for (const auto & c : ckpts) {
        if (!c.data.empty()) {
            n++;
        }
    }
    return n;
}

// enforce: total entries <= cap_total; resident entries <= ram_live.
// victim choice uses the same variance-eviction rule as cap eviction;
// with spill disabled this reduces to today's total-cap eviction.
static void enforce_checkpoint_memory(server_slot & slot, int cap_total, int ram_live,
        const std::string & dir, common_checkpoint_eviction eviction) {
    auto & ckpts = slot.server_cached_prompt.checkpoints;
    const bool use_variance = eviction == COMMON_CHECKPOINT_EVICTION_VARIANCE ||
                              eviction == COMMON_CHECKPOINT_EVICTION_AUTO;
    if (!dir.empty() && ram_live >= 0) {
        while ((int) count_resident_ckpts(ckpts) > ram_live && !ckpts.empty()) {
            auto it = ckpts.begin();
            if (use_variance) {
                it = evict_checkpoint_by_variance(slot, ckpts);
            }
            it = skip_prompt_end(ckpts, it);
            if (it->data.empty()) {
                // already spilled; nothing to offload, drop it to make progress
                it = drop_checkpoint_entry(ckpts, it);
                continue;
            }
            spill_checkpoint(slot.id, *it, dir);
            if (!it->data.empty()) {
                break; // spill write failed; do not loop on the same entry
            }
        }
    }
    while ((int) ckpts.size() > cap_total && cap_total >= 0 && !ckpts.empty()) {
        auto it = ckpts.begin();
        if (use_variance) {
            it = evict_checkpoint_by_variance(slot, ckpts);
        }
        it = drop_checkpoint_entry(ckpts, skip_prompt_end(ckpts, it));
    }
}

bool server_context::create_checkpoint(server_slot & slot, bool prompt_end) {
    // Under single-checkpoint mode (--ctx-checkpoints 1), never let a non-prompt-end snapshot
    // overwrite and invalidate an existing prompt-end checkpoint.
    if (!prompt_end && params_base.ctx_checkpoints_n <= 1) {
        for (const auto & ckpt : slot.server_cached_prompt.checkpoints) {
            if (ckpt.prompt_end) {
                return false;
            }
        }
    }

    bool do_checkpoint = !slot.image_just_processed;
    int32_t pos_min = llama_kv_cache_seq_pos_min(slot.ctx, slot.id);
    const auto pos_max = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);

    // no need for empty or small checkpoints
    do_checkpoint = do_checkpoint && (pos_min >= 0 && slot.cache_tokens.n_tokens() >= 64);

    // no need to create checkpoints that are too close together
    do_checkpoint = do_checkpoint && (slot.server_cached_prompt.checkpoints.empty() || slot.cache_tokens.n_tokens() > slot.server_cached_prompt.checkpoints.back().n_tokens);

    if (do_checkpoint) {
        if (slot.uses_mtp() && slot.spec != nullptr) {
            common_speculative_mtp_save_prompt_hidden_checkpoint(slot.spec, slot.id, pos_max);
        }
        const int64_t t_start = ggml_time_us();
        if (prompt_end) {
            for (auto & ckpt : slot.server_cached_prompt.checkpoints) {
                ckpt.prompt_end = false;
            }
        }
        while (slot.server_cached_prompt.checkpoints.size() >= (size_t)params_base.ctx_checkpoints_n) {
            // make room for the new checkpoint, if needed
            auto it = slot.server_cached_prompt.checkpoints.begin();
            if (params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_VARIANCE ||
                params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_AUTO) {
                it = evict_checkpoint_by_variance(slot, slot.server_cached_prompt.checkpoints);
            }
            it = skip_prompt_end(slot.server_cached_prompt.checkpoints, it);
            const auto & cur = *it;
            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float)cur.data.size() / 1024 / 1024);
            drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, it);
        }

        auto & cur = slot.server_cached_prompt.checkpoints.emplace_back();
        server_prompt_checkpoint_update(cur, ctx, slot.id, slot.cache_tokens.n_tokens(), pos_min, pos_max);
        cur.prompt_end = prompt_end;
        slot.checkpoint_pos = pos_max;

        SLT_WRN(slot, "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB, took %.2f ms)\n",
            (int)slot.server_cached_prompt.checkpoints.size(), params_base.ctx_checkpoints_n, cur.pos_min, cur.pos_max, cur.n_tokens, (float)cur.data.size() / 1024 / 1024,
            (ggml_time_us() - t_start) / 1000.0);
        enforce_checkpoint_memory(slot, params_base.ctx_checkpoints_n,
            params_base.ctx_checkpoint_ram_live, params_base.ctx_checkpoint_spill_dir,
            params_base.ctx_checkpoint_eviction);
    }
    return do_checkpoint;
}

bool server_context::try_radix_cow_attach(server_slot & slot) {
    if (!params_base.radix_prefix_sharing || slots.size() <= 1 ||
        !slot.params.cache_prompt || slot.embedding || slot.infill ||
        slot.ga_n != 1 || slot.n_discarded_prompt != 0 ||
        slot.prompt_tokens.has_mtmd || slot.prompt_tokens.empty()) {
        return false;
    }
    if (slot.spec != nullptr && common_speculative_mtp_requires_fresh_warmup(slot.spec)) {
        return false;
    }
    const auto & p_toks = slot.prompt_tokens.get_text_tokens();
    const bool is_recurrent = llama_model_has_recurrent(model);
    const size_t min_tail = (slot.n_buffer != 0 && params_base.can_ban_phrases && is_recurrent) ? 2u : 1u;
    if (p_toks.size() <= min_tail + 16u) {
        return false;
    }
    const size_t max_usable = p_toks.size() - min_tail;

    // Compute how much prefix this slot already holds in its own cache.
    size_t own_lcp = 0;
    if (slot.n_prompt_tokens > 0) {
        own_lcp = (size_t) std::max<int32_t>(0, slot.n_past_prompt);
    } else if (!slot.cache_tokens.empty() && !slot.cache_tokens.has_mtmd) {
        const auto & c_toks = slot.cache_tokens.get_text_tokens();
        const size_t lim = std::min(max_usable, c_toks.size());
        while (own_lcp < lim && c_toks[own_lcp] == p_toks[own_lcp]) {
            ++own_lcp;
        }
        if (is_recurrent && own_lcp < c_toks.size()) {
            own_lcp = 0;
        }
    }

    // ESE v3.0 R7b: Chunk-Hashed Radix Prefix Index + Recurrent Checkpoint-Assisted CoW.
    // 1) Precompute 16-token rolling FNV/SplitMix prefix chunk hashes of p_toks once in O(len).
    // 2) For each eligible donor, binary-search deepest matching 16-token chunk in O(log(len/16))
    //    (skipping donors whose first divergent chunk is <= best_lcp in O(1)!).
    // 3) For hybrid recurrent models (DeltaNet/Qwen4), if donor's live tail advanced past our
    //    prefix, also check donor's FlashStates checkpoints for an exact matching checkpoint prefix!
    constexpr size_t k_radix_chunk = 16u;
    const size_t n_p_chunks = max_usable / k_radix_chunk;
    std::vector<uint64_t> p_chunk_hashes(n_p_chunks);
    {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t c = 0; c < n_p_chunks; ++c) {
            const size_t base = c * k_radix_chunk;
            for (size_t k = 0; k < k_radix_chunk; ++k) {
                uint64_t v = (uint64_t) (uint32_t) p_toks[base + k] + 0x9e3779b97f4a7c15ULL;
                v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
                h ^= v + (h << 6) + (h >> 2);
            }
            p_chunk_hashes[c] = h;
        }
    }

    int best_donor_idx = -1;
    const server_prompt_checkpoint * best_donor_ckpt = nullptr;
    size_t best_lcp = own_lcp;
    int best_role_priority = -1; // Role-Tiered Priority: 2 = system/idle warm donor, 1 = user prompt donor, 0 = active assistant tail
    const bool cache_blend_enabled = params_base.cache_blend ||
        (std::getenv("ESE_CACHE_BLEND") != nullptr && std::strcmp(std::getenv("ESE_CACHE_BLEND"), "0") != 0);

    // 16-token chunk hash index for CacheBlend non-prefix overlap estimation.
    std::unordered_set<uint64_t> p_chunk_set;
    if (cache_blend_enabled && n_p_chunks > 1) {
        p_chunk_set.reserve(n_p_chunks);
        for (size_t c = 0; c < n_p_chunks; ++c) {
            uint64_t ch = 0x9e3779b97f4a7c15ULL;
            const size_t base = c * k_radix_chunk;
            for (size_t k = 0; k < k_radix_chunk; ++k) {
                uint64_t v = (uint64_t) (uint32_t) p_toks[base + k] + 0x9e3779b97f4a7c15ULL;
                v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
                ch ^= v + (ch << 6) + (ch >> 2);
            }
            p_chunk_set.insert(ch);
        }
    }

    auto compute_lcp_fast = [&](const std::vector<llama_token> & d_toks, size_t lim) -> size_t {
        // Fast reject at current best_lcp boundary before linear scan!
        if (best_lcp >= k_radix_chunk && best_lcp < lim) {
            if (d_toks[0] != p_toks[0] || d_toks[best_lcp - 1] != p_toks[best_lcp - 1]) {
                return 0;
            }
        }
        size_t lcp = 0;
        // Advance in 16-token chunks with 1-cycle prefix hash checks when aligned
        size_t chunk_lim = std::min(n_p_chunks, lim / k_radix_chunk);
        uint64_t dh = 0x9e3779b97f4a7c15ULL;
        for (size_t c = 0; c < chunk_lim; ++c) {
            const size_t base = c * k_radix_chunk;
            for (size_t k = 0; k < k_radix_chunk; ++k) {
                uint64_t v = (uint64_t) (uint32_t) d_toks[base + k] + 0x9e3779b97f4a7c15ULL;
                v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
                dh ^= v + (dh << 6) + (dh >> 2);
            }
            if (dh != p_chunk_hashes[c]) {
                // Exact token position inside this divergent 16-token chunk
                lcp = base;
                while (lcp < base + k_radix_chunk && lcp < lim && d_toks[lcp] == p_toks[lcp]) {
                    ++lcp;
                }
                return lcp;
            }
            lcp = base + k_radix_chunk;
        }
        while (lcp < lim && d_toks[lcp] == p_toks[lcp]) {
            ++lcp;
        }
        return lcp;
    };

    for (size_t di = 0; di < slots.size(); ++di) {
        const auto & donor = slots[di];
        if (donor.id == slot.id || donor.embedding || donor.ga_n != 1 ||
            donor.n_discarded_prompt != 0 || donor.cache_tokens.has_mtmd ||
            donor.cache_tokens.empty()) {
            continue;
        }
        if (donor.prompt_batch_i1 > donor.prompt_batch_i0 || !donor.i_batch_dft.empty()) {
            continue;
        }
        const auto & d_toks = donor.cache_tokens.get_text_tokens();
        const size_t lim = std::min(max_usable, d_toks.size());
        if (lim < best_lcp + 16u) {
            continue;
        }
        // Role-Tiered Priority (system > user > assistant): prefer donors holding reusable
        // system/user prefixes (idle or early prompt) over mid-generation assistant tails on ties.
        const int donor_role_prio = (donor.state == SLOT_STATE_IDLE)
            ? 2
            : (donor.n_decoded == 0 ? 1 : 0);

        size_t lcp = compute_lcp_fast(d_toks, lim);
        if (cache_blend_enabled && !p_chunk_set.empty() && lcp < lim && d_toks.size() >= k_radix_chunk) {
            size_t blend_chunks = 0;
            const size_t d_chunks = d_toks.size() / k_radix_chunk;
            for (size_t c = lcp / k_radix_chunk; c < d_chunks; ++c) {
                uint64_t ch = 0x9e3779b97f4a7c15ULL;
                const size_t base = c * k_radix_chunk;
                for (size_t k = 0; k < k_radix_chunk; ++k) {
                    uint64_t v = (uint64_t) (uint32_t) d_toks[base + k] + 0x9e3779b97f4a7c15ULL;
                    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    ch ^= v + (ch << 6) + (ch >> 2);
                }
                if (p_chunk_set.find(ch) != p_chunk_set.end()) {
                    ++blend_chunks;
                }
            }
            if (blend_chunks > 0) {
                LOG_VERBOSE("CacheBlend 16-tok chunk overlap detected", {
                    {"slot_id", slot.id},
                    {"donor_id", donor.id},
                    {"lcp_tokens", lcp},
                    {"blend_chunks", blend_chunks},
                    {"blend_tokens", blend_chunks * k_radix_chunk},
                });
            }
        }
        if (is_recurrent && lcp != d_toks.size()) {
            // FlashStates recurrent checkpoint-assisted CoW: if donor has an in-RAM checkpoint
            // at an exact prefix <= lcp, we can restore that checkpoint into `slot` directly!
            const server_prompt_checkpoint * matched_ckpt = nullptr;
            size_t matched_ckpt_len = best_lcp;
            for (const auto & ckpt : donor.server_cached_prompt.checkpoints) {
                if (ckpt.data.empty() || ckpt.n_tokens <= 0) continue;
                const size_t cn = (size_t) ckpt.n_tokens;
                if (cn <= lcp && cn >= matched_ckpt_len + 16u) {
                    matched_ckpt = &ckpt;
                    matched_ckpt_len = cn;
                }
            }
            if (matched_ckpt != nullptr) {
                best_lcp = matched_ckpt_len;
                best_donor_idx = (int) di;
                best_donor_ckpt = matched_ckpt;
                best_role_priority = donor_role_prio;
            }
            continue;
        }
        if (lcp >= best_lcp + 16u || (best_donor_idx >= 0 && lcp == best_lcp && donor_role_prio > best_role_priority)) {
            best_lcp = lcp;
            best_donor_idx = (int) di;
            best_donor_ckpt = nullptr;
            best_role_priority = donor_role_prio;
        }
    }

    if (best_donor_idx < 0) {
        return false;
    }

    const int64_t t0 = ggml_time_us();
    const auto & donor = slots[(size_t) best_donor_idx];
    const int32_t sys_len = (int32_t) system_tokens.size();
    const llama_pos p_start = (llama_pos) sys_len;
    const llama_pos p_end   = (llama_pos) (sys_len + (int32_t) best_lcp);

    if (slot.uses_mtp() && slot.spec != nullptr) {
        if (!donor.uses_mtp() || donor.spec == nullptr ||
            !common_speculative_mtp_copy_prefix(slot.spec, slot.id, donor.spec, donor.id, p_start, p_end)) {
            return false;
        }
    }

    llama_kv_cache_seq_rm(ctx, slot.id, p_start, -1);
    if (sys_len > 0) {
        llama_kv_cache_seq_cp(ctx, 0, slot.id, 0, p_start);
    }
    llama_kv_cache_seq_cp(ctx, donor.id, slot.id, p_start, p_end);
    if (best_donor_ckpt != nullptr) {
        // Restore donor's exact FlashStates recurrent snapshot at best_lcp alongside zero-copy KV sharing!
        const size_t restored = llama_state_seq_set_data(
                ctx, best_donor_ckpt->data.data(), best_donor_ckpt->data.size(), slot.id,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (restored == 0) {
            llama_kv_cache_seq_rm(ctx, slot.id, p_start, -1);
            return false;
        }
    } else if (is_recurrent) {
        // Materialize donor's recurrent snapshot into slot's private recurrent buffer NOW
        // before donor advances past `best_lcp`.
        llama_kv_cache_update(ctx);
    }

    const llama_tokens shared_vec(p_toks.begin(), p_toks.begin() + (ptrdiff_t) best_lcp);
    slot.cache_tokens = server_tokens(shared_vec, false);
    slot.n_discarded_prompt = 0;
    slot.n_kept_prompt = 0;
    slot.radix_shared_tokens = (int32_t) best_lcp;
    clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);

    if (slot.n_prompt_tokens > 0) {
        slot.n_past = (int32_t) best_lcp;
        slot.n_past_prompt = (int32_t) best_lcp;
        slot.n_prompt_tokens_cache = (int32_t) best_lcp;
        common_sampler_reset(slot.ctx_sampling);
        for (size_t i = 0; i < best_lcp; ++i) {
            common_sampler_accept(slot.ctx_sampling, ctx, shared_vec[i], false);
        }
    }

    metrics.radix_cow_hits++;
    metrics.radix_cow_tokens_saved += (uint64_t) (best_lcp - own_lcp);
    LLAMA_LOG_INFO("Radix CoW attached %zu shared prefix tokens (delta +%zu) from slot %d -> slot %d (0 KV bytes copied, %.2f ms)\n",
            best_lcp, best_lcp - own_lcp, donor.id, slot.id, (ggml_time_us() - t0) / 1000.0);
    return true;
}

bool server_context::check_radix_leader_defer(server_slot & slot) {
    if (!params_base.radix_prefix_sharing || slots.size() <= 1 ||
        !slot.params.cache_prompt || slot.embedding || slot.infill ||
        slot.ga_n != 1 || slot.n_discarded_prompt != 0 ||
        slot.prompt_tokens.has_mtmd || slot.prompt_tokens.empty()) {
        return false;
    }
    if (slot.spec != nullptr && common_speculative_mtp_requires_fresh_warmup(slot.spec)) {
        return false;
    }
    const auto & p_toks = slot.prompt_tokens.get_text_tokens();
    const bool is_recurrent = llama_model_has_recurrent(model);
    const size_t min_tail = (slot.n_buffer != 0 && params_base.can_ban_phrases && is_recurrent) ? 2u : 1u;
    if (p_toks.size() <= min_tail + 64u) {
        return false;
    }
    const int32_t cur_past = slot.n_prompt_tokens > 0
        ? std::max<int32_t>(0, slot.n_past_prompt)
        : 0;

    for (auto & leader : slots) {
        if (leader.id >= slot.id) continue;
        if (leader.state != SLOT_STATE_IDLE || leader.command != SLOT_COMMAND_LOAD_PROMPT) continue;
        if (leader.embedding || leader.infill || leader.ga_n != 1 ||
            leader.n_discarded_prompt != 0 || leader.prompt_tokens.has_mtmd ||
            leader.prompt_tokens.empty()) {
            continue;
        }
        const auto & l_toks = leader.prompt_tokens.get_text_tokens();
        if (l_toks.size() <= min_tail + 64u) continue;
        const size_t lim = std::min(p_toks.size() - min_tail, l_toks.size() - min_tail);
        size_t lcp = 0;
        while (lcp < lim && l_toks[lcp] == p_toks[lcp]) {
            ++lcp;
        }
        if (lcp < 64u) continue;
        const int32_t lcp_i = (int32_t) lcp;
        const int32_t leader_past = leader.n_prompt_tokens > 0 ? leader.n_past_prompt : 0;
        if (lcp_i > cur_past + 16 && leader_past < lcp_i) {
            leader.radix_break_target = (leader.radix_break_target > 0)
                ? std::min<int32_t>(leader.radix_break_target, lcp_i)
                : lcp_i;
            return true;
        }
    }
    return false;
}

void server_context::batch_pending_prompt(const int32_t n_ubatch, const int32_t n_batch,  int32_t & batch_type) {
    if (params_base.cont_batching || batch.n_tokens == 0) {
        for (auto & s : slots) {
            s.prompt_batch_i0 = -1;
            s.prompt_batch_i1 = -1;
            s.radix_break_target = 0;
        }
        if (params_base.radix_prefix_sharing && slots.size() > 1) {
            // Phase 1: Attach any waiting follower slots to live donors (including leaders that
            // just paused at `radix_break_target` on the previous decode) BEFORE leaders advance!
            for (auto & s : slots) {
                if (s.state == SLOT_STATE_IDLE && s.command == SLOT_COMMAND_LOAD_PROMPT) {
                    (void) try_radix_cow_attach(s);
                }
            }
            // Phase 2: Register burst leader break points so simultaneous cold arrivals with
            // a shared prefix coalesce onto the lowest-ID leader instead of prefilling N times!
            for (auto & s : slots) {
                if (s.state == SLOT_STATE_IDLE && s.command == SLOT_COMMAND_LOAD_PROMPT) {
                    (void) check_radix_leader_defer(s);
                }
            }
        }
        // Order pending prompts by shared prefix-hash cohort (ordered by each cohort's lowest
        // slot ID so Radix leaders still prefill first, followed immediately by same-prefix peers).
        std::vector<size_t> prompt_slot_order;
        prompt_slot_order.reserve(slots.size());
        {
            struct prompt_order_key {
                size_t   slot_idx;
                int      group_leader_id;
                int      slot_id;
            };
            std::unordered_map<uint64_t, int> group_min_id;
            std::vector<prompt_order_key> pending_keys;
            pending_keys.reserve(slots.size());
            for (size_t si = 0; si < slots.size(); ++si) {
                const auto & s = slots[si];
                if (s.state == SLOT_STATE_IDLE && s.command == SLOT_COMMAND_LOAD_PROMPT) {
                    const uint64_t ph = server_slot_prefix_hash(s);
                    int leader_id = s.id;
                    if (ph != 0ULL) {
                        auto it = group_min_id.find(ph);
                        if (it == group_min_id.end()) {
                            group_min_id.emplace(ph, s.id);
                        } else {
                            leader_id = std::min(it->second, s.id);
                            it->second = leader_id;
                        }
                    }
                    pending_keys.push_back({ si, leader_id, s.id });
                }
            }
            for (auto & k : pending_keys) {
                const uint64_t ph = server_slot_prefix_hash(slots[k.slot_idx]);
                if (ph != 0ULL) {
                    auto it = group_min_id.find(ph);
                    if (it != group_min_id.end()) {
                        k.group_leader_id = it->second;
                    }
                }
            }
            std::sort(pending_keys.begin(), pending_keys.end(),
                    [](const prompt_order_key & a, const prompt_order_key & b) {
                        if (a.group_leader_id != b.group_leader_id) {
                            return a.group_leader_id < b.group_leader_id;
                        }
                        return a.slot_id < b.slot_id;
                    });
            for (const auto & k : pending_keys) {
                prompt_slot_order.push_back(k.slot_idx);
            }
        }

        const bool is_hybrid = llama_model_is_hybrid(model);
        bool batch_has_multi_tok_seq = false;
        if (is_hybrid && batch.n_tokens > 1 && batch.n_seq_id != nullptr && batch.seq_id != nullptr) {
            std::unordered_set<llama_seq_id> seen_in_batch;
            seen_in_batch.reserve((size_t) batch.n_tokens);
            for (int32_t t = 0; t < batch.n_tokens; ++t) {
                if (batch.n_seq_id[t] > 0 && batch.seq_id[t] != nullptr &&
                    !seen_in_batch.insert(batch.seq_id[t][0]).second) {
                    batch_has_multi_tok_seq = true;
                    break;
                }
            }
        }

        for (size_t prompt_si : prompt_slot_order) {
            auto & slot = slots[prompt_si];
            // this slot still has a prompt to be processed
            if (slot.state == SLOT_STATE_IDLE && slot.command == SLOT_COMMAND_LOAD_PROMPT) {
                // If the batch is already full, only continue for slots that have not tokenized
                // yet (so simultaneous Radix CoW bursts register leader break points on iter 1).
                if (batch.n_tokens >= n_batch && (!params_base.radix_prefix_sharing || slots.size() <= 1 || (!slot.prompt_tokens.empty() && slot.n_prompt_tokens > 0))) {
                    continue;
                }
                auto& prompt_tokens = slot.prompt_tokens;

                // we haven't tokenized the prompt yet - do it now:
                if (prompt_tokens.empty() || slot.n_prompt_tokens == 0) {
                    LOG_VERBOSE("tokenizing prompt", {
                        {"id_slot", slot.id},
                        {"id_task", slot.id_task}
                        });

                    slot.t_start_process_prompt = ggml_time_us();
                    slot.t_start_generation = 0;

                    if (slot.infill) {
                        const bool add_bos = llama_should_add_bos_token(model);
                        bool suff_rm_leading_spc = true;
                        if (slot.params.input_suffix.is_string()) {
                            auto & suffix_str = slot.params.input_suffix.get_ref<std::string &>();
                            if (suffix_str.find_first_of(' ') == 0 && suffix_str.size() > 1) {
                                suffix_str.erase(0, 1);
                                suff_rm_leading_spc = false;
                            }
                        }

                        auto prefix_tokens = tokenize(slot.params.input_prefix, false);
                        auto suffix_tokens = tokenize(slot.params.input_suffix, false);

                        const int space_token = 29871; // TODO: this should not be hardcoded
                        if (suff_rm_leading_spc && !suffix_tokens.empty() && suffix_tokens[0] == space_token) {
                            suffix_tokens.erase(suffix_tokens.begin());
                        }

                        prefix_tokens.insert(prefix_tokens.begin(), llama_token_prefix(model));
                        suffix_tokens.insert(suffix_tokens.begin(), llama_token_suffix(model));

                        auto embd_inp = params_base.spm_infill ? suffix_tokens : prefix_tokens;
                        auto embd_end = params_base.spm_infill ? prefix_tokens : suffix_tokens;
                        if (add_bos) {
                            embd_inp.insert(embd_inp.begin(), llama_token_bos(model));
                        }
                        embd_inp.insert(embd_inp.end(), embd_end.begin(), embd_end.end());

                        const llama_token middle_token = llama_token_middle(model);
                        if (middle_token >= 0) {
                            embd_inp.push_back(middle_token);
                        }

                        prompt_tokens = server_tokens(embd_inp, false);
                    }
                    else {
                        // prompt_tokens = tokenize(slot.prompt, system_prompt.empty()); // add BOS if there isn't system prompt
                    }

                    slot.n_past = 0;
                    slot.n_prompt_tokens = prompt_tokens.size();

                    LOG_VERBOSE("prompt tokenized", {
                        {"id_slot",         slot.id},
                        {"id_task",         slot.id_task},
                        {"n_ctx",           slot.n_ctx},
                        {"n_keep",          slot.params.n_keep},
                        {"n_prompt_tokens", slot.n_prompt_tokens},
                        {"prompt_tokens", prompt_tokens.detokenize(ctx, true)},
                        });

                    // empty prompt passed -> release the slot and send empty response
                    if (prompt_tokens.empty()) {
                        LOG_INFO("empty prompt - releasing slot", {
                            {"id_slot", slot.id},
                            {"id_task", slot.id_task}
                            });

                        slot.state = SLOT_STATE_PROCESSING;
                        slot.command = SLOT_COMMAND_NONE;
                        send_final_response(slot);
                        slot.release();
                        slot.print_timings();
                        continue;
                    }

                    if (slot.embedding) {
                        // this prompt is too large to process - discard it
                        if (slot.n_prompt_tokens > n_ubatch) {
                            slot.state = SLOT_STATE_PROCESSING;
                            slot.command = SLOT_COMMAND_NONE;
                            slot.release();
                            send_error(slot, "input is too large to process. increase the physical batch size", ERROR_TYPE_SERVER);
                            continue;
                        }
                    }
                    else {
                        // if input prompt is too big, truncate it (if group attention self-extend is disabled)
                        // context shift for prompt processing
                        if (slot.ga_n == 1 && slot.n_prompt_tokens >= slot.n_ctx) {
                            const int32_t grow_headroom = slot.params.n_predict > 0
                                ? std::min<int32_t>(slot.params.n_predict, 2048) : 1024;
                            try_grow_elastic_kv(slot.n_prompt_tokens + std::max<int32_t>(512, grow_headroom), &slot);
                        }
                        if (slot.ga_n == 1 && slot.n_prompt_tokens >= slot.n_ctx) {
                            if (!params_base.ctx_shift) {
                                slot.state = SLOT_STATE_PROCESSING;
                                slot.command = SLOT_COMMAND_NONE;
                                send_error(slot,
                                        string_format("request (%d tokens) exceeds the available context size (%d tokens), try increasing it",
                                            slot.n_prompt_tokens, slot.n_ctx),
                                        ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }
                            context_shift_prompt(ctx, slot);
                            slot.truncated = true;
                            LOG_VERBOSE("input truncated", {
                                {"id_slot",         slot.id},
                                {"id_task",         slot.id_task},
                                {"n_ctx",           slot.n_ctx},
                                {"n_keep",          slot.params.n_keep},
                                {"n_left",          slot.n_ctx - slot.params.n_keep},
                                {"n_prompt_tokens", slot.n_prompt_tokens},
                                {"prompt_tokens",   prompt_tokens.detokenize(ctx, true)},
                                });

                            GGML_ASSERT(slot.n_prompt_tokens < slot.n_ctx);

#ifndef NDEBUG
                            // debug
                            common_prefix prefix = slot.cache_tokens.get_common_prefix(ctx, prompt_tokens, false);
                            int32_t back = 1;
                            if (slot.cache_tokens.size() && slot.cache_tokens.size() > prefix.first + 20
                                && prefix.second >= back && prefix.first >= back) {
                                LLAMA_LOG_INFO("After context shift :\n");
                                print_tokens(slot.prompt_tokens, slot.cache_tokens, prefix.second - back, prefix.first - back, 50);
                            }
#endif
                        }
                        else {
                            slot.n_discarded_prompt = 0;
                        }
                        common_sampler_reset(slot.ctx_sampling);

                        if (!slot.params.cache_prompt) {
                            slot.n_past_se = 0;
                            slot.ga_i = 0;
                        }
                        else {
                            GGML_ASSERT(slot.ga_n == 1);

                            // reuse any previously computed tokens that are common with the new prompt
                            common_prefix prefix = slot.cache_tokens.get_common_prefix(ctx, prompt_tokens);
                            LLAMA_LOG_INFO("======== Cache: cache_size = %d, n_past =  %d, n_past_prompt = %d\n", (int32_t)slot.cache_tokens.size(),  (int32_t)prefix.first, (int32_t)prefix.second);
                            int32_t size_threshold = 20;
                            slot.n_past = prefix.first;
                            slot.n_past_prompt = prefix.second;
                            if (!llama_model_supports_partial_kv_reuse(model) &&
                                slot.n_past < (int32_t) slot.cache_tokens.size()) {
                                // the cache diverges from the new prompt mid-sequence; this
                                // model can only extend or reset a cached sequence (per-position
                                // side state past the divergence point is already lost)
                                LLAMA_LOG_INFO("%s: cached sequence diverges at %d/%d and this model does not support partial KV reuse - reprocessing from scratch\n",
                                        __func__, (int) slot.n_past, (int) slot.cache_tokens.size());
                                slot.n_past = 0;
                                slot.n_past_prompt = 0;
                            }

                            if (slot.n_past > 0 && slot.spec != nullptr &&
                                common_speculative_mtp_requires_fresh_warmup(slot.spec)) {
                                // the request drafts with more MTP heads than the cached
                                // prefix was warmed with; deeper-head cache rows for the
                                // reused span were never written
                                LLAMA_LOG_INFO("%s: request drafts with more MTP heads than the cached prefix was warmed with - reprocessing from scratch\n",
                                        __func__);
                                slot.n_past = 0;
                                slot.n_past_prompt = 0;
                            }

                            if ((slot.n_past + size_threshold < slot.cache_tokens.size()))
                            {
                                int32_t back = 4;
                                if (prefix.second >= back && prefix.first >= back) {
                                    print_tokens(slot.prompt_tokens, slot.cache_tokens, prefix.second - back, prefix.first - back, 30);
                                }
                            }

                            // push the prompt into the sampling context (do not apply grammar)
                            for (int i = 0; i < slot.n_past; ++i) {
                                common_sampler_accept(slot.ctx_sampling, ctx, slot.cache_tokens[i], false);
                            }
                        }
                    }
                    if (slot.n_past_prompt == slot.n_prompt_tokens && slot.n_past_prompt > 0) {
                        // we have to evaluate at least 1 token to generate logits.
                        LOG_INFO("we have to evaluate at least 1 token to generate logits", {
                            { "id_slot", slot.id },
                            { "id_task", slot.id_task }
                            });

                        slot.n_past_prompt--;
                        slot.n_past--;
                        if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                            //banned strings need to evaluate at p-2 and save checkpoint at p-1
                            if (slot.n_past_prompt > 0 && slot.n_past > 0) {
                                slot.n_past_prompt--;
                                slot.n_past--;
                            }
                        }
                        if (slot.ga_i > 0) {
                            slot.n_past_se--;
                        }
                    }
                    apply_checkpoint(slot);
                    slot.n_prompt_tokens_cache = slot.n_past_prompt;
                    slot.n_prompt_tokens_processed = 0;
                    if (params_base.radix_prefix_sharing && slots.size() > 1) {
                        (void) try_radix_cow_attach(slot);
                    }
                }

                if (check_radix_leader_defer(slot)) {
                    // Defer prefilling the shared cold prefix until our Radix leader reaches `lcp`
                    // so we zero-copy CoW-attach instead of duplicating prefill & KV memory!
                    continue;
                }
                if (batch.n_tokens >= n_batch) {
                    continue;
                }
                const bool qwen4exp_multi_run_prompts =
                    llama_model_is_qwen4exp(model) && !slot.prompt_tokens.has_mtmd;
                if (is_hybrid && batch.n_tokens > 0 && !qwen4exp_multi_run_prompts) {
                    const int32_t rem_prompt = slot.n_prompt_tokens - slot.n_past_prompt;
                    if (batch_has_multi_tok_seq || rem_prompt > 1 || slot.prompt_tokens.has_mtmd) {
                        // Hybrid recurrent/KDA batches cannot mix a multi-token sequence with
                        // other sequences without triggering repeated-seq_id splits; defer
                        // multi-token prompts (or anything after a multi-token prompt) cleanly
                        // while still allowing 1-token Radix CoW follower tails to co-batch.
                        continue;
                    }
                }

                if (slot.embedding) {
                    // cannot fit the prompt in the current batch - will try next iter
                    if (batch.n_tokens + slot.n_prompt_tokens > n_batch) {
                        continue;
                    }
                }

                // check that we are in the right batch_type, if not defer the slot
                bool slot_type = slot.embedding ? 1 : 0;
                if (batch_type == -1) {
                    batch_type = slot_type;
                }
                else if (batch_type != slot_type) {
                    continue;
                }

                // keep only the common part
                // remove the non-common part from the cache
                if (slot.n_past < 0)
                {
                    slot.n_past = 0;
                }
                slot.cache_tokens.keep_first(slot.n_past);
                int p0 = (int)system_tokens.size() + slot.n_past;
                p0 = system_tokens.size() + slot.cache_tokens.pos_next();
                const bool trimmed = common_speculative_trim_sequence(slot.spec, ctx, slot.id, p0);
                if (!trimmed) {
                    // could not partially delete (likely using a non-Transformer model)
                    common_speculative_clear_sequence_kv(slot.spec, ctx, slot.id);

                    p0 = (int)system_tokens.size();
                    if (p0 != 0) {
                        // copy over the system prompt when there is one
                        llama_kv_cache_seq_cp(ctx, 0, slot.id, -1, -1);
                    }

                    // there is no common part left (except for the system prompt)
                    slot.cache_tokens.clear();
                    slot.n_past = 0;
                    slot.n_past_prompt = 0;
                    slot.n_discarded_prompt = 0;
                    slot.n_kept_prompt = 0;
                    slot.n_past_se = 0;
                    slot.n_prompt_tokens_cache = 0;
                    slot.ga_i = 0;
                    clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
                    // TODO: is the system prompt ever in the sampling context?
                    common_sampler_reset(slot.ctx_sampling);
                }

                if (p0 == 0 && slot.n_past == 0 && !slot.gdn_cartridge_data.empty()) {
                    const size_t n_seeded = llama_state_seq_set_gdn_cartridge_data(
                            ctx,
                            slot.gdn_cartridge_data.data(),
                            slot.gdn_cartridge_data.size(),
                            slot.id,
                            nullptr);
                    if (n_seeded == 0) {
                        SLT_WRN(slot, "failed to re-seed mounted GDN cartridge '%s' at n_past=0\n",
                                slot.gdn_cartridge_name.c_str());
                    }
                }

                LOG_INFO("kv cache rm [p0, end)", {
                    { "id_slot", slot.id },
                    { "id_task", slot.id_task },
                    { "p0",      p0 }
                    });

                // check if we should process the image
                if (slot.n_past_prompt < slot.n_prompt_tokens
                    && slot.prompt_tokens[slot.n_past_prompt] == LLAMA_TOKEN_NULL) {
                    // process the image
                    size_t n_tokens_out = 0;
                    llama_pos p1 = slot.cache_tokens.pos_next();
                    server_mtp_warmup mtp_media_warmup {
                        ctx,
                        slot.uses_mtp() && slot.spec && slot.can_speculate() ? &slot : nullptr,
                    };
                    mtmd_helper_eval_batch_callback mtp_media_callback =
                        mtp_media_warmup.slot ? server_mtp_media_warmup_callback : nullptr;
                    int32_t res = slot.prompt_tokens.process_chunk(
                            ctx, mctx, slot.n_past_prompt, p1, slot.id, n_tokens_out,
                            mtp_media_callback, &mtp_media_warmup);
                    if (res != 0) {
                        LLAMA_LOG_ERROR("failed to process image, res = %d\n", res);
                        slot.state = SLOT_STATE_PROCESSING;
                        slot.command = SLOT_COMMAND_NONE;
                        send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                        slot.release();
                        continue;
                    }

                    // add the image chunk to cache
                    {
                        slot.prompt_tokens.free_raw_media_data(slot.n_past_prompt);
                        const auto& chunk = slot.prompt_tokens.find_chunk(slot.n_past_prompt);
                        slot.cache_tokens.push_back(chunk.get()); // copy
                    }

                    slot.n_past += n_tokens_out;
                    slot.n_past_prompt += n_tokens_out;
                    slot.n_prompt_tokens_processed += n_tokens_out;
                    slot.image_just_processed = true; // do not checkpoint right after an image chunk
                }



                if (is_hybrid && batch.n_tokens > 0 && !qwen4exp_multi_run_prompts &&
                    (batch_has_multi_tok_seq || (slot.n_prompt_tokens - slot.n_past_prompt) > 1)) {
                    // Cache trim fallback may have rewound n_past_prompt to 0; defer this
                    // now multi-token prompt cleanly to the next pure prefill tick.
                    continue;
                }

                int32_t slot_npast = slot.n_past_se > 0 ? slot.n_past_se : slot.n_past;

                int32_t ga_i = slot.ga_i;
                int32_t ga_n = slot.ga_n;
                int32_t ga_w = slot.ga_w;
                const int32_t prompt_batch_i0 = batch.n_tokens;

                // add prompt tokens for processing in the current batch
                // TODO: the self-extend stuff here is a mess - simplify and/or abstract it somehow
                while (slot.n_past_prompt < slot.n_prompt_tokens && batch.n_tokens < n_batch) {
                    // get next token to process
                    llama_token cur_tok = slot.prompt_tokens[slot.n_past_prompt];
                    if (cur_tok == LLAMA_TOKEN_NULL) {
                        break; // end of text chunk
                    }
                    if (slot.ga_n != 1) {
                        while (slot_npast >= ga_i + ga_w) {
                            const int bd = (ga_w / ga_n) * (ga_n - 1);
                            slot_npast -= bd;
                            ga_i += ga_w / ga_n;
                        }
                    }

                    int p0 = system_tokens.size() + slot.cache_tokens.pos_next();
                    common_batch_add(batch, cur_tok, p0, { slot.id }, slot.need_embd());

                    slot.cache_tokens.push_back(cur_tok);


                    slot.n_prompt_tokens_processed++;
                    slot_npast++;
                    slot.n_past_prompt++;
                    slot.n_past++;
                    slot.image_just_processed = false;
                    if (params_base.do_checkpoint && slot.n_prompt_tokens - slot.n_past_prompt == params_base.ctx_checkpoints_tolerance) {
                        slot.do_checkpoint = true;
                    }
                    if (slot.n_prompt_tokens - slot.n_past_prompt == 1) {
                        if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                            slot.do_rewind_chekpoint = true;
                        }
                    }
                    if (slot.do_checkpoint || slot.do_rewind_chekpoint) {
                        break;
                    }
                    if (slot.radix_break_target > 0 && slot.n_past_prompt >= slot.radix_break_target) {
                        break;
                    }
                    // For hybrid recurrent models under FlashKV, end a prompt batch cleanly
                    // at the final full-page boundary so DeltaNet/SSM state matches exact page end.
                    if (llama_flash_kv_is_enabled(ctx) && llama_model_has_recurrent(model) &&
                            !slot.prompt_tokens.has_mtmd && slot.n_discarded_prompt == 0 &&
                            slot.ga_n == 1) {
                        const uint32_t pt = llama_flash_kv_page_tokens(ctx);
                        const int32_t sys_len = (int32_t) system_tokens.size();
                        if (pt > 0 && sys_len + slot.n_prompt_tokens > int32_t(pt)) {
                            const int32_t align_target = ((sys_len + slot.n_prompt_tokens - 1) / int32_t(pt)) * int32_t(pt);
                            if (sys_len + slot.n_past_prompt == align_target) {
                                break;
                            }
                        }
                    }
                }
                slot.prompt_batch_i0 = prompt_batch_i0;
                slot.prompt_batch_i1 = batch.n_tokens;
                if (batch.n_tokens - prompt_batch_i0 > 1) {
                    batch_has_multi_tok_seq = true;
                }

                LOG_VERBOSE("prompt processing progress", {
                    {"id_slot",  slot.id},
                    {"n_past",   slot.n_past},
                    {"n_ctx",    n_ctx},
                    {"n_tokens", batch.n_tokens},
                    {"progress", (float)slot.n_prompt_tokens_processed / slot.n_prompt_tokens},
                    });

                // entire prompt has been processed - start decoding new tokens
                if (slot.n_past_prompt == slot.n_prompt_tokens) {
                    slot.state = SLOT_STATE_PROCESSING;
                    slot.command = SLOT_COMMAND_NONE;
                    GGML_ASSERT(batch.n_tokens > 0);
                    GGML_ASSERT((size_t)slot.n_prompt_tokens == slot.prompt_tokens.size());
                    common_sampler_reset(slot.ctx_sampling);
                    for (int i = 0; i < slot.n_prompt_tokens; ++i) {
                        llama_token id = slot.prompt_tokens[i];
                        if (id != LLAMA_TOKEN_NULL) {
                            common_sampler_accept(slot.ctx_sampling, ctx, id, false);
                        }
                    }
                    slot.ctx_sampling->is_decoding = true;

                    // extract the logits only for the last token
                    batch.logits[batch.n_tokens - 1] = true;

                    slot.n_decoded = 0;
                    slot.i_batch = batch.n_tokens - 1;

                    LOG_VERBOSE("prompt done", {
                        {"id_slot",  slot.id},
                        {"n_past",   slot.n_past},
                        {"n_ctx",    n_ctx},
                        {"n_tokens", batch.n_tokens},
                        });
                }
            }

            if (batch.n_tokens >= n_batch && (!params_base.radix_prefix_sharing || slots.size() <= 1)) {
                break;
            }
        }
    }
}

void server_context::extend_context(const int32_t n_tokens) {
    for (auto& slot : slots) {
        if (slot.ga_n != 1) {
            // context extension via Self-Extend
            // TODO: simplify and/or abstract this
            while (slot.n_past_se >= slot.ga_i + slot.ga_w) {
                const int ib = (slot.ga_n * slot.ga_i) / slot.ga_w;
                const int bd = (slot.ga_w / slot.ga_n) * (slot.ga_n - 1);
                const int dd = (slot.ga_w / slot.ga_n) - ib * bd - slot.ga_w;

                LOG_TEE("\n");
                LOG_TEE("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", slot.ga_i, slot.n_past_se, ib * bd, slot.ga_i + ib * bd, slot.n_past_se + ib * bd);
                LOG_TEE("div:   [%6d, %6d] / %6d -> [%6d, %6d]\n", slot.ga_i + ib * bd, slot.ga_i + ib * bd + slot.ga_w, slot.ga_n, (slot.ga_i + ib * bd) / slot.ga_n, (slot.ga_i + ib * bd + slot.ga_w) / slot.ga_n);
                LOG_TEE("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", slot.ga_i + ib * bd + slot.ga_w, slot.n_past_se + ib * bd, dd, slot.ga_i + ib * bd + slot.ga_w + dd, slot.n_past_se + ib * bd + dd);

                llama_kv_cache_seq_add(ctx, slot.id, slot.ga_i, slot.n_past_se, ib * bd);
                llama_kv_cache_seq_div(ctx, slot.id, slot.ga_i + ib * bd, slot.ga_i + ib * bd + slot.ga_w, slot.ga_n);
                llama_kv_cache_seq_add(ctx, slot.id, slot.ga_i + ib * bd + slot.ga_w, slot.n_past_se + ib * bd, dd);

                slot.n_past_se -= bd;

                slot.ga_i += slot.ga_w / slot.ga_n;

                LOG_TEE("\nn_past_old = %d, n_past = %d, ga_i = %d\n\n", slot.n_past_se + bd, slot.n_past_se, slot.ga_i);
            }

            slot.n_past_se += n_tokens;
        }
    }
}

static inline void create_rewind_checkpoint(server_slot & slot) {
    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
        const int32_t max_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
        if (!llama_spec_ckpt_save(slot.ctx, slot.id)) {
            LOG_ERROR("request-time ban rewind checkpoint save failed", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"pos", max_pos},
                {"buffer", slot.n_buffer},
            });
        }
    }
}

void server_context::speculative_decoding_accept() {
    // Phase 1: Sample all speculative slots from the shared target batch BEFORE any
    // slot calls common_speculative_commit() — on recurrent/hybrid models, commit() may
    // replay accepted tokens through llama_decode(ctx, ...), which overwrites ctx->logits
    // and ctx->output_ids for subsequent slots.
    struct pending_spec_accept {
        server_slot * slot = nullptr;
        llama_token sampled_before = LLAMA_TOKEN_NULL;
        size_t n_draft = 0;
        llama_pos spec_pos_base = 0;
        std::vector<llama_token> ids;
        std::vector<int32_t> accepted_output_indices;
        std::vector<completion_token_output> pre_probs;
    };
    std::vector<pending_spec_accept> pending;
    pending.reserve(slots.size());

    // Phase 1a: Parallel multi-slot speculative sampling across CPU threads when >= 2 eligible
    // slots have active drafts (eliminates serial 1-core sorting of 32..128 x 248K logit rows!).
    struct par_spec_job {
        size_t slot_idx = 0;
        std::vector<float *> logits_ptrs;
        std::vector<llama_token> ids;
        bool failed = false;
        std::string error;
    };
    std::vector<par_spec_job> par_spec_jobs;
    std::vector<int32_t> slot_to_par_spec;
    {
        const bool can_use_tgt_argmax = llama_get_target_argmax_token(ctx, 0, nullptr) || false;
        GGML_UNUSED(can_use_tgt_argmax);
        par_spec_jobs.reserve(slots.size());
        for (size_t si = 0; si < slots.size(); ++si) {
            auto & slot = slots[si];
            if (slot.state != SLOT_STATE_PROCESSING || slot.i_batch_dft.empty()) {
                continue;
            }
            const bool ban_phrases = slot.n_buffer != 0 && params_base.can_ban_phrases;
            if (ban_phrases || !slot.draft_proposal_dists.empty() || slot.sparams.n_probs > 0 ||
                !server_slot_can_parallel_sample(slot) || slot.ctx_sampling->smpl != nullptr) {
                continue;
            }
            // Skip parallel float-logits sampling if target_argmax fast path is active for greedy temp=0.
            llama_token probe_tok = LLAMA_TOKEN_NULL;
            if (slot.ctx_sampling->params.temp == 0.0f &&
                llama_get_target_argmax_token(ctx, slot.i_batch_dft[0], &probe_tok)) {
                continue;
            }
            par_spec_job job;
            job.slot_idx = si;
            par_spec_jobs.push_back(std::move(job));
        }
        if (par_spec_jobs.size() >= 2u) {
            slot_to_par_spec.assign(slots.size(), -1);
            const int n_vocab = llama_n_vocab(model);
            const llama_token nl_token = llama_token_nl(model);
            for (size_t ji = 0; ji < par_spec_jobs.size(); ++ji) {
                auto & job = par_spec_jobs[ji];
                auto & slot = slots[job.slot_idx];
                slot_to_par_spec[job.slot_idx] = (int32_t) ji;

                apply_server_biases(slot);
                if (slot.ctx_sampling->params.dry_multiplier > 0.0f) {
                    slot.ctx_sampling->generated_text = slot.generated_text;
                }
                slot.ctx_sampling->playing_text.clear();
                for (const auto & token : slot.token_buffer) {
                    slot.ctx_sampling->playing_text.append(token.text_to_send);
                }

                job.logits_ptrs.resize(slot.i_batch_dft.size(), nullptr);
                try {
                    for (size_t k = 0; k < slot.i_batch_dft.size(); ++k) {
                        job.logits_ptrs[k] = llama_get_logits_ith(ctx, slot.i_batch_dft[k]);
                        if (job.logits_ptrs[k] == nullptr) {
                            throw std::runtime_error("null logits pointer in speculative verify");
                        }
                    }
                } catch (const std::exception & e) {
                    job.failed = true;
                    job.error = e.what();
                }
            }

            server_get_sampling_pool().parallel_for(par_spec_jobs.size(), [&](size_t ji) {
                auto & job = par_spec_jobs[ji];
                if (job.failed) {
                    return;
                }
                auto & slot = slots[job.slot_idx];
                const auto & draft = slot.drafted;
                const size_t n_draft = draft.size();
                job.ids.clear();
                job.ids.reserve(n_draft + 1);
                std::vector<llama_token_data> dummy_pre;
                try {
                    for (size_t k = 0; k <= n_draft; ++k) {
                        llama_token id = LLAMA_TOKEN_NULL;
                        float dummy_prob = 1.0f;
                        server_sample_slot_parallel(
                                slot.ctx_sampling,
                                job.logits_ptrs[k],
                                n_vocab,
                                nl_token,
                                0,
                                false,
                                false,
                                id,
                                dummy_prob,
                                dummy_pre);
                        common_sampler_accept(slot.ctx_sampling, ctx, id, true);
                        job.ids.push_back(id);
                        if (k < n_draft && draft[k] != id) {
                            break;
                        }
                    }
                } catch (const std::exception & e) {
                    job.failed = true;
                    job.error = e.what();
                } catch (...) {
                    job.failed = true;
                    job.error = "unknown parallel speculative sampling exception";
                }
            });
        } else {
            par_spec_jobs.clear();
        }
    }

    for (size_t si = 0; si < slots.size(); ++si) {
        auto & slot = slots[si];
        if (slot.state != SLOT_STATE_PROCESSING || slot.i_batch_dft.empty()) {
            continue;
        }

        const llama_token sampled_before = slot.sampled;
        const size_t n_draft = slot.drafted.size();
        const int32_t par_ji = (si < slot_to_par_spec.size()) ? slot_to_par_spec[si] : -1;

        std::vector<llama_token> ids;
        if (par_ji >= 0) {
            auto & job = par_spec_jobs[(size_t) par_ji];
            if (job.failed) {
                LOG_ERROR("speculative sampling failed, releasing slot", {
                    {"id_slot", slot.id},
                    {"id_task", slot.id_task},
                    {"error", job.error},
                });
                send_error(slot, std::string("sampling error: ") + job.error, ERROR_TYPE_SERVER);
                slot.release();
                slot.i_batch = -1;
                slot.i_batch_dft.clear();
                slot.drafted.clear();
                slot.draft_proposal_dists.clear();
                continue;
            }
            ids = std::move(job.ids);
        } else {
            apply_server_biases(slot);

            slot.ctx_sampling->generated_text = slot.generated_text;
            slot.ctx_sampling->playing_text.clear();
            for (const auto & token : slot.token_buffer) {
                slot.ctx_sampling->playing_text.append(token.text_to_send);
            }

            std::unordered_map<int32_t, std::set<llama_token>> sampling_logit_bias;
            positional_ban_set * ban_set_ptr = nullptr;
            positional_ban_set   ban_set;

            const bool ban_phrases = slot.n_buffer != 0 && params_base.can_ban_phrases;
            if (ban_phrases) {
                for (const auto & [key, value] : slot.positional_bans) {
                    auto offset = key - slot.n_past + (int32_t) n_draft;
                    if (offset >= 0) {
                        sampling_logit_bias[offset] = value;
                    }
                }
                ban_set = {sampling_logit_bias, slot.ban_phrases_bias};
                ban_set_ptr = &ban_set;
            }

            try {
                ids = slot.draft_proposal_dists.empty()
                    ? common_sampler_sample_and_accept_n(slot.ctx_sampling, ctx, slot.i_batch_dft, slot.drafted, false, ban_set_ptr)
                    : common_sampler_sample_and_accept_n(slot.ctx_sampling, ctx, slot.i_batch_dft, slot.drafted, slot.draft_proposal_dists, false, ban_set_ptr);
            } catch (const std::exception & e) {
                LOG_ERROR("speculative sampling failed, releasing slot", {
                    {"id_slot", slot.id},
                    {"id_task", slot.id_task},
                    {"error", e.what()},
                });
                send_error(slot, std::string("sampling error: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
                slot.i_batch = -1;
                slot.i_batch_dft.clear();
                slot.drafted.clear();
                slot.draft_proposal_dists.clear();
                continue;
            }
        }

        std::vector<int32_t> accepted_output_indices;
        if (server_speculative_uses_target_features(slot.params.speculative) && !ids.empty()) {
            accepted_output_indices.assign(slot.i_batch_dft.begin(), slot.i_batch_dft.begin() + ids.size());
        }

        std::vector<completion_token_output> pre_probs;
        if (slot.sparams.n_probs > 0) {
            pre_probs.resize(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                pre_probs[i].tok = ids[i];
                pre_probs[i].prob = 1.0f;
                const int32_t logit_idx = (i < slot.i_batch_dft.size()) ? slot.i_batch_dft[i] : (int32_t) i;
                populate_token_probs(slot, pre_probs[i], slot.params.post_sampling_probs, params_base.special, logit_idx);
            }
        }

        slot.i_batch_dft.clear();
        slot.drafted.clear();
        slot.draft_proposal_dists.clear();
        slot.n_past += ids.size();
        const int64_t t_current = ggml_time_us();
        slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

        const size_t n_draft_accepted = ids.size() - 1;
        slot.n_draft_accepted += n_draft_accepted;
        if (slot.n_draft_accepted_by_depth.size() < n_draft_accepted) {
            slot.n_draft_accepted_by_depth.resize(n_draft_accepted, 0);
        }
        for (size_t i = 0; i < n_draft_accepted; ++i) {
            slot.n_draft_accepted_by_depth[i]++;
        }

        // rollback to the state before sampling the draft tokens
        slot.cache_tokens.keep_first(slot.cache_tokens.n_tokens() - n_draft);
        const llama_pos spec_pos_base = slot.cache_tokens.pos_next();
        slot.n_past = slot.cache_tokens.n_tokens();

        pending_spec_accept item;
        item.slot = &slot;
        item.sampled_before = sampled_before;
        item.n_draft = n_draft;
        item.spec_pos_base = spec_pos_base;
        item.ids = std::move(ids);
        item.accepted_output_indices = std::move(accepted_output_indices);
        item.pre_probs = std::move(pre_probs);
        pending.push_back(std::move(item));
    }

    // Phase 2: Commit checkpoints/KV in one batched replay pass and emit accepted tokens.
    std::vector<common_speculative_batch_commit_item> commit_items;
    commit_items.reserve(pending.size());
    for (auto & item : pending) {
        server_slot & slot = *item.slot;
        common_speculative_batch_commit_item ci;
        ci.spec = slot.spec;
        ci.sampler_dst = slot.ctx_sampling;
        ci.seq_id = slot.id;
        ci.sampled_before = item.sampled_before;
        ci.ids = &item.ids;
        ci.n_draft = (int) item.n_draft;
        ci.pos_base = item.spec_pos_base;
        ci.accepted_output_indices = &item.accepted_output_indices;
        commit_items.push_back(ci);
    }
    common_speculative_commit_batch(ctx, commit_items);

    for (size_t pi = 0; pi < pending.size(); ++pi) {
        auto & item = pending[pi];
        server_slot & slot = *item.slot;
        auto & ids = item.ids;
        auto & pre_probs = item.pre_probs;

        if (!commit_items[pi].ok) {
            LOG_ERROR("speculative checkpoint restore/commit failed, releasing slot", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
            });
            send_error(slot, "speculative checkpoint restore failed", ERROR_TYPE_SERVER);
            slot.release();
            slot.i_batch = -1;
            slot.i_batch_dft.clear();
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            continue;
        }
        slot.spec_target_only = false;

        bool rewind_failed = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            completion_token_output result;

            slot.n_decoded += 1;

            result.tok = ids[i];
            result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
            result.prob = 1.0f; // set later
            if (i > 0) {
                // buffer_and_check_string_ban needs to have cache_tokens and n_past updated as more token is processed
                // does not work if they are added all at once
                slot.cache_tokens.push_back(ids[i - 1]);
                slot.n_past++;
            }
            if (slot.sparams.n_probs > 0) {
                result.prob = pre_probs[i].prob;
                result.probs = std::move(pre_probs[i].probs);
            }

            slot.ctx_sampling->n_rewind = 0;
            slot.ctx_sampling->rewinded_text.clear();

            if (slot.n_buffer == 0 || !params_base.can_ban_phrases) {
                if (!process_token(result, slot)) {
                    // release slot because of stop condition
                    send_final_response(slot);
                    release_slot_after_final_response(slot);
                    break;
                }
            } else {
                if (!buffer_and_check_string_ban(slot, result)) {
                    rewind_failed = true;
                    break;
                }
                if (slot.task == nullptr) {
                    break;
                }
            }

            common_sampler_review(slot.ctx_sampling, slot.token_buffer.size(), slot.rewind_status);

            update_allowlist_state(slot);

            if (slot.ctx_sampling->n_rewind > 0) {
                break;
            }

        }
        if (rewind_failed) {
            continue;
        }
        SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int)ids.size() - 1, (int)slot.drafted.size(), slot.n_past);
        LOG_VERBOSE("speculative decoding result", {
            {"id_slot", slot.id},
            {"accepted", (int)ids.size() - 1},
            {"total", (int)slot.drafted.size()},
            {"new_n_past", slot.n_past}
            });
    }
}


bool server_context::accept_special_token(const server_slot& slot, const  llama_token token) {
    return params_base.special || slot.sparams.preserved_tokens.find(token) != slot.sparams.preserved_tokens.end();
}

void server_context::release_slot_after_final_response(server_slot & slot) {
    slot.print_timings();
    // Under single prompt-end checkpoint mode (--ctx-checkpoints 1) on recurrent models,
    // keep the prompt-end checkpoint intact instead of performing a redundant release D2H copy
    // (the live recurrent slot state already holds end-of-generation for multi-turn reuse).
    const bool skip_release_ckpt =
        params_base.ctx_checkpoints_n <= 1 && llama_model_has_recurrent(model);
    if (params_base.do_checkpoint && !skip_release_ckpt) {
        create_checkpoint(slot);
    }
    slot.release();
    slot.released = true;
    metrics.on_prediction(slot);
}

void server_context::send_token_results(completion_token_outputs& results, server_slot& slot, int32_t n) {
    int count = 0;
    bool released = false;

    int32_t start_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1;

    for (auto& it : results) {
        bool has_next = process_token(it, slot, &it == &results.back());

        // Clean up positional bans for the token we just confirmed/sent
        slot.positional_bans.erase(start_pos + count);

        count++;
        if (!has_next) {
            if (slot.stopped_limit && !slot.stopped_eos && !slot.stopped_word) {
                continue;
            }
            send_final_response(slot);
            release_slot_after_final_response(slot);
            released = true;
            break;
        }
        if (n > 0 && count >= n) {
            break;
        }
    }

    if (!released && slot.stopped_limit && !slot.stopped_eos && !slot.stopped_word) {
        send_final_response(slot);
        release_slot_after_final_response(slot);
    }

    if (count > 0) {
        slot.sampled = results[results.size()-1].tok;
        results.erase(results.begin(), results.begin() + count);
    }

}

inline int32_t check_ban_phrase(server_slot& slot) {
    if (slot.token_buffer.empty()) return -1;

    std::string string_buffer;
    std::vector<size_t> token_offsets;

    for (const auto& it : slot.token_buffer) {
        token_offsets.push_back(string_buffer.size());
        string_buffer += it.text_to_send;
    }

    size_t best_start = std::string::npos;
    bool found = false;
    std::string string_buffer_lower = string_lower(string_buffer);

    // 1. Check strings
    for (const auto& phrase : slot.ban_phrases) {
        size_t start = string_buffer_lower.find(phrase);
        if (start != std::string::npos) {
            if (start < best_start) {
                best_start = start;
            found = true;
        }
    }
    }

    // 2. Check regex
    for (const auto& pattern : slot.ban_regex) {
        try {
            std::regex re(pattern);
            std::smatch match;
            if (std::regex_search(string_buffer, match, re)) {
                if (match.position() < best_start) {
                    best_start = match.position();
                    found = true;
                }
            }
        } catch (...) { continue; }
    }

    // 3. Check regex case insensitive
    for (const auto& pattern : slot.ban_regex_ci) {
        try {
            std::regex re(pattern, std::regex_constants::icase);
            std::smatch match;
            if (std::regex_search(string_buffer, match, re)) {
                if (match.position() < best_start) {
                    best_start = match.position();
                    found = true;
                }
            }
        } catch (...) { continue; }
    }

    if (found) {
        int32_t token_idx = -1;
        for (size_t i = 0; i < token_offsets.size(); ++i) {
            size_t len = (i == token_offsets.size() - 1)
                ? string_buffer.size() - token_offsets[i]
                : token_offsets[i+1] - token_offsets[i];

            if (best_start >= token_offsets[i] && best_start < token_offsets[i] + len) {
                token_idx = (int32_t)i;
                break;
    }
}

        if (token_idx != -1) {
            int32_t abs_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1 + token_idx;
            return abs_pos;
        }
    }

    return -1;
}


bool server_context::rewind_context(server_slot& slot, int32_t ban_pos) {
    int32_t buffer_start_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1;
    int32_t n_keep_buffer = ban_pos - buffer_start_pos;
    if (n_keep_buffer < 0) n_keep_buffer = 0;

    int32_t n_rewind_total = (slot.n_past + 1) - ban_pos;

    size_t n_keep_cache = 0;
    if (ban_pos > 0) {
        n_keep_cache = (size_t)(ban_pos - 1);
    }

    if (n_keep_cache > slot.cache_tokens.size()) {
        n_keep_cache = slot.cache_tokens.size();
    }
    const bool recurrent = llama_model_has_recurrent(llama_get_model(slot.ctx));
    const auto reset_failed_rewind = [&]() {
        llama_kv_cache_seq_rm(slot.ctx, slot.id, 0, -1);
        llama_spec_ckpt_discard_seq(slot.ctx, slot.id);
        if (slot.spec != nullptr) {
            common_speculative_clear_sequence(slot.spec, slot.id);
        }
    };
    if (recurrent) {
        const llama_pos n_past = slot.cache_tokens.pos_next(n_keep_cache);
        if (!llama_spec_ckpt_restore(slot.ctx, slot.id, n_past, 0)) {
            LOG_ERROR("request-time ban rewind failed: checkpoint restore failed", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"ban_pos", ban_pos},
                {"checkpoint_pos", n_past - 1},
            });
            reset_failed_rewind();
            return false;
        }
        llama_spec_ckpt_discard_seq(slot.ctx, slot.id);
    }

    slot.rewind_count++;
    slot.ctx_sampling->n_rewind += slot.token_buffer.size() - n_keep_buffer;
    LLAMA_LOG_DEBUG("%s[%d]: n_rewind = %d\n", __func__, __LINE__, slot.ctx_sampling->n_rewind);
    for (int32_t j = n_keep_buffer; j < slot.token_buffer.size(); ++j) {
        slot.ctx_sampling->rewinded_text.append(slot.token_buffer[j].text_to_send);
    }
    if (slot.banned_n != 0) {
        int32_t n = 0;
        for (auto result = slot.token_buffer.begin() + n_keep_buffer; result != slot.token_buffer.end(); result++) {
            llama_token banned_tok = result->tok;
            if (n == 0) {
                LLAMA_LOG_DEBUG("Banned pattern detected at pos %d. Banning token %d ('%s') and rewinding.\n",
                    ban_pos, banned_tok, result->text_to_send.c_str());
            }
            slot.positional_bans[ban_pos].insert(banned_tok);
            n++;
            if (slot.banned_n > 0 && n == slot.banned_n) {
                break;
            }
        }
    }
    if (n_keep_cache < slot.cache_tokens.size()) {
        slot.sampled = slot.cache_tokens[n_keep_cache];
    } else {
        slot.sampled = 0;
    }

    // Truncate cache
    slot.cache_tokens.keep_first(n_keep_cache);
    slot.n_past = slot.cache_tokens.n_tokens();

    if (!recurrent) {
        // Remove from KV cache
        llama_kv_cache_seq_rm(slot.ctx, slot.id, slot.cache_tokens.pos_next(slot.n_past), -1);
    }

    // Truncate buffer
    slot.token_buffer.resize(n_keep_buffer);

    // Adjust decoded count
    if (slot.saturate_predict) {
        slot.n_decoded -= n_rewind_total;
        if (slot.n_decoded < 0) slot.n_decoded = 0;
    }
    return true;
}

bool server_context::buffer_and_check_string_ban(server_slot & slot, completion_token_output & result) {
    slot.token_buffer.push_back(result);

    bool next_token = has_next_token(result, slot);
    // If buffer full or generation stopped, we might send tokens
    bool buffer_full = slot.token_buffer.size() >= slot.n_buffer;

    int32_t ban_pos = -1;
    bool sent_results = false;

    // Always reset logit bias to base before checking bans
    slot.ctx_sampling->params.logit_bias = slot.logit_bias;

    if (slot.ban_phrases.size() > 0 || slot.ban_regex.size() > 0 || slot.ban_regex_ci.size() > 0) {
        ban_pos = check_ban_phrase(slot);
    }

    bool allow_rewind = true;
    if (ban_pos >= 0) {
        if (slot.rewind_count_max == -1) {
            // Automatic / Heuristic logic
            // Account for strings + regex + regex_ci
            size_t total_bans = slot.ban_phrases.size() + slot.ban_regex.size() + slot.ban_regex_ci.size();

            // Heuristic: Allow if under 20 OR under 2 * total_bans
            // Conversely: Stop if >= 20 AND > 2 * total_bans
            if (slot.rewind_count >= 20 && slot.rewind_count > 2 * total_bans) {
                allow_rewind = false;
            }
        }
        else if (slot.rewind_count_max > 0) {
            // Strict limit logic
            if (slot.rewind_count >= slot.rewind_count_max) {
                allow_rewind = false;
            }
        }
        // If slot.rewind_count_max == 0, allow_rewind remains true (Infinite)
    }
    if (ban_pos >= 0 && allow_rewind) {
        if (!rewind_context(slot, ban_pos)) {
            send_error(slot, "request-time ban rewind failed, request aborted", ERROR_TYPE_SERVER);
            slot.cache_tokens.clear();
            slot.n_past = 0;
            slot.n_past_prompt = 0;
            slot.n_prompt_tokens_cache = 0;
            slot.n_prompt_tokens_processed = 0;
            clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
            slot.server_cached_prompt.tokens.clear();
            slot.server_cached_prompt.data.clear();
            slot.token_buffer.clear();
            slot.positional_bans.clear();
            slot.n_buffer = 0;
            slot.rewind_count = 0;
            slot.rewind_status = false;
            if (slot.ctx_sampling != nullptr) {
                slot.ctx_sampling->n_rewind = 0;
                slot.ctx_sampling->rewinded_text.clear();
            }
            slot.release();
            slot.i_batch = -1;
            slot.i_batch_dft.clear();
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            return false;
        }
        slot.rewind_status = true;
    }
    else if (buffer_full || !next_token) {
        slot.rewind_status = false;
        slot.rewind_count = 0;

        if (!next_token) {
            // send all remaining tokens
            send_token_results(slot.token_buffer, slot);
        }
        else {
            // send 1 token from the front (FIFO)
            send_token_results(slot.token_buffer, slot, 1);
        }
    }
    else {
        // buffer the result, wait for more tokens to validate string
        slot.sampled = result.tok;
    }
    return true;
}

void server_context::update_allowlist_state(server_slot& slot) {
    const auto& kws = slot.allow_kws;
    auto& idx = slot.allow_idx;
    if ((slot.allow_kw_delay > slot.n_decoded) || (idx >= kws.size())) {
        return;
    }

    // search for keyword
    auto kw = kws[idx];
    auto pos = slot.generated_text.find(kw, std::max(0, slot.last_gentxt_len - (int32_t)kw.length() + 1));
    while (pos != std::string::npos) {
        if (++idx >= kws.size()) {
            break;
        }
        kw = kws[idx];
        pos = slot.generated_text.find(kw, pos + 1);
    }
}


void server_context::process_batch_tokens(int32_t & n_batch) {
    for (int32_t i = 0; i < batch.n_tokens; i += n_batch) {
        const int32_t n_tokens = std::min(n_batch, batch.n_tokens - i);
        bool finish_prompt_warmup_batch = false;
        extend_context(n_tokens);

        llama_batch batch_view = {
            n_tokens,
            batch.token + i,
            nullptr,
            batch.pos + i,
            batch.n_seq_id + i,
            batch.seq_id + i,
            batch.logits + i,
            0, 0, 0, // unused
        };

        // token index -> output-row index (differs once non-output rows are pruned)
        auto batch_out_index = [&](int32_t tok) -> int32_t {
            if (batch.logits == nullptr) {
                return tok - i;
            }
            int32_t n = 0;
            for (int32_t t = i; t < tok; ++t) {
                n += batch.logits[t] != 0;
            }
            return n;
        };

        static const bool disable_target_argmax = []() {
            const char * e = std::getenv("ESE_CUDA_DISABLE_TARGET_ARGMAX");
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        bool use_target_argmax = !disable_target_argmax &&
            i == 0 && batch.n_tokens == n_tokens && n_tokens >= 1 && n_tokens <= 2048;
        if (use_target_argmax) {
            int n_eligible_slots = 0;
            for (const auto & slot : slots) {
                if (slot.state != SLOT_STATE_PROCESSING) {
                    continue;
                }
                const bool in_batch = (slot.i_batch >= 0) || !slot.i_batch_dft.empty();
                if (!in_batch) {
                    continue;
                }
                if (slot.n_decoded == 0 || slot.embedding ||
                        slot.command == SLOT_COMMAND_LOAD_PROMPT ||
                        slot.do_checkpoint || slot.do_rewind_chekpoint ||
                        (slot.task && slot.task->type == SERVER_TASK_TYPE_DECISION) ||
                        slot.ctx_sampling == nullptr ||
                        slot.ctx_sampling->grammar != nullptr ||
                        slot.ctx_sampling->rbudget != nullptr ||
                        slot.ctx_sampling->elb_states.size() > slot.ctx_sampling->elb_idx ||
                        slot.allow_idx < slot.allow_biasess.size() ||
                        !slot.logit_bias.empty() || !slot.positional_bans.empty() ||
                        (slot.n_buffer != 0 && params_base.can_ban_phrases) ||
                        !slot.draft_proposal_dists.empty()) {
                    use_target_argmax = false;
                    break;
                }
                const auto & sp = slot.ctx_sampling->params;
                const int32_t pln = sp.penalty_last_n < 0 ? sp.n_prev : sp.penalty_last_n;
                const bool has_penalties = pln != 0 &&
                    (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
                if (sp.temp != 0.0f || sp.n_probs != 0 || slot.sparams.n_probs != 0 || sp.dry_multiplier != 0.0f ||
                        !sp.logit_bias.empty() || has_penalties) {
                    use_target_argmax = false;
                    break;
                }
                ++n_eligible_slots;
            }
            if (n_eligible_slots == 0) {
                use_target_argmax = false;
            }
        }
        llama_set_target_argmax_only(ctx, use_target_argmax);
        const int ret = server_decode(ctx, batch_view);
        if (ret != 0) {
            if (n_batch == 1 || ret != 1) {
                const int user_cancel = -3;
                std::string decode_error;
                if (ret == user_cancel) {
                    LLAMA_LOG_INFO("Decode process is canceled by user.\n");
                }
                else {
                    if (ret == 1) decode_error = "KV cache is full. Please try increasing the context size.";
                    else if (ret == LLAMA_DECODE_ERROR_ABORTED) decode_error = "Decode graph was aborted. Please retry the request.";
                    else if (ret == -2) decode_error = "Failed to allocate working memory for decoding.";
                    else decode_error = "Failed to decode the batch.";
                    LOG_ERROR("failed to decode the batch", {
                        {"i",   i},
                        {"n_batch",  n_batch},
                        {"ret",   ret},
                        {"error", decode_error},
                        });
                    if (ret != 1) invalidate_failed_decode_context();
                }

                for (auto& slot : slots) {
                    // Do not manufacture failures for idle slots or contexts
                    // that did not participate in this decode.
                    if (slot.ctx != ctx || !slot.is_processing()) continue;
                    slot.state = SLOT_STATE_PROCESSING;
                    slot.command = SLOT_COMMAND_NONE;
                    if (ret == user_cancel) {
                        llama_pos cur_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
                        slot.n_past = slot.cache_tokens.size_up_to_pos(cur_pos + 1);
                        slot.cache_tokens.keep_first(slot.n_past);
                        slot.release();
                    }
                    else {
                        if (ret == 1) {
                            // Slot exhaustion happens before the graph runs;
                            // retain only its already completed prefix.
                            const llama_pos cur_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
                            slot.n_past = slot.cache_tokens.size_up_to_pos(cur_pos + 1);
                            slot.cache_tokens.keep_first(slot.n_past);
                        }
                        slot.release();
                        send_error(slot, decode_error);
                    }
                }
                break; // break loop of n_batch
            }
            // retry with half the batch size to try to find a free slot in the KV cache
            n_batch /= 2;
            i -= n_batch;

            LOG_WARNING("failed to find free space in the KV cache, retrying with smaller batch size - try increasing it via the context size or enable defragmentation", {
                {"i",   i},
                {"n_batch",  n_batch},
                {"ret",   ret},
                });

            continue; // continue loop of n_batch
        }

    if (server_speculative_uses_target_features(params_base.speculative)) {
        for (auto & slot : slots) {
            if (!slot.spec || !slot.can_speculate() || !server_speculative_uses_target_features(slot.params.speculative)) {
                continue;
            }

            if (slot.spec_prompt_warmup_failed) {
                continue;
            }

            // stateless MTP: hidden is captured from the output index at sampling time
            if (!common_speculative_needs_all_target_hidden(slot.spec)) {
                continue;
            }

            if (!server_slot_prompt_batch_overlaps(slot, i, i + n_tokens)) {
                continue;
            }

            if (common_speculative_on_target_seq_batch(slot.spec, ctx, batch_view, slot.id, true) != 0) {
                common_speculative_clear_sequence_hidden(slot.spec, slot.id);
                slot.spec_prompt_warmup_failed = true;
                LOG_ERROR("failed to warm up speculative target-feature state from prompt batch for slot %d\n", slot.id);
            } else {
                finish_prompt_warmup_batch = true;
            }
        }
    }

        // Parallel multi-slot sampling + pre-sampling logprobs when >= 4 eligible slots are
        // ready in this batch chunk. Keeps per-slot RNG/seed state 100% private and deterministic.
        struct parallel_sample_job {
            size_t      slot_idx      = 0;
            int         tok_idx       = -1;
            float     * logits        = nullptr;
            bool        do_pre_probs  = false;
            bool        do_post_sort  = false;
            bool        failed        = false;
            std::string error;
            llama_token sampled_tok   = LLAMA_TOKEN_NULL;
            float       sampled_prob  = 1.0f;
            std::vector<llama_token_data> pre_probs;
        };
        std::vector<parallel_sample_job> par_jobs;
        std::vector<int32_t> slot_to_par_job;
        if (!use_target_argmax) {
            par_jobs.reserve(slots.size());
            for (size_t si = 0; si < slots.size(); ++si) {
                const auto & slot = slots[si];
                if (slot.state != SLOT_STATE_PROCESSING ||
                    slot.i_batch < (int) i || slot.i_batch >= (int) (i + n_tokens)) {
                    continue;
                }
                if (slot.embedding ||
                    (slot.task && slot.task->type == SERVER_TASK_TYPE_DECISION) ||
                    !slot.i_batch_dft.empty()) {
                    continue;
                }
                if (!server_slot_can_parallel_sample(slot)) {
                    continue;
                }
                parallel_sample_job job;
                job.slot_idx     = si;
                job.tok_idx      = slot.i_batch - i;
                job.do_pre_probs = slot.sparams.n_probs > 0 && !slot.params.post_sampling_probs;
                job.do_post_sort = slot.sparams.n_probs > 0 && slot.params.post_sampling_probs;
                par_jobs.push_back(std::move(job));
            }
        }
        if (par_jobs.size() >= 4u) {
            slot_to_par_job.assign(slots.size(), -1);
            const int n_vocab = llama_n_vocab(model);
            const llama_token nl_token = llama_token_nl(model);

            // Owner-thread pre-pass: prepare per-slot biases, speculative/MTP hooks, and fetch
            // disjoint logits pointers (synchronizing the backend once safely on the owner thread).
            for (size_t ji = 0; ji < par_jobs.size(); ++ji) {
                auto & job  = par_jobs[ji];
                auto & slot = slots[job.slot_idx];
                slot_to_par_job[job.slot_idx] = (int32_t) ji;

                if (slot.n_decoded == 0 && slot.can_speculate()) {
                    static const llama_tokens empty_prompt;
                    const llama_tokens & spec_prompt =
                        (slot.params.speculative.has_dflash_family_stage() || slot.uses_mtp()) &&
                        !slot.params.speculative.has_composite_stage_chain()
                            ? empty_prompt
                            : slot.cache_tokens.get_text_tokens();
                    common_speculative_begin(slot.spec, spec_prompt);
                }

                slot.ctx_sampling->params.logit_bias = slot.logit_bias;
                auto ban_it = slot.positional_bans.find(slot.n_past);
                if (ban_it != slot.positional_bans.end()) {
                    for (llama_token tok : ban_it->second) {
                        slot.ctx_sampling->params.logit_bias[tok] += slot.ban_phrases_bias;
                    }
                }

                if (slot.uses_mtp() && slot.n_decoded == 0) {
                    const int out_idx = (common_speculative_needs_all_target_hidden(slot.spec) && !slot.need_embd())
                        ? (slot.i_batch - (int) i)
                        : batch_out_index(slot.i_batch);
                    (void) common_speculative_capture_output_hidden(slot.spec, ctx, out_idx, slot.id, slot.n_past);
                }

                apply_server_biases(slot);

                if (slot.ctx_sampling->params.dry_multiplier > 0.0f) {
                    slot.ctx_sampling->generated_text = slot.generated_text;
                }
                slot.ctx_sampling->playing_text.clear();
                for (const auto & token : slot.token_buffer) {
                    slot.ctx_sampling->playing_text.append(token.text_to_send);
                }

                try {
                    job.logits = llama_get_logits_ith(ctx, job.tok_idx);
                } catch (const std::exception & e) {
                    job.failed = true;
                    job.error  = e.what();
                }
            }

            server_get_sampling_pool().parallel_for(par_jobs.size(), [&](size_t ji) {
                auto & job = par_jobs[ji];
                if (job.failed || job.logits == nullptr) {
                    return;
                }
                auto & slot = slots[job.slot_idx];
                try {
                    server_sample_slot_parallel(
                            slot.ctx_sampling,
                            job.logits,
                            n_vocab,
                            nl_token,
                            slot.sparams.n_probs,
                            job.do_pre_probs,
                            job.do_post_sort,
                            job.sampled_tok,
                            job.sampled_prob,
                            job.pre_probs);
                } catch (const std::exception & e) {
                    job.failed = true;
                    job.error  = e.what();
                } catch (...) {
                    job.failed = true;
                    job.error  = "unknown parallel sampling exception";
                }
            });
        } else {
            par_jobs.clear();
        }

        for (size_t slot_si = 0; slot_si < slots.size(); ++slot_si) {
            auto & slot = slots[slot_si];
            bool is_active_slot = (slot.state == SLOT_STATE_PROCESSING);

            if (!is_active_slot || slot.i_batch < (int)i || slot.i_batch >= (int)(i + n_tokens)) {
                // save checkpoint during prompt processing
                if (slot.command == SLOT_COMMAND_LOAD_PROMPT) {
                    if (slot.do_checkpoint) {
                        create_checkpoint(slot, true);
                        slot.do_checkpoint = false;
                    } else {
                        create_checkpoint_at_interval(slot);
                    }
                    if (slot.do_rewind_chekpoint) {
                        create_rewind_checkpoint(slot);
                        slot.do_rewind_chekpoint = false;
                    }
                }
                continue; // continue loop of slots
            }

            // prompt evaluated for embedding
            if (slot.embedding) {
                send_embedding(slot, batch_view);
                slot.release();
                slot.i_batch = -1;
                continue; // continue loop of slots
            }

            if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                send_decision(slot, slot.i_batch - i);
                slot.release();
                slot.i_batch = -1;
                continue; // continue loop of slots
            }

            const int32_t par_idx = (slot_si < slot_to_par_job.size()) ? slot_to_par_job[slot_si] : -1;

            if (par_idx < 0) {
                if (slot.n_decoded == 0 && slot.can_speculate()) {
                    static const llama_tokens empty_prompt;
                    // Standalone DFlash/DSpark or MTP drafts ignore the text stream, so skip it when mtmd is loaded.
                    // Composite two-stage chains (e.g. sam -> dflash / sam -> mtp) still need text history for Stage 1.
                    const llama_tokens & spec_prompt =
                        (slot.params.speculative.has_dflash_family_stage() || slot.uses_mtp()) &&
                        !slot.params.speculative.has_composite_stage_chain()
                            ? empty_prompt
                            : slot.cache_tokens.get_text_tokens();
                    common_speculative_begin(slot.spec, spec_prompt);
                }

                if (slot.i_batch_dft.size() > 0) {
                    continue; // sample using speculative decoding
                }

                // RESTORE AND APPLY POSITIONAL BANS
                slot.ctx_sampling->params.logit_bias = slot.logit_bias;
                auto ban_it = slot.positional_bans.find(slot.n_past);
                if (ban_it != slot.positional_bans.end()) {
                    for (llama_token tok : ban_it->second) {
                        slot.ctx_sampling->params.logit_bias[tok] += slot.ban_phrases_bias;
                    }
                }
            }

            completion_token_output result;
            // logits/sampling use a token index; hidden capture uses an output-row index
            const int tok_idx = slot.i_batch - i;

            if (par_idx < 0) {
                if (slot.uses_mtp() && slot.n_decoded == 0) {
                    const int out_idx = (common_speculative_needs_all_target_hidden(slot.spec) && !slot.need_embd())
                        ? (slot.i_batch - (int) i)
                        : batch_out_index(slot.i_batch);
                    (void) common_speculative_capture_output_hidden(slot.spec, ctx, out_idx, slot.id, slot.n_past);
                }

                apply_server_biases(slot);

                slot.ctx_sampling->generated_text = slot.generated_text;
                slot.ctx_sampling->playing_text.clear();
                for (const auto& token: slot.token_buffer) {
                    slot.ctx_sampling->playing_text.append(token.text_to_send);
                }
            }

            llama_token id;
            try {
                if (par_idx >= 0) {
                    const auto & job = par_jobs[(size_t) par_idx];
                    if (job.failed) {
                        throw std::runtime_error(job.error);
                    }
                    id = job.sampled_tok;
                    common_sampler_accept(slot.ctx_sampling, ctx, id, true);
                } else {
                    id = common_sampler_sample(slot.ctx_sampling, ctx, tok_idx);
                    common_sampler_accept(slot.ctx_sampling, ctx, id, true);
                }
            } catch (const std::exception & e) {
                LOG_ERROR("sampling failed, releasing slot", {
                    {"id_slot", slot.id},
                    {"id_task", slot.id_task},
                    {"error", e.what()},
                });
                send_error(slot, std::string("sampling error: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
                slot.i_batch = -1;
                continue;
            }

            slot.n_decoded += 1;
            const int64_t t_current = ggml_time_us();

            if (slot.n_decoded == 1) {
                slot.t_start_generation = ggml_time_us();
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                metrics.on_prompt_eval(slot);
                // create checkpoint after prompt processing ends
                if (params_base.ctx_checkpoints_tolerance<=0 && params_base.do_checkpoint) {
                    create_checkpoint(slot, true);
                }
                if (slot.n_buffer != 0 && params_base.can_ban_phrases) {
                    create_rewind_checkpoint(slot);
                }
            }

            // create checkpoint during generation
            if (slot.n_decoded > 1) {
                create_checkpoint_at_interval(slot);
                if (slot.n_buffer != 0 && params_base.can_ban_phrases) {
                    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                        int32_t n = slot.n_past - 1 * (int32_t)slot.n_buffer - 3;
                        llama_spec_ckpt_discard_seq(slot.ctx, slot.id);
                    }
                    create_rewind_checkpoint(slot);
                }
            }

            slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

            result.tok = id;
            result.prob = 1.0f; // TODO: set it here instead of doing inside populate_token_probs
            result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
            if (slot.sparams.n_probs > 0) {
                if (par_idx >= 0 && par_jobs[(size_t) par_idx].do_pre_probs) {
                    const auto & job = par_jobs[(size_t) par_idx];
                    result.prob = job.sampled_prob;
                    result.probs.reserve(job.pre_probs.size());
                    for (const auto & td : job.pre_probs) {
                        result.probs.push_back({
                            td.id,
                            common_token_to_piece(ctx, td.id, params_base.special),
                            td.p
                        });
                    }
                } else {
                    populate_token_probs(slot, result, slot.params.post_sampling_probs, params_base.special, tok_idx);
                }
            }

            slot.ctx_sampling->n_rewind = 0;
            slot.ctx_sampling->rewinded_text.clear();

            // no ban string for recurrent/hybrid model
            if (slot.n_buffer == 0 || !params_base.can_ban_phrases) {
                slot.token_buffer = { result };
                send_token_results(slot.token_buffer, slot);
            } else {
                // buffer the result and check string ban.
                // if ban, we need to go back, apply logit bias and regenerate
                if (!buffer_and_check_string_ban(slot, result)) {
                    continue;
                }
            }

            common_sampler_review(slot.ctx_sampling, slot.token_buffer.size(), slot.rewind_status);

            update_allowlist_state(slot);

            slot.i_batch = -1;
        }
        // speculative decoding - main model sample and accept
        speculative_decoding_accept();

        if (finish_prompt_warmup_batch) {
            llama_finish_dflash_capture_batch(ctx, true);
        }
    }

    // Persist newly prefilled full KV pages to FlashKV via non-blocking background ingest
    // + NVMe write-behind, skipping redundant syncs/scans when no new full page completed.
    if (llama_flash_kv_is_enabled(ctx)) {
        const uint32_t pt = llama_flash_kv_page_tokens(ctx);
        for (auto & slot : slots) {
            if (pt == 0 || slot.prompt_batch_i1 <= slot.prompt_batch_i0 || slot.embedding ||
                    slot.cache_tokens.has_mtmd || slot.n_discarded_prompt != 0 || slot.ga_n != 1) {
                continue;
            }
            const auto & cached_toks = slot.cache_tokens.get_text_tokens();
            const size_t total_len = system_tokens.size() + cached_toks.size();
            const size_t total_pages = total_len / pt;
            if (total_pages <= slot.flash_kv_saved_pages) {
                continue;
            }
            llama_tokens full_cached_toks;
            const llama_token * save_ptr = cached_toks.data();
            size_t save_len = cached_toks.size();
            if (!system_tokens.empty()) {
                full_cached_toks.reserve(total_len);
                full_cached_toks.insert(full_cached_toks.end(), system_tokens.begin(), system_tokens.end());
                full_cached_toks.insert(full_cached_toks.end(), cached_toks.begin(), cached_toks.end());
                save_ptr = full_cached_toks.data();
                save_len = full_cached_toks.size();
            }
            const size_t n_saved = llama_flash_kv_save_seq(ctx, slot.id, save_ptr, save_len);
            slot.flash_kv_saved_pages = total_pages;
            if (n_saved > 0) {
                LLAMA_LOG_DEBUG("FlashKV queued %zu newly prefilled pages for slot %d (%zu tokens, non-blocking)\n",
                        n_saved, slot.id, save_len);
            }
        }
    }
}

void server_context::update_slots() {
    if (system_need_update) {
        system_prompt_update();
        if (system_need_update) {
            release_slots();
            return;
        }
    }
    // release slots
    release_slots();

    // check if all slots are idle
    if (slots_idle()) {
        return;
    }

    {
        LOG_VERBOSE("posting NEXT_RESPONSE", {});
        server_task task;
        task.type = SERVER_TASK_TYPE_NEXT_RESPONSE;
        task.id_target = -1;

        if (!queue_tasks.try_post(std::move(task))) {
            // SIGINT/SIGTERM closes admission before the owner loop returns.
            // Do not schedule another decode iteration; shutdown cleanup will
            // release the active slot and every queued/deferred exact owner.
            return;
        }
    }

    // apply context-shift if needed
    // TODO: simplify and improve
    context_shift();

    // start populating the batch for this iteration
    common_batch_clear(batch);

    for (auto & slot : slots) {
        slot.prompt_batch_i0 = -1;
        slot.prompt_batch_i1 = -1;
    }

    // process in chunks of params.n_batch
    int32_t n_batch = llama_n_batch(ctx);
    int32_t n_ubatch = llama_n_ubatch(ctx);

    // ESE v2.0.0 Pillar 2B: Interleaved Chunked Prefill + Decode.
    // When at least one slot is actively decoding AND another slot has a pending prompt,
    // strictly interleave pure CUDA-Graph decode ticks with bounded `chunk_limit` prefill
    // chunks so concurrent p99 ITL stays low without breaking CUDA Graphs or speculative decode!
    const int32_t chunk_limit = params_base.chunked_prefill_tokens < 0
        ? 0
        : (params_base.chunked_prefill_tokens > 0
            ? params_base.chunked_prefill_tokens
            : (slots.size() > 1 ? std::min<int32_t>(n_ubatch, 256) : 0));
    bool has_decoding_slot = false;
    bool has_pending_prompt = false;
    for (const auto & s : slots) {
        if (s.state == SLOT_STATE_PROCESSING) {
            has_decoding_slot = true;
        } else if (s.state == SLOT_STATE_IDLE && s.command == SLOT_COMMAND_LOAD_PROMPT) {
            has_pending_prompt = true;
        }
    }

    static const bool ragged_prefill_decode = []() {
        const char * ev = std::getenv("ESE_RAGGED_PREFILL_DECODE");
        return ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0;
    }();
    const bool is_hybrid = llama_model_is_hybrid(model);
    int32_t batch_type = -1;
    if ((chunk_limit > 0 || is_hybrid) && has_decoding_slot && has_pending_prompt) {
        const int32_t prefill_cap = chunk_limit > 0 ? std::min<int32_t>(n_batch, chunk_limit) : n_batch;
        if (ragged_prefill_decode && !is_hybrid) {
            // Unified Ragged Prefill+Decode Batching (Sarathi-Serve / POD-Attention):
            // pack active decode tokens + bounded prefill chunk into one llama_batch!
            add_sampled_tokens();
            batch_type = batch.n_tokens > 0 ? 0 : -1;
            const int32_t ragged_cap = std::min<int32_t>(n_batch, batch.n_tokens + prefill_cap);
            batch_pending_prompt(n_ubatch, ragged_cap, batch_type);
            interleave_decode_streak = 0;
            metrics.chunked_prefill_interleaves++;
        } else if (interleave_decode_streak < 2) {
            add_sampled_tokens();
            batch_type = batch.n_tokens > 0 ? 0 : -1;
            interleave_decode_streak++;
            metrics.chunked_prefill_interleaves++;
        } else {
            for (auto & s : slots) {
                s.released = false;
                s.i_batch  = -1;
            }
            batch_pending_prompt(n_ubatch, prefill_cap, batch_type);
            interleave_decode_streak = 0;
            metrics.chunked_prefill_interleaves++;
            if (batch.n_tokens == 0) {
                add_sampled_tokens();
                batch_type = batch.n_tokens > 0 ? 0 : -1;
            }
        }
    } else {
        interleave_decode_streak = 0;
        // first, add sampled tokens from any ongoing sequences
        add_sampled_tokens(); // Prepare batch for inference

        // track if this is an embedding or non-embedding batch
        // if we've added sampled tokens above, we are in non-embedding mode
        // -1: none, 0: non-embedding, 1: embedding
        batch_type = batch.n_tokens > 0 ? 0 : -1;

        // next, batch any pending prompts without exceeding n_batch
        // (on hybrid recurrent/KDA models, never append multi-token prompts into a decode batch)
        if (!is_hybrid || batch.n_tokens == 0) {
            batch_pending_prompt(n_ubatch, n_batch, batch_type); // Prepare batch for prompt process
        }
    }

    if (batch.n_tokens == 0) {
        LOG_VERBOSE("no tokens to decode", {});
        return;
    }

    LOG_VERBOSE("decoding batch", {
        {"n_tokens", batch.n_tokens},
        });

    // make sure we're in the right embedding mode
    llama_set_embeddings(ctx, batch_type == 1);

    if (common_speculative_needs_checkpoint(model)) {
        const int ckpt_mode = params_base.speculative.spec_ckpt_mode;

        // Remove draft rows if checkpoint setup fails, otherwise rejection is unsafe.
        auto make_root_only = [&](server_slot & slot) {
            if (slot.i_batch_dft.empty()) {
                return;
            }

            const int32_t root_index = slot.i_batch_dft.front();
            const int32_t old_n_tokens = batch.n_tokens;
            std::vector<uint8_t> remove(old_n_tokens, 0);
            for (size_t i = 1; i < slot.i_batch_dft.size(); ++i) {
                const int32_t index = slot.i_batch_dft[i];
                if (index >= 0 && index < old_n_tokens) {
                    remove[index] = 1;
                }
            }

            std::vector<int32_t> remap(old_n_tokens, -1);
            int32_t write = 0;
            for (int32_t read = 0; read < old_n_tokens; ++read) {
                if (remove[read]) {
                    continue;
                }
                if (write != read) {
                    batch.token[write] = batch.token[read];
                    batch.pos[write] = batch.pos[read];
                    batch.n_seq_id[write] = batch.n_seq_id[read];
                    for (size_t seq = 0; seq < batch.n_seq_id[read]; ++seq) {
                        batch.seq_id[write][seq] = batch.seq_id[read][seq];
                    }
                    batch.logits[write] = batch.logits[read];
                }
                remap[read] = write++;
            }
            batch.n_tokens = write;

            if (root_index >= 0 && root_index < old_n_tokens) {
                slot.i_batch = remap[root_index];
            }
            for (auto & other : slots) {
                if (&other == &slot) {
                    continue;
                }
                if (other.i_batch >= 0 && other.i_batch < old_n_tokens) {
                    other.i_batch = remap[other.i_batch];
                }
                for (auto & idx : other.i_batch_dft) {
                    if (idx >= 0 && idx < old_n_tokens) {
                        idx = remap[idx];
                    }
                }
                if (other.prompt_batch_i0 >= 0 && other.prompt_batch_i0 < old_n_tokens) {
                    other.prompt_batch_i0 = remap[other.prompt_batch_i0];
                }
                if (other.prompt_batch_i1 > 0 && other.prompt_batch_i1 <= old_n_tokens) {
                    other.prompt_batch_i1 = remap[other.prompt_batch_i1 - 1] + 1;
                }
            }
            slot.cache_tokens.keep_first(slot.cache_tokens.n_tokens() - (int32_t) slot.drafted.size());
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            slot.i_batch_dft.clear();
            slot.n_past = slot.cache_tokens.n_tokens();
            slot.spec_target_only = false;
            SLT_WRN(slot, "%s", "spec checkpoint unavailable; removed draft rows and continuing root-only\n");
        };

        std::vector<server_slot *> draft_slots;
        std::vector<common_speculative_batch_draft_item> draft_items;
        draft_slots.reserve(slots.size());
        draft_items.reserve(slots.size());
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_PROCESSING || slot.i_batch_dft.empty()) {
                continue;
            }
            const int32_t n_pre_spec_tokens = slot.cache_tokens.n_tokens() - (int32_t) (slot.drafted.size() + 1);
            const llama_pos n_past_pre_spec = slot.cache_tokens.pos_next(n_pre_spec_tokens);
            const int max_tokens = (int) slot.drafted.size() + 1;
            if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                int32_t n = n_past_pre_spec - 1 * (int32_t)slot.n_buffer - 3;
                llama_spec_ckpt_discard_seq(slot.ctx, slot.id);
                create_rewind_checkpoint(slot); // snapshot before speculative decoding
            }
            common_speculative_batch_draft_item di;
            di.spec = slot.spec;
            di.model = model;
            di.sampler_src = slot.ctx_sampling;
            di.sparams = &slot.sparams;
            di.seq_id = slot.id;
            di.n_past = n_past_pre_spec;
            di.sampled = slot.sampled;
            di.max_tokens = max_tokens;
            draft_slots.push_back(&slot);
            draft_items.push_back(di);
        }
        common_speculative_before_draft_batch(ctx, ckpt_mode, draft_items);
        for (size_t di = 0; di < draft_slots.size(); ++di) {
            server_slot & slot = *draft_slots[di];
            if (draft_items[di].ok) {
                const common_speculative_checkpoint * ckpt = common_speculative_get_checkpoint(slot.spec);
                GGML_ASSERT(ckpt != nullptr);
                const char * mode_name = ckpt->mode == LLAMA_SPEC_CKPT_PER_STEP ? "per-step" :
                    ckpt->mode == LLAMA_SPEC_CKPT_GPU_FALLBACK ? "gpu-fallback" : "cpu";
                SLT_DBG(slot, "spec checkpoint saved (mode=%s), n_past_pre_spec=%d\n",
                    mode_name, ckpt->n_past);
            } else {
                SLT_WRN(slot, "%s", "failed to save spec checkpoint\n");
                make_root_only(slot);
            }
        }
    }

    // process the created batch of tokens
    process_batch_tokens(n_batch); // Decode with batch

    LOG_VERBOSE("run slots completed", {});
}

json server_context::model_meta() const {
    return json{
        {"vocab_type",  llama_vocab_type(llama_model_get_vocab(model))},
        {"n_vocab",     llama_n_vocab(model)},
        {"n_ctx_train", llama_n_ctx_train(model)},
        {"n_embd",      llama_model_n_embd(model)},
        {"n_params",    llama_model_n_params(model)},
        {"size",        llama_model_size(model)},
    };
}
