#include "llama-qwen4exp-ple-cartridge.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace {

static uint64_t next_pow2_u64(uint64_t v) {
    if (v <= 1) return 1;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

static uint64_t splitmix64_hash(uint64_t h) noexcept {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static std::string get_kv_str(const gguf_context * gctx, const char * key, const std::string & def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0 || gguf_get_kv_type(gctx, kid) != GGUF_TYPE_STRING) {
        return def;
    }
    const char * s = gguf_get_val_str(gctx, kid);
    return s ? std::string(s) : def;
}

static float get_kv_f32(const gguf_context * gctx, const char * key, float def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(gctx, kid);
    if (t == GGUF_TYPE_FLOAT64) return float(gguf_get_val_f64(gctx, kid));
    return def;
}

static uint32_t get_kv_u32(const gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, kid);
    if (t == GGUF_TYPE_INT32)  return uint32_t(gguf_get_val_i32(gctx, kid));
    return def;
}

} // namespace

qwen4exp_ple_cartridge qwen4exp_ple_cartridge::load_from_gguf(const std::string & path, float scale_override) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &meta_ctx,
    };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (meta_ctx) ggml_free(meta_ctx);
        if (gctx) gguf_free(gctx);
        throw std::runtime_error("failed to load PLE cartridge GGUF: " + path);
    }

    struct gguf_guard {
        gguf_context * g;
        ggml_context * m;
        ~gguf_guard() {
            if (m) ggml_free(m);
            if (g) gguf_free(g);
        }
    } guard{gctx, meta_ctx};

    const std::string gtype = get_kv_str(gctx, "general.type", "");
    if (!gtype.empty() && gtype != "ple_cartridge") {
        throw std::runtime_error("GGUF file is not a ple_cartridge (general.type=" + gtype + "): " + path);
    }

    qwen4exp_ple_cartridge cart;
    cart.path             = path;
    cart.name             = get_kv_str(gctx, "ple_cartridge.name", path);
    cart.domain           = get_kv_str(gctx, "ple_cartridge.domain", "unknown");
    cart.version          = get_kv_u32(gctx, "ple_cartridge.version", 1);
    cart.head_dim         = get_kv_u32(gctx, "ple_cartridge.head_dim", 128);
    cart.num_heads        = get_kv_u32(gctx, "ple_cartridge.num_heads", 16);
    cart.scale            = scale_override > 0.0f ? scale_override : get_kv_f32(gctx, "ple_cartridge.scale", 1.0f);
    cart.router_tau_lo    = get_kv_f32(gctx, "ple_cartridge.router_tau_lo", 0.05f);
    cart.router_tau_hi    = get_kv_f32(gctx, "ple_cartridge.router_tau_hi", 0.25f);
    cart.router_ema_decay = std::clamp(get_kv_f32(gctx, "ple_cartridge.router_ema_decay", 0.97f), 0.0f, 0.9999f);

    ggml_tensor * t_idx = ggml_get_tensor(meta_ctx, "ple_cartridge.row_indices");
    ggml_tensor * t_w   = ggml_get_tensor(meta_ctx, "ple_cartridge.row_weights");
    ggml_tensor * t_idf = ggml_get_tensor(meta_ctx, "ple_cartridge.row_idf");
    if (!t_idx || !t_w) {
        throw std::runtime_error("PLE cartridge missing required tensors (row_indices / row_weights): " + path);
    }
    if (t_idx->type != GGML_TYPE_I64) {
        throw std::runtime_error("ple_cartridge.row_indices must be I64");
    }

    const uint64_t n_rows = uint64_t(ggml_nelements(t_idx));
    if (n_rows == 0 || n_rows > uint64_t(UINT32_MAX - 1)) {
        throw std::runtime_error("PLE cartridge has invalid row count");
    }
    if (uint64_t(t_w->ne[0]) != cart.head_dim || uint64_t(t_w->ne[1]) != n_rows) {
        throw std::runtime_error("ple_cartridge.row_weights shape mismatch");
    }

    cart.num_rows = n_rows;
    const size_t total_elems = size_t(n_rows) * size_t(cart.head_dim);

    if (t_w->type == GGML_TYPE_F16) {
        cart.weights_is_f16 = true;
        cart.weights_f16.resize(total_elems);
        std::memcpy(cart.weights_f16.data(), t_w->data, total_elems * sizeof(uint16_t));
    } else if (t_w->type == GGML_TYPE_F32) {
        cart.weights_is_f16 = false;
        cart.weights_f32.resize(total_elems);
        std::memcpy(cart.weights_f32.data(), t_w->data, total_elems * sizeof(float));
    } else {
        throw std::runtime_error("ple_cartridge.row_weights must be F16 or F32");
    }

    cart.row_idf.assign(size_t(n_rows), 1.0f);
    if (t_idf && t_idf->type == GGML_TYPE_F32 && uint64_t(ggml_nelements(t_idf)) == n_rows) {
        std::memcpy(cart.row_idf.data(), t_idf->data, size_t(n_rows) * sizeof(float));
    }

    // Build power-of-2 open-addressing hash map (load factor <= 0.5)
    const uint64_t cap = std::max<uint64_t>(16, next_pow2_u64(n_rows * 2));
    cart.hash_mask = cap - 1;
    cart.hash_keys.assign(size_t(cap), EMPTY_KEY);
    cart.hash_slots.assign(size_t(cap), UINT32_MAX);

    const auto * raw_idx = static_cast<const int64_t *>(t_idx->data);
    for (uint64_t i = 0; i < n_rows; ++i) {
        if (raw_idx[i] < 0) continue;
        const uint64_t key = uint64_t(raw_idx[i]);
        if (key == EMPTY_KEY) continue;
        uint64_t pos = splitmix64_hash(key) & cart.hash_mask;
        while (cart.hash_keys[pos] != EMPTY_KEY && cart.hash_keys[pos] != key) {
            pos = (pos + 1) & cart.hash_mask;
        }
        cart.hash_keys[pos]  = key;
        cart.hash_slots[pos] = uint32_t(i);
    }

    return cart;
}

void qwen4exp_ple_cartridge::add_row_scaled(uint32_t slot, float gate, float * dst, size_t count) const noexcept {
    if (slot >= num_rows || count == 0 || gate == 0.0f) return;
    const size_t n = std::min<size_t>(count, head_dim);
    const size_t off = size_t(slot) * size_t(head_dim);
    if (weights_is_f16) {
        const uint16_t * src = weights_f16.data() + off;
        for (size_t d = 0; d < n; ++d) {
            dst[d] += gate * ggml_fp16_to_fp32(ggml_fp16_t(src[d]));
        }
    } else {
        const float * src = weights_f32.data() + off;
        for (size_t d = 0; d < n; ++d) {
            dst[d] += gate * src[d];
        }
    }
}

size_t qwen4exp_ple_cartridge::memory_bytes() const noexcept {
    return weights_f16.size() * sizeof(uint16_t)
         + weights_f32.size() * sizeof(float)
         + row_idf.size() * sizeof(float)
         + hash_keys.size() * sizeof(uint64_t)
         + hash_slots.size() * sizeof(uint32_t);
}

int32_t qwen4exp_ple_cartridge_bank::add_from_gguf(const std::string & path, float scale_override) {
    auto cart = qwen4exp_ple_cartridge::load_from_gguf(path, scale_override);
    return add_cartridge(std::move(cart));
}

int32_t qwen4exp_ple_cartridge_bank::add_cartridge(qwen4exp_ple_cartridge cart) {
    const int32_t idx = int32_t(cartridges_.size());
    cartridges_.push_back(std::move(cart));
    // Resize existing sequence EMA vectors to include the new cartridge
    for (auto & kv : seqs_) {
        kv.second.ema.resize(cartridges_.size(), 0.0f);
    }
    for (auto & kv : staged_seqs_) {
        kv.second.ema.resize(cartridges_.size(), 0.0f);
    }
    return idx;
}

void qwen4exp_ple_cartridge_bank::clear_cartridges() {
    cartridges_.clear();
    seqs_.clear();
    staged_seqs_.clear();
    staging_ = false;
}

void qwen4exp_ple_cartridge_bank::set_router(qwen4exp_ple_router_mode mode, int32_t top_k, float temperature) {
    mode_        = mode;
    top_k_       = std::max<int32_t>(1, top_k);
    temperature_ = std::max<float>(1e-4f, temperature);
}

void qwen4exp_ple_cartridge_bank::stage_begin() {
    staged_seqs_ = seqs_;
    staging_ = true;
}

void qwen4exp_ple_cartridge_bank::stage_commit() {
    if (staging_) {
        seqs_ = std::move(staged_seqs_);
        staging_ = false;
    }
}

void qwen4exp_ple_cartridge_bank::stage_abort() {
    staged_seqs_.clear();
    staging_ = false;
}

void qwen4exp_ple_cartridge_bank::seq_clear() {
    seqs_.clear();
    staged_seqs_.clear();
    staging_ = false;
}

void qwen4exp_ple_cartridge_bank::seq_remove(int32_t seq_id, int32_t p0, int32_t p1) {
    // Full sequence wipe resets routing EMA; partial suffix trims (e.g. speculative rollback) keep domain lock.
    if (p0 <= 0 && p1 < 0) {
        if (seq_id < 0) {
            seqs_.clear();
            staged_seqs_.clear();
        } else {
            seqs_.erase(seq_id);
            staged_seqs_.erase(seq_id);
        }
    }
}

void qwen4exp_ple_cartridge_bank::seq_copy(int32_t seq_src, int32_t seq_dst) {
    auto it = seqs_.find(seq_src);
    if (it != seqs_.end()) {
        seqs_[seq_dst] = it->second;
    } else {
        seqs_.erase(seq_dst);
    }
}

void qwen4exp_ple_cartridge_bank::seq_keep(int32_t seq_id) {
    for (auto it = seqs_.begin(); it != seqs_.end(); ) {
        if (it->first != seq_id) {
            it = seqs_.erase(it);
        } else {
            ++it;
        }
    }
}

void qwen4exp_ple_cartridge_bank::apply_token(
        int32_t seq_id,
        const uint64_t * token_rows,
        size_t n_heads,
        float * ple_token_dst,
        size_t head_dim,
        std::vector<float> * out_gates) {
    const size_t n_c = cartridges_.size();
    if (out_gates) {
        out_gates->assign(n_c, 0.0f);
    }
    if (n_c == 0 || mode_ == qwen4exp_ple_router_mode::OFF || n_heads == 0) {
        return;
    }

    auto & state_map = active_map();
    auto & st = state_map[seq_id];
    if (st.ema.size() != n_c) {
        st.ema.assign(n_c, 0.0f);
    }

    // Small stack-friendly hit buffer: up to 32 heads per cartridge
    struct hit_pair { uint16_t head; uint32_t slot; };
    std::vector<std::vector<hit_pair>> hits_per_c(n_c);
    std::vector<float> affinities(n_c, 0.0f);

    const float inv_heads = 1.0f / float(n_heads);
    const uint64_t n_tok = st.n_tokens;

    for (size_t c = 0; c < n_c; ++c) {
        auto & cart = cartridges_[c];
        auto & hits = hits_per_c[c];
        float idf_sum = 0.0f;
        for (size_t h = 0; h < n_heads; ++h) {
            const uint32_t slot = cart.find_slot(token_rows[h]);
            if (slot != UINT32_MAX) {
                hits.push_back({uint16_t(h), slot});
                idf_sum += cart.row_idf[slot];
            }
        }
        cart.total_hits += hits.size();

        const float inst_score = idf_sum * inv_heads;
        if (n_tok < 16) {
            st.ema[c] = (st.ema[c] * float(n_tok) + inst_score) / float(n_tok + 1);
        } else {
            const float lam = cart.router_ema_decay;
            st.ema[c] = lam * st.ema[c] + (1.0f - lam) * inst_score;
        }
        const float denom = std::max<float>(cart.router_tau_hi - cart.router_tau_lo, 1e-4f);
        affinities[c] = (st.ema[c] - cart.router_tau_lo) / denom;
    }
    st.n_tokens = n_tok + 1;
    ++total_tokens_;

    std::vector<float> gates(n_c, 0.0f);
    int32_t primary_c = -1;

    if (mode_ == qwen4exp_ple_router_mode::ALWAYS) {
        for (size_t c = 0; c < n_c; ++c) {
            gates[c] = cartridges_[c].scale;
        }
        primary_c = 0;
    } else {
        std::vector<std::pair<float, size_t>> active;
        active.reserve(n_c);
        for (size_t c = 0; c < n_c; ++c) {
            if (affinities[c] > 0.0f) {
                active.emplace_back(affinities[c], c);
            }
        }
        if (!active.empty()) {
            std::sort(active.begin(), active.end(), [](const auto & a, const auto & b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const size_t k = std::min<size_t>(active.size(), size_t(top_k_));
            primary_c = int32_t(active[0].second);
            if (k == 1) {
                const float a_val = active[0].first;
                const size_t c = active[0].second;
                gates[c] = std::min<float>(1.0f, a_val) * cartridges_[c].scale;
            } else {
                const float max_a = active[0].first;
                const float strength = std::min<float>(1.0f, max_a);
                std::vector<float> exps(k, 0.0f);
                float z = 0.0f;
                for (size_t i = 0; i < k; ++i) {
                    exps[i] = std::exp((active[i].first - max_a) / temperature_);
                    z += exps[i];
                }
                const float inv_z = z > 0.0f ? (1.0f / z) : (1.0f / float(k));
                for (size_t i = 0; i < k; ++i) {
                    const size_t c = active[i].second;
                    gates[c] = strength * (exps[i] * inv_z) * cartridges_[c].scale;
                }
            }
        }
    }

    if (primary_c != st.last_primary) {
        st.last_primary = primary_c;
        ++route_switches_;
    }
    last_primary_ = primary_c;

    for (size_t c = 0; c < n_c; ++c) {
        const float g = gates[c];
        auto & cart = cartridges_[c];
        cart.last_gate = g;
        cart.last_ema  = c < st.ema.size() ? st.ema[c] : 0.0f;
        if (g == 0.0f) continue;
        ++cart.active_tokens;
        for (const auto & hp : hits_per_c[c]) {
            cart.add_row_scaled(hp.slot, g, ple_token_dst + size_t(hp.head) * head_dim, head_dim);
        }
    }

    if (out_gates) {
        *out_gates = std::move(gates);
    }
}

void qwen4exp_ple_cartridge_bank::apply_batch(
        const uint64_t * rows,
        int32_t n_tokens,
        const int32_t * const * seq_ids,
        float * ple_dst,
        size_t ple_heads,
        size_t head_dim) {
    if (cartridges_.empty() || mode_ == qwen4exp_ple_router_mode::OFF || n_tokens <= 0) {
        return;
    }
    const size_t token_stride = ple_heads * head_dim;
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t sid = (seq_ids && seq_ids[t]) ? seq_ids[t][0] : 0;
        apply_token(
            sid,
            rows + size_t(t) * ple_heads,
            ple_heads,
            ple_dst + size_t(t) * token_stride,
            head_dim,
            nullptr);
    }
}

qwen4exp_ple_cartridge_stats qwen4exp_ple_cartridge_bank::stats() const noexcept {
    qwen4exp_ple_cartridge_stats s;
    s.num_cartridges = cartridges_.size();
    s.total_tokens   = total_tokens_;
    s.route_switches = route_switches_;
    for (const auto & c : cartridges_) {
        s.total_hits   += c.total_hits;
        s.memory_bytes += c.memory_bytes();
    }
    return s;
}
