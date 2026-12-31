#include "llama-mhc-loop.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

static std::string get_kv_str(const gguf_context * gctx, const char * key, const std::string & def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0 || gguf_get_kv_type(gctx, kid) != GGUF_TYPE_STRING) {
        return def;
    }
    const char * s = gguf_get_val_str(gctx, kid);
    return s ? std::string(s) : def;
}

static int32_t get_kv_i32(const gguf_context * gctx, const char * key, int32_t def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gctx, kid);
    if (t == GGUF_TYPE_UINT32) return int32_t(gguf_get_val_u32(gctx, kid));
    if (t == GGUF_TYPE_INT64)  return int32_t(gguf_get_val_i64(gctx, kid));
    return def;
}

static uint32_t get_kv_u32(const gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, kid);
    if (t == GGUF_TYPE_INT32)  return uint32_t(std::max<int32_t>(0, gguf_get_val_i32(gctx, kid)));
    return def;
}

static float get_kv_f32(const gguf_context * gctx, const char * key, float def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(gctx, kid);
    if (t == GGUF_TYPE_FLOAT64) return float(gguf_get_val_f64(gctx, kid));
    return def;
}

static bool get_kv_bool(const gguf_context * gctx, const char * key, bool def) {
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return def;
    const auto t = gguf_get_kv_type(gctx, kid);
    if (t == GGUF_TYPE_BOOL)   return gguf_get_val_bool(gctx, kid);
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gctx, kid) != 0;
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, kid) != 0;
    if (t == GGUF_TYPE_INT8)   return gguf_get_val_i8(gctx, kid) != 0;
    if (t == GGUF_TYPE_UINT8)  return gguf_get_val_u8(gctx, kid) != 0;
    return def;
}

static ggml_tensor * find_tensor(ggml_context * ctx, const std::string & name) {
    return ctx ? ggml_get_tensor(ctx, name.c_str()) : nullptr;
}

// Compute per-row RMS(x) + rms_eps = sqrt(mean(x^2) + 1e-12) + rms_eps -> [1, n_tokens].
// Matches `StateAwareDeltaRouter.compute_dx_rel` and `AdaptiveHaltHead.forward_logits` bit-for-bit.
static ggml_tensor * build_row_rms_plus_eps(
        ggml_context * ctx,
        ggml_tensor  * x,
        float          rms_eps) {
    ggml_tensor * sq      = ggml_sqr(ctx, x);                         // [D, T]
    ggml_tensor * mean_sq = ggml_mean(ctx, sq);                       // [1, T]
    ggml_tensor * safe_sq = ggml_scale_bias(ctx, mean_sq, 1.0f, 1.0e-12f);
    ggml_tensor * rms     = ggml_sqrt(ctx, safe_sq);                  // [1, T]
    return ggml_scale_bias(ctx, rms, 1.0f, rms_eps);                  // [1, T]
}

} // namespace

void llama_mhc_loop_split_scratch::release() noexcept {
    for (ggml_backend_buffer_t b : mask_bufs) {
        if (b != nullptr) ggml_backend_buffer_free(b);
    }
    mask_bufs.clear();
    for (ggml_context * c : mask_ctxs) {
        if (c != nullptr) ggml_free(c);
    }
    mask_ctxs.clear();

    for (ggml_backend_buffer_t b : bufs) {
        if (b != nullptr) ggml_backend_buffer_free(b);
    }
    bufs.clear();
    for (ggml_context * c : ctxs) {
        if (c != nullptr) ggml_free(c);
    }
    ctxs.clear();

    start_layer  = -1;
    end_layer    = -1;
    hidden_size  = 0;
    stream_count = 0;
    h_in_0       = nullptr;
    h_cur        = nullptr;
    h_prev       = nullptr;
    x_prev.clear();
    conv_pre.clear();
    qsa_kv_idx.clear();
    qsa_kv_idx_cols.clear();
    qsa_mask.clear();
    qsa_mask_active.clear();
}

ggml_tensor * llama_mhc_loop_split_scratch::alloc_tensor(
        ggml_backend_buffer_type_t buft,
        ggml_type type,
        int64_t ne0,
        int64_t ne1) {
    ggml_backend_buffer_type_t target = buft ? buft : ggml_backend_cpu_buffer_type();
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 4,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * c = ggml_init(params);
    if (!c) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_2d(c, type, ne0, ne1);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, target);
    if (!b) {
        ggml_free(c);
        return nullptr;
    }
    ggml_backend_buffer_clear(b, 0);
    ctxs.push_back(c);
    bufs.push_back(b);
    return t;
}

ggml_tensor * llama_mhc_loop_split_scratch::ensure_qsa_mask(
        int32_t core_idx,
        ggml_backend_buffer_type_t buft,
        ggml_type type,
        int64_t ne0,
        int64_t ne1) {
    if (core_idx < 0 || (size_t) core_idx >= qsa_mask.size()) {
        return nullptr;
    }
    ggml_backend_buffer_type_t target = buft ? buft : ggml_backend_cpu_buffer_type();
    ggml_tensor * cur = qsa_mask[(size_t) core_idx];
    if (cur != nullptr && cur->type == type && cur->ne[0] == ne0 && cur->ne[1] == ne1 &&
        cur->buffer != nullptr && ggml_backend_buffer_get_type(cur->buffer) == target) {
        return cur;
    }
    if (mask_bufs.size() < qsa_mask.size()) mask_bufs.resize(qsa_mask.size(), nullptr);
    if (mask_ctxs.size() < qsa_mask.size()) mask_ctxs.resize(qsa_mask.size(), nullptr);
    if (mask_bufs[(size_t) core_idx] != nullptr) {
        ggml_backend_buffer_free(mask_bufs[(size_t) core_idx]);
        mask_bufs[(size_t) core_idx] = nullptr;
    }
    if (mask_ctxs[(size_t) core_idx] != nullptr) {
        ggml_free(mask_ctxs[(size_t) core_idx]);
        mask_ctxs[(size_t) core_idx] = nullptr;
    }
    qsa_mask[(size_t) core_idx] = nullptr;

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 4,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * c = ggml_init(params);
    if (!c) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_2d(c, type, ne0, ne1);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, target);
    if (!b) {
        ggml_free(c);
        return nullptr;
    }
    ggml_backend_buffer_clear(b, 0);
    mask_ctxs[(size_t) core_idx] = c;
    mask_bufs[(size_t) core_idx] = b;
    qsa_mask[(size_t) core_idx]  = t;
    return t;
}

llama_mhc_loop_adapter::~llama_mhc_loop_adapter() {
    if (buffer != nullptr) {
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    if (ggml_ctx != nullptr) {
        ggml_free(ggml_ctx);
        ggml_ctx = nullptr;
    }
}

std::unique_ptr<llama_mhc_loop_adapter> llama_mhc_loop_adapter::load_from_gguf(
        const std::string & path,
        ggml_backend_buffer_type_t buft) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (meta_ctx) ggml_free(meta_ctx);
        if (gctx) gguf_free(gctx);
        throw std::runtime_error("failed to load mHC-LoopMoE adapter GGUF: " + path);
    }

    struct gguf_only_guard {
        gguf_context * g;
        ~gguf_only_guard() {
            if (g) gguf_free(g);
        }
    } gguard{gctx};

    const std::string gtype = get_kv_str(gctx, "general.type", "");
    const bool has_loop_kv = gguf_find_key(gctx, "mhc_loop.version") >= 0;
    if (!gtype.empty() && gtype != "mhc_loop" && !(gtype == "model" && has_loop_kv)) {
        ggml_free(meta_ctx);
        throw std::runtime_error("GGUF file is not an mhc_loop adapter (general.type=" + gtype + "): " + path);
    }

    // Extract ONLY `mhc_loop.*` tensors into a clean dedicated ggml_context so loading an
    // embedded native loop directly from a multi-GB model GGUF allocates only ~1-4 MiB!
    const int64_t n_all_tensors = gguf_get_n_tensors(gctx);
    std::vector<int64_t> loop_tensor_indices;
    loop_tensor_indices.reserve(64);
    for (int64_t i = 0; i < n_all_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(gctx, i);
        if (tname != nullptr && std::strncmp(tname, "mhc_loop.", 9) == 0) {
            loop_tensor_indices.push_back(i);
        }
    }
    ggml_init_params lparams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (loop_tensor_indices.size() + 16),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * loop_ctx = ggml_init(lparams);
    if (!loop_ctx) {
        ggml_free(meta_ctx);
        throw std::runtime_error("failed to allocate ggml_context for mHC-LoopMoE adapter: " + path);
    }
    for (int64_t idx : loop_tensor_indices) {
        const char * tname = gguf_get_tensor_name(gctx, idx);
        ggml_tensor * src_t = ggml_get_tensor(meta_ctx, tname);
        if (!src_t) continue;
        ggml_tensor * dst_t = ggml_dup_tensor(loop_ctx, src_t);
        ggml_set_name(dst_t, tname);
    }
    ggml_free(meta_ctx);
    meta_ctx = loop_ctx;

    auto adapter = std::make_unique<llama_mhc_loop_adapter>();
    adapter->ggml_ctx       = meta_ctx;
    adapter->path           = path;
    adapter->name           = get_kv_str(gctx, "mhc_loop.name", path);
    adapter->version        = get_kv_u32(gctx, "mhc_loop.version", 1);
    adapter->start_layer    = get_kv_i32(gctx, "mhc_loop.start_layer", -1);
    adapter->end_layer      = get_kv_i32(gctx, "mhc_loop.end_layer", -1);
    adapter->max_loops      = std::max<int32_t>(1, get_kv_i32(gctx, "mhc_loop.max_loops", 1));
    adapter->hidden_size    = get_kv_i32(gctx, "mhc_loop.hidden_size", 0);
    adapter->stream_count   = std::max<int32_t>(1, get_kv_i32(gctx, "mhc_loop.stream_count", 4));
    adapter->num_experts    = std::max<int32_t>(0, get_kv_i32(gctx, "mhc_loop.num_experts", 0));
    adapter->bridge_rank    = std::max<int32_t>(0, get_kv_i32(gctx, "mhc_loop.bridge_rank", 0));
    adapter->halt_rank      = std::max<int32_t>(0, get_kv_i32(gctx, "mhc_loop.halt_rank", 0));
    adapter->router_delta   = get_kv_bool(gctx, "mhc_loop.router_delta", false);
    adapter->gate_threshold = std::clamp(get_kv_f32(gctx, "mhc_loop.gate_threshold", 0.50f), 0.0f, 1.0f);
    adapter->halt_threshold = std::clamp(get_kv_f32(gctx, "mhc_loop.halt_threshold", adapter->gate_threshold), 0.0f, 1.0f);
    adapter->rms_eps        = std::max<float>(1.0e-12f, get_kv_f32(gctx, "mhc_loop.rms_eps", 1.0e-6f));
    adapter->lora_scale     = get_kv_f32(gctx, "mhc_loop.lora_scale", 1.0f);

    if (adapter->version != 1u && adapter->version != 2u) {
        throw std::runtime_error("unsupported mHC-LoopMoE adapter version: " + std::to_string(adapter->version));
    }
    if (adapter->start_layer < 0 || adapter->end_layer <= adapter->start_layer) {
        throw std::runtime_error("mHC-LoopMoE adapter has invalid layer range [" +
                std::to_string(adapter->start_layer) + ", " + std::to_string(adapter->end_layer) + ")");
    }
    if (adapter->hidden_size <= 0) {
        throw std::runtime_error("mHC-LoopMoE adapter missing valid mhc_loop.hidden_size");
    }

    ggml_backend_buffer_type_t target_buft = buft ? buft : ggml_backend_cpu_buffer_type();
    if (!loop_tensor_indices.empty()) {
        adapter->buffer = ggml_backend_alloc_ctx_tensors_from_buft(meta_ctx, target_buft);
        if (!adapter->buffer) {
            throw std::runtime_error("failed to allocate backend buffer for mHC-LoopMoE adapter: " + path);
        }
        adapter->memory_bytes = ggml_backend_buffer_get_size(adapter->buffer);

        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            throw std::runtime_error("failed to reopen mHC-LoopMoE adapter GGUF for tensor data: " + path);
        }
        struct file_guard {
            FILE * f;
            ~file_guard() { if (f) std::fclose(f); }
        } fguard{fp};

        const size_t data_offset = gguf_get_data_offset(gctx);
        std::vector<uint8_t> tmp;
        for (int64_t i : loop_tensor_indices) {
            const char * tname = gguf_get_tensor_name(gctx, i);
            ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
            if (!t) continue;
            const size_t nbytes = ggml_nbytes(t);
            const size_t toff   = data_offset + gguf_get_tensor_offset(gctx, i);
            if (std::fseek(fp, long(toff), SEEK_SET) != 0) {
                throw std::runtime_error(std::string("failed to seek to mhc_loop tensor ") + tname);
            }
            tmp.resize(nbytes);
            if (nbytes > 0 && std::fread(tmp.data(), 1, nbytes, fp) != nbytes) {
                throw std::runtime_error(std::string("failed to read mhc_loop tensor ") + tname);
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        }
    }

    const int64_t stream_width = int64_t(adapter->hidden_size) * int64_t(adapter->stream_count);

    auto validate_bridge = [&](const llama_mhc_loop_bridge_weights & b, const std::string & pfx, bool is_v2) {
        if (b.norm && b.norm->ne[0] != stream_width) {
            throw std::runtime_error("mHC-LoopMoE bridge norm shape mismatch for " + pfx + "norm");
        }
        if (is_v2) {
            if (b.vel_norm && b.vel_norm->ne[0] != stream_width) {
                throw std::runtime_error("mHC-LoopMoE bridge vel_norm shape mismatch for " + pfx + "vel_norm");
            }
            if (b.vel_gamma &&
                b.vel_gamma->ne[0] != stream_width &&
                b.vel_gamma->ne[0] != adapter->stream_count &&
                b.vel_gamma->ne[0] != 1) {
                throw std::runtime_error("mHC-LoopMoE bridge vel_gamma shape mismatch for " + pfx + "vel_gamma");
            }
        }
        if (b.stream_mix && (b.stream_mix->ne[0] != adapter->stream_count || b.stream_mix->ne[1] != adapter->stream_count)) {
            throw std::runtime_error("mHC-LoopMoE bridge stream_mix shape mismatch for " + pfx + "stream_mix");
        }
        if (b.alpha && b.alpha->ne[0] != adapter->stream_count) {
            throw std::runtime_error("mHC-LoopMoE bridge alpha shape mismatch for " + pfx + "alpha");
        }
        if ((b.down != nullptr) != (b.up != nullptr)) {
            throw std::runtime_error("mHC-LoopMoE bridge down/up must both be present or both absent for " + pfx);
        }
        if (b.down && b.up) {
            if (b.down->ne[0] != adapter->hidden_size || b.up->ne[0] != b.down->ne[1] || b.up->ne[1] != adapter->hidden_size) {
                throw std::runtime_error("mHC-LoopMoE bridge down/up projection shape mismatch for " + pfx);
            }
        }
    };

    if (adapter->is_v2()) {
        // v2: Shared velocity-aware anchored bridge (`mhc_loop.bridge.*`)
        const std::string pfx = "mhc_loop.bridge.";
        auto & b = adapter->bridge_v2;
        b.norm       = find_tensor(meta_ctx, pfx + "norm");
        b.vel_norm   = find_tensor(meta_ctx, pfx + "vel_norm");
        b.vel_gamma  = find_tensor(meta_ctx, pfx + "vel_gamma");
        b.stream_mix = find_tensor(meta_ctx, pfx + "stream_mix");
        b.alpha      = find_tensor(meta_ctx, pfx + "alpha");
        b.down          = find_tensor(meta_ctx, pfx + "down");
        b.up            = find_tensor(meta_ctx, pfx + "up");
        b.conformal_cos = find_tensor(meta_ctx, pfx + "conformal_cos");
        b.conformal_sin = find_tensor(meta_ctx, pfx + "conformal_sin");
        if ((b.conformal_cos != nullptr) != (b.conformal_sin != nullptr)) {
            throw std::runtime_error("mHC-LoopMoE conformal_cos/conformal_sin must both be present or both absent");
        }
        if (b.conformal_cos && (b.conformal_cos->ne[0] != adapter->hidden_size / 2 || b.conformal_sin->ne[0] != adapter->hidden_size / 2)) {
            throw std::runtime_error("mHC-LoopMoE conformal_cos/conformal_sin shape mismatch (expected hidden_size / 2)");
        }
        adapter->expert_excl_beta = find_tensor(meta_ctx, "mhc_loop.expert_excl_beta");
        if (adapter->expert_excl_beta && adapter->expert_excl_beta->ne[0] != (adapter->end_layer - adapter->start_layer)) {
            throw std::runtime_error("mHC-LoopMoE expert_excl_beta shape mismatch (expected end_layer - start_layer)");
        }
        validate_bridge(b, pfx, true);
        if (b.down && adapter->bridge_rank == 0) {
            adapter->bridge_rank = int32_t(b.down->ne[1]);
        }

        // v2: Per-core-layer schedule-agnostic weights (`mhc_loop.blk.{il}.*`)
        bool any_router_delta = false;
        for (int32_t il = adapter->start_layer; il < adapter->end_layer; ++il) {
            llama_mhc_loop_layer_weights lw;
            lw.lora_scale = adapter->lora_scale;
            const std::string bpfx = "mhc_loop.blk." + std::to_string(il) + ".";
            lw.router_delta_w        = find_tensor(meta_ctx, bpfx + "router_delta_w");
            lw.attn_embd_v2          = find_tensor(meta_ctx, bpfx + "attn_embd");
            lw.ffn_embd_v2           = find_tensor(meta_ctx, bpfx + "ffn_embd");
            lw.attn_wo_lora_a        = find_tensor(meta_ctx, bpfx + "attn_wo.lora_a");
            lw.attn_wo_lora_b        = find_tensor(meta_ctx, bpfx + "attn_wo.lora_b");
            lw.ffn_shexp_down_lora_a = find_tensor(meta_ctx, bpfx + "ffn_shexp_down.lora_a");
            lw.ffn_shexp_down_lora_b = find_tensor(meta_ctx, bpfx + "ffn_shexp_down.lora_b");

            if (lw.router_delta_w) {
                if (lw.router_delta_w->ne[0] != adapter->hidden_size || lw.router_delta_w->ne[1] <= 0) {
                    throw std::runtime_error("mHC-LoopMoE v2 router_delta_w shape mismatch for " + bpfx + "router_delta_w");
                }
                if (adapter->num_experts > 0 && lw.router_delta_w->ne[1] != adapter->num_experts) {
                    throw std::runtime_error("mHC-LoopMoE v2 router_delta_w expert count mismatch for " + bpfx + "router_delta_w");
                }
                if (adapter->num_experts == 0) {
                    adapter->num_experts = int32_t(lw.router_delta_w->ne[1]);
                }
                any_router_delta = true;
            }
            if (lw.attn_embd_v2 && lw.attn_embd_v2->ne[0] != adapter->hidden_size) {
                throw std::runtime_error("mHC-LoopMoE v2 attn_embd shape mismatch for " + bpfx + "attn_embd");
            }
            if (lw.ffn_embd_v2 && lw.ffn_embd_v2->ne[0] != adapter->hidden_size) {
                throw std::runtime_error("mHC-LoopMoE v2 ffn_embd shape mismatch for " + bpfx + "ffn_embd");
            }
            if ((lw.attn_wo_lora_a != nullptr) != (lw.attn_wo_lora_b != nullptr)) {
                throw std::runtime_error("mHC-LoopMoE v2 attn_wo lora_a/lora_b mismatch for " + bpfx);
            }
            if (lw.attn_wo_lora_a && (lw.attn_wo_lora_a->ne[0] != adapter->hidden_size ||
                    lw.attn_wo_lora_b->ne[0] != lw.attn_wo_lora_a->ne[1] ||
                    lw.attn_wo_lora_b->ne[1] != adapter->hidden_size)) {
                throw std::runtime_error("mHC-LoopMoE v2 attn_wo lora shape mismatch for " + bpfx);
            }
            if ((lw.ffn_shexp_down_lora_a != nullptr) != (lw.ffn_shexp_down_lora_b != nullptr)) {
                throw std::runtime_error("mHC-LoopMoE v2 ffn_shexp_down lora_a/lora_b mismatch for " + bpfx);
            }
            if (lw.ffn_shexp_down_lora_a && (lw.ffn_shexp_down_lora_a->ne[0] != adapter->hidden_size ||
                    lw.ffn_shexp_down_lora_b->ne[0] != lw.ffn_shexp_down_lora_a->ne[1] ||
                    lw.ffn_shexp_down_lora_b->ne[1] != adapter->hidden_size)) {
                throw std::runtime_error("mHC-LoopMoE v2 ffn_shexp_down lora shape mismatch for " + bpfx);
            }

            const bool any = lw.router_delta_w || lw.attn_embd_v2 || lw.ffn_embd_v2 ||
                             lw.attn_wo_lora_a || lw.ffn_shexp_down_lora_a;
            if (any) {
                adapter->layers[il] = std::move(lw);
            }
        }
        if (any_router_delta) {
            adapter->router_delta = true;
        }

        // v2: Schedule-agnostic PonderNet Adaptive HaltHead (`mhc_loop.halt.*`)
        auto & hh = adapter->halt;
        hh.norm_h = find_tensor(meta_ctx, "mhc_loop.halt.norm_h");
        hh.norm_d = find_tensor(meta_ctx, "mhc_loop.halt.norm_d");
        hh.w_h1   = find_tensor(meta_ctx, "mhc_loop.halt.w_h1");
        hh.w_d1   = find_tensor(meta_ctx, "mhc_loop.halt.w_d1");
        hh.b1     = find_tensor(meta_ctx, "mhc_loop.halt.b1");
        hh.w_out  = find_tensor(meta_ctx, "mhc_loop.halt.w_out");
        hh.b_out  = find_tensor(meta_ctx, "mhc_loop.halt.b_out");
        const bool any_halt = hh.norm_h || hh.norm_d || hh.w_h1 || hh.w_d1 || hh.b1 || hh.w_out || hh.b_out;
        if (any_halt) {
            if (!hh.norm_h || !hh.norm_d || !hh.w_h1 || !hh.w_d1 || !hh.w_out) {
                throw std::runtime_error("mHC-LoopMoE v2 halt head is incomplete (missing norm_h/norm_d/w_h1/w_d1/w_out)");
            }
            if (hh.norm_h->ne[0] != stream_width || hh.norm_d->ne[0] != stream_width) {
                throw std::runtime_error("mHC-LoopMoE v2 halt.norm_{h,d} shape mismatch");
            }
            if (hh.w_h1->ne[0] != stream_width || hh.w_d1->ne[0] != stream_width ||
                hh.w_h1->ne[1] != hh.w_d1->ne[1] || hh.w_h1->ne[1] <= 0) {
                throw std::runtime_error("mHC-LoopMoE v2 halt.w_{h1,d1} shape mismatch");
            }
            const int64_t hr = hh.w_h1->ne[1];
            if (adapter->halt_rank > 0 && adapter->halt_rank != hr) {
                throw std::runtime_error("mHC-LoopMoE v2 halt_rank metadata mismatches halt.w_h1");
            }
            adapter->halt_rank = int32_t(hr);
            if (hh.b1 && hh.b1->ne[0] != hr) {
                throw std::runtime_error("mHC-LoopMoE v2 halt.b1 shape mismatch");
            }
            if (hh.w_out->ne[0] != hr) {
                throw std::runtime_error("mHC-LoopMoE v2 halt.w_out shape mismatch");
            }
            if (hh.b_out && hh.b_out->ne[0] != 1) {
                throw std::runtime_error("mHC-LoopMoE v2 halt.b_out shape mismatch");
            }
        }
    } else {
        // v1: Resolve per-loop bridges (r = 0 .. max_loops-1)
        adapter->bridges.resize((size_t) adapter->max_loops);
        for (int32_t r = 0; r < adapter->max_loops; ++r) {
            const std::string pfx = "mhc_loop.bridge.r" + std::to_string(r) + ".";
            auto & b = adapter->bridges[(size_t) r];
            b.norm       = find_tensor(meta_ctx, pfx + "norm");
            b.stream_mix = find_tensor(meta_ctx, pfx + "stream_mix");
            b.down       = find_tensor(meta_ctx, pfx + "down");
            b.up         = find_tensor(meta_ctx, pfx + "up");
            b.alpha      = find_tensor(meta_ctx, pfx + "alpha");
            validate_bridge(b, pfx, false);
        }

        // v1: Resolve optional per-layer step embeddings and loop-only LoRA
        for (int32_t il = adapter->start_layer; il < adapter->end_layer; ++il) {
            llama_mhc_loop_layer_weights lw;
            lw.lora_scale = adapter->lora_scale;
            lw.attn_embd.resize((size_t) adapter->max_loops, nullptr);
            lw.ffn_embd.resize((size_t) adapter->max_loops, nullptr);
            lw.router_bias.resize((size_t) adapter->max_loops, nullptr);
            bool any = false;
            for (int32_t r = 0; r < adapter->max_loops; ++r) {
                const std::string lpfx = "mhc_loop.blk." + std::to_string(il) + ".r" + std::to_string(r) + ".";
                lw.attn_embd[(size_t) r]   = find_tensor(meta_ctx, lpfx + "attn_embd");
                lw.ffn_embd[(size_t) r]    = find_tensor(meta_ctx, lpfx + "ffn_embd");
                lw.router_bias[(size_t) r] = find_tensor(meta_ctx, lpfx + "router_bias");
                any = any || lw.attn_embd[(size_t) r] || lw.ffn_embd[(size_t) r] || lw.router_bias[(size_t) r];
            }
            const std::string bpfx = "mhc_loop.blk." + std::to_string(il) + ".";
            lw.attn_wo_lora_a        = find_tensor(meta_ctx, bpfx + "attn_wo.lora_a");
            lw.attn_wo_lora_b        = find_tensor(meta_ctx, bpfx + "attn_wo.lora_b");
            lw.ffn_shexp_down_lora_a = find_tensor(meta_ctx, bpfx + "ffn_shexp_down.lora_a");
            lw.ffn_shexp_down_lora_b = find_tensor(meta_ctx, bpfx + "ffn_shexp_down.lora_b");
            any = any || lw.attn_wo_lora_a || lw.ffn_shexp_down_lora_a;
            if (any) {
                adapter->layers[il] = std::move(lw);
            }
        }

        // v1: Resolve optional Oracle Benefit-Gate head
        adapter->gate_norm = find_tensor(meta_ctx, "mhc_loop.gate.norm");
        adapter->gate_w    = find_tensor(meta_ctx, "mhc_loop.gate.w");
        adapter->gate_b    = find_tensor(meta_ctx, "mhc_loop.gate.b");
        if (adapter->gate_norm && adapter->gate_norm->ne[0] != stream_width) {
            throw std::runtime_error("mHC-LoopMoE gate.norm shape mismatch");
        }
        if (adapter->gate_w && adapter->gate_w->ne[0] != stream_width) {
            throw std::runtime_error("mHC-LoopMoE gate.w shape mismatch");
        }
    }

    return adapter;
}

ggml_tensor * llama_mhc_loop_build_bridge(
        ggml_context * ctx,
        ggml_tensor  * h_in_0,
        ggml_tensor  * h_out_prev,
        const llama_mhc_loop_bridge_weights * bridge,
        float          damped_beta,
        int64_t        hidden_size,
        int64_t        stream_count,
        float          rms_eps) {
    GGML_ASSERT(ctx != nullptr);
    GGML_ASSERT(h_in_0 != nullptr && h_out_prev != nullptr);
    const int64_t stream_width = hidden_size * stream_count;
    const int64_t n_tokens     = h_in_0->ne[1];
    GGML_ASSERT(h_in_0->ne[0] == stream_width && h_out_prev->ne[0] == stream_width);
    GGML_ASSERT(h_out_prev->ne[1] == n_tokens);

    // Compute refinement residual delta: H_out^(r-1) - H_in^(0)
    ggml_tensor * delta = ggml_sub(ctx, h_out_prev, h_in_0);

    // Training-free damped Euler path when no trained bridge weights are provided
    if (bridge == nullptr || bridge->alpha == nullptr) {
        if (damped_beta == 0.0f) {
            return h_in_0;
        }
        return ggml_add(ctx, h_in_0, ggml_scale(ctx, delta, damped_beta));
    }

    // 1. RMSNorm across the full 4-stream delta vector [H*S, T]
    ggml_tensor * cur = ggml_rms_norm(ctx, delta, rms_eps);
    if (bridge->norm != nullptr) {
        cur = ggml_mul(ctx, cur, bridge->norm);
    }

    // Reshape into per-stream layout [H, S, T]
    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, hidden_size, stream_count, n_tokens);

    // 2. Optional low-rank channel refinement residual: x + W_up(SiLU(W_down(x)))
    //    (down is [H, R_b] so ggml_mul_mat(down, cur_3d) -> [R_b, S, T];
    //     wait: in GGML, ggml_mul_mat(A, B) requires A->ne[0] == B->ne[0], so
    //     A = [K, M] and B = [K, N, ...] produces [M, N, ...].
    //     Here down = [H, R_b] (K=H, M=R_b) and up = [R_b, H] (K=R_b, M=H).)
    if (bridge->down != nullptr && bridge->up != nullptr) {
        ggml_tensor * ch = ggml_mul_mat(ctx, bridge->down, cur_3d); // [R_b, S, T]
        ch = ggml_silu(ctx, ch);
        ch = ggml_mul_mat(ctx, bridge->up, ch);                     // [H, S, T]
        cur_3d = ggml_add(ctx, cur_3d, ch);
    }

    // 3. 4-Stream Hyper-Connection cross-stream mixer: mix [S, S] across stream dim S
    //    Permute [H, S, T] -> [S, H, T], apply mul_mat(stream_mix [S, S], [S, H, T]) -> [S, H, T],
    //    permute back -> [H, S, T].
    if (bridge->stream_mix != nullptr && stream_count > 1) {
        ggml_tensor * s_first = ggml_cont(ctx, ggml_permute(ctx, cur_3d, 1, 0, 2, 3)); // [S, H, T]
        ggml_tensor * s_mixed = ggml_mul_mat(ctx, bridge->stream_mix, s_first);        // [S, H, T]
        cur_3d = ggml_cont(ctx, ggml_permute(ctx, s_mixed, 1, 0, 2, 3));               // [H, S, T]
    }

    // 4. Zero-initialized per-stream tanh(alpha) gate: [1, S, 1] * [H, S, T]
    //    When alpha == 0, tanh(0) == 0 => H_in^(r) == H_in^(0) bit-exactly!
    ggml_tensor * gate = ggml_tanh(ctx, bridge->alpha);                                // [S]
    ggml_tensor * gate_3d = ggml_reshape_3d(ctx, gate, 1, stream_count, 1);
    cur_3d = ggml_mul(ctx, cur_3d, gate_3d);

    ggml_tensor * update = ggml_reshape_2d(ctx, cur_3d, stream_width, n_tokens);
    return ggml_add(ctx, h_in_0, update);
}

ggml_tensor * llama_mhc_loop_build_bridge_v2(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        ggml_tensor  * h_in_0,
        ggml_tensor  * h_prev,
        ggml_tensor  * h_prev2) {
    GGML_ASSERT(ctx != nullptr);
    GGML_ASSERT(h_in_0 != nullptr && h_prev != nullptr);
    const int64_t hidden_size  = adapter.hidden_size;
    const int64_t stream_count = adapter.stream_count;
    const int64_t stream_width = hidden_size * stream_count;
    const int64_t n_tokens     = h_in_0->ne[1];
    GGML_ASSERT(h_in_0->ne[0] == stream_width && h_prev->ne[0] == stream_width);
    GGML_ASSERT(h_prev->ne[1] == n_tokens);
    if (h_prev2 != nullptr) {
        GGML_ASSERT(h_prev2->ne[0] == stream_width && h_prev2->ne[1] == n_tokens);
    }

    const auto & br = adapter.bridge_v2;
    if (br.alpha == nullptr) {
        return h_in_0;
    }

    // 1. Anchored displacement delta = h_{k-1} - h_in_0 and velocity dh = h_{k-1} - h_{k-2}
    //    (when h_prev2 == nullptr, dh = delta, matching MHCStreamBridgeV2 with h_{-1} = h_in_0).
    //    When Blockwise Conformal Depth-RoPE (`conformal_cos`, `conformal_sin`) is present, apply
    //    blockdiag(c_{g(i)} R(theta_i)) across P = H / 2 coordinate pairs on every mHC stream!
    auto apply_conformal_depth_rot = [&](ggml_tensor * x) -> ggml_tensor * {
        const int64_t rot_pairs = hidden_size / 2;
        ggml_tensor * x_4d   = ggml_reshape_4d(ctx, x, 2, rot_pairs, stream_count, n_tokens);
        ggml_tensor * x_p2st = ggml_cont(ctx, ggml_permute(ctx, x_4d, 1, 0, 2, 3)); // [P, 2, S, T]
        ggml_tensor * x0     = ggml_view_4d(ctx, x_p2st, rot_pairs, 1, stream_count, n_tokens,
                                            x_p2st->nb[1], x_p2st->nb[2], x_p2st->nb[3], 0);
        ggml_tensor * x1     = ggml_view_4d(ctx, x_p2st, rot_pairs, 1, stream_count, n_tokens,
                                            x_p2st->nb[1], x_p2st->nb[2], x_p2st->nb[3], x_p2st->nb[1]);
        ggml_tensor * cc     = ggml_reshape_4d(ctx, br.conformal_cos, rot_pairs, 1, 1, 1);
        ggml_tensor * cs     = ggml_reshape_4d(ctx, br.conformal_sin, rot_pairs, 1, 1, 1);
        ggml_tensor * y0     = ggml_sub(ctx, ggml_mul(ctx, x0, cc), ggml_mul(ctx, x1, cs));
        ggml_tensor * y1     = ggml_add(ctx, ggml_mul(ctx, x0, cs), ggml_mul(ctx, x1, cc));
        ggml_tensor * y_p2st = ggml_concat(ctx, y0, y1, 1);                         // [P, 2, S, T]
        ggml_tensor * y_2pst = ggml_cont(ctx, ggml_permute(ctx, y_p2st, 1, 0, 2, 3)); // [2, P, S, T]
        return ggml_reshape_2d(ctx, y_2pst, stream_width, n_tokens);
    };

    ggml_tensor * delta = ggml_sub(ctx, h_prev, h_in_0);
    ggml_tensor * dh    = (h_prev2 != nullptr) ? ggml_sub(ctx, h_prev, h_prev2) : delta;
    if (br.conformal_cos != nullptr && br.conformal_sin != nullptr) {
        delta = apply_conformal_depth_rot(delta);
        dh    = (h_prev2 != nullptr) ? apply_conformal_depth_rot(dh) : delta;
    }

    ggml_tensor * u_delta = ggml_rms_norm(ctx, delta, adapter.rms_eps);
    if (br.norm != nullptr) {
        u_delta = ggml_mul(ctx, u_delta, br.norm);
    }

    ggml_tensor * u_vel = ggml_rms_norm(ctx, dh, adapter.rms_eps);
    if (br.vel_norm != nullptr) {
        u_vel = ggml_mul(ctx, u_vel, br.vel_norm);
    }
    if (br.vel_gamma != nullptr) {
        if (br.vel_gamma->ne[0] == stream_width || br.vel_gamma->ne[0] == 1) {
            u_vel = ggml_mul(ctx, u_vel, br.vel_gamma);
        } else if (br.vel_gamma->ne[0] == stream_count) {
            ggml_tensor * uv_3d = ggml_reshape_3d(ctx, u_vel, hidden_size, stream_count, n_tokens);
            ggml_tensor * vg_3d = ggml_reshape_3d(ctx, br.vel_gamma, 1, stream_count, 1);
            u_vel = ggml_reshape_2d(ctx, ggml_mul(ctx, uv_3d, vg_3d), stream_width, n_tokens);
        }
    }

    ggml_tensor * u_k    = ggml_add(ctx, u_delta, u_vel);
    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, u_k, hidden_size, stream_count, n_tokens);

    // 2. Optional low-rank channel MLP residual: u_k + W_up(SiLU(W_down(u_k)))
    if (br.down != nullptr && br.up != nullptr) {
        ggml_tensor * ch = ggml_mul_mat(ctx, br.down, cur_3d); // [R_b, S, T]
        ch = ggml_silu(ctx, ch);
        ch = ggml_mul_mat(ctx, br.up, ch);                     // [H, S, T]
        cur_3d = ggml_add(ctx, cur_3d, ch);
    }

    // 3. Cross-stream mixer Mix [S, S]
    if (br.stream_mix != nullptr && stream_count > 1) {
        ggml_tensor * s_first = ggml_cont(ctx, ggml_permute(ctx, cur_3d, 1, 0, 2, 3)); // [S, H, T]
        ggml_tensor * s_mixed = ggml_mul_mat(ctx, br.stream_mix, s_first);             // [S, H, T]
        cur_3d = ggml_cont(ctx, ggml_permute(ctx, s_mixed, 1, 0, 2, 3));               // [H, S, T]
    }

    // 4. Zero-initialized per-stream tanh(alpha) gate -> bit-exact h_in_0 identity when alpha == 0
    ggml_tensor * gate    = ggml_tanh(ctx, br.alpha);                                  // [S]
    ggml_tensor * gate_3d = ggml_reshape_3d(ctx, gate, 1, stream_count, 1);
    cur_3d = ggml_mul(ctx, cur_3d, gate_3d);

    ggml_tensor * update = ggml_reshape_2d(ctx, cur_3d, stream_width, n_tokens);
    return ggml_add(ctx, h_in_0, update);
}

ggml_tensor * llama_mhc_loop_build_router_delta(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        int32_t        il,
        ggml_tensor  * x_k,
        ggml_tensor  * x_prev) {
    if (!ctx || !x_k || !x_prev) {
        return nullptr;
    }
    const auto * lw = adapter.layer_weights(il);
    if (!lw || !lw->router_delta_w) {
        return nullptr;
    }
    GGML_ASSERT(x_k->ne[0] == adapter.hidden_size && x_prev->ne[0] == adapter.hidden_size);
    GGML_ASSERT(x_k->ne[1] == x_prev->ne[1]);
    GGML_ASSERT(lw->router_delta_w->ne[0] == adapter.hidden_size);

    // dx_rel = (x_k - x_prev) / (sqrt(mean(x_k^2) + 1e-12) + rms_eps) -> [H, T]
    ggml_tensor * dx     = ggml_sub(ctx, x_k, x_prev);
    ggml_tensor * rms    = build_row_rms_plus_eps(ctx, x_k, adapter.rms_eps);
    ggml_tensor * dx_rel = ggml_div(ctx, dx, rms);
    // D_il @ dx_rel -> [n_expert, T]
    return ggml_mul_mat(ctx, lw->router_delta_w, dx_rel);
}

ggml_tensor * llama_mhc_loop_build_halt_head(
        ggml_context * ctx,
        const llama_mhc_loop_adapter & adapter,
        ggml_tensor  * h_k,
        ggml_tensor  * h_prev) {
    GGML_ASSERT(ctx != nullptr && h_k != nullptr);
    GGML_ASSERT(adapter.has_halt_head());
    const int64_t stream_width = int64_t(adapter.hidden_size) * int64_t(adapter.stream_count);
    GGML_ASSERT(h_k->ne[0] == stream_width);

    const auto & hh = adapter.halt;

    // u_h = RMSNorm(h_k) * norm_h -> [W, T]
    ggml_tensor * u_h = ggml_rms_norm(ctx, h_k, adapter.rms_eps);
    u_h = ggml_mul(ctx, u_h, hh.norm_h);
    ggml_tensor * pre = ggml_mul_mat(ctx, hh.w_h1, u_h); // [R_h, T]

    // u_d = ((h_k - h_prev) / (sqrt(mean(h_k^2) + 1e-12) + rms_eps)) * norm_d -> [W, T]
    if (h_prev != nullptr) {
        GGML_ASSERT(h_prev->ne[0] == stream_width && h_prev->ne[1] == h_k->ne[1]);
        ggml_tensor * dh_k  = ggml_sub(ctx, h_k, h_prev);
        ggml_tensor * rms_h = build_row_rms_plus_eps(ctx, h_k, adapter.rms_eps);
        ggml_tensor * u_d   = ggml_mul(ctx, ggml_div(ctx, dh_k, rms_h), hh.norm_d);
        pre = ggml_add(ctx, pre, ggml_mul_mat(ctx, hh.w_d1, u_d)); // [R_h, T]
    }

    if (hh.b1 != nullptr) {
        pre = ggml_add(ctx, pre, hh.b1);
    }
    ggml_tensor * hid      = ggml_silu(ctx, pre);                                   // [R_h, T]
    ggml_tensor * w_out_2d = ggml_reshape_2d(ctx, hh.w_out, hh.w_out->ne[0], 1);    // [R_h, 1]
    ggml_tensor * logit    = ggml_mul_mat(ctx, w_out_2d, hid);                      // [1, T]
    if (hh.b_out != nullptr) {
        logit = ggml_add(ctx, logit, hh.b_out);
    }
    return ggml_sigmoid(ctx, logit); // [1, T] in (0, 1)
}

ggml_tensor * llama_mhc_loop_build_benefit_gate(
        ggml_context * ctx,
        ggml_tensor  * h_out_0,
        const llama_mhc_loop_adapter & adapter,
        float          rms_eps) {
    GGML_ASSERT(ctx != nullptr && h_out_0 != nullptr);
    GGML_ASSERT(adapter.has_gate_head());
    ggml_tensor * normed = ggml_rms_norm(ctx, h_out_0, rms_eps);
    normed = ggml_mul(ctx, normed, adapter.gate_norm);
    // gate_w is [stream_width] (1D) or [stream_width, 1] (2D): dot with normed [stream_width, T] -> [1, T]
    ggml_tensor * w2d = ggml_reshape_2d(ctx, adapter.gate_w, adapter.gate_w->ne[0], 1);
    ggml_tensor * logit = ggml_mul_mat(ctx, w2d, normed); // [1, T]
    if (adapter.gate_b != nullptr) {
        logit = ggml_add(ctx, logit, adapter.gate_b);
    }
    return ggml_sigmoid(ctx, logit); // [1, T] in (0, 1)
}

ggml_tensor * llama_mhc_loop_apply_lora(
        ggml_context * ctx,
        ggml_tensor  * base_out,
        ggml_tensor  * x,
        ggml_tensor  * lora_a,
        ggml_tensor  * lora_b,
        float          scale) {
    if (!lora_a || !lora_b || scale == 0.0f) {
        return base_out;
    }
    // lora_a: [in_dim, rank], x: [in_dim, T] -> [rank, T]
    // lora_b: [rank, out_dim] -> [out_dim, T]
    ggml_tensor * mid = ggml_mul_mat(ctx, lora_a, x);
    ggml_tensor * delta = ggml_mul_mat(ctx, lora_b, mid);
    if (scale != 1.0f) {
        delta = ggml_scale(ctx, delta, scale);
    }
    return ggml_add(ctx, base_out, delta);
}

float llama_mhc_loop_logits_pmax(const float * logits, int32_t n_vocab) noexcept {
    if (!logits || n_vocab <= 0) {
        return 1.0f;
    }
    float max_l = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(double(logits[i] - max_l));
    }
    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        return 1.0f;
    }
    return float(1.0 / sum_exp);
}
