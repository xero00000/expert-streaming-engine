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

static ggml_tensor * find_tensor(ggml_context * ctx, const std::string & name) {
    return ctx ? ggml_get_tensor(ctx, name.c_str()) : nullptr;
}

} // namespace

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
    if (!gtype.empty() && gtype != "mhc_loop") {
        ggml_free(meta_ctx);
        throw std::runtime_error("GGUF file is not an mhc_loop adapter (general.type=" + gtype + "): " + path);
    }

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
    adapter->bridge_rank    = std::max<int32_t>(0, get_kv_i32(gctx, "mhc_loop.bridge_rank", 0));
    adapter->gate_threshold = std::clamp(get_kv_f32(gctx, "mhc_loop.gate_threshold", 0.50f), 0.0f, 1.0f);
    adapter->rms_eps        = std::max<float>(1.0e-12f, get_kv_f32(gctx, "mhc_loop.rms_eps", 1.0e-6f));
    adapter->lora_scale     = get_kv_f32(gctx, "mhc_loop.lora_scale", 1.0f);

    if (adapter->start_layer < 0 || adapter->end_layer <= adapter->start_layer) {
        throw std::runtime_error("mHC-LoopMoE adapter has invalid layer range [" +
                std::to_string(adapter->start_layer) + ", " + std::to_string(adapter->end_layer) + ")");
    }
    if (adapter->hidden_size <= 0) {
        throw std::runtime_error("mHC-LoopMoE adapter missing valid mhc_loop.hidden_size");
    }

    ggml_backend_buffer_type_t target_buft = buft ? buft : ggml_backend_cpu_buffer_type();
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    if (n_tensors > 0) {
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
        for (int64_t i = 0; i < n_tensors; ++i) {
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

    // Resolve per-loop bridges (r = 0 .. max_loops-1)
    adapter->bridges.resize((size_t) adapter->max_loops);
    for (int32_t r = 0; r < adapter->max_loops; ++r) {
        const std::string pfx = "mhc_loop.bridge.r" + std::to_string(r) + ".";
        auto & b = adapter->bridges[(size_t) r];
        b.norm       = find_tensor(meta_ctx, pfx + "norm");
        b.stream_mix = find_tensor(meta_ctx, pfx + "stream_mix");
        b.down       = find_tensor(meta_ctx, pfx + "down");
        b.up         = find_tensor(meta_ctx, pfx + "up");
        b.alpha      = find_tensor(meta_ctx, pfx + "alpha");

        if (b.norm && b.norm->ne[0] != stream_width) {
            throw std::runtime_error("mHC-LoopMoE bridge norm shape mismatch for " + pfx + "norm");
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
    }

    // Resolve optional per-layer step embeddings and loop-only LoRA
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

    // Resolve optional Oracle Benefit-Gate head
    adapter->gate_norm = find_tensor(meta_ctx, "mhc_loop.gate.norm");
    adapter->gate_w    = find_tensor(meta_ctx, "mhc_loop.gate.w");
    adapter->gate_b    = find_tensor(meta_ctx, "mhc_loop.gate.b");
    if (adapter->gate_norm && adapter->gate_norm->ne[0] != stream_width) {
        throw std::runtime_error("mHC-LoopMoE gate.norm shape mismatch");
    }
    if (adapter->gate_w && adapter->gate_w->ne[0] != stream_width) {
        throw std::runtime_error("mHC-LoopMoE gate.w shape mismatch");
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
