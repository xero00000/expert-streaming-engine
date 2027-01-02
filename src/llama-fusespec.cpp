#include "llama-fusespec.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

constexpr float kLayerNormEps = 1e-5f;

inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float logit_f(float p) {
    const float c = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(c / (1.0f - c));
}

inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

// Exact erf GELU matching PyTorch nn.GELU(approximate='none')
inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

void layer_norm_f32(
        const float * x,
        const float * w,
        const float * b,
        int32_t n,
        float * out) {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += (double) x[i];
    }
    const double mean = sum / (double) n;
    double var = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) x[i] - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt((float) (var / (double) n) + kLayerNormEps);
    const float mean_f  = (float) mean;
    for (int32_t i = 0; i < n; ++i) {
        float v = (x[i] - mean_f) * inv_std;
        if (w) v *= w[i];
        if (b) v += b[i];
        out[i] = v;
    }
}

// y[out_dim] = W[out_dim, in_dim] @ x[in_dim] + bias[out_dim]
void linear_f32(
        const float * x,
        const float * W,
        const float * bias,
        int32_t in_dim,
        int32_t out_dim,
        float * y) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const float * wrow = W + (size_t) o * (size_t) in_dim;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int32_t i = 0;
        for (; i + 3 < in_dim; i += 4) {
            acc0 += wrow[i + 0] * x[i + 0];
            acc1 += wrow[i + 1] * x[i + 1];
            acc2 += wrow[i + 2] * x[i + 2];
            acc3 += wrow[i + 3] * x[i + 3];
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        for (; i < in_dim; ++i) {
            acc += wrow[i] * x[i];
        }
        y[o] = bias ? (acc + bias[o]) : acc;
    }
}

bool read_gguf_tensor_f32(
        gguf_context * ctx_gguf,
        ggml_context * ctx_meta,
        llama_file   & file,
        const char   * name,
        std::vector<float> & dst) {
    const int64_t tid = gguf_find_tensor(ctx_gguf, name);
    if (tid < 0) {
        return false;
    }
    ggml_tensor * t = ggml_get_tensor(ctx_meta, name);
    if (!t) {
        return false;
    }
    const int64_t ne = ggml_nelements(t);
    const size_t nbytes = ggml_nbytes(t);
    const size_t offs = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tid);
    dst.resize((size_t) ne);
    file.seek(offs, SEEK_SET);
    if (t->type == GGML_TYPE_F32) {
        file.read_raw(dst.data(), nbytes);
        return true;
    }
    std::vector<uint8_t> raw(nbytes);
    file.read_raw(raw.data(), nbytes);
    if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), dst.data(), ne);
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), dst.data(), ne);
        return true;
    }
    const auto traits = ggml_internal_get_type_traits(t->type);
    if (!traits.to_float) {
        return false;
    }
    traits.to_float(raw.data(), dst.data(), ne);
    return true;
}

int32_t gguf_get_u32_or(gguf_context * ctx, const char * key, int32_t fallback) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    const auto t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_UINT32) return (int32_t) gguf_get_val_u32(ctx, id);
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(ctx, id);
    return fallback;
}

bool dequant_raw_host_row_f32(
        const std::vector<uint8_t> & buf,
        ggml_type type,
        size_t row_bytes,
        int64_t n_rows,
        int32_t n_cols,
        llama_token token,
        float * out_f32) {
    if (buf.empty() || token < 0 || (int64_t) token >= n_rows) {
        return false;
    }
    const uint8_t * src = buf.data() + (size_t) token * row_bytes;
    if (type == GGML_TYPE_F32) {
        std::memcpy(out_f32, src, (size_t) n_cols * sizeof(float));
        return true;
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), out_f32, n_cols);
        return true;
    }
    if (type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), out_f32, n_cols);
        return true;
    }
    const auto traits = ggml_internal_get_type_traits(type);
    if (!traits.to_float) {
        return false;
    }
    traits.to_float(src, out_f32, n_cols);
    return true;
}

const float * get_cached_token_embd(
        const llama_fusespec_adapter & adapter,
        llama_token token,
        std::vector<float> & scratch) {
    if (!adapter.base_model) {
        return nullptr;
    }
    auto it = adapter.tok_embd_cache.find(token);
    if (it != adapter.tok_embd_cache.end()) {
        return it->second.data();
    }
    const int32_t H = adapter.hparams.hidden_size;
    scratch.resize((size_t) H);
    const ggml_tensor * out_t = adapter.base_model->output ? adapter.base_model->output : adapter.base_model->tok_embd;
    bool ok = false;
    if (!adapter.tok_raw_host.empty()) {
        ok = dequant_raw_host_row_f32(adapter.tok_raw_host, adapter.tok_raw_type,
                adapter.tok_row_bytes, adapter.tok_n_rows, H, token, scratch.data());
    } else if (adapter.base_model->tok_embd == out_t && !adapter.output_raw_host.empty()) {
        ok = dequant_raw_host_row_f32(adapter.output_raw_host, adapter.output_raw_type,
                adapter.output_row_bytes, adapter.output_n_rows, H, token, scratch.data());
    } else {
        ok = llama_fusespec_get_token_embd(adapter.base_model, token, scratch.data());
    }
    if (!ok) {
        return nullptr;
    }
    if (adapter.tok_embd_cache.size() < 16384) {
        auto [ins_it, _] = adapter.tok_embd_cache.emplace(token, scratch);
        return ins_it->second.data();
    }
    return scratch.data();
}

} // namespace

llama_fusespec_adapter::~llama_fusespec_adapter() {
    if (lora) {
        llama_lora_adapter_free(lora);
        lora = nullptr;
    }
}

struct llama_fusespec_adapter * llama_fusespec_adapter_init(
        struct llama_model * model,
        const char * path_fusespec) {
    if (!model || !path_fusespec || !path_fusespec[0]) {
        return nullptr;
    }
    auto * adapter = new llama_fusespec_adapter();
    adapter->base_model = model;
    adapter->hparams.hidden_size = (int32_t) model->hparams.n_embd;

    // 1. Load row-gated LoRA tensors (skips fusespec.* sidecar tensors automatically).
    adapter->lora = llama_lora_adapter_init(model, path_fusespec);
    if (!adapter->lora) {
        delete adapter;
        return nullptr;
    }
    adapter->lora->is_fusespec_draft = true;

    // 2. Load FuseSpec metadata + sidecar heads (mask_embd, bigram head, 4-layer micro-verifier).
    ggml_context * ctx_meta = nullptr;
    gguf_init_params meta_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_meta,
    };
    gguf_context * ctx_gguf = gguf_init_from_file(path_fusespec, meta_params);
    if (!ctx_gguf) {
        delete adapter;
        return nullptr;
    }

    auto & hp = adapter->hparams;
    hp.block_size      = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.block_size", 16));
    hp.bigram_top_k    = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.top_k", 256));
    hp.soft_embd_top_k = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.soft_embd_top_k", 64));
    hp.tap_layer       = std::max(0, gguf_get_u32_or(ctx_gguf, "fusespec.tap_layer", 0));
    hp.max_branches    = std::clamp(gguf_get_u32_or(ctx_gguf, "fusespec.max_branches", 5), 1, LLAMA_FUSESPEC_MAX_BRANCHES);
    hp.bigram_proj_dim = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.bigram.proj_dim", 256));
    hp.bigram_mlp_dim  = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.bigram.mlp_dim", 512));
    hp.mv_d_model      = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.mv.d_model", 176));
    hp.mv_n_layers     = std::max(0, gguf_get_u32_or(ctx_gguf, "fusespec.mv.n_layers", 4));
    hp.mv_n_heads      = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.mv.n_heads", 8));
    hp.mv_ffn_dim      = std::max(1, gguf_get_u32_or(ctx_gguf, "fusespec.mv.ffn_dim", 704));
    hp.mv_ctx_window   = std::max(0, gguf_get_u32_or(ctx_gguf, "fusespec.mv.ctx_window", 32));

    try {
        llama_file file(path_fusespec, "rb");

        if (!read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mask_embd", adapter->mask_embd)) {
            adapter->mask_embd.assign((size_t) hp.hidden_size, 0.0f);
        }

        // Bigram correction head
        auto & bg = adapter->bigram;
        std::vector<float> lam_v;
        const bool bg_ok =
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.w_h", bg.w_h) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.w_e", bg.w_e) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.w_o", bg.w_o) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.mlp_fc1.weight", bg.mlp_fc1_w) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.mlp_fc1.bias", bg.mlp_fc1_b) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.mlp_fc2.weight", bg.mlp_fc2_w) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.mlp_fc2.bias", bg.mlp_fc2_b);
        if (bg_ok) {
            bg.present = true;
            bg.lambda = (read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.bigram.lambda", lam_v) && !lam_v.empty())
                ? lam_v[0] : 1.0f;
        }

        // Micro-verifier
        auto & mv = adapter->mv;
        std::vector<float> tw_v, oh_b;
        bool mv_ok =
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.in_proj.weight", mv.in_proj_w) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.in_proj.bias", mv.in_proj_b) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.pos_embd", mv.pos_embd) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.out_norm.weight", mv.out_norm_w) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.out_norm.bias", mv.out_norm_b) &&
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.out_head.weight", mv.out_head_w);
        if (mv_ok) {
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.tap_norm.weight", mv.tap_norm_w);
            read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.tap_norm.bias", mv.tap_norm_b);
            mv.tap_weight = (read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.tap_weight", tw_v) && !tw_v.empty())
                ? tw_v[0] : 0.0f;
            mv.out_head_b = (read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, "fusespec.mv.out_head.bias", oh_b) && !oh_b.empty())
                ? oh_b[0] : 0.0f;
            mv.layers.resize((size_t) hp.mv_n_layers);
            for (int32_t l = 0; l < hp.mv_n_layers && mv_ok; ++l) {
                auto & ly = mv.layers[(size_t) l];
                auto key = [&](const char * sfx) {
                    return "fusespec.mv.blk." + std::to_string(l) + "." + sfx;
                };
                mv_ok =
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_norm.weight").c_str(), ly.attn_norm_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_norm.bias").c_str(), ly.attn_norm_b) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_qkv.weight").c_str(), ly.attn_qkv_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_qkv.bias").c_str(), ly.attn_qkv_b) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_out.weight").c_str(), ly.attn_out_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("attn_out.bias").c_str(), ly.attn_out_b) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_norm.weight").c_str(), ly.ffn_norm_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_norm.bias").c_str(), ly.ffn_norm_b) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_up.weight").c_str(), ly.ffn_up_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_up.bias").c_str(), ly.ffn_up_b) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_down.weight").c_str(), ly.ffn_down_w) &&
                    read_gguf_tensor_f32(ctx_gguf, ctx_meta, file, key("ffn_down.bias").c_str(), ly.ffn_down_b);
            }
            mv.present = mv_ok;
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed loading FuseSpec sidecar tensors from '%s': %s\n",
                __func__, path_fusespec, e.what());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        delete adapter;
        return nullptr;
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    // Shadow GPU-resident output / tok_embd raw quantized rows once into host RAM (<= 512 MiB)
    // so Bigram and soft-embedding lookups avoid per-token synchronous cudaMemcpy roundtrips.
    auto shadow_gpu_table = [](const ggml_tensor * t,
                               std::vector<uint8_t> & dst,
                               ggml_type & out_type,
                               size_t & out_row_bytes,
                               int64_t & out_n_rows) {
        constexpr size_t kMaxShadowBytes = 512ULL * 1024ULL * 1024ULL;
        if (!t || !t->buffer || ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) {
            return;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes == 0 || nbytes > kMaxShadowBytes) {
            return;
        }
        const size_t rbytes = ggml_row_size(t->type, t->ne[0]);
        if (rbytes != t->nb[1]) {
            return;
        }
        dst.resize(nbytes);
        ggml_backend_tensor_get(const_cast<ggml_tensor *>(t), dst.data(), 0, nbytes);
        out_type      = t->type;
        out_row_bytes = rbytes;
        out_n_rows    = t->ne[1];
    };
    const ggml_tensor * out_t = model->output ? model->output : model->tok_embd;
    if (adapter->bigram.present) {
        shadow_gpu_table(out_t, adapter->output_raw_host, adapter->output_raw_type,
                adapter->output_row_bytes, adapter->output_n_rows);
    }
    if (model->tok_embd != out_t || adapter->output_raw_host.empty()) {
        shadow_gpu_table(model->tok_embd, adapter->tok_raw_host, adapter->tok_raw_type,
                adapter->tok_row_bytes, adapter->tok_n_rows);
    }

    LLAMA_LOG_INFO("%s: loaded FuseSpec bundle '%s' (B=%d, M_max=%d, bigram=%s, micro_verifier=%s [%dL x %dD], host_out_shadow=%.1f MiB)\n",
            __func__, path_fusespec, hp.block_size, hp.max_branches,
            adapter->bigram.present ? "yes" : "no",
            adapter->mv.present ? "yes" : "no",
            hp.mv_n_layers, hp.mv_d_model,
            (double) adapter->output_raw_host.size() / (1024.0 * 1024.0));
    return adapter;
}

void llama_fusespec_adapter_free(struct llama_fusespec_adapter * adapter) {
    delete adapter;
}

struct llama_lora_adapter * llama_fusespec_adapter_get_lora(struct llama_fusespec_adapter * adapter) {
    return adapter ? adapter->lora : nullptr;
}

bool llama_fusespec_get_cached_token_embd(
        const llama_fusespec_adapter & adapter,
        llama_token token,
        float * out_embd) {
    if (!out_embd) {
        return false;
    }
    std::vector<float> scratch;
    const float * ptr = get_cached_token_embd(adapter, token, scratch);
    if (!ptr) {
        return false;
    }
    std::memcpy(out_embd, ptr, (size_t) adapter.hparams.hidden_size * sizeof(float));
    return true;
}

llama_fusespec_top_k_row llama_fusespec_extract_top_k(
        const float * logits,
        int32_t n_vocab,
        int32_t k) {
    llama_fusespec_top_k_row out;
    if (!logits || n_vocab <= 0 || k <= 0) {
        return out;
    }
    const int32_t eff_k = std::min(k, n_vocab);

    // Maintain a compact min-heap of size eff_k in O(V log K) with zero 248K allocation,
    // and track max_l simultaneously so exp() skips negligible tail entries (< max_l - 20).
    struct cand_pair {
        float val;
        int32_t id;
    };
    auto min_cmp = [](const cand_pair & a, const cand_pair & b) {
        return a.val > b.val; // min-heap root = smallest logit among top-K
    };
    std::vector<cand_pair> heap;
    heap.reserve((size_t) eff_k);
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > max_l) max_l = lv;
        if ((int32_t) heap.size() < eff_k) {
            heap.push_back({ lv, v });
            if ((int32_t) heap.size() == eff_k) {
                std::make_heap(heap.begin(), heap.end(), min_cmp);
            }
        } else if (lv > heap.front().val) {
            std::pop_heap(heap.begin(), heap.end(), min_cmp);
            heap.back() = { lv, v };
            std::push_heap(heap.begin(), heap.end(), min_cmp);
        }
    }
    std::sort(heap.begin(), heap.end(), [](const cand_pair & a, const cand_pair & b) {
        return a.val > b.val;
    });

    // Exact top-K softmax over the retained eff_k candidates (O(K) exp calls; invariant for
    // both Bigram scoring, which uses raw cand.logits, and top-M soft embedding renormalization).
    out.ids.resize((size_t) eff_k);
    out.logits.resize((size_t) eff_k);
    out.probs.resize((size_t) eff_k);
    const float top_max = heap.empty() ? 0.0f : heap[0].val;
    double sum_exp = 0.0;
    for (int32_t i = 0; i < eff_k; ++i) {
        out.ids[(size_t) i]    = heap[(size_t) i].id;
        out.logits[(size_t) i] = heap[(size_t) i].val;
        const double e = std::exp((double) (heap[(size_t) i].val - top_max));
        out.probs[(size_t) i] = (float) e;
        sum_exp += e;
    }
    const float inv_sum = sum_exp > 0.0 ? (float) (1.0 / sum_exp) : 0.0f;
    for (int32_t i = 0; i < eff_k; ++i) {
        out.probs[(size_t) i] *= inv_sum;
    }
    return out;
}

void llama_fusespec_bigram_score_row(
        const llama_fusespec_adapter & adapter,
        const float * draft_hidden,
        const float * prev_tok_embd,
        const llama_fusespec_top_k_row & cand,
        std::vector<float> & out_scores,
        std::vector<float> & out_probs) {
    const int32_t K = (int32_t) cand.ids.size();
    out_scores.resize((size_t) K);
    out_probs.resize((size_t) K);
    if (K == 0) return;

    if (!adapter.bigram.present || !draft_hidden || !prev_tok_embd) {
        out_scores = cand.logits;
        const float max_s = *std::max_element(out_scores.begin(), out_scores.end());
        double sum = 0.0;
        for (int32_t i = 0; i < K; ++i) {
            out_probs[(size_t) i] = std::exp(out_scores[(size_t) i] - max_s);
            sum += out_probs[(size_t) i];
        }
        const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
        for (int32_t i = 0; i < K; ++i) out_probs[(size_t) i] *= inv;
        return;
    }

    const auto & bg = adapter.bigram;
    const int32_t H = adapter.hparams.hidden_size;
    const int32_t P = adapter.hparams.bigram_proj_dim;
    const int32_t M = adapter.hparams.bigram_mlp_dim;

    thread_local std::vector<float> zh, ze, zsum, h1, corr;
    zh.resize((size_t) P);
    ze.resize((size_t) P);
    zsum.resize((size_t) P);
    h1.resize((size_t) M);
    corr.resize((size_t) P);
    linear_f32(draft_hidden, bg.w_h.data(), nullptr, H, P, zh.data());
    linear_f32(prev_tok_embd, bg.w_e.data(), nullptr, H, P, ze.data());
    for (int32_t i = 0; i < P; ++i) {
        zsum[(size_t) i] = zh[(size_t) i] + ze[(size_t) i];
    }
    linear_f32(zsum.data(), bg.mlp_fc1_w.data(), bg.mlp_fc1_b.data(), P, M, h1.data());
    for (int32_t i = 0; i < M; ++i) {
        h1[(size_t) i] = silu_f(h1[(size_t) i]);
    }
    linear_f32(h1.data(), bg.mlp_fc2_w.data(), bg.mlp_fc2_b.data(), M, P, corr.data());

    // Algebraic transposition: (O_i @ W_o^T) @ corr == O_i @ (W_o^T @ corr).
    // Computing corr_h = W_o^T @ corr ONCE per slot cuts Bigram FLOPs by ~128x vs projecting all K candidates!
    const bool use_proj_cache_only = adapter.output_raw_host.empty() && !adapter.base_model && !adapter.proj_out_cache.empty();
    thread_local std::vector<float> corr_h;
    if (!use_proj_cache_only) {
        corr_h.assign((size_t) H, 0.0f);
        for (int32_t p = 0; p < P; ++p) {
            const float cp = corr[(size_t) p];
            if (cp == 0.0f) continue;
            const float * wrow = bg.w_o.data() + (size_t) p * (size_t) H;
            for (int32_t h = 0; h < H; ++h) {
                corr_h[(size_t) h] += cp * wrow[h];
            }
        }
    }

    thread_local std::vector<float> tmp_o;
    tmp_o.resize((size_t) H);
    float max_s = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < K; ++i) {
        const llama_token tok = cand.ids[(size_t) i];
        float dot = 0.0f;
        if (use_proj_cache_only) {
            auto it = adapter.proj_out_cache.find(tok);
            if (it != adapter.proj_out_cache.end() && (int32_t) it->second.size() >= P) {
                const float * po = it->second.data();
                for (int32_t p = 0; p < P; ++p) {
                    dot += po[p] * corr[(size_t) p];
                }
            }
        } else {
            const bool ok = !adapter.output_raw_host.empty()
                ? dequant_raw_host_row_f32(adapter.output_raw_host, adapter.output_raw_type,
                        adapter.output_row_bytes, adapter.output_n_rows, H, tok, tmp_o.data())
                : (adapter.base_model != nullptr && llama_fusespec_get_output_embd(adapter.base_model, tok, tmp_o.data()));
            if (ok) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                int32_t h = 0;
                for (; h + 3 < H; h += 4) {
                    d0 += tmp_o[(size_t) h + 0] * corr_h[(size_t) h + 0];
                    d1 += tmp_o[(size_t) h + 1] * corr_h[(size_t) h + 1];
                    d2 += tmp_o[(size_t) h + 2] * corr_h[(size_t) h + 2];
                    d3 += tmp_o[(size_t) h + 3] * corr_h[(size_t) h + 3];
                }
                dot = (d0 + d1) + (d2 + d3);
                for (; h < H; ++h) {
                    dot += tmp_o[(size_t) h] * corr_h[(size_t) h];
                }
            }
        }
        const float s = bg.lambda * cand.logits[(size_t) i] + dot;
        out_scores[(size_t) i] = s;
        if (s > max_s) max_s = s;
    }

    double sum = 0.0;
    for (int32_t i = 0; i < K; ++i) {
        const float e = std::exp(out_scores[(size_t) i] - max_s);
        out_probs[(size_t) i] = e;
        sum += e;
    }
    const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
    for (int32_t i = 0; i < K; ++i) {
        out_probs[(size_t) i] *= inv;
    }
}

void llama_fusespec_fuse_tap(
        const llama_fusespec_mv_weights & mv,
        const float * h_final,
        const float * h_tap0,
        int32_t H,
        float * out_fused) {
    if (!h_tap0 || mv.tap_weight == 0.0f) {
        std::memcpy(out_fused, h_final, (size_t) H * sizeof(float));
        return;
    }
    std::vector<float> normed((size_t) H);
    const float * tw = mv.tap_norm_w.empty() ? nullptr : mv.tap_norm_w.data();
    const float * tb = mv.tap_norm_b.empty() ? nullptr : mv.tap_norm_b.data();
    layer_norm_f32(h_tap0, tw, tb, H, normed.data());
    const float a0 = mv.tap_weight;
    for (int32_t i = 0; i < H; ++i) {
        out_fused[i] = h_final[i] + a0 * normed[(size_t) i];
    }
}

void llama_fusespec_micro_verify(
        const llama_fusespec_adapter & adapter,
        const float * ctx_fused_hidden,
        const float * ctx_tok_embd,
        int32_t n_ctx_rows,
        const float * draft_fused_hidden,
        const float * draft_tok_embd,
        int32_t n_draft_rows,
        std::vector<float> & out_accept_probs) {
    out_accept_probs.assign((size_t) std::max(0, n_draft_rows), 0.5f);
    if (n_draft_rows <= 0 || !adapter.mv.present) {
        return;
    }

    const auto & hp = adapter.hparams;
    const auto & mv = adapter.mv;
    const int32_t H = hp.hidden_size;
    const int32_t D = hp.mv_d_model;
    const int32_t n_heads = hp.mv_n_heads;
    const int32_t head_dim = D / n_heads;
    const int32_t F = hp.mv_ffn_dim;
    const int32_t max_pos = (int32_t) (mv.pos_embd.size() / (size_t) D);
    const int32_t eff_ctx = std::min(std::max(0, n_ctx_rows), hp.mv_ctx_window);
    const int32_t T = eff_ctx + n_draft_rows;

    // Input projection: concat([fused_hidden, tok_embd]) [2H] -> [D] + learned pos_embd.
    std::vector<float> x((size_t) T * (size_t) D, 0.0f);
    std::vector<float> cat((size_t) (2 * H));
    const int32_t ctx_start = n_ctx_rows - eff_ctx;
    for (int32_t t = 0; t < T; ++t) {
        const float * h_row = nullptr;
        const float * e_row = nullptr;
        int32_t pos_idx = 0;
        if (t < eff_ctx) {
            const int32_t c_idx = ctx_start + t;
            h_row = ctx_fused_hidden + (size_t) c_idx * (size_t) H;
            e_row = ctx_tok_embd     + (size_t) c_idx * (size_t) H;
            pos_idx = t;
        } else {
            const int32_t d_idx = t - eff_ctx;
            h_row = draft_fused_hidden + (size_t) d_idx * (size_t) H;
            e_row = draft_tok_embd     + (size_t) d_idx * (size_t) H;
            pos_idx = std::min(hp.mv_ctx_window + d_idx, max_pos - 1);
        }
        std::memcpy(cat.data(), h_row, (size_t) H * sizeof(float));
        std::memcpy(cat.data() + H, e_row, (size_t) H * sizeof(float));
        float * xt = x.data() + (size_t) t * (size_t) D;
        linear_f32(cat.data(), mv.in_proj_w.data(), mv.in_proj_b.data(), 2 * H, D, xt);
        if (pos_idx >= 0 && pos_idx < max_pos) {
            const float * pe = mv.pos_embd.data() + (size_t) pos_idx * (size_t) D;
            for (int32_t d = 0; d < D; ++d) {
                xt[d] += pe[d];
            }
        }
    }

    // 4 pre-norm causal Transformer layers
    std::vector<float> norm_buf((size_t) T * (size_t) D);
    std::vector<float> qkv((size_t) T * (size_t) (3 * D));
    std::vector<float> attn_out((size_t) T * (size_t) D);
    std::vector<float> proj_buf((size_t) D);
    std::vector<float> ffn_mid((size_t) F);
    std::vector<float> scores((size_t) T);
    const float attn_scale = 1.0f / std::sqrt((float) head_dim);

    for (const auto & ly : mv.layers) {
        // 1. Pre-norm + QKV
        for (int32_t t = 0; t < T; ++t) {
            layer_norm_f32(x.data() + (size_t) t * D, ly.attn_norm_w.data(), ly.attn_norm_b.data(),
                    D, norm_buf.data() + (size_t) t * D);
            linear_f32(norm_buf.data() + (size_t) t * D, ly.attn_qkv_w.data(), ly.attn_qkv_b.data(),
                    D, 3 * D, qkv.data() + (size_t) t * (3 * D));
        }

        // 2. Multi-head causal self-attention
        std::fill(attn_out.begin(), attn_out.end(), 0.0f);
        for (int32_t h = 0; h < n_heads; ++h) {
            const int32_t h_off = h * head_dim;
            for (int32_t t = 0; t < T; ++t) {
                const float * q_vec = qkv.data() + (size_t) t * (3 * D) + h_off;
                float max_s = -std::numeric_limits<float>::infinity();
                for (int32_t s = 0; s <= t; ++s) {
                    const float * k_vec = qkv.data() + (size_t) s * (3 * D) + D + h_off;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot += q_vec[d] * k_vec[d];
                    }
                    const float sc = dot * attn_scale;
                    scores[(size_t) s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int32_t s = 0; s <= t; ++s) {
                    const float e = std::exp(scores[(size_t) s] - max_s);
                    scores[(size_t) s] = e;
                    sum_e += e;
                }
                const float inv_e = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
                float * out_h = attn_out.data() + (size_t) t * D + h_off;
                for (int32_t s = 0; s <= t; ++s) {
                    const float w = scores[(size_t) s] * inv_e;
                    const float * v_vec = qkv.data() + (size_t) s * (3 * D) + 2 * D + h_off;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        out_h[d] += w * v_vec[d];
                    }
                }
            }
        }

        // 3. Output projection + residual + FFN pre-norm + GELU FFN + residual
        for (int32_t t = 0; t < T; ++t) {
            linear_f32(attn_out.data() + (size_t) t * D, ly.attn_out_w.data(), ly.attn_out_b.data(),
                    D, D, proj_buf.data());
            float * xt = x.data() + (size_t) t * D;
            for (int32_t d = 0; d < D; ++d) {
                xt[d] += proj_buf[(size_t) d];
            }
            layer_norm_f32(xt, ly.ffn_norm_w.data(), ly.ffn_norm_b.data(), D, norm_buf.data() + (size_t) t * D);
            linear_f32(norm_buf.data() + (size_t) t * D, ly.ffn_up_w.data(), ly.ffn_up_b.data(), D, F, ffn_mid.data());
            for (int32_t f = 0; f < F; ++f) {
                ffn_mid[(size_t) f] = gelu_f(ffn_mid[(size_t) f]);
            }
            linear_f32(ffn_mid.data(), ly.ffn_down_w.data(), ly.ffn_down_b.data(), F, D, proj_buf.data());
            for (int32_t d = 0; d < D; ++d) {
                xt[d] += proj_buf[(size_t) d];
            }
        }
    }

    // Final LayerNorm + 176 -> 1 + sigmoid on draft rows only
    for (int32_t i = 0; i < n_draft_rows; ++i) {
        const float * xt = x.data() + (size_t) (eff_ctx + i) * D;
        layer_norm_f32(xt, mv.out_norm_w.data(), mv.out_norm_b.data(), D, proj_buf.data());
        float logit = mv.out_head_b;
        for (int32_t d = 0; d < D; ++d) {
            logit += mv.out_head_w[(size_t) d] * proj_buf[(size_t) d];
        }
        out_accept_probs[(size_t) i] = sigmoid_f(logit);
    }
}

void llama_fusespec_build_soft_embd(
        const llama_fusespec_adapter & adapter,
        const llama_fusespec_top_k_row & cand,
        int32_t top_m,
        float * out_embd) {
    const int32_t H = adapter.hparams.hidden_size;
    std::fill(out_embd, out_embd + H, 0.0f);
    const int32_t m = std::min<int32_t>(top_m, (int32_t) cand.ids.size());
    if (m <= 0) {
        if ((int32_t) adapter.mask_embd.size() == H) {
            std::memcpy(out_embd, adapter.mask_embd.data(), (size_t) H * sizeof(float));
        }
        return;
    }
    double denom = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        denom += (double) std::max(0.0f, cand.probs[(size_t) i]);
    }
    if (denom <= 0.0) {
        if ((int32_t) adapter.mask_embd.size() == H) {
            std::memcpy(out_embd, adapter.mask_embd.data(), (size_t) H * sizeof(float));
        }
        return;
    }
    const float inv_d = (float) (1.0 / denom);
    std::vector<float> scratch;
    for (int32_t i = 0; i < m; ++i) {
        const float w = std::max(0.0f, cand.probs[(size_t) i]) * inv_d;
        if (w <= 0.0f) continue;
        const float * emb = get_cached_token_embd(adapter, cand.ids[(size_t) i], scratch);
        if (!emb) continue;
        for (int32_t h = 0; h < H; ++h) {
            out_embd[h] += w * emb[h];
        }
    }
}

llama_fusespec_policy_result llama_fusespec_select_prefixes_dp(
        const std::vector<float> & mv_probs,
        const std::vector<float> & draft_probs,
        int32_t m_max,
        float gamma_lat,
        bool is_reused_tail,
        float moe_token_lat_ratio,
        int32_t block_size) {
    llama_fusespec_policy_result res;
    const int32_t B = (int32_t) mv_probs.size();
    if (B <= 0 || m_max <= 0) {
        return res;
    }
    if (B == 1) {
        res.selected_k = { 1 };
        res.expected_progress = 1.0f;
        res.coverage_prob = 1.0f;
        res.objective = 2.0f - gamma_lat;
        return res;
    }

    const int32_t eff_m_max = std::min(m_max, B);

    // Eq. (19)-(20): upward-only logit-space confidence blend for fresh/full drafts;
    // conservative micro-verifier estimate alone for corrected reused tails.
    std::vector<float> v_eff((size_t) B + 1, 1.0f); // 1-indexed
    for (int32_t i = 2; i <= B; ++i) {
        const float vi = std::clamp(mv_probs[(size_t) (i - 1)], 1e-6f, 1.0f - 1e-6f);
        if (is_reused_tail || (size_t) (i - 1) >= draft_probs.size()) {
            v_eff[(size_t) i] = vi;
        } else {
            const float di = std::clamp(draft_probs[(size_t) (i - 1)], 1e-6f, 1.0f - 1e-6f);
            const float bi = sigmoid_f(0.8f * logit_f(vi) + 0.2f * logit_f(di));
            v_eff[(size_t) i] = std::max(vi, bi);
        }
    }

    // Eq. (21): survival S_k and exact stopping mass w_k = S_k - S_{k+1}
    std::vector<float> S((size_t) B + 1, 0.0f);
    std::vector<float> cumS((size_t) B + 1, 0.0f);
    std::vector<float> w((size_t) B + 1, 0.0f);
    S[1] = 1.0f;
    cumS[1] = 1.0f;
    for (int32_t k = 2; k <= B; ++k) {
        S[(size_t) k] = S[(size_t) (k - 1)] * v_eff[(size_t) k];
        cumS[(size_t) k] = cumS[(size_t) (k - 1)] + S[(size_t) k];
        w[(size_t) (k - 1)] = S[(size_t) (k - 1)] - S[(size_t) k];
    }
    w[(size_t) B] = S[(size_t) B];

    // Eq. (24): D[m][t] = max coverage choosing m prefixes from {1..t}
    const float kNegInf = -1e30f;
    const int32_t max_sub = eff_m_max - 1;
    std::vector<std::vector<float>> D((size_t) max_sub + 1, std::vector<float>((size_t) B + 1, kNegInf));
    std::vector<std::vector<uint8_t>> take((size_t) max_sub + 1, std::vector<uint8_t>((size_t) B + 1, 0));

    if (!is_reused_tail) {
        for (int32_t t = 0; t <= B; ++t) D[0][(size_t) t] = 0.0f;
        for (int32_t m = 1; m <= max_sub; ++m) {
            for (int32_t t = m; t < B; ++t) {
                const float skip = D[(size_t) m][(size_t) (t - 1)];
                const float pick = D[(size_t) (m - 1)][(size_t) (t - 1)] + w[(size_t) t];
                if (pick >= skip) {
                    D[(size_t) m][(size_t) t] = pick;
                    take[(size_t) m][(size_t) t] = 1;
                } else {
                    D[(size_t) m][(size_t) t] = skip;
                }
            }
        }
    } else {
        // Appendix D.1: corrected reused tails reserve prefix length 1 (so M >= 2 when feasible).
        if (max_sub >= 1) {
            for (int32_t t = 1; t < B; ++t) {
                D[1][(size_t) t] = w[1];
                take[1][(size_t) t] = (t == 1) ? 1 : 0;
            }
            for (int32_t m = 2; m <= max_sub; ++m) {
                for (int32_t t = m; t < B; ++t) {
                    const float skip = D[(size_t) m][(size_t) (t - 1)];
                    const float pick = D[(size_t) (m - 1)][(size_t) (t - 1)] + w[(size_t) t];
                    if (pick >= skip) {
                        D[(size_t) m][(size_t) t] = pick;
                        take[(size_t) m][(size_t) t] = 1;
                    } else {
                        D[(size_t) m][(size_t) t] = skip;
                    }
                }
            }
        } else {
            for (int32_t t = 0; t <= B; ++t) D[0][(size_t) t] = 0.0f;
        }
    }

    const int32_t m_min = (is_reused_tail && eff_m_max >= 2) ? 2 : 1;
    const int32_t k_max_min = std::min(2, B);

    float best_obj = kNegInf;
    int32_t best_M = m_min;
    int32_t best_kM = k_max_min;
    float best_prog = 0.0f;
    float best_cov  = 0.0f;

    for (int32_t M = m_min; M <= eff_m_max; ++M) {
        for (int32_t kM = std::max(k_max_min, M); kM <= B; ++kM) {
            const float sub_cov = D[(size_t) (M - 1)][(size_t) (kM - 1)];
            if (sub_cov < -1e20f) continue;
            const float prog = cumS[(size_t) kM];
            const float cov  = S[(size_t) kM] + sub_cov;
            float obj = prog + cov - gamma_lat * (float) M;
            if (moe_token_lat_ratio > 0.0f && block_size > 0) {
                // Sparse-MoE U(T)-aware throughput objective: verified tokens add full marginal
                // expert traffic while [MASK]/soft draft tokens share ~72-84% expert overlap.
                const float eff_tokens = (float) kM + 0.35f * (float) (M * block_size);
                const float rel_lat = 1.0f + moe_token_lat_ratio * std::max(0.0f, eff_tokens - 1.0f);
                obj = (prog + 0.5f * cov) / rel_lat;
            }
            if (obj > best_obj) {
                best_obj  = obj;
                best_M    = M;
                best_kM   = kM;
                best_prog = prog;
                best_cov  = cov;
            }
        }
    }

    // Backtrack selected prefixes in ascending order
    std::vector<int32_t> ks;
    ks.reserve((size_t) best_M);
    ks.push_back(best_kM);
    int32_t cur_m = best_M - 1;
    int32_t cur_t = best_kM - 1;
    while (cur_m > 0 && cur_t > 0) {
        if (is_reused_tail && cur_m == 1) {
            ks.push_back(1);
            break;
        }
        if (take[(size_t) cur_m][(size_t) cur_t]) {
            ks.push_back(cur_t);
            cur_m--;
            cur_t--;
        } else {
            cur_t--;
        }
    }
    std::sort(ks.begin(), ks.end());

    res.selected_k = std::move(ks);
    res.expected_progress = best_prog;
    res.coverage_prob     = best_cov;
    res.objective         = best_obj;
    return res;
}

void llama_fusespec_latency_calibrator::reset() {
    history.clear();
    ema_ms_per_draft = 0.0f;
    init_sum = 0.0f;
    init_count = 0;
    initialized = false;
    round_counter = 0;
}

void llama_fusespec_latency_calibrator::observe(int32_t m, float latency_ms) {
    const int32_t r = round_counter++;
    // Match against the most recent sample within 32 rounds that used a different draft count M.
    for (int i = (int) history.size() - 1; i >= 0; --i) {
        if (r - history[(size_t) i].round_id > 32) break;
        if (history[(size_t) i].m != m) {
            const float slope = (latency_ms - history[(size_t) i].latency_ms) /
                                (float) (m - history[(size_t) i].m);
            if (!initialized) {
                init_sum += slope;
                init_count++;
                if (init_count >= 4) {
                    ema_ms_per_draft = init_sum / (float) init_count;
                    initialized = true;
                }
            } else {
                ema_ms_per_draft = (7.0f / 8.0f) * ema_ms_per_draft + (1.0f / 8.0f) * slope;
            }
            break;
        }
    }
    history.push_back({ m, latency_ms, r });
    if (history.size() > 64) {
        history.erase(history.begin());
    }
}

float llama_fusespec_latency_calibrator::gamma(int32_t valid_len) const {
    if (!initialized || valid_len < 5) {
        return 0.12f;
    }
    return 0.5f * std::max(0.0f, ema_ms_per_draft);
}
