#include "llama-lastkv.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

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

static bool parse_lastkv_tensor_name(const char * name, int32_t & out_il, bool & out_is_mk) {
    // Expected: "lastkv.blk.<il>.mk" or "lastkv.blk.<il>.mv"
    if (!name || std::strncmp(name, "lastkv.blk.", 11) != 0) return false;
    const char * p = name + 11;
    char * end = nullptr;
    long il = std::strtol(p, &end, 10);
    if (end == p || !end || *end != '.') return false;
    const char * suffix = end + 1;
    if (std::strcmp(suffix, "mk") == 0) {
        out_il = int32_t(il);
        out_is_mk = true;
        return true;
    }
    if (std::strcmp(suffix, "mv") == 0) {
        out_il = int32_t(il);
        out_is_mk = false;
        return true;
    }
    return false;
}

} // namespace

llama_lastkv_adapter::~llama_lastkv_adapter() {
    for (ggml_backend_buffer_t b : buffers) {
        if (b != nullptr) ggml_backend_buffer_free(b);
    }
    buffers.clear();
    for (ggml_context * c : ggml_ctxs) {
        if (c != nullptr) ggml_free(c);
    }
    ggml_ctxs.clear();
}

std::unique_ptr<llama_lastkv_adapter> llama_lastkv_adapter::load_from_gguf(
        const std::string & path,
        int32_t n_layer,
        const std::function<ggml_backend_buffer_type_t(int32_t)> & buft_for_layer) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (meta_ctx) ggml_free(meta_ctx);
        if (gctx) gguf_free(gctx);
        throw std::runtime_error("failed to load LastKV GGUF: " + path);
    }
    struct guard_t {
        gguf_context * g;
        ggml_context * c;
        ~guard_t() {
            if (c) ggml_free(c);
            if (g) gguf_free(g);
        }
    } guard{gctx, meta_ctx};

    const int32_t donor_layer = get_kv_i32(gctx, "lastkv.donor_layer", -1);
    const int32_t window      = get_kv_i32(gctx, "lastkv.window", 128);
    if (donor_layer < 0 || donor_layer >= n_layer || window <= 0) {
        return nullptr;
    }

    auto adp = std::make_unique<llama_lastkv_adapter>();
    adp->path        = path;
    adp->version     = get_kv_u32(gctx, "lastkv.version", 1);
    adp->donor_layer = donor_layer;
    adp->window      = window;
    adp->is_consumer_mask.assign((size_t) std::max<int32_t>(0, n_layer), 0u);

    // Group `lastkv.blk.<il>.{mk,mv}` tensors by target backend buffer type (supports multi-GPU layer split!).
    struct tentry {
        int64_t       gguf_idx;
        int32_t       il;
        bool          is_mk;
        std::string   name;
        ggml_tensor * meta_t;
    };
    std::map<ggml_backend_buffer_type_t, std::vector<tentry>> by_buft;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(gctx, i);
        int32_t il = -1;
        bool is_mk = false;
        if (!parse_lastkv_tensor_name(tname, il, is_mk)) continue;
        if (il < 0 || il >= n_layer || il == donor_layer) continue;
        ggml_tensor * mt = ggml_get_tensor(meta_ctx, tname);
        if (!mt) continue;
        ggml_backend_buffer_type_t buft = buft_for_layer ? buft_for_layer(il) : nullptr;
        if (!buft) buft = ggml_backend_cpu_buffer_type();
        by_buft[buft].push_back({ i, il, is_mk, std::string(tname), mt });
    }

    if (by_buft.empty()) {
        return nullptr;
    }

    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("failed to reopen GGUF for LastKV tensor data: " + path);
    }
    struct file_guard {
        FILE * f;
        ~file_guard() { if (f) std::fclose(f); }
    } fguard{fp};

    const size_t data_offset = gguf_get_data_offset(gctx);
    std::vector<uint8_t> tmp;

    for (auto & kv : by_buft) {
        ggml_backend_buffer_type_t target_buft = kv.first;
        auto & entries = kv.second;

        ggml_init_params lparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (entries.size() + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * lctx = ggml_init(lparams);
        if (!lctx) {
            throw std::runtime_error("failed to init ggml_context for LastKV adapter");
        }
        adp->ggml_ctxs.push_back(lctx);

        std::vector<ggml_tensor *> dst_tensors;
        dst_tensors.reserve(entries.size());
        for (const auto & e : entries) {
            ggml_tensor * dt = ggml_dup_tensor(lctx, e.meta_t);
            ggml_set_name(dt, e.name.c_str());
            dst_tensors.push_back(dt);
            if (e.is_mk) adp->layers[e.il].mk = dt;
            else         adp->layers[e.il].mv = dt;
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(lctx, target_buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate backend buffer for LastKV adapter");
        }
        adp->buffers.push_back(buf);
        adp->memory_bytes += ggml_backend_buffer_get_size(buf);

        for (size_t k = 0; k < entries.size(); ++k) {
            const auto & e = entries[k];
            ggml_tensor * dt = dst_tensors[k];
            const size_t nbytes = ggml_nbytes(dt);
            const size_t off    = data_offset + gguf_get_tensor_offset(gctx, e.gguf_idx);
            tmp.resize(nbytes);
            if (std::fseek(fp, (long) off, SEEK_SET) != 0 ||
                std::fread(tmp.data(), 1, nbytes, fp) != nbytes) {
                throw std::runtime_error("failed reading LastKV tensor " + e.name + " from " + path);
            }
            ggml_backend_tensor_set(dt, tmp.data(), 0, nbytes);
        }
    }

    // Only mark layers that have BOTH mk and mv as valid consumers.
    for (auto it = adp->layers.begin(); it != adp->layers.end(); ) {
        if (it->second.mk != nullptr && it->second.mv != nullptr) {
            adp->consumer_layers.push_back(it->first);
            adp->is_consumer_mask[(size_t) it->first] = 1u;
            ++it;
        } else {
            it = adp->layers.erase(it);
        }
    }
    std::sort(adp->consumer_layers.begin(), adp->consumer_layers.end());

    if (!adp->is_valid()) {
        return nullptr;
    }
    return adp;
}
