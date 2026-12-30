#pragma once

#include "llama.h"
#include "llama-impl.h"
#include "llama-expert-io.h"
#include "llama-mmap.h"
#include "llama-arch.h"
#include "llama-hparams.h"

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <map>

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

static const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

using llama_buf_map = std::unordered_map<uint32_t, ggml_backend_buffer_t>;

struct llama_layer;

struct llama_model_loader {
    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;
    int n_skipped = 0;
    size_t size_skipped = 0;

    int64_t n_elements = 0;
    size_t  n_bytes    = 0;

    int     ncmoe      = 0;

    bool use_mmap = false;
    bool check_tensors;
    bool repack_tensors = false;
    bool fp8_w8a8 = false;
    bool use_thp = false;
    bool merge_qkv = false;
    bool merge_up_gate_exps = false;
    bool defer_experts = false;
    bool defer_ple = false;
    // Explicit --no-mmap with deferred tables: copy dense weights out, alias deferred only.
    bool defer_copy_dense = false;
    std::vector<ggml_backend_buffer_type_t> integrated_bufts;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file
        size_t   alignment;

        ggml_tensor * tensor;
        std::vector<float> nvfp4_scale;
        std::vector<float> f8_scale;
        bool mxfp4_repack = false;

        llama_tensor_weight(const llama_file * file, uint16_t idx, const char * name, const struct gguf_context * gguf_ctx, ggml_tensor * tensor, const std::vector<size_t> & tensor_ends) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx, name);
            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            alignment = gguf_get_alignment(gguf_ctx);

            if (tensor->type == GGML_TYPE_F8_E4M3) {
                const size_t end = tensor_ends[tensor_idx];
                const size_t size_f8 = ggml_nbytes(tensor);
                const size_t padded_f8 = GGML_PAD(size_f8, alignment);
                const bool matches_f8 = (end >= offs && (end - offs) >= size_f8 && (end - offs) <= padded_f8);
                if (!matches_f8) {
                    bool upgraded_mxfp8 = false;
                    const int64_t mxfp8_blck = ggml_blck_size(GGML_TYPE_MXFP8);
                    const size_t  mxfp8_ts   = ggml_type_size(GGML_TYPE_MXFP8);
                    const int64_t nrows      = ggml_nrows(tensor);
                    if (tensor->ne[0] > 0 && nrows > 0 && (tensor->ne[0] % mxfp8_blck) == 0) {
                        const size_t row_bytes_mxfp8 = ggml_row_size(GGML_TYPE_MXFP8, tensor->ne[0]);
                        if (row_bytes_mxfp8 <= SIZE_MAX / (size_t) nrows) {
                            const size_t size_mxfp8   = (size_t) nrows * row_bytes_mxfp8;
                            const size_t padded_mxfp8 = GGML_PAD(size_mxfp8, alignment);
                            if (size_mxfp8 > size_f8 && end >= offs &&
                                (end - offs) >= size_mxfp8 && (end - offs) <= padded_mxfp8) {
                                tensor->type  = GGML_TYPE_MXFP8;
                                tensor->nb[0] = mxfp8_ts;
                                tensor->nb[1] = row_bytes_mxfp8;
                                tensor->nb[2] = tensor->nb[1] * (size_t) tensor->ne[1];
                                tensor->nb[3] = tensor->nb[2] * (size_t) tensor->ne[2];
                                LLAMA_LOG_INFO("llama_model_loader: tensor '%s': detected block-scaled MXFP8 (33 B / 32 values, %zu bytes) stored under legacy type 43 -> loading as mxfp8\n",
                                        name, size_mxfp8);
                                upgraded_mxfp8 = true;
                            }
                        }
                    }
                    if (!upgraded_mxfp8) {
                        throw std::runtime_error(format("tensor '%s': type 43 is neither one-byte F8_E4M3 (expected %zu bytes, at most %zu with padding) nor block-scaled MXFP8 (stored extent %zu)",
                                    name, size_f8, padded_f8, end >= offs ? end - offs : 0));
                    }
                }
            }

            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                auto data_offset = gguf_get_data_offset(gguf_ctx);
                auto tensor_offset = gguf_get_tensor_offset(gguf_ctx, tensor_idx);
                fprintf(stderr, "Error while loading tensor %s: offs = %zu (%zu, %zu), size: %zu, file size: %zu\n", name,
                        offs, data_offset, tensor_offset, ggml_nbytes(tensor), file->size());
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", name));
            }
        }
    };
    std::vector<llama_tensor_weight> weights;
    std::vector<llama_tensor_weight> scale_weights; // the .scale and .input_scale tensors consumed at load

    std::unordered_map<std::string, struct llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context * meta = NULL;
    std::vector<ggml_context *> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);
    mutable bool arch_resolved = false;
    mutable llm_arch resolved_arch = LLM_ARCH_UNKNOWN;
    llama_expert_tensor_index expert_tensor_index;
    llama_expert_tensor_index ple_tensor_index;

    llama_model_loader(const std::string & fname, int ncmoe, bool use_mmap, bool check_tensors, bool repack_tensors, bool use_thp,
            bool merge_qkv, bool merge_up_gate_exps, bool defer_experts,
            const llama_model_kv_override * param_overrides_p,
            const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
            const std::string & ngram_fname = std::string(),
            llama_nvfp4_precision nvfp4_precision = LLAMA_NVFP4_PRECISION_AUTO,
            llama_fp8_precision fp8_precision = LLAMA_FP8_PRECISION_AUTO);

    ~llama_model_loader();

    void read_scale(const llama_tensor_weight & scale, float * dst);
    bool import_nvfp4(llama_nvfp4_precision precision);
    bool import_f8_e4m3();

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, const bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const enum llm_kv kid, T & result, const bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, const bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, const bool required = true);

    template<typename T>
    bool get_arr(const enum llm_kv kid, T & result, const bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, const bool required = true);

    template<typename T>
    bool get_key(const enum llm_kv kid, T & result, const bool required = true);

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, const bool required = true);

    template<typename T>
    bool get_key_or_arr(const enum llm_kv kid, T & result, uint32_t n, const bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    const std::string& get_arch_name() const { return arch_name; }

    enum llm_arch get_arch() const {
        if (!arch_resolved) {
            resolved_arch = llm_kv.arch;
            if ((resolved_arch == LLM_ARCH_DFLASH || resolved_arch == LLM_ARCH_DFLASH_DRAFT) &&
                    get_tensor_meta("selector_hidden.weight") != nullptr) {
                resolved_arch = LLM_ARCH_DFLASH2;
            } else if (resolved_arch == LLM_ARCH_DFLASH_DRAFT &&
                    (get_tensor_meta("blk.0.attn_q_a.weight") != nullptr ||
                     get_tensor_meta("blk.0.hc_attn_base.weight") != nullptr)) {
                resolved_arch = LLM_ARCH_DFLASH;
            }
            if (resolved_arch == LLM_ARCH_GLM5NEXT_DASHED) {
                resolved_arch = LLM_ARCH_GLM5NEXT;
            }
            arch_resolved = true;
        }
        return resolved_arch;
    }

    const char * get_tensor_name(int i) const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight * get_weight(int i) const {
        return get_weight(get_tensor_name(i));
    }

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const char * name) const;

    struct ggml_tensor * get_tensor_meta(int i) const {
        return get_tensor_meta(get_tensor_name(i));
    }

    struct ggml_tensor * create_tensor_for(struct ggml_context * ctx, const struct ggml_tensor * cur, bool duplicated);

    const struct ggml_tensor * check_tensor_dims(const std::string & name, const std::vector<int64_t> & ne, bool required) const;

    static const int TENSOR_NOT_REQUIRED = 1 << 0;
    static const int TENSOR_DUPLICATED   = 1 << 1;
    static const int TENSOR_SKIP         = 1 << 2;

    struct ggml_tensor * create_tensor(struct ggml_context * ctx, const std::string & name, const std::vector<int64_t> & ne, int flags = 0);

    struct ggml_tensor * create_tensor_as_view(struct ggml_context * ctx, struct ggml_tensor * base,
            const std::string & name, const std::vector<int64_t> & ne, size_t offset, bool required = true);

    void done_getting_tensors() const;

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr, bool use_thp = false);

    void build_expert_tensor_index(const llama_hparams & hparams);

    bool should_defer_expert_mmaps() const;

    bool has_anonymous_mapping() const;

    void drop_mmap_expert_pages() const;

    void build_ple_tensor_index();

    bool should_defer_ple_mmaps() const;

    void apply_ple_mmap_policy() const;

    // File holds deferred ranges (PLE, engram): skip prefetch and pinning for it.
    bool file_has_deferred_ple(int idx) const;

    bool ple_range_overlaps(int idx, size_t first, size_t last) const;
    bool expert_range_overlaps(int idx, size_t first, size_t last) const;

    // deferred bytes of the index inside [first, last) of file idx
    size_t ple_deferred_bytes_in(int idx, size_t first, size_t last) const;

    void get_mapping_range(size_t * first, size_t * last, void ** addr, int idx, ggml_context * ctx) const;

    // for backwards compatibility, does not support ggml-backend
    void load_data_for(struct ggml_tensor * cur) const;

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // Returns false if canceled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            struct llama_model * model,
            llama_buf_map & bufs_mmap,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    // Multi-context parallel loader: loads all GPU + host contexts concurrently when fast CUDA loading is active.
    bool load_all_data_multi(
            std::vector<std::pair<struct ggml_context *, llama_buf_map>> & ctx_bufs,
            struct llama_model * model,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

private:
    bool load_all_data_impl(
            std::vector<std::pair<struct ggml_context *, llama_buf_map *>> & ctx_items,
            struct llama_model * model,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);
};

void llm_load_arch(llama_model_loader & ml, llama_model & model);

void llm_load_hparams(llama_model_loader & ml, llama_model & model, bool ignore_vocab = false);

// Prism ternary Hadamard rotations; no-op unless the GGUF declares them
void llm_load_hadamard(llama_model_loader & ml, llama_model & model);

struct create_tensors_helper_interface {
    virtual ~create_tensors_helper_interface() = default;
    virtual bool create_tensors() = 0;
    virtual std::map<ggml_backend_buffer_type_t, ggml_context *> & get_ctx_map() = 0;
    virtual size_t get_ctx_size() const = 0;

    static std::unique_ptr<create_tensors_helper_interface> instance(llama_model_loader & ml, llama_model & model);
};
