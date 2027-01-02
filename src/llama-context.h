#pragma once
#include "llama-deepseek-v41-runtime.h"

#include "llama-impl.h"
#include "llama-cparams.h"
#include "../ggml/src/ggml-memory-budget.h"
#include "ggml-flash-kv-stream.h"
#include "ggml-gpu-expert-cache.h"
#include "llama-flash-kv-nvme-stream.h"
#include "llama-flash-kv-sparse.h"
#include "llama-sampling.h"

#include "llama-spec-features.h"
#include "llama-mhc-loop.h"

struct llama_model;
class llama_moe_cache;
struct llama_expert_prefetch_worker;
class qwen4exp_ple_sequence_state;
class qwen4exp_ple_cartridge_bank;
namespace qwen4exp_ple_storage { class row_store; class two_tier_store; }
namespace llama_flash_kv { class kv_page_store; }
struct llama_kvbits_runtime;

#include <vector>
#include <map>
#include <tuple>
#include <set>
#include <memory>

// Compact, model-specific layer-0 ridge head exported by
// expert_streaming_lab/export_route_head.py.  It remains per-context because
// the evaluation callback owns the prefetch policy.
struct llama_expert_prefetch_model {
    bool loaded = false;
    uint32_t source_layer = 0;
    uint32_t layers = 0;
    uint32_t experts = 0;
    uint32_t train_tokens = 0;
    uint32_t prediction_experts = 0;
    uint32_t prefetch_targets = 0;
    float ridge_alpha = 0.0f;
    std::vector<float> mean;
    std::vector<float> scale;
    std::vector<float> source_train;
    std::vector<float> dual_by_target;
};

struct llama_swa_window_view {
    int64_t w_view  = 0;
    int64_t win_off = 0;
    bool engaged    = false;
};

static inline llama_swa_window_view llama_swa_calc_window_view(
        int64_t n_kv, int64_t n_tokens, int64_t window, int64_t pad) {
    llama_swa_window_view result;
    if (window <= 0 || n_kv <= 0) {
        result.w_view = n_kv;
        return result;
    }

    const int64_t unpadded = window + pad + n_tokens;
    const int64_t overcovered = pad > 1 ? ((unpadded + pad - 1) / pad) * pad : unpadded;
    result.w_view  = overcovered < n_kv ? overcovered : n_kv;
    result.win_off = n_kv - result.w_view;
    result.engaged = result.w_view < n_kv;
    return result;
}

static inline llama_swa_window_view llama_swa_calc_window_view_compact(
        int64_t live, int64_t sink_rows, int64_t n_tokens, int64_t window, int64_t pad) {
    llama_swa_window_view result;
    const int64_t live_padded = pad > 1 ? ((live + pad - 1) / pad) * pad : live;

    const int64_t unpadded = window + pad + n_tokens;
    const int64_t overcovered = pad > 1 ? ((unpadded + pad - 1) / pad) * pad : unpadded;
    result.w_view  = overcovered < live_padded ? overcovered : live_padded;
    result.win_off = sink_rows + live_padded - result.w_view;
    result.engaged = true;
    return result;
}

struct llama_kv_cell {
    llama_pos pos   = -1;
    // the token stored in this cell; n-gram architectures (DeepSeek-V4.1 engram)
    // read a token's predecessors from here, which can sit in an earlier decode call
    llama_token tok = -1;
    llama_pos delta = 0;
    int64_t qwen4exp_order = -1; // token chronology, independent of rotary position
    int32_t   src   = 0; // used by recurrent state models to copy states

    std::set<llama_seq_id> seq_id;

    bool has_seq_id(const llama_seq_id & id) const {
        return seq_id.find(id) != seq_id.end();
    }

    bool is_empty() const {
        return seq_id.empty();
    }

    bool is_same_seq(const llama_kv_cell & other) const {
        return seq_id == other.seq_id;
    }
};

// ring-buffer of cached KV data
struct ggml_cuda_flash_kv_sparse_cache;
struct ggml_cuda_vmm_slab;

struct llama_kv_cache {
    // the FA kernels require padding to avoid extra runtime boundary checks
    static uint32_t get_padding(bool flash_attn) { return flash_attn ? 256u : 32u; }

    bool has_shift = false;
    // cell-index order no longer matches position order; index-based SWA attention
    // windowing must not be used
    bool cells_disordered = false;
    bool do_defrag = false;
    bool do_copy   = false;
    bool recurrent = false; // with recurrent state models, a cell can hold the state for more than one past token
    bool hybrid    = false;
    bool qwen4exp_ordered = false;
    bool v_trans   = true;  // the value tensor is transposed

    // openPangu s_l holds position-strict MoME conv state, not per-sequence recurrent slots: qnext
    // seq ops and generic serialization skip it, the openPangu state layouts carry it instead.
    bool s_l_position_strict = false;

    // standard Mamba-2 (Nemotron-H): the rolling conv window in k_l is keyed by absolute position,
    // so a cell shift would corrupt it. Set when such a cache is created.
    bool conv_state_position_strict = false;
    // row width of the rolling conv state (k-side slot); 0 when this cache has none. The
    // checkpoint shadows only rows of this width, so attention layers' K caches are skipped.
    uint32_t conv_state_width = 0;

    // Note: The value of head isn't only used to optimize searching
    // for a free KV slot. llama_decode_internal also uses it, so it
    // cannot be freely changed after a slot has been allocated.
    uint32_t head = 0;
    uint32_t size = 0;
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    std::vector<uint32_t> row_count;

    bool any_compacted() const { return !row_count.empty(); }

    uint32_t rows(int il) const {
        return row_count.empty() ? size : row_count[il];
    }

    bool is_compacted(int il) const {
        return !row_count.empty() && row_count[il] < size;
    }

    // rows [sinks|window]; row(pos) = sink_rows + pos - pos_base_swa
    // sink_rows == hparams.param_sink_number, which only the openPangu loader sets (0 elsewhere)
    uint32_t  size_swa     = 0;
    uint32_t  sink_rows    = 0;
    uint32_t  window_swa   = 0;
    uint32_t  head_swa     = 0;
    llama_pos pos_base_swa = 0;

    uint32_t live_swa() const { return head_swa - sink_rows; }

    // computed before each graph build
    uint32_t n = 0;

    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;

    std::vector<llama_kv_cell> cells;

    std::vector<struct ggml_tensor *> k_l; // per layer
    std::vector<struct ggml_tensor *> v_l;
    std::vector<struct ggml_tensor *> s_l; // per layer recurrent state storage (Qwen3Next)
    std::vector<struct ggml_tensor *> s_ssm_l; // optional separate BF16/Q8_0 SSM state matrix [ssm_state_dim, slots]
    std::vector<struct ggml_tensor *> lastkv_ring_k_l; // LastKV consumer local FP16 ring [D*Hkv, ring_stride*slots]
    std::vector<struct ggml_tensor *> lastkv_ring_v_l;
    int32_t lastkv_ring_stride = 0; // W + ring_extra (guaranteed collision-free for ubatch <= ring_extra)

    // Persistent DSA indexer-key cache. One per indexer layer, MQA single head:
    // [indexer_head_size, kv_size]. Stores architecture-specific indexer keys in their
    // scoring representation so a decoded token scores against all past indexer keys.
    // Empty unless the model has the DSA indexer.
    std::vector<struct ggml_tensor *> kr_l;

    // Pooled block keys for Qwen sparse attention: [indexer_head_size, kv_size/compress_ratio],
    // already normalized and rotated. Empty unless the model scores blocks.
    std::vector<struct ggml_tensor *> kp_l;

    // Compact raw-key tail staging buffer for streamed Qwen4Exp incremental kp_l mode:
    // holds un-pooled raw keys [qwen4exp_kp_tail_base .. kv_head) so kr_l (full kv_size)
    // is omitted on VRAM (~1.9 GiB saved at 1M) while keeping CUDA Graphs and multi-turn exact.
    std::vector<struct ggml_tensor *> kr_tail_l;
    uint32_t qwen4exp_kp_tail_base = 0;
    uint32_t qwen4exp_kp_ratio     = 0;

    // O(1) incremental fast-path metadata for contiguous single-sequence ordered KV caches:
    // when qwen4exp_identity_len > 0, cells[0 .. qwen4exp_identity_len - 1] are guaranteed
    // to be occupied exclusively by qwen4exp_identity_seq in strictly increasing order
    // ending with qwen4exp_identity_max_order, and all higher cells are empty (len == used).
    uint32_t     qwen4exp_identity_len       = 0;
    llama_seq_id qwen4exp_identity_seq       = -1;
    int64_t      qwen4exp_identity_max_order = -1;

    // O(1) incremental per-sequence chronological row index for multi-slot Qwen4Exp caches.
    // Eliminates O(N * kv.n) full-cache scans on every decode step while remaining exact
    // under seq_rm / seq_cp / seq_keep / defrag / rollback via invalidate_qwen4exp_seq_rows().
    struct qwen4exp_seq_rows_entry {
        std::vector<int32_t> rows;
        int64_t              max_order   = -1;
        bool                 is_identity = false;
    };
    mutable std::unordered_map<llama_seq_id, qwen4exp_seq_rows_entry> qwen4exp_seq_rows;
    mutable bool qwen4exp_seq_rows_valid = false;

    void invalidate_qwen4exp_seq_rows() const noexcept {
        qwen4exp_seq_rows_valid = false;
        qwen4exp_seq_rows.clear();
    }

    bool is_qwen4exp_identity(llama_seq_id seq) const {
        return qwen4exp_identity_len > 0 &&
               qwen4exp_identity_len == used &&
               used <= n &&
               used <= cells.size() &&
               seq == qwen4exp_identity_seq;
    }

    // When true, the delta_net graph builder will enable per-step SSM state saves
    bool save_per_step_ssm = false;

    // ESE Native GDN-Only Cartridge: per-sequence armed bit indicating that the next pos == 0
    // decode for seq_id must preserve the loaded recurrent SSM state instead of zeroing it.
    std::vector<uint8_t> recurrent_cartridge_seeded;

    bool should_reset_recurrent(llama_seq_id seq_id, llama_pos pos) const noexcept {
        if (pos != 0) {
            return false;
        }
        if (seq_id >= 0 && (size_t) seq_id < recurrent_cartridge_seeded.size() &&
            recurrent_cartridge_seeded[(size_t) seq_id] != 0u) {
            return false;
        }
        return true;
    }

    void set_recurrent_cartridge_seeded(llama_seq_id seq_id, bool seeded) {
        if (seq_id < 0) {
            return;
        }
        if ((size_t) seq_id >= recurrent_cartridge_seeded.size()) {
            if (!seeded) {
                return;
            }
            recurrent_cartridge_seeded.resize((size_t) seq_id + 1, 0u);
        }
        recurrent_cartridge_seeded[(size_t) seq_id] = seeded ? 1u : 0u;
    }

    void clear_all_recurrent_cartridge_seeded() noexcept {
        std::fill(recurrent_cartridge_seeded.begin(), recurrent_cartridge_seeded.end(), 0u);
    }

    std::vector<llama_split_tensor> split_k_l;
    std::vector<llama_split_tensor> split_v_l;
    std::vector<llama_split_tensor> split_s_l;

    // Per-device replicas of the MLA compressed-latent KV cache (-sm graph for DEEPSEEK2/GLM_DSA/MISTRAL4).
    std::vector<llama_split_tensor> replicated_k_l;

    // ESE FlashKV Phase 4: live layer-pipelined KV streaming state.
    // Authoritative full KV for streamed layers resides in k_l/v_l (CUDA-pinned host RAM).
    // stream.k_l[il] / stream.v_l[il] are VRAM alias headers pointing into per-device
    // 1- or 2-slot ping-pong staging buffers owned by `bufs`.
    struct flash_kv_stage_dev {
        int                   device        = -1;
        size_t                total_bytes   = 0;
        size_t                slot_stride   = 0;
        size_t                aligned_max_k = 0;
        ggml_backend_buffer_t buf           = nullptr;
    };

    struct flash_kv_stream_state {
        std::vector<int32_t> layer_device; // -1 if resident, >=0 CUDA device id if streamed
        std::vector<int32_t> layer_slot;   // 0 or 1 ping-pong slot on layer_device
        std::vector<uint8_t> layer_nvme;   // 1 if streamed layer is backed by NVMe swap ring
        std::vector<struct ggml_tensor *> k_l;
        std::vector<struct ggml_tensor *> v_l;
        std::vector<flash_kv_stage_dev> stage_devs;
        bool stage_reclaimed = false;
        // Phase 6: compact per-layer resident sparse VRAM caches (top_k_pages * page_tokens rows).
        std::vector<struct ggml_tensor *> sparse_k_l;
        std::vector<struct ggml_tensor *> sparse_v_l;
        uint32_t sparse_rows = 0;
        uint32_t sparse_pool_pages = 0;
        struct ggml_cuda_flash_kv_sparse_cache * gpu_sparse = nullptr;
        void (*gpu_sparse_destroy)(struct ggml_cuda_flash_kv_sparse_cache *) = nullptr;
        uint64_t gpu_sparse_vram_bytes = 0;
        std::unique_ptr<llama_flash_kv::sparse_page_index> sparse;
        std::unique_ptr<llama_flash_kv::nvme_live_streamer> nvme;
        uint32_t n_streamed_layers  = 0;
        uint32_t n_nvme_layers      = 0;
        uint64_t staging_vram_bytes = 0;
        uint64_t host_pinned_bytes  = 0;
        uint64_t nvme_swap_bytes    = 0;
        bool active = false;
    } stream;

    bool has_streamed_layers() const { return stream.active; }

    bool has_nvme_streamed_layers() const { return stream.active && stream.nvme != nullptr && stream.n_nvme_layers > 0; }

    bool has_gpu_sparse(int il) const {
        return stream.active && stream.gpu_sparse != nullptr && stream.sparse_rows > 0 &&
               il >= 0 && (size_t) il < stream.sparse_k_l.size() && stream.sparse_k_l[il] != nullptr;
    }

    struct ggml_tensor * sparse_k(int il) const {
        return has_gpu_sparse(il) ? stream.sparse_k_l[il] : nullptr;
    }

    struct ggml_tensor * sparse_v(int il) const {
        return has_gpu_sparse(il) && (size_t) il < stream.sparse_v_l.size() ? stream.sparse_v_l[il] : nullptr;
    }

    bool is_streamed(int il) const {
        return stream.active && il >= 0 && (size_t) il < stream.layer_device.size() && stream.layer_device[il] >= 0;
    }

    bool is_nvme_streamed(int il) const {
        return is_streamed(il) && (size_t) il < stream.layer_nvme.size() && stream.layer_nvme[il] != 0;
    }

    struct ggml_tensor * active_k(int il) const {
        return is_streamed(il) && (size_t) il < stream.k_l.size() && stream.k_l[il] != nullptr
            ? stream.k_l[il]
            : ((il >= 0 && (size_t) il < k_l.size()) ? k_l[il] : nullptr);
    }

    struct ggml_tensor * active_v(int il) const {
        return is_streamed(il) && (size_t) il < stream.v_l.size() && stream.v_l[il] != nullptr
            ? stream.v_l[il]
            : ((il >= 0 && (size_t) il < v_l.size()) ? v_l[il] : nullptr);
    }

    std::vector<struct ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    // ESE Elastic KV ("Don't worry about KV"): zero-copy CUDA VMM slabs (linear KV / indexers)
    // + GPU-direct cudaArray grow (bc5_tmu), soft-capped by GGUF + free-VRAM prescanning.
    struct elastic_tensor_backing {
        struct ggml_tensor *        tensor         = nullptr;
        int                         device         = -1;
        struct ggml_cuda_vmm_slab * vmm_slab       = nullptr;
        bool                        is_tmu         = false;
        bool                        is_1d_v        = false;
        int32_t                     layer          = -1;
        int32_t                     n_head_kv      = 1;
        int32_t                     head_dim_alloc = 0;
        uint32_t                    ratio          = 1;
        size_t                      bytes_per_row  = 0;
        size_t                      mapped_bytes   = 0;
        size_t                      reserved_bytes = 0;
    };
    bool     elastic_enabled         = false;
    uint32_t elastic_initial_size    = 0;
    uint32_t elastic_soft_limit      = 0;
    uint32_t elastic_max_size        = 0;
    uint64_t elastic_bytes_per_token = 0;
    uint64_t elastic_mapped_bytes    = 0;
    uint64_t elastic_reserved_bytes  = 0;
    uint64_t elastic_grow_count      = 0;
    double   elastic_grow_total_ms   = 0.0;
    std::vector<elastic_tensor_backing> elastic_tensors;

    size_t total_size() const {
        size_t size = 0;
        for (ggml_backend_buffer_t buf : bufs) {
            size += ggml_backend_buffer_get_size(buf);
        }
        return size;
    }

    // GPU-resident checkpoint for recurrent/hybrid speculative decoding
    struct gpu_checkpoint {
        struct sequence_snapshot {
            bool saved = false;
            bool base_saved = false;
            llama_pos n_past = 0;
            // Latest chronological output may precede max rotary position
            // after a partial shift or position compression.
            llama_pos qwen4exp_logit_pos = -1;
            llama_kv_cell cell;
            std::vector<uint8_t> cpu_data;
            size_t cpu_limit = 0;
        };
        // Fixed startup capacity: one row/snapshot per configured sequence.
        std::vector<sequence_snapshot> sequences;

        std::vector<ggml_tensor *> s_l_shadow;
        // Optional separate BF16 SSM state matrix shadow when --ssm-state-bf16 is active
        std::vector<ggml_tensor *> s_ssm_l_shadow;
        // the standard Mamba-2 layout keeps the rolling conv window in the k-side cache, so a
        // full-state checkpoint has to shadow that row as well
        std::vector<ggml_tensor *> k_l_shadow;

        std::vector<std::vector<ggml_tensor *>> split_s_l_shadow;

        // Per-step SSM state checkpoints for speculative decoding.
        std::vector<std::vector<ggml_tensor *>> per_step_ssm;

        // Per-step conv feature buffer: stores qkv_mixed features from the
        // verification forward pass so conv state can be reconstructed at any step.
        // One tensor per recurrent layer, each sized [conv_dim * max_tokens].
        //std::vector<std::vector<ggml_tensor *>> per_step_qkv;
        std::vector<std::vector<ggml_tensor *>> per_step_conv;
        // Qwen4Exp PLE checkpoint state
        std::vector<std::vector<ggml_tensor *>> per_step_ple;
        std::vector<int64_t> per_step_ple_dim;
        std::vector<int64_t> per_step_ple_offset;

        // Experimental Qwen complete-row journals, one bounded window per sequence.
        std::vector<ggml_tensor *> qwen4exp_prefix_state;
        std::vector<ggml_tensor *> qwen4exp_prefix_ssm;
        std::vector<ggml_tensor *> qwen4exp_prefix_conv;
        std::vector<ggml_tensor *> qwen4exp_prefix_ple;
        std::vector<float> qwen4exp_prefix_base_logits;
        std::vector<float> qwen4exp_prefix_logits;
        std::vector<int32_t> qwen4exp_prefix_tokens;
        std::vector<uint8_t> qwen4exp_prefix_active;
        std::vector<uint8_t> qwen4exp_prefix_argmax_only;
        llama_seq_id qwen4exp_prefix_logits_in_ctx_seq = -1;
        int32_t qwen4exp_prefix_logits_in_ctx_n = 0;

        // Zero-replay multi-slot deferred rollback logs for Qwen4Exp (-np 2..64, F32 & BF16 SSM).
        // Leaves s_l / s_ssm_l untouched at S_0 during verification and commits exact accepted steps
        // via 1 batched CUDA replay kernel per GPU (zero llama_decode replay pass, ~5x less VRAM).
        std::vector<ggml_tensor *> ms_dn_log;    // [260 * num_v_heads, ms_max_steps, n_slots] F32
        std::vector<ggml_tensor *> ms_conv_log;  // [conv_dim,          ms_max_steps, n_slots] F32
        std::vector<ggml_tensor *> ms_ple_log;   // [stream_width,      ms_max_steps, n_slots] F32 (PLE layers only)
        std::vector<struct ggml_context *> ms_ctxs;
        std::vector<ggml_backend_buffer_t> ms_bufs;
        std::vector<uint8_t> ms_deferred_active; // 0=idle, 1=armed for verify, 2=logged awaiting commit
        std::vector<int32_t> ms_deferred_tokens; // verified run length logged for each slot
        int32_t ms_max_steps = 0;
        bool ms_allocated = false;
        bool has_qwen4exp_prefix() const {
            return !qwen4exp_prefix_ssm.empty() || !qwen4exp_prefix_state.empty();
        }
        int qwen4exp_prefix_offset(llama_seq_id seq) const {
            return seq >= 0 && size_t(seq) < qwen4exp_prefix_active.size() && qwen4exp_prefix_active[seq]
                ? qwen4exp_prefix_tokens[seq] : -1;
        }

        int32_t per_step_n_tokens = 0;
        int32_t per_step_max_allocated = 0;
        int64_t per_step_ssm_state_size = 0;
        int64_t per_step_conv_state_dim = 0;
        int64_t per_step_conv_dim = 0;
        int32_t per_step_d_conv = 0;

        // DSV4 per-step compressor-state base and per-row deltas.
        std::vector<ggml_tensor *> dsv4_per_step_state;
        std::vector<ggml_tensor *> dsv4_per_step_state_shadow;
        std::vector<ggml_tensor *> dsv4_per_step_delta;
        std::vector<ggml_context *> dsv4_per_step_shadow_ctxs;
        std::vector<ggml_backend_buffer_t> dsv4_per_step_shadow_bufs;
        std::vector<int32_t> dsv4_per_step_csa_dst;
        std::vector<int32_t> dsv4_per_step_hca_dst;
        std::vector<int32_t> dsv4_per_step_lid_dst;
        std::vector<int32_t> dsv4_per_step_csa_src;
        std::vector<int32_t> dsv4_per_step_hca_src;
        std::vector<int32_t> dsv4_per_step_lid_src;
        bool dsv4_per_step_allocated = false;
        bool dsv4_per_step_saved = false;
        int32_t dsv4_per_step_max_tokens = 0;
        size_t dsv4_per_step_base_bytes = 0;
        size_t dsv4_per_step_delta_bytes = 0;

        int selected_spec_mode = -1;
        int fixed_spec_mode = LLAMA_SPEC_CKPT_NONE;
        int32_t fixed_max_tokens = 0;

        // Serialized sequence state for CPU mode
        std::vector<uint8_t> cpu_state_data;

        // Private DSV4 state snapshot used by GPU/CPU fallback modes.
        std::vector<std::vector<uint8_t>> dsv4_state_data;
        std::vector<ggml_tensor *> dsv4_state_shadow;
        std::vector<struct ggml_context *> dsv4_shadow_ctxs;
        std::vector<ggml_backend_buffer_t> dsv4_shadow_bufs;
        bool dsv4_shadow_allocated = false;
        bool dsv4_shadow_saved = false;

        // Separate storage for per-step allocations
        std::vector<struct ggml_context *>   per_step_ctxs;
        std::vector<ggml_backend_buffer_t>   per_step_bufs;

        std::vector<struct ggml_context *>   shadow_ctxs;
        std::vector<ggml_backend_buffer_t>   shadow_bufs;

        bool allocated = false;
        bool shadow_conv_only = false;

        void release_dsv4_per_step();
        void release_dsv4_snapshot();

        void release_per_step() {
            for (struct ggml_context * ctx : per_step_ctxs) {
                ggml_free(ctx);
            }
            for (ggml_backend_buffer_t buf : per_step_bufs) {
                ggml_backend_buffer_free(buf);
            }
            per_step_ctxs.clear();
            per_step_bufs.clear();
            per_step_ssm.clear();
            per_step_conv.clear();
            per_step_ple.clear();
            per_step_ple_dim.clear();
            per_step_ple_offset.clear();
            per_step_n_tokens = 0;
            per_step_max_allocated = 0;
            per_step_ssm_state_size = 0;
            per_step_conv_state_dim = 0;
            per_step_conv_dim = 0;
            per_step_d_conv = 0;
        }

        void release_shadows() {
            for (struct ggml_context * ctx : shadow_ctxs) {
                ggml_free(ctx);
            }
            shadow_ctxs.clear();
            for (ggml_backend_buffer_t buf : shadow_bufs) {
                ggml_backend_buffer_free(buf);
            }
            shadow_bufs.clear();
            s_l_shadow.clear();
            s_ssm_l_shadow.clear();
            k_l_shadow.clear();
            split_s_l_shadow.clear();
            shadow_conv_only = false;
            allocated = false;
        }

        void release_ms_deferred() {
            for (struct ggml_context * ctx : ms_ctxs) {
                ggml_free(ctx);
            }
            for (ggml_backend_buffer_t buf : ms_bufs) {
                ggml_backend_buffer_free(buf);
            }
            ms_ctxs.clear();
            ms_bufs.clear();
            ms_dn_log.clear();
            ms_conv_log.clear();
            ms_ple_log.clear();
            ms_deferred_active.clear();
            ms_deferred_tokens.clear();
            ms_max_steps = 0;
            ms_allocated = false;
        }

        void release() {
            release_dsv4_per_step();
            release_dsv4_snapshot();
            release_shadows();
            release_per_step();
            release_ms_deferred();
            sequences.clear();

            qwen4exp_prefix_state.clear();
            qwen4exp_prefix_ssm.clear();
            qwen4exp_prefix_conv.clear();
            qwen4exp_prefix_ple.clear();
            qwen4exp_prefix_base_logits.clear();
            qwen4exp_prefix_logits.clear();
            qwen4exp_prefix_tokens.clear();
            qwen4exp_prefix_active.clear();
            qwen4exp_prefix_argmax_only.clear();
            qwen4exp_prefix_logits_in_ctx_seq = -1;
            qwen4exp_prefix_logits_in_ctx_n = 0;
        }

        ~gpu_checkpoint() {
            release();
        }
    };

    gpu_checkpoint ckpt;
    std::map<llama_pos, gpu_checkpoint *> ckpt_rewind_map;
    std::vector<std::unique_ptr<gpu_checkpoint>> ckpt_rewind_pool;

    bool checkpoint_alloc_shadows(bool conv_only_shadow = false, uint32_t n_sequences = 1);
    bool checkpoint_supported() const;
    bool checkpoint_save(ggml_backend_sched_t sched, llama_seq_id seq_id);
    bool checkpoint_restore(ggml_backend_sched_t sched, llama_seq_id seq_id);
    bool checkpoint_save_batch(ggml_backend_sched_t sched, const llama_seq_id * seq_ids, int n_seqs, bool sync = false);
    bool checkpoint_restore_batch(ggml_backend_sched_t sched, const llama_seq_id * seq_ids, int n_seqs, bool sync = false);
    void checkpoint_delete(llama_seq_id seq_id = -1);
    void checkpoint_invalidate(llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // Per-step checkpoint: allocate, restore step k's full state (SSM + conv) to cache
    bool per_step_alloc(const llama_model & model, int max_tokens);
    bool per_step_restore(const llama_model & model, ggml_backend_sched_t sched, int step);

    ~llama_kv_cache() {
        if (stream.gpu_sparse && stream.gpu_sparse_destroy) {
            stream.gpu_sparse_destroy(stream.gpu_sparse);
            stream.gpu_sparse = nullptr;
        }
        for (flash_kv_stage_dev & sd : stream.stage_devs) {
            if (sd.buf) {
                ggml_backend_buffer_free(sd.buf);
                sd.buf = nullptr;
            }
        }
        stream.stage_devs.clear();
        for (struct ggml_context * ctx : ctxs) {
            ggml_free(ctx);
        }
        for (ggml_backend_buffer_t buf : bufs) {
            ggml_backend_buffer_free(buf);
        }
    }
};

struct llama_control_vector {
    std::vector<struct ggml_tensor *> tensors; // per layer
    std::vector<struct ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    // ESE Elastic KV ("Don't worry about KV"): zero-copy CUDA VMM slabs (linear KV / indexers)
    // + GPU-direct cudaArray grow (bc5_tmu), soft-capped by GGUF + free-VRAM prescanning.
    struct elastic_tensor_backing {
        struct ggml_tensor *        tensor         = nullptr;
        int                         device         = -1;
        struct ggml_cuda_vmm_slab * vmm_slab       = nullptr;
        bool                        is_tmu         = false;
        bool                        is_1d_v        = false;
        int32_t                     layer          = -1;
        int32_t                     n_head_kv      = 1;
        int32_t                     head_dim_alloc = 0;
        uint32_t                    ratio          = 1;
        size_t                      bytes_per_row  = 0;
        size_t                      mapped_bytes   = 0;
        size_t                      reserved_bytes = 0;
    };
    bool     elastic_enabled         = false;
    uint32_t elastic_initial_size    = 0;
    uint32_t elastic_soft_limit      = 0;
    uint32_t elastic_max_size        = 0;
    uint64_t elastic_bytes_per_token = 0;
    uint64_t elastic_mapped_bytes    = 0;
    uint64_t elastic_reserved_bytes  = 0;
    uint64_t elastic_grow_count      = 0;
    double   elastic_grow_total_ms   = 0.0;
    std::vector<elastic_tensor_backing> elastic_tensors;

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    struct ggml_tensor * tensor_for(int il) const {
        if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
            return nullptr;
        }
        return tensors[il];
    }

    // split mode graph: a copy of each layer's direction on every device, [il][device]
    std::vector<std::vector<struct ggml_tensor *>> dev_tensors;
    // graph currently being built (set by llm_build_context::new_graph_custom), used by apply_to
    struct ggml_cgraph * graph = nullptr;

    struct ggml_tensor * apply_to(struct ggml_context * ctx, struct ggml_tensor * cur, int  il) const {
        ggml_tensor * layer_dir = tensor_for(il);
        if (layer_dir == nullptr) {
            return cur;
        }
        if (ggml_tensor * res = apply_to_reduce(ctx, cur, il)) {
            return res;
        }
        return ggml_add(ctx, cur, layer_dir);
    }

    struct ggml_tensor * apply_to_device(struct ggml_context * ctx, struct ggml_tensor * cur, int il, int id) const;
    struct ggml_tensor * apply_to_reduce(struct ggml_context * ctx, struct ggml_tensor * cur, int il) const;

    ~llama_control_vector() {
        for (struct ggml_context * ctx : ctxs) {
            ggml_free(ctx);
        }
        for (ggml_backend_buffer_t buf : bufs) {
            ggml_backend_buffer_free(buf);
        }
    }
};

struct llama_context {

    struct periodic_tg_completion_state {
        bool pending = false;

        void arm(bool eligible, bool submitted) {
            pending |= eligible && submitted;
        }

        bool consume(bool synchronization_eligible) {
            const bool completed = pending && synchronization_eligible;
            pending = false;
            return completed;
        }
    };

    llama_context(const llama_model & model);

    ~llama_context();

    const struct llama_model & model;
    std::unique_ptr<deepseek_v41::runtime_state> dsv41_runtime;
    uint32_t dsv41_spec_max_tokens = 0;
    std::map<uint32_t, ggml_tensor *> dsv41_row_inputs;

    struct llama_cparams        cparams;
    // CUDA-visible device order; graph arenas and all this context's pools
    // retain their own references to each shared physical admission ledger.
    std::vector<ggml_memory_budget_t> compute_budgets;
    // Immutable load-time ceiling. cparams.n_ctx is the active graph/KV
    // geometry and may change after a committed runtime KV transaction.
    uint32_t                    n_ctx_max = 0;
    struct llama_sampling       sampling;
    struct llama_kv_cache       kv_self;
    llama_kv_cache_transaction_t kv_cache_transaction = nullptr;
    struct llama_context      * mtp_target_ctx   = nullptr;
    struct llama_control_vector cvec;

    std::vector<float> scale_data;

    std::unordered_map<struct llama_lora_adapter *, float> lora_adapters;

    std::vector<ggml_backend_t> backends;
    std::unique_ptr<llama_moe_cache> moe_cache;
    std::unique_ptr<llama_flash_kv::kv_page_store> flash_kv;
#ifdef GGML_USE_METAL
    ggml_backend_t backend_metal = nullptr;
#endif
    ggml_backend_t backend_cpu = nullptr;

    bool has_evaluated_once = false;

    int64_t t_start_us;
    int64_t t_load_us;
    int64_t t_p_eval_us = 0;
    int64_t t_eval_us   = 0;

    int64_t t_compute_start_us = 0;
    int64_t n_queued_tokens = 0;
    periodic_tg_completion_state periodic_tg_completion;

    int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    int32_t n_eval   = 0; // number of eval calls

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_t buf_output = nullptr;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    size_t  logits_size = 0; // capacity (of floats) for logits
    float * logits      = nullptr;

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers
    size_t  output_size = 0; // capacity (of tokens positions) for the output buffers
    int32_t n_outputs   = 0; // number of actually-used outputs in the current ubatch or last logical batch
    int32_t n_outputs_embd = 0; // number of embedding rows produced for the current logical batch

    bool logits_all = false;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    size_t  embd_size = 0; // capacity (of floats) for embeddings
    float * embd      = nullptr;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // whether we are computing encoder output or decoder output
    bool is_encoding = false;

    // output of the encoder part of the encoder-decoder models
    std::vector<float> embd_enc;
    std::vector<std::set<llama_seq_id>> seq_ids_enc;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;
    ggml_backend_sched_t sched = nullptr;

    static bool sched_copy_moe_cache(ggml_backend_t backend, const ggml_tensor * src,
            ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_copy_phase phase, void * user_data);
    static size_t sched_copy_moe_cache_expert_range(ggml_backend_t backend, const ggml_tensor * src,
            ggml_tensor * dst, int32_t first_expert, size_t max_experts, int64_t n_tokens, void * user_data);

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    // Lab-only page-cache prefetch hook.  When LLAMA_EXPERT_PREFETCH=1 is
    // supplied, llama.cpp observes the router's selected experts and issues a
    // bounded MADV_WILLNEED for the corresponding mmap slices.  The original
    // callback is retained so instrumentation clients keep working.
    ggml_backend_sched_eval_callback cb_eval_user = nullptr;
    void * cb_eval_user_data = nullptr;
    bool expert_prefetch_enabled = false;
    bool expert_prefetch_current_route = false;
    bool expert_prefetch_predictor = false;
    // Extra logit-ranked experts per CPU-MoE layer beyond the fired top-k
    // (LLAMA_EXPERT_PREFETCH_TAIL). Lab-measured: the real router tail covers
    // ~19-21% of the future experts that history-based reuse misses.
    int32_t expert_prefetch_tail = 0;
    llama_expert_prefetch_model expert_prefetch_model;
    std::unique_ptr<llama_expert_prefetch_worker> expert_prefetch_worker;
    uint64_t expert_prefetch_callbacks = 0;
    std::atomic<uint64_t> expert_prefetch_slices{0};
    std::atomic<uint64_t> expert_prefetch_bytes{0};
    uint64_t expert_prefetch_failures = 0;
    uint64_t expert_prefetch_tail_slices = 0;
    uint64_t expert_prefetch_prediction_requests = 0;
    uint64_t expert_prefetch_prediction_actuals = 0;
    uint64_t expert_prefetch_prediction_matches = 0;
    std::vector<std::vector<int32_t>> expert_prefetch_predictions;

    const float * draft_input_hidden_state = nullptr;
    size_t draft_input_hidden_state_n_floats = 0;
    std::vector<float> draft_input_hidden_state_owned;

    struct dflash_runtime {
        struct target_window_state {
            const float * features = nullptr;
            size_t features_n_floats = 0;
            int32_t features_n_rows = 0;
            const float * append_features = nullptr;
            size_t append_features_n_floats = 0;
            int32_t append_features_n_rows = 0;
            const llama_pos * positions = nullptr;
            size_t positions_n = 0;
            uint64_t version = 0;
            int32_t keep_rows = 0;
            int32_t append_rows = 0;
            bool replace = false;
            std::vector<float> features_owned;
            std::vector<float> append_features_owned;
            std::vector<llama_pos> positions_owned;
            std::vector<float> features_padded;
            std::vector<llama_pos> pos_ctx_data;
            std::vector<float> kq_mask_data;
            std::vector<float> kq_mask_swa_data;
        };

        struct kv_runtime_state {
            std::vector<struct ggml_tensor *> k_ctx_cache;
            std::vector<struct ggml_tensor *> v_ctx_cache;
            struct ggml_context * cache_ctx = nullptr;
            std::vector<ggml_backend_buffer_t> cache_bufs;
            std::vector<llama_pos> cache_pos;
            std::vector<uint8_t> cache_slot_valid;
            int32_t cache_write_pos = 0;
            int32_t cache_n_filled = 0;
            int32_t cache_update_rows = 0;
            int32_t cache_reserved_rows = 0;
            int32_t cache_view_write_pos = 0;
            int32_t cache_view_n_filled = 0;
            uint64_t cache_applied_window_version = 0;
            bool cache_valid = false;
            bool cache_view_valid = false;
            std::vector<uint8_t> cache_compute_meta;
            ggml_backend_sched_t cache_sched = nullptr;
            ggml_cgraph * cache_graph = nullptr;
            int32_t cache_graph_rows = 0;
            int32_t cache_graph_write_pos = 0;
            struct ggml_tensor * cache_input_target_features = nullptr;
            struct ggml_tensor * cache_input_pos_ctx = nullptr;
            struct ggml_tensor * cache_input_rows = nullptr;
            struct ggml_tensor * kq_mask_tensor = nullptr;
            struct ggml_tensor * kq_mask_swa_tensor = nullptr;
            struct ggml_tensor * draft_tail_rows_tensor = nullptr;
        };

        struct capture_state {
            std::vector<int32_t> layer_ids;
            std::vector<std::vector<float>> layer_rows;
            struct capture_chunk {
                int32_t row_offset = 0;
                int32_t row_count = 0;
                size_t byte_offset = 0;
                ggml_type type = GGML_TYPE_COUNT;
            };
            std::vector<std::vector<capture_chunk>> layer_chunks;
            std::vector<int32_t> layer_rows_written;
            int32_t row_count = 0;
            int32_t row_width = 0;
            int32_t expected_rows = 0;
            uint64_t capture_batch_id = 0;
            std::vector<uint64_t> layer_seen_batch_id;
            bool readback_pending = false;
            bool invalid = false;
            ggml_backend_sched_eval_callback prev_cb_eval = nullptr;
            void * prev_cb_eval_user_data = nullptr;
        };

        struct input_state {
            struct ggml_tensor * target_features = nullptr; // F32 [n_target_features, cross_ctx]
            struct ggml_tensor * pos_ctx = nullptr;         // I32 [cross_ctx]
            struct ggml_tensor * kq_mask = nullptr;         // F32 [cross_ctx + n_batch, GGML_PAD(n_batch)]
            struct ggml_tensor * kq_mask_swa = nullptr;     // F32 [cross_ctx + n_batch, GGML_PAD(n_batch)]
        };

        target_window_state target;
        kv_runtime_state kv;
        std::unique_ptr<capture_state> capture;
        std::vector<float> feature_view_buffer;
        input_state inputs;
        int32_t visible_cross_ctx = 0;
        bool dspark = false;
        bool want_dspark_logits = false;

        std::vector<llama_token> draft_tokens;
        struct ggml_tensor * draft_tokens_tensor = nullptr;
        struct ggml_tensor * draft_lattice_tensor = nullptr;
        struct ggml_tensor * draft_lattice_ids_tensor = nullptr;
        std::vector<float> draft_lattice;
        std::vector<int32_t> draft_lattice_ids;
        int32_t draft_lattice_top_k = 0;
    };
    dflash_runtime dflash;
    using dflash_capture_state = dflash_runtime::capture_state;

    struct dsv4_runtime {
        static constexpr uint32_t CSA_RATIO = 4;
        static constexpr uint32_t HCA_RATIO = 128;

        struct slot_info {
            int32_t s0 = 0;
            int32_t s1 = 0;
            std::vector<llama_seq_id> strm;
            std::vector<std::vector<uint32_t>> idxs;

            void resize(size_t n) {
                strm.resize(n);
                idxs.resize(n);
            }

            size_t size() const {
                GGML_ASSERT(strm.size() == idxs.size());
                if (idxs.empty()) {
                    return 0;
                }

                return idxs[0].size();
            }

            size_t n_stream() const {
                GGML_ASSERT(strm.size() == idxs.size());
                return strm.size();
            }

            bool empty() const {
                return idxs.empty();
            }
        };

        struct raw_context {
            std::vector<int32_t> write_src_idxs;
            std::vector<int32_t> write_dst_idxs;
            std::vector<int32_t> read_dst_idxs;
            std::vector<int32_t> write_counts;
            std::vector<int32_t> read_counts;
            slot_info sinfo_write;
            slot_info sinfo_read;
            int64_t graph_n_stream = 1;
            int64_t n_kv = 0;
        };

        struct comp_context {
            slot_info sinfo;
            int64_t graph_n_stream = 1;
            int64_t n_kv = 0;
        };

        struct comp_plan {
            std::vector<int32_t> state_pos;
            std::vector<int32_t> state_delta_src_idxs;
            std::vector<int32_t> state_delta_dst_idxs;
            std::vector<int32_t> state_persist_src_idxs;
            std::vector<int32_t> state_persist_dst_idxs;
            std::vector<int32_t> state_read_idxs;
            std::vector<int64_t> state_write_idxs;
            std::vector<int64_t> state_write_idxs_lid;
            std::vector<int32_t> state_write_pos;
            std::vector<int32_t> n_visible;
            int64_t n_stream = 1;
            int64_t n_kv = 0;
        };

        struct comp_inputs {
            struct ggml_tensor * state_pos = nullptr;
            struct ggml_tensor * state_persist_src_idxs = nullptr;
            struct ggml_tensor * state_persist_dst_idxs = nullptr;
            struct ggml_tensor * state_read_idxs = nullptr;
            struct ggml_tensor * state_write_idxs = nullptr;
            struct ggml_tensor * state_write_idxs_lid = nullptr;
            struct ggml_tensor * cand_pin = nullptr;
            struct ggml_tensor * state_write_pos = nullptr;
            struct ggml_tensor * kq_mask = nullptr;
            struct ggml_tensor * n_visible = nullptr;
        };

        struct storage {
            std::vector<struct ggml_tensor *> csa_k;
            std::vector<struct ggml_tensor *> hca_k;
            std::vector<struct ggml_tensor *> lid_k;

            std::vector<struct ggml_tensor *> csa_state_kv;
            std::vector<struct ggml_tensor *> csa_state_score;
            std::vector<struct ggml_tensor *> hca_state_kv;
            std::vector<struct ggml_tensor *> hca_state_score;
            std::vector<struct ggml_tensor *> lid_state_kv;
            std::vector<struct ggml_tensor *> lid_state_score;

            struct ggml_tensor * cand_topk = nullptr;

            struct ggml_context * cache_ctx = nullptr;
            std::vector<ggml_backend_buffer_t> cache_bufs;
            uint32_t n_stream = 1;
        };

        struct input_state {
            struct ggml_tensor * raw_k_write_src_idxs = nullptr;
            struct ggml_tensor * raw_k_write_idxs = nullptr;
            struct ggml_tensor * raw_k_read_idxs = nullptr;
            comp_inputs csa;
            comp_inputs hca;
            comp_inputs lid;
        };

        storage cache;
        input_state inputs;
        raw_context raw;
        comp_context csa_ctx;
        comp_context hca_ctx;
        comp_context lid_ctx;
        comp_plan csa_plan;
        comp_plan hca_plan;
        comp_plan lid_plan;
        // compressor state ring -> per-token state rows of the current graph (per-step checkpoint capture)
        std::map<const ggml_tensor *, ggml_tensor *> capture_rows;
        // compressor state rings the current graph persists into
        std::set<const ggml_tensor *> persisted_rings;

        // the indexer top-k an index source picked, reused by its stream; one graph build only
        struct ggml_tensor * top_k_a = nullptr;
        struct ggml_tensor * top_k_b = nullptr;
    };
    dsv4_runtime dsv4;

    // input tensors
    struct ggml_tensor * inp_tokens = nullptr;      // I32 [n_batch]
    std::vector<struct ggml_tensor *> inp_engram_rows; // I32 [n_cols*n_batch], one per engram layer
    std::vector<struct ggml_tensor *> inp_engram_gate_ids; // I32 [hc]: 0..hc-1, dequantizes the gate scales via get_rows
    struct ggml_tensor * inp_engram_gate_mask = nullptr; // F32 [n_batch]: 0 at image tokens (engram gate shut), 1 elsewhere
    struct ggml_tensor * inp_embd = nullptr;        // F32 [n_embd, n_batch]
    struct ggml_tensor * inp_pos = nullptr;         // I32 [n_batch]
    struct ggml_tensor * inp_out_ids = nullptr;     // I32 [n_outputs]
    struct ggml_tensor * inp_KQ_mask = nullptr;     // F32 [kv_size, n_batch]
    struct ggml_tensor * inp_KQ_mask_swa = nullptr; // F32 [kv_size, n_batch]
    struct ggml_tensor * inp_KQ_mask_swa_win = nullptr; // F32 [SWA W_view, n_batch]
    struct ggml_tensor * inp_KQ_mask_flash_kv_sparse = nullptr; // F16/F32 [sparse_n_kv, pad(1)]
    int32_t flash_kv_sparse_valid_end = 0;
    struct ggml_tensor * inp_KQ_mask_flash_kv_sparse_host = nullptr; // F16/F32 [host_sparse_n_kv, pad(1)] (hybrid RAM+NVMe)
    int32_t flash_kv_sparse_host_valid_end = 0;
    int32_t flash_kv_sparse_prefix_checked = -1; // -1 unchecked, 0 invalid, 1 contiguous single-seq
    bool flash_kv_sparse_mask_initialized = false;
    int64_t flash_kv_sparse_mask_last_valid_end = -1;
    std::vector<ggml_fp16_t> flash_kv_sparse_mask_f16;
    std::vector<float> flash_kv_sparse_mask_f32;
    struct ggml_tensor * inp_K_shift = nullptr;     // I32 [kv_size]
    struct ggml_tensor * inp_mean = nullptr;        // F32 [n_batch, n_batch]
    struct ggml_tensor * inp_cls = nullptr;         // I32 [n_batch]
    struct ggml_tensor * inp_s_copy = nullptr;      // I32 [kv_size]
    struct ggml_tensor * inp_s_mask = nullptr;      // F32 [1, n_kv]
    struct ggml_tensor * inp_s_seq = nullptr;       // I32 [n_kv, n_batch]
    struct ggml_tensor * inp_s_seq_qnext = nullptr; // I32 [1, n_batch]
    struct ggml_tensor * inp_delta_net_seq_ids = nullptr; // I32 [n_batch] (slot | (reset ? 0x40000000 : 0))
    struct ggml_tensor * inp_delta_net_runs = nullptr;    // I32 [3 * n_runs] ({tok_start, tok_len, raw_seq})
    struct ggml_tensor * inp_swarm_slot = nullptr;        // I32 [n_batch] (0 for slot 0, 1..63 Walsh-Hadamard row for slots >= 1)
    struct ggml_tensor * inp_swarm_wh   = nullptr;        // F32 [n_expert, 64 * 8] (zero-mean orthogonal Walsh-Hadamard router bias)
    struct ggml_tensor * inp_ssm_ids = nullptr;     // I32 [n_seqs] — ssm_scan source state ids (Mamba-2 / Nemotron-H)
    struct ggml_tensor * inp_ple_rows = nullptr; // I32 [ple_n_heads * n_batch], qwen4exp n-gram rows
    struct ggml_tensor * inp_pos_bucket = nullptr;    // I32 [n_batch|n_kv, n_batch]
    struct ggml_tensor * inp_rel_pos = nullptr;       // I32 [n_kv, n_batch] inkling2 relative distances
    struct ggml_tensor * inp_rel_pos_swa = nullptr;   // I32 [n_kv, n_batch] same, clamped to the sliding window
    struct ggml_tensor * inp_pos_f32 = nullptr;       // F32 [n_batch] positions of the tokens, for the log-scaled positions
    struct ggml_tensor * inp_embd_enc = nullptr;      // F32 [n_embd, n_outputs_enc]
    struct ggml_tensor * inp_KQ_mask_cross = nullptr; // F32 [n_outputs_enc, n_batch]
    struct ggml_tensor * inp_scale = nullptr; // F32 [n_tokens]
    struct ggml_tensor * inp_mtp_states = nullptr;
    struct ggml_tensor * inp_mtp_carry = nullptr; // F32 [n_embd, nextn-1] per-head hidden at the last committed position
    struct ggml_tensor * inp_dsa_sink = nullptr; // F32 [n_kv, n_tokens] per-sequence attention-sink boost for DSA indexer top-k
    struct ggml_tensor * inp_kpool_cells     = nullptr; // I32 [kpool*n_pool] cell index of each pool member (pool b, member j at [b*kpool+j])
    struct ggml_tensor * inp_kpool_pos       = nullptr; // I32 [n_pool] first-member token position of each pool (b*kpool), for indexer RoPE
    struct ggml_tensor * inp_kpool_bias      = nullptr; // F32 [n_pool, n_tokens] 0 if pool complete & visible to query, else -inf
    struct ggml_tensor * inp_kpool_tail      = nullptr; // I32 [kpool-1, n_tokens] trailing incomplete pool cells (null when kpool==1)
    struct ggml_tensor * inp_kpool_ape_slots = nullptr; // I32 [kpool] identity [0..kpool-1], gathers the ape rows in order
    struct ggml_tensor * inp_msa_cells       = nullptr; // I32 [n_kv] identity, MiniMax-M3 expands selected blocks to cells with it
    struct ggml_tensor * inp_msa_bias        = nullptr; // F32 [n_blocks, 1, n_tokens] forces each query's own block into the selection
    // Latest completed output for each Qwen sequence, separate from global batch outputs.
    std::vector<float> qwen4exp_last_logits;
    std::vector<llama_pos> qwen4exp_last_logit_pos;
    llama_seq_id qwen4exp_last_logits_deferred_seq = -1;
    int32_t qwen4exp_last_logits_deferred_row = 0;
    struct ggml_tensor * inp_qwen4exp_prefix_columns = nullptr; // I32 fixed PLE prefix gather indices
    struct ggml_tensor * inp_qwen4exp_ple = nullptr; // F32 [n_embd, n_tokens] staged 16x160 PLE rows
    struct ggml_tensor * inp_qwen4exp_qsa_tail = nullptr; // I32 [compress_ratio-1, n_tokens]
    struct ggml_tensor * inp_qwen4exp_qsa_tail_enabled = nullptr; // F32 [1, n_tokens]
    struct ggml_tensor * inp_qwen4exp_qsa_block_pos = nullptr; // I32 [complete_blocks]
    struct ggml_tensor * inp_qwen4exp_qsa_block_end = nullptr; // I32 [complete_blocks]
    struct ggml_tensor * inp_qwen4exp_qsa_block_map = nullptr; // I32 [ratio, complete_blocks]

    struct qwen4exp_attention_input {
        llama_seq_id sequence = 0;
        int32_t first_query = 0;
        int32_t query_count = 0;
        int32_t key_count = 0;
        bool identity_order = false;
        bool uses_identity_order = false;
        bool use_compact_mask = false;
        bool direct_phys_kv_idx = false;
        int32_t phys_kv_idx_cols = 0;
        std::vector<int32_t> physical_rows;
        ggml_tensor * rows = nullptr; // I32 [key_count, KV heads]
        ggml_tensor * phys_kv_idx = nullptr; // I32 [phys_kv_idx_cols, query_count] direct physical KV rows (or -1)
        ggml_tensor * causal_mask = nullptr;
        ggml_tensor * n_visible = nullptr;        // I32 [1, pad(query_count)]
        ggml_tensor * n_visible_blocks = nullptr; // I32 [1, query_count]
        ggml_tensor * block_mask = nullptr;
        ggml_tensor * block_pos = nullptr;
        ggml_tensor * block_end = nullptr;
        ggml_tensor * block_map = nullptr;
        ggml_tensor * tail = nullptr;
        ggml_tensor * tail_enabled = nullptr;
        std::vector<ggml_tensor *> layer_masks;
        std::vector<ggml_tensor *> layer_kv_idx;
        std::vector<uint8_t>       layer_kv_idx_is_physical;
    };
    std::vector<qwen4exp_attention_input> qwen4exp_attention_inputs;
    struct ggml_tensor * inp_qwen4exp_phys_kv_idx = nullptr; // I32 [K_sel, n_tokens] batched direct physical KV rows
    struct ggml_tensor * inp_lastkv_ring_dst      = nullptr; // I32 [n_tokens] ring write slot = seq*R + (pos % R)
    struct ggml_tensor * inp_lastkv_loc_idx       = nullptr; // I32 [W, n_tokens] local ring read slots (-1 pad)
    struct ggml_tensor * inp_lastkv_don_idx       = nullptr; // I32 [don_cols, n_tokens] donor L27 physical rows (-1 pad)
    int64_t              lastkv_don_cols          = 0;

    // Qwen sparse attention: everything that depends on cache layout is computed on the host,
    // so the graph only gathers, pools and scores. One entry per distinct compress ratio.
    struct qsa_input {
        int32_t ratio    = 0;
        struct ggml_tensor * cell_blk  = nullptr; // I32 [n_kv]           block each cell belongs to
        struct ggml_tensor * bias      = nullptr; // F32 [n_kv, n_tokens] causal mask plus the tail boost
        // only the blocks this ubatch writes into are pooled again; the rest are read from kp_l
        struct ggml_tensor * win_blocks = nullptr; // I32 [n_win]         which block each entry rebuilds
        struct ggml_tensor * win_cells  = nullptr; // I32 [ratio*n_win]   member cells of those blocks
        struct ggml_tensor * win_pos    = nullptr; // I32 [4*n_win]       mrope position of those blocks
        struct ggml_tensor * head_w     = nullptr; // F32 [n_idx_h, n_tokens] all ones; the head sum is unweighted
        struct ggml_tensor * cut_mask   = nullptr;
    };
    std::vector<qsa_input> inp_qsa;

    // the pooled block keys no longer match the raw indexer keys and the next built graph must
    // pool every block; set on state restore and defrag, cleared by that graph's host fill
    bool qsa_pooled_stale = false;

    // Pending commit state for incremental Qwen4Exp kp_l pooling (applied on graph success).
    uint32_t qwen4exp_kp_pending_tail_base = 0;
    bool     qwen4exp_kp_pending_commit    = false;
    bool     qwen4exp_kp_graph_non_sparse  = false;

    // token at each position of a sequence, read by the PLE n-gram hash
    std::map<llama_seq_id, std::vector<llama_token>> ple_hist;

    // per-graph memo of Hadamard-rotated activations (prism.hadamard folded weights):
    // several folded weights consume the same input activation; rotate it once per graph.
    // Keyed by content (signs tensor + transform params), not by the per-weight transform
    // pointer, so weights sharing one rotation reuse a single rotated tensor.
    std::map<std::tuple<const struct ggml_tensor *, const struct ggml_tensor *, int64_t, int64_t, int64_t, int64_t>, struct ggml_tensor *> hadamard_memo;

    struct swa_window_view_state {
        bool active       = false;
        bool compacted    = false;
        int32_t n_kv      = 0;
        int32_t n_tokens  = 0;
        uint32_t window   = 0;
        uint32_t pad      = 0;
        int64_t w_view    = 0;
        int64_t win_off   = 0;
    } swa_window_view;

    // keep slice chosen by the builder for this ubatch, read by the capture row accounting
    struct dsv41_replay_state {
        bool    active       = false;
        bool    skip_decoder = false;
        int64_t keep         = 0;
    } dsv41_replay;

    // multi-head MTP chaining state: head k's output row at the last committed position,
    // written back after each warmup/update decode and fed into the next MTP graph through
    // inp_mtp_carry (zeroed when a prompt warmup restarts from position 0). The readback is
    // issued async after compute; mtp_carry_pending marks a copy that must be synchronized
    // before the host buffer is read or resized.
    std::vector<float> mtp_carry;
    bool mtp_carry_pending = false;

    std::vector<uint8_t> swa_compact_buf;

    ggml_backend_t ggml_backend_by_name(const char * name);

    struct Prev;
    std::unique_ptr<Prev> prev;
    std::unique_ptr<Prev> prev_mtp;
    bool active_expert_decode = false;
    int32_t mtp_step_idx = 0;
    int32_t mtp_n_heads = 0;
    bool mtp_argmax_only = false;
    bool mtp_argmax_valid = false;
    bool mtp_argmax_has_prob = false;
    bool mtp_argmax_synced = false;
    int32_t mtp_argmax_token = 0;
    int32_t mtp_argmax_pair[2] = {0, 0};
    int32_t mtp_argmax_n_outputs = 0;
    std::vector<int32_t> mtp_argmax_pairs;
    float mtp_argmax_prob = 1.0f;
    struct ggml_tensor * mtp_argmax_tensor = nullptr;
    bool target_argmax_only = false;
    bool target_argmax_valid = false;
    bool target_argmax_synced = false;
    std::vector<int32_t> target_argmax_tokens;
    struct ggml_tensor * target_argmax_tensor = nullptr;
    // FuseSpec (arXiv:2612.37709) per-pass execution state & graph outputs.
    struct fusespec_state {
        llama_fusespec_pass pass = {};
        uint32_t last_kv_head = 0;
        int32_t  last_n_tokens = 0;
        int32_t  last_n_verify = 0;
        struct ggml_tensor * inp_draft_embd = nullptr;      // F32 [n_embd, n_draft]
        struct ggml_tensor * tap0_tensor = nullptr;         // F32 [n_embd, n_tokens]
        struct ggml_tensor * final_hidden_tensor = nullptr; // F32 [n_embd, n_outputs]
        std::vector<float> tap0_host;
        std::vector<float> final_hidden_host;
        int32_t tap0_rows = 0;
        int32_t tap0_embd = 0;
        int32_t final_hidden_rows = 0;
        int32_t final_hidden_embd = 0;
    } fusespec;
    // ESE v2.3.0 R3 FutureRelay: pinned host relay buffer [0..1]=mtp_argmax, [2..2050]=target_argmax
    // so ggml_backend_tensor_get_async executes as a true zero-stall async D2H DMA!
    static constexpr size_t FUTURE_RELAY_MAX_TARGETS = 2048u;
    static constexpr size_t FUTURE_RELAY_TOTAL_INTS  = FUTURE_RELAY_MAX_TARGETS + 8u;
    ggml_backend_buffer_t future_relay_buf = nullptr;
    int32_t * future_relay_ptr = nullptr;
    // Cached static Walsh-Hadamard swarm diversity matrix upload state
    const void * swarm_wh_uploaded_ptr = nullptr;
    int64_t      swarm_wh_uploaded_n_exp = 0;
    float        swarm_wh_uploaded_val = 0.0f;
    std::vector<uint8_t> qwen4exp_last_logits_argmax_only;

    void reset_scheduler();
    bool can_reuse_graph(const llama_batch & u_batch, uint64_t seq_fingerprint, uint64_t model_state_hash);
    bool implicit_causal_mask_eligible(const llama_kv_cache & kv, const llama_batch * batch,
            int64_t n_kv, bool causal, bool worst_case) const;

    struct CacheCopy {
        ggml_tensor * cpy = nullptr;
        size_t        step = 0;
    };
    std::vector<CacheCopy> cache_copies;
    // GLM-DSA lightning indexer: the indexer-key cache (kr_l) write is a separate ggml_cpy that
    // the K/V cache_copies fixup does NOT cover. Under graph reuse (FA pads KV to 256, so n_kv
    // stays constant across consecutive decode ubatches and the graph IS reused) its view_offs
    // would stay baked at the first ubatch's kv_head, scattering this ubatch's indexer keys to a
    // stale slot. Later ubatches never populate their own recent index-key cells (those cells read
    // uninitialized -> wrong block-max-pool/top-k -> degraded/NaN sparse-FA decode). Register the
    // kr_l cpy per layer here and patch its offset in update_cache_copies(), exactly like K/V.
    std::vector<CacheCopy> dsa_cache_copies;
    // Host-side position/token history needed to reconstruct PLE bigram and
    // trigram hashes across rollback, copy, reset, and state restoration.
    std::unique_ptr<qwen4exp_ple_sequence_state> qwen4exp_ple_sequences;
    std::unique_ptr<qwen4exp_ple_sequence_state> qwen4exp_ple_sequences_pending;
    std::unique_ptr<qwen4exp_ple_cartridge_bank> qwen4exp_ple_cartridges;
    llama_mhc_loop_state mhc_loop;

    // ESE mHC-LoopMoE v2: 3-Graph Split Early-Exit Decode Cache (gf_prelude, gf_loop_step, gf_coda)
    struct mhc_loop_split_slot {
        ggml_backend_sched_t              sched = nullptr;
        std::vector<uint8_t>              buf_compute_meta;
        ggml_cgraph                     * graph = nullptr;
        std::vector<CacheCopy>            cache_copies;
        std::vector<CacheCopy>            dsa_cache_copies;
        std::vector<ggml_gpu_expert_step> gpu_expert_steps;
        const ggml_cgraph               * gpu_expert_graph = nullptr;

        ggml_tensor * inp_tokens                  = nullptr;
        ggml_tensor * inp_embd                    = nullptr;
        ggml_tensor * inp_pos                     = nullptr;
        ggml_tensor * inp_out_ids                 = nullptr;
        ggml_tensor * inp_s_seq_qnext             = nullptr;
        ggml_tensor * inp_delta_net_seq_ids       = nullptr;
        ggml_tensor * inp_delta_net_runs          = nullptr;
        ggml_tensor * inp_qwen4exp_ple            = nullptr;
        ggml_tensor * inp_qwen4exp_prefix_columns = nullptr;
        ggml_tensor * inp_qwen4exp_phys_kv_idx    = nullptr;
        ggml_tensor * inp_lastkv_ring_dst         = nullptr;
        ggml_tensor * inp_lastkv_loc_idx          = nullptr;
        ggml_tensor * inp_lastkv_don_idx          = nullptr;
        int64_t       lastkv_don_cols             = 0;
        std::vector<qwen4exp_attention_input> qwen4exp_attention_inputs;
        ggml_tensor * target_argmax_tensor        = nullptr;
        ggml_tensor * halt_out_tensor             = nullptr;
        bool          qwen4exp_kp_graph_non_sparse = false;

        int32_t  all_seq_id             = 0;
        int32_t  n_outputs              = 0;
        int32_t  n_kv                   = 0;
        int32_t  n_tokens               = 0;
        int32_t  qwen4exp_prefix_offset = -1;
        bool     target_argmax_only     = false;
        uint64_t seq_fingerprint        = 0;
        uint64_t model_state_hash       = 0;
        enum ggml_backend_expert_hybrid_guard_status expert_hybrid_guard_status =
            GGML_BACKEND_EXPERT_HYBRID_GUARD_DISABLED;
        std::vector<std::pair<llama_seq_id, bool>> recurrent_state_identity;
        bool     valid                  = false;

        void invalidate() noexcept {
            valid            = false;
            graph            = nullptr;
            gpu_expert_graph = nullptr;
            gpu_expert_steps.clear();
            std::fill(cache_copies.begin(), cache_copies.end(), CacheCopy{});
            std::fill(dsa_cache_copies.begin(), dsa_cache_copies.end(), CacheCopy{});
            qwen4exp_attention_inputs.clear();
            inp_tokens = inp_embd = inp_pos = inp_out_ids = inp_s_seq_qnext = inp_delta_net_seq_ids = inp_delta_net_runs = nullptr;
            inp_qwen4exp_ple = inp_qwen4exp_prefix_columns = inp_qwen4exp_phys_kv_idx = nullptr;
            inp_lastkv_ring_dst = inp_lastkv_loc_idx = inp_lastkv_don_idx = nullptr;
            lastkv_don_cols = 0;
            target_argmax_tensor = halt_out_tensor = nullptr;
            qwen4exp_kp_graph_non_sparse = false;
        }
    };
    struct mhc_loop_split_cache {
        mhc_loop_split_slot prelude;
        mhc_loop_split_slot loop_step;
        mhc_loop_split_slot coda;

        void invalidate_all() noexcept {
            prelude.invalidate();
            loop_step.invalidate();
            coda.invalidate();
        }
        void release() noexcept {
            invalidate_all();
            if (prelude.sched)   { ggml_backend_sched_free(prelude.sched);   prelude.sched   = nullptr; }
            if (loop_step.sched) { ggml_backend_sched_free(loop_step.sched); loop_step.sched = nullptr; }
            if (coda.sched)      { ggml_backend_sched_free(coda.sched);      coda.sched      = nullptr; }
            prelude.buf_compute_meta.clear();
            loop_step.buf_compute_meta.clear();
            coda.buf_compute_meta.clear();
        }
    } mhc_loop_split;
    std::unique_ptr<llama_kvbits_runtime> kvbits;
    std::unique_ptr<qwen4exp_ple_storage::two_tier_store> qwen4exp_ple_store;
    std::unique_ptr<qwen4exp_ple_storage::row_store> qwen4exp_ple_row_store;
    uint64_t qwen4exp_ple_read_owner = 0;
    uint64_t qwen4exp_ple_logical_rows = 0;
    uint64_t qwen4exp_ple_logical_bytes = 0;
    uint64_t qwen4exp_ple_input_wait_calls = 0;
    uint64_t qwen4exp_ple_input_wait_ns = 0;
    uint64_t qwen4exp_ple_input_wait_max_ns = 0;
    std::vector<CacheCopy> openpangu_cache_copies;
    std::vector<CacheCopy> openpangu_cache_copies_mtp;

    // ESE FlashKV Phase 4: per-graph live streaming steps built during llama_build_graph
    // and armed onto CUDA backends right before ggml_backend_sched_graph_compute_async.
    std::vector<ggml_flash_kv_layer_step> flash_kv_stream_steps;
    std::vector<llama_flash_kv::sparse_step_plan> flash_kv_sparse_steps;
    const struct ggml_cgraph * flash_kv_stream_graph = nullptr;

    // ESE v0.7.0: GPU-resident zero-sync MoE expert cache (compact per-layer VRAM slices
    // + UVA-pinned host expert gather + GPU LRU/SLRU inside whole-model CUDA Graphs).
    struct gpu_expert_layer_tensors {
        int32_t               device        = -1;
        uint32_t              n_slots       = 0;
        uint32_t              base_n_slots  = 0;
        uint32_t              n_expert      = 0;
        uint32_t              n_expert_used = 0;
        size_t                bytes_per_slot = 0;
        ggml_backend_t        backend       = nullptr;
        struct ggml_context * weight_ctx    = nullptr;
        ggml_backend_buffer_t weight_buf    = nullptr;
        struct ggml_cuda_vmm_slab * vmm_slabs[3] = { nullptr, nullptr, nullptr };
        ggml_backend_buffer_t vmm_bufs[3]   = { nullptr, nullptr, nullptr };
        struct ggml_tensor *  orig_up_gate  = nullptr;
        struct ggml_tensor *  orig_up       = nullptr;
        struct ggml_tensor *  orig_gate     = nullptr;
        struct ggml_tensor *  orig_down     = nullptr;
        struct ggml_tensor *  orig_down_s   = nullptr;
        struct ggml_tensor *  vram_up_gate  = nullptr;
        struct ggml_tensor *  vram_up       = nullptr;
        struct ggml_tensor *  vram_gate     = nullptr;
        struct ggml_tensor *  vram_down     = nullptr;
        struct ggml_tensor *  vram_down_s   = nullptr;
        struct ggml_tensor *  vram_remap_ids = nullptr;
    };
    struct gpu_expert_cache_state {
        struct ggml_cuda_gpu_expert_cache * handle = nullptr;
        void (*destroy_fn)(struct ggml_cuda_gpu_expert_cache *) = nullptr;
        std::vector<struct ggml_context *>    ctxs;
        std::vector<ggml_backend_buffer_t>    bufs;
        std::vector<gpu_expert_layer_tensors> layers;
        uint64_t                              vram_weight_bytes      = 0;
        uint32_t                              n_active_layers        = 0;
        uint32_t                              total_slots            = 0;
        uint32_t                              base_total_slots       = 0;
        bool                                  active                 = false;
        bool                                  decode_reclaimed       = false;
        uint64_t                              vmm_grow_count         = 0;
        uint64_t                              vmm_shrink_count       = 0;
        uint64_t                              vmm_reclaimed_bytes    = 0;
        bool                                  vram_draft_mode        = false;
        std::vector<llama_pos>                vram_draft_saved_q4_pos;
        std::vector<uint8_t>                  vram_draft_saved_q4_argmax;
        std::vector<float>                    vram_draft_saved_q4_logits;
    } gpu_expert_cache;
    std::vector<ggml_gpu_expert_step> gpu_expert_steps;
    const struct ggml_cgraph *        gpu_expert_graph = nullptr;

    // The context owns at most one open expert-cache transaction. Keeping this
    // as the final data member prevents overlapping publication candidates and
    // lets teardown roll a published candidate back while its scheduler and
    // backends are still alive.
    llama_expert_cache_transaction_t active_expert_cache_transaction = nullptr;

    bool update_cache_copies();

    bool ensure_dflash_kv_cache_tensors(int32_t cross_ctx);
    void free_dflash_kv_cache_tensors();
    bool ensure_dsv4_cache_tensors();
    void free_dsv4_cache_tensors();

    bool prepare_mtp_graph_inputs(
        struct llama_context & lctx);
    void set_mtp_op_type(llama_mtp_op_type value);
    void set_mtp_step_idx(int32_t value);
    void set_mtp_n_heads(int32_t value);

    int max_nodes(int n_tokens, int n_kv) const;
};

std::vector<llama_context::qwen4exp_attention_input> llama_qwen4exp_attention_layout(
        const llama_context & context, const llama_batch & batch, int32_t reservation_rows = 0,
        bool populate_physical_rows = true);
void llama_qwen4exp_set_attention_inputs(llama_context & context, const llama_batch & batch);
int64_t llama_lastkv_compute_don_cols(const llama_context & context, const llama_batch & batch, bool worst_case);
void llama_lastkv_set_inputs(llama_context & context, const llama_batch & batch);
