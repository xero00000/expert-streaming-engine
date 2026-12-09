#pragma once

#include "llama-flash-kv-io.h"
#include "llama-flash-kv-nvme-stream.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llama_flash_kv {

// 128-bit Merkle prefix key identifying a unique page of `page_tokens` tokens
// under a specific model + KV cache layout + preceding token prefix.
struct page_key {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool operator==(const page_key & other) const {
        return hi == other.hi && lo == other.lo;
    }
    bool operator!=(const page_key & other) const {
        return !(*this == other);
    }
    bool empty() const {
        return hi == 0 && lo == 0;
    }
};

struct page_key_hash {
    size_t operator()(const page_key & k) const noexcept {
        uint64_t x = k.hi ^ (k.lo * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return size_t(x);
    }
};

// Fast deterministic CRC32C (Castagnoli) checksum for page integrity & manifests.
uint32_t crc32c(const void * data, size_t len, uint32_t seed = 0);

// Deterministic 128-bit Merkle prefix chain.
page_key make_layout_seed(uint64_t model_fingerprint, uint64_t layout_fingerprint, uint32_t page_tokens);
page_key chain_page_key(page_key parent, const int32_t * tokens, uint32_t count, uint32_t page_index);

// Describes one attention KV tensor (K, V, or DSA/QSA indexer KR) in llama_kv_cache.
struct kv_tensor_binding {
    ggml_tensor *        tensor      = nullptr;
    ggml_backend_t       backend     = nullptr; // owning backend (CUDA0/1/2 or CPU) for non-split tensors
    uint32_t             layer       = 0;
    uint8_t              kind        = 0;       // 0 = K, 1 = V, 2 = KR indexer
    uint32_t             row_bytes   = 0;       // exact bytes per token cell row
    uint32_t             cache_rows  = 0;       // total rows in tensor (for split-mode graph tensors)
    uint64_t             page_offset = 0;       // computed by layout builder: offset within page payload
    nvme_live_streamer * nvme        = nullptr; // non-null if backed by Phase 5A NVMe live streaming swap
};

// Describes one hybrid recurrent state tensor (DeltaNet s_l or rolling conv in k_l).
struct recurrent_tensor_binding {
    ggml_tensor *  tensor         = nullptr;
    ggml_backend_t backend        = nullptr;
    uint32_t       layer          = 0;
    uint8_t        kind           = 0;   // 0 = s_l, 1 = conv k_l
    uint32_t       row_bytes      = 0;   // exact bytes for one sequence slot
    uint64_t       sidecar_offset = 0;   // computed by layout builder
};

struct kv_layout {
    uint64_t model_fingerprint  = 0;
    uint64_t layout_fingerprint = 0;
    uint32_t page_tokens        = 16;

    std::vector<kv_tensor_binding>        kv_bindings;
    std::vector<recurrent_tensor_binding> recurrent_bindings;

    // Optional: per-device backends for split tensors (indexed by split device id).
    std::vector<ggml_backend_t> split_backends;

    uint64_t kv_payload_bytes        = 0;
    uint64_t page_stride_bytes       = 0; // 4 KiB-aligned on-disk / RAM slot size for one KV page
    uint64_t recurrent_payload_bytes = 0;
    uint64_t sidecar_stride_bytes    = 0; // 4 KiB-aligned slot size for one recurrent snapshot (0 if none)

    // Compute offsets, strides, and layout_fingerprint from bindings + page_tokens.
    void finalize();
    bool has_recurrent() const { return recurrent_payload_bytes > 0; }
};

struct kv_store_config {
    std::string dir;                           // empty => RAM-only; non-empty => NVMe pool in <dir>
    uint64_t    ram_budget_bytes  = 2048ULL << 20;
    uint64_t    disk_budget_bytes = 16384ULL << 20;
    uint32_t    page_tokens       = 16;
    uint32_t    queue_depth       = 32;
    uint32_t    staging_mib       = 64;        // total double-buffered CUDA-pinned staging budget
    bool        persist_index     = true;
    bool        use_direct_io     = true;
    bool        verify_crc        = true;
    io_backend  backend           = io_backend::auto_select;
};

struct kv_store_stats {
    uint32_t page_tokens          = 0;
    uint64_t page_stride_bytes    = 0;
    uint64_t sidecar_stride_bytes = 0;

    uint64_t ram_capacity_pages   = 0;
    uint64_t ram_resident_pages   = 0;
    uint64_t disk_capacity_pages  = 0;
    uint64_t disk_resident_pages  = 0;
    uint64_t disk_capacity_sidecars = 0;
    uint64_t disk_resident_sidecars = 0;

    uint64_t ram_hits             = 0;
    uint64_t disk_hits            = 0;
    uint64_t misses               = 0;
    uint64_t pages_saved          = 0;
    uint64_t pages_dedup_skipped  = 0;
    uint64_t pages_restored       = 0;
    uint64_t sidecars_saved       = 0;
    uint64_t sidecars_restored    = 0;
    uint64_t ram_evictions        = 0;
    uint64_t disk_evictions       = 0;
    uint64_t crc_errors           = 0;
    uint64_t pending_writes       = 0;

    uint64_t restore_calls        = 0;
    uint64_t save_calls           = 0;
    uint64_t restore_total_ns     = 0;
    uint64_t save_d2h_total_ns    = 0;
    uint64_t tokens_restored      = 0;

    bool     nvme_enabled         = false;
    bool     staging_cuda_pinned  = false;
    io_link_stats io;
};

struct prefix_match_result {
    uint32_t matched_pages      = 0; // total prefix pages matched [0 .. matched_pages)
    uint32_t ram_hit_pages      = 0;
    uint32_t disk_hit_pages     = 0;
    bool     has_recurrent_snap = false;
    std::vector<page_key> keys;      // Merkle keys for pages [0 .. matched_pages)
};

// Content-addressed 3-tier paged KV store (VRAM <-> Warm RAM <-> Cold NVMe io_uring).
// Supports:
//  - O(1) Merkle prefix matching at `page_tokens` granularity
//  - 3-stage pipelined restore: NVMe io_uring || CPU strip repack || multi-GPU async H2D
//  - Non-blocking background write-behind NVMe flush after fast multi-GPU async D2H
//  - Optional recurrent state sidecars for hybrid models (Qwen4Exp, Qwen3Next, Nemotron-H)
//  - CRC32C-verified persistent manifest across server restarts
class kv_page_store {
public:
    kv_page_store(const kv_store_config & config, kv_layout layout);
    ~kv_page_store();

    kv_page_store(const kv_page_store &) = delete;
    kv_page_store & operator=(const kv_page_store &) = delete;

    // Query the longest cached prefix of `tokens[0..n_tokens)` (in full pages).
    // For hybrid models (`layout.has_recurrent()`), stops at the longest prefix
    // that also has a cached recurrent state snapshot.
    prefix_match_result match_prefix(const int32_t * tokens, size_t n_tokens,
            uint32_t start_page = 0) const;

    // Save full KV pages `[start_page .. end_page)` for `tokens[0 .. end_page*page_tokens)`
    // from live KV tensors (`cell_positions[i]` gives the physical KV cell index for
    // logical token `i`). Skips pages already cached by Merkle key.
    // If `layout.has_recurrent()` and `recurrent_seq_slot >= 0`, also captures and
    // persists the recurrent state snapshot at `end_page`.
    // Returns number of newly captured pages (async NVMe write-behind runs in background).
    size_t save_from_tensors(
            const int32_t * tokens,
            size_t n_tokens,
            const uint32_t * cell_indices,
            uint32_t start_page = 0,
            int32_t recurrent_seq_slot = -1);

    // Restore pages `[start_page .. match.matched_pages)` into live KV tensors starting
    // at contiguous destination cell `dst_cell_base` (total `(matched_pages - start_page) * page_tokens`
    // cells). If `layout.has_recurrent()` and `recurrent_seq_slot >= 0`, restores the
    // matching recurrent state snapshot into `recurrent_seq_slot`.
    // Returns true on full exact restore, false if a page was evicted/corrupted mid-flight.
    bool restore_to_tensors(
            const prefix_match_result & match,
            uint32_t start_page,
            uint32_t dst_cell_base,
            int32_t recurrent_seq_slot = -1);

    // Low-level raw page put/get API (useful for unit tests and direct custom callers).
    bool put_raw_page(page_key key, const uint8_t * payload, size_t payload_len);
    bool get_raw_page(page_key key, uint8_t * dst_payload, size_t payload_len);
    bool has_page(page_key key) const;

    // Wait for all pending background NVMe write-behind batches to complete.
    void flush();

    // Persist index manifest to `<dir>/flashkv.index` (automatically called on clean destructor).
    bool save_manifest();

    // Clear all RAM and NVMe entries (e.g. when KV layout changes).
    void clear();

    const kv_layout & layout() const;
    kv_store_stats stats() const;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace llama_flash_kv
