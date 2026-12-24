#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum class qwen4exp_ple_router_mode : int32_t {
    AUTO   = 0,
    ALWAYS = 1,
    OFF    = 2,
};

struct qwen4exp_ple_cartridge {
    std::string name;
    std::string domain;
    std::string path;

    uint32_t version   = 1;
    uint32_t head_dim  = 128;
    uint32_t num_heads = 16;
    float    scale     = 1.0f;

    float router_tau_lo    = 0.05f;
    float router_tau_hi    = 0.25f;
    float router_ema_decay = 0.97f;

    uint64_t num_rows = 0;
    bool     weights_is_f16 = true;

    // Compact row payloads: either F16 (2 B/elem) or F32 (4 B/elem)
    std::vector<uint16_t> weights_f16;
    std::vector<float>    weights_f32;
    std::vector<float>    row_idf;

    // Open-addressing power-of-2 hash table: global_row_id -> compact slot index [0..num_rows-1]
    static constexpr uint64_t EMPTY_KEY = UINT64_MAX;
    uint64_t              hash_mask = 0;
    std::vector<uint64_t> hash_keys;
    std::vector<uint32_t> hash_slots;

    // Per-cartridge telemetry
    uint64_t total_hits     = 0;
    uint64_t active_tokens  = 0;
    float    last_gate      = 0.0f;
    float    last_ema       = 0.0f;

    static qwen4exp_ple_cartridge load_from_gguf(const std::string & path, float scale_override = 0.0f);

    // O(1) lookup; returns UINT32_MAX on miss
    inline uint32_t find_slot(uint64_t global_row) const noexcept {
        if (hash_keys.empty() || global_row == EMPTY_KEY) {
            return UINT32_MAX;
        }
        uint64_t h = global_row;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        uint64_t pos = h & hash_mask;
        for (;;) {
            const uint64_t k = hash_keys[pos];
            if (k == global_row) {
                return hash_slots[pos];
            }
            if (k == EMPTY_KEY) {
                return UINT32_MAX;
            }
            pos = (pos + 1) & hash_mask;
        }
    }

    void add_row_scaled(uint32_t slot, float gate, float * dst, size_t count) const noexcept;
    size_t memory_bytes() const noexcept;
};

struct qwen4exp_ple_cartridge_stats {
    size_t   num_cartridges  = 0;
    uint64_t total_tokens    = 0;
    uint64_t total_hits      = 0;
    uint64_t route_switches  = 0;
    size_t   memory_bytes    = 0;
};

// Host-side bank of Sparse PLE/Engram Domain Cartridges with an O(1) IDF-affinity
// per-sequence EMA auto-router and full transactional staging for decode/rollback safety.
class qwen4exp_ple_cartridge_bank {
public:
    qwen4exp_ple_cartridge_bank() = default;

    int32_t add_from_gguf(const std::string & path, float scale_override = 0.0f);
    int32_t add_cartridge(qwen4exp_ple_cartridge cart);
    void    clear_cartridges();

    void set_router(qwen4exp_ple_router_mode mode, int32_t top_k = 1, float temperature = 0.15f);
    qwen4exp_ple_router_mode router_mode() const noexcept { return mode_; }
    int32_t top_k() const noexcept { return top_k_; }
    float   temperature() const noexcept { return temperature_; }

    bool   empty() const noexcept { return cartridges_.empty(); }
    size_t size()  const noexcept { return cartridges_.size(); }
    const qwen4exp_ple_cartridge & at(size_t idx) const { return cartridges_.at(idx); }

    // Transactional staging aligned with qwen4exp_ple_sequence_state
    void stage_begin();
    void stage_commit();
    void stage_abort();

    // Sequence lifecycle mirrors (KV cache clear / rm / cp / keep)
    void seq_clear();
    void seq_remove(int32_t seq_id, int32_t p0, int32_t p1);
    void seq_copy(int32_t seq_src, int32_t seq_dst);
    void seq_keep(int32_t seq_id);

    // Apply routed cartridge deltas to a single token's [n_heads * head_dim] F32 PLE vector.
    void apply_token(
            int32_t seq_id,
            const uint64_t * token_rows,
            size_t n_heads,
            float * ple_token_dst,
            size_t head_dim,
            std::vector<float> * out_gates = nullptr);

    // Apply routed cartridge deltas to an entire staged batch [n_tokens, n_heads, head_dim].
    void apply_batch(
            const uint64_t * rows,
            int32_t n_tokens,
            const int32_t * const * seq_ids,
            float * ple_dst,
            size_t ple_heads,
            size_t head_dim);

    qwen4exp_ple_cartridge_stats stats() const noexcept;
    int32_t last_primary() const noexcept { return last_primary_; }

private:
    struct seq_router_state {
        std::vector<float> ema;
        uint64_t           n_tokens = 0;
        int32_t            last_primary = -1;
    };

    std::unordered_map<int32_t, seq_router_state> & active_map() {
        return staging_ ? staged_seqs_ : seqs_;
    }

    std::vector<qwen4exp_ple_cartridge> cartridges_;
    qwen4exp_ple_router_mode mode_        = qwen4exp_ple_router_mode::AUTO;
    int32_t                  top_k_       = 1;
    float                    temperature_ = 0.15f;

    std::unordered_map<int32_t, seq_router_state> seqs_;
    std::unordered_map<int32_t, seq_router_state> staged_seqs_;
    bool     staging_        = false;
    uint64_t total_tokens_   = 0;
    uint64_t route_switches_ = 0;
    int32_t  last_primary_   = -1;
};
