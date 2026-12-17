#include "llama-flash-kv.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#define FLASH_KV_HAVE_RUNTIME_SSE42 1
#define FLASH_KV_HAVE_ARM_CRC32 0
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define FLASH_KV_HAVE_RUNTIME_SSE42 0
#define FLASH_KV_HAVE_ARM_CRC32 1
#else
#define FLASH_KV_HAVE_RUNTIME_SSE42 0
#define FLASH_KV_HAVE_ARM_CRC32 0
#endif

namespace llama_flash_kv {

namespace {

constexpr uint32_t k_page_magic      = 0x464B5631u; // "FKV1"
constexpr uint32_t k_manifest_magic  = 0x464B4D31u; // "FKM1"
constexpr uint32_t k_manifest_ver    = 1u;
constexpr uint32_t k_flag_sidecar    = 1u << 0;

struct alignas(8) page_footer {
    uint32_t magic         = k_page_magic;
    uint32_t flags         = 0;
    uint64_t key_hi        = 0;
    uint64_t key_lo        = 0;
    uint32_t payload_bytes = 0;
    uint32_t checksum      = 0;
};
static_assert(sizeof(page_footer) == 32, "page_footer must be 32 bytes");

uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

// Software Castagnoli CRC32C table (fallback when SSE4.2 is absent).
const uint32_t * crc32c_table() {
    static uint32_t table[256];
    static bool init = []() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        return true;
    }();
    (void) init;
    return table;
}

// Helper to asynchronously read/write a contiguous row slice of a ggml tensor
// (handling both standard single-device tensors and -sm graph split tensors).
void tensor_get_rows_async(
        const kv_tensor_binding & b,
        const std::vector<ggml_backend_t> & split_backends,
        uint32_t src_cell_start,
        uint32_t n_rows,
        uint8_t * dst_pinned,
        std::vector<uint8_t> & split_scratch,
        std::vector<ggml_backend_t> & touched_backends) {
    if (n_rows == 0 || b.row_bytes == 0 || !b.tensor) return;
    auto record_backend = [&](ggml_backend_t bk) {
        if (!bk) return;
        for (auto * existing : touched_backends) {
            if (existing == bk) return;
        }
        touched_backends.push_back(bk);
    };

    if (b.tensor->extra == nullptr) {
        const size_t offset = size_t(src_cell_start) * b.row_bytes;
        const size_t nbytes = size_t(n_rows) * b.row_bytes;
        if (b.nvme) {
            b.nvme->read_layer_bytes(int32_t(b.layer), b.kind == 1u, offset, dst_pinned, nbytes);
            return;
        }
        if (b.backend) {
            ggml_backend_tensor_get_async(b.backend, b.tensor, dst_pinned, offset, nbytes);
            record_backend(b.backend);
        } else {
            ggml_backend_tensor_get(b.tensor, dst_pinned, offset, nbytes);
        }
        return;
    }

    // Split-mode graph tensor: assemble rows from each active device split.
    const auto * extra = static_cast<const ggml_split_tensor_t *>(b.tensor->extra);
    if (!extra || b.cache_rows == 0) return;

    // Replicated MLA tensors (split_dim == -1) hold identical data on each split.
    if (extra->split_dim < 0) {
        for (int id = 0; id < extra->n_device; ++id) {
            ggml_tensor * sp = extra->splits[id];
            if (!sp) continue;
            const size_t offset = size_t(src_cell_start) * b.row_bytes;
            const size_t nbytes = size_t(n_rows) * b.row_bytes;
            ggml_backend_t bk = (size_t(id) < split_backends.size()) ? split_backends[id] : nullptr;
            if (bk) {
                ggml_backend_tensor_get_async(bk, sp, dst_pinned, offset, nbytes);
                record_backend(bk);
            } else {
                ggml_backend_tensor_get(sp, dst_pinned, offset, nbytes);
            }
            return;
        }
        return;
    }

    size_t col_off = 0;
    for (int id = 0; id < extra->n_device; ++id) {
        ggml_tensor * sp = extra->splits[id];
        if (!sp) continue;
        const size_t split_row = ggml_nbytes(sp) / b.cache_rows;
        const size_t nbytes = split_row * n_rows;
        split_scratch.resize(nbytes);
        ggml_backend_tensor_get(sp, split_scratch.data(), size_t(src_cell_start) * split_row, nbytes);
        for (uint32_t r = 0; r < n_rows; ++r) {
            std::memcpy(dst_pinned + size_t(r) * b.row_bytes + col_off,
                    split_scratch.data() + size_t(r) * split_row, split_row);
        }
        col_off += split_row;
    }
}

void tensor_set_rows_async(
        const kv_tensor_binding & b,
        const std::vector<ggml_backend_t> & split_backends,
        uint32_t dst_cell_start,
        uint32_t n_rows,
        const uint8_t * src_pinned,
        std::vector<uint8_t> & split_scratch,
        std::vector<ggml_backend_t> & touched_backends) {
    if (n_rows == 0 || b.row_bytes == 0 || !b.tensor) return;
    auto record_backend = [&](ggml_backend_t bk) {
        if (!bk) return;
        for (auto * existing : touched_backends) {
            if (existing == bk) return;
        }
        touched_backends.push_back(bk);
    };

    if (b.tensor->extra == nullptr) {
        const size_t offset = size_t(dst_cell_start) * b.row_bytes;
        const size_t nbytes = size_t(n_rows) * b.row_bytes;
        if (b.nvme) {
            b.nvme->write_layer_bytes(int32_t(b.layer), b.kind == 1u, offset, src_pinned, nbytes);
            return;
        }
        if (b.backend) {
            ggml_backend_tensor_set_async(b.backend, b.tensor, src_pinned, offset, nbytes);
            record_backend(b.backend);
        } else {
            ggml_backend_tensor_set(b.tensor, src_pinned, offset, nbytes);
        }
        return;
    }

    const auto * extra = static_cast<const ggml_split_tensor_t *>(b.tensor->extra);
    if (!extra || b.cache_rows == 0) return;

    if (extra->split_dim < 0) {
        const size_t offset = size_t(dst_cell_start) * b.row_bytes;
        const size_t nbytes = size_t(n_rows) * b.row_bytes;
        for (int id = 0; id < extra->n_device; ++id) {
            ggml_tensor * sp = extra->splits[id];
            if (!sp) continue;
            ggml_backend_t bk = (size_t(id) < split_backends.size()) ? split_backends[id] : nullptr;
            if (bk) {
                ggml_backend_tensor_set_async(bk, sp, src_pinned, offset, nbytes);
                record_backend(bk);
            } else {
                ggml_backend_tensor_set(sp, src_pinned, offset, nbytes);
            }
        }
        return;
    }

    size_t col_off = 0;
    for (int id = 0; id < extra->n_device; ++id) {
        ggml_tensor * sp = extra->splits[id];
        if (!sp) continue;
        const size_t split_row = ggml_nbytes(sp) / b.cache_rows;
        const size_t nbytes = split_row * n_rows;
        split_scratch.resize(nbytes);
        for (uint32_t r = 0; r < n_rows; ++r) {
            std::memcpy(split_scratch.data() + size_t(r) * split_row,
                    src_pinned + size_t(r) * b.row_bytes + col_off, split_row);
        }
        ggml_backend_tensor_set(sp, split_scratch.data(), size_t(dst_cell_start) * split_row, nbytes);
        col_off += split_row;
    }
}

void recurrent_get_async(
        const recurrent_tensor_binding & b,
        int32_t seq_slot,
        uint8_t * dst_pinned,
        std::vector<uint8_t> & split_scratch,
        std::vector<ggml_backend_t> & touched_backends) {
    if (seq_slot < 0 || b.row_bytes == 0 || !b.tensor) return;
    auto record_backend = [&](ggml_backend_t bk) {
        if (!bk) return;
        for (auto * existing : touched_backends) {
            if (existing == bk) return;
        }
        touched_backends.push_back(bk);
    };
    if (b.tensor->extra == nullptr) {
        const size_t offset = size_t(seq_slot) * b.row_bytes;
        if (b.backend) {
            ggml_backend_tensor_get_async(b.backend, b.tensor, dst_pinned, offset, b.row_bytes);
            record_backend(b.backend);
        } else {
            ggml_backend_tensor_get(b.tensor, dst_pinned, offset, b.row_bytes);
        }
        return;
    }
    const auto * extra = static_cast<const ggml_split_tensor_t *>(b.tensor->extra);
    if (!extra) return;
    size_t col_off = 0;
    for (int id = 0; id < extra->n_device; ++id) {
        ggml_tensor * sp = extra->splits[id];
        if (!sp) continue;
        const size_t split_row = ggml_row_size(sp->type, sp->ne[0]);
        split_scratch.resize(split_row);
        ggml_backend_tensor_get(sp, split_scratch.data(), size_t(seq_slot) * split_row, split_row);
        std::memcpy(dst_pinned + col_off, split_scratch.data(), split_row);
        col_off += split_row;
    }
}

void recurrent_set_async(
        const recurrent_tensor_binding & b,
        int32_t seq_slot,
        const uint8_t * src_pinned,
        std::vector<uint8_t> & split_scratch,
        std::vector<ggml_backend_t> & touched_backends) {
    if (seq_slot < 0 || b.row_bytes == 0 || !b.tensor) return;
    auto record_backend = [&](ggml_backend_t bk) {
        if (!bk) return;
        for (auto * existing : touched_backends) {
            if (existing == bk) return;
        }
        touched_backends.push_back(bk);
    };
    if (b.tensor->extra == nullptr) {
        const size_t offset = size_t(seq_slot) * b.row_bytes;
        if (b.backend) {
            ggml_backend_tensor_set_async(b.backend, b.tensor, src_pinned, offset, b.row_bytes);
            record_backend(b.backend);
        } else {
            ggml_backend_tensor_set(b.tensor, src_pinned, offset, b.row_bytes);
        }
        return;
    }
    const auto * extra = static_cast<const ggml_split_tensor_t *>(b.tensor->extra);
    if (!extra) return;
    size_t col_off = 0;
    for (int id = 0; id < extra->n_device; ++id) {
        ggml_tensor * sp = extra->splits[id];
        if (!sp) continue;
        const size_t split_row = ggml_row_size(sp->type, sp->ne[0]);
        split_scratch.resize(split_row);
        std::memcpy(split_scratch.data(), src_pinned + col_off, split_row);
        ggml_backend_tensor_set(sp, split_scratch.data(), size_t(seq_slot) * split_row, split_row);
        col_off += split_row;
    }
}

// Intrusive O(1) LRU list over fixed indices [0 .. cap-1].
struct index_lru {
    static constexpr uint32_t k_none = UINT32_MAX;
    struct node {
        uint32_t prev = k_none;
        uint32_t next = k_none;
        bool     linked = false;
    };
    std::vector<node> nodes;
    uint32_t head = k_none; // MRU
    uint32_t tail = k_none; // LRU

    void init(size_t n) {
        nodes.assign(n, {});
        head = tail = k_none;
    }

    void unlink(uint32_t idx) {
        auto & nd = nodes[idx];
        if (!nd.linked) return;
        if (nd.prev != k_none) nodes[nd.prev].next = nd.next;
        else head = nd.next;
        if (nd.next != k_none) nodes[nd.next].prev = nd.prev;
        else tail = nd.prev;
        nd.prev = nd.next = k_none;
        nd.linked = false;
    }

    void touch_mru(uint32_t idx) {
        if (head == idx && nodes[idx].linked) return;
        unlink(idx);
        auto & nd = nodes[idx];
        nd.prev = k_none;
        nd.next = head;
        if (head != k_none) nodes[head].prev = idx;
        else tail = idx;
        head = idx;
        nd.linked = true;
    }

    void clear() {
        for (auto & nd : nodes) nd = {};
        head = tail = k_none;
    }
};

// Adaptive Replacement Cache (ARC: T1 recency + T2 frequency + B1/B2 ghost lists)
// over fixed slot indices [0 .. cap-1]. Scan-resistant against one-shot prompts
// while adapting target_t1 dynamically to working-set reuse patterns.
struct index_arc {
    static constexpr uint32_t k_none = index_lru::k_none;
    index_lru t1;
    index_lru t2;
    uint32_t  t1_size   = 0;
    uint32_t  t2_size   = 0;
    uint32_t  cap       = 0;
    uint32_t  target_t1 = 0;
    std::vector<uint8_t> slot_list; // 0 = unlinked, 1 = T1, 2 = T2

    std::deque<page_key>                               b1_fifo;
    std::unordered_set<page_key, page_key_hash>        b1_set;
    std::deque<page_key>                               b2_fifo;
    std::unordered_set<page_key, page_key_hash>        b2_set;

    void init(size_t n) {
        t1.init(n);
        t2.init(n);
        t1_size = 0;
        t2_size = 0;
        cap = uint32_t(n);
        target_t1 = cap / 2u;
        slot_list.assign(n, 0u);
        b1_fifo.clear(); b1_set.clear();
        b2_fifo.clear(); b2_set.clear();
    }

    void unlink(uint32_t idx) {
        if (idx >= slot_list.size()) return;
        const uint8_t which = slot_list[idx];
        if (which == 1u) {
            t1.unlink(idx);
            if (t1_size > 0) --t1_size;
        } else if (which == 2u) {
            t2.unlink(idx);
            if (t2_size > 0) --t2_size;
        }
        slot_list[idx] = 0u;
    }

    void push_ghost(std::deque<page_key> & fifo, std::unordered_set<page_key, page_key_hash> & set, page_key key) {
        if (cap == 0 || set.find(key) != set.end()) return;
        while (fifo.size() >= cap) {
            set.erase(fifo.front());
            fifo.pop_front();
        }
        fifo.push_back(key);
        set.insert(key);
    }

    void admit(uint32_t idx, page_key key) {
        unlink(idx);
        const bool in_b1 = b1_set.erase(key) > 0;
        const bool in_b2 = !in_b1 && (b2_set.erase(key) > 0);
        if (in_b1) {
            const uint32_t delta = std::max<uint32_t>(1u, uint32_t(b2_set.size() / std::max<size_t>(1u, b1_set.size() + 1u)));
            target_t1 = std::min<uint32_t>(cap, target_t1 + delta);
            t2.touch_mru(idx);
            ++t2_size;
            slot_list[idx] = 2u;
        } else if (in_b2) {
            const uint32_t delta = std::max<uint32_t>(1u, uint32_t(b1_set.size() / std::max<size_t>(1u, b2_set.size() + 1u)));
            target_t1 = (target_t1 > delta) ? (target_t1 - delta) : 0u;
            t2.touch_mru(idx);
            ++t2_size;
            slot_list[idx] = 2u;
        } else {
            t1.touch_mru(idx);
            ++t1_size;
            slot_list[idx] = 1u;
        }
    }

    void touch_mru(uint32_t idx) {
        if (idx >= slot_list.size()) return;
        const uint8_t which = slot_list[idx];
        if (which == 1u) {
            t1.unlink(idx);
            if (t1_size > 0) --t1_size;
            t2.touch_mru(idx);
            ++t2_size;
            slot_list[idx] = 2u;
        } else if (which == 2u) {
            t2.touch_mru(idx);
        } else {
            t1.touch_mru(idx);
            ++t1_size;
            slot_list[idx] = 1u;
        }
    }

    void record_eviction_ghost(uint8_t from_list, page_key key) {
        if (from_list == 1u) {
            push_ghost(b1_fifo, b1_set, key);
        } else if (from_list == 2u) {
            push_ghost(b2_fifo, b2_set, key);
        }
    }

    void clear() {
        t1.clear();
        t2.clear();
        t1_size = 0;
        t2_size = 0;
        target_t1 = cap / 2u;
        std::fill(slot_list.begin(), slot_list.end(), 0u);
        b1_fifo.clear(); b1_set.clear();
        b2_fifo.clear(); b2_set.clear();
    }
};

#if FLASH_KV_HAVE_RUNTIME_SSE42
__attribute__((target("sse4.2")))
static uint32_t crc32c_hw_sse42(const void * data, size_t len, uint32_t seed) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t crc = uint32_t(~seed);
    while (len >= 32) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, p,      8);
        std::memcpy(&v1, p + 8,  8);
        std::memcpy(&v2, p + 16, 8);
        std::memcpy(&v3, p + 24, 8);
        crc = _mm_crc32_u64(crc, v0);
        crc = _mm_crc32_u64(crc, v1);
        crc = _mm_crc32_u64(crc, v2);
        crc = _mm_crc32_u64(crc, v3);
        p += 32;
        len -= 32;
    }
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        crc = _mm_crc32_u64(crc, v);
        p += 8;
        len -= 8;
    }
    uint32_t crc32 = uint32_t(crc);
    while (len >= 4) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        crc32 = _mm_crc32_u32(crc32, v);
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        crc32 = _mm_crc32_u8(crc32, *p++);
        --len;
    }
    return ~crc32;
}
#endif

// Split a large contiguous sidecar buffer into 256 KiB QD=32 io_requests to saturate NVMe.
static void append_chunked_io(
        std::vector<io_request> & out,
        uint64_t base_offset,
        uint8_t * base_buf,
        uint64_t total_bytes,
        uint32_t chunk_bytes = 262144u) {
    uint64_t pos = 0;
    while (pos < total_bytes) {
        const uint32_t len = uint32_t(std::min<uint64_t>(chunk_bytes, total_bytes - pos));
        out.push_back({ base_offset + pos, base_buf + pos, len });
        pos += len;
    }
}

} // namespace

uint32_t crc32c(const void * data, size_t len, uint32_t seed) {
#if FLASH_KV_HAVE_RUNTIME_SSE42
    static const bool has_sse42 = __builtin_cpu_supports("sse4.2");
    if (has_sse42) {
        return crc32c_hw_sse42(data, len, seed);
    }
#elif FLASH_KV_HAVE_ARM_CRC32
    {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        uint32_t crc = ~seed;
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            uint64_t v = 0;
            std::memcpy(&v, p + i, sizeof(v));
            crc = __crc32cd(crc, v);
        }
        for (; i + 4 <= len; i += 4) {
            uint32_t v = 0;
            std::memcpy(&v, p + i, sizeof(v));
            crc = __crc32cw(crc, v);
        }
        for (; i < len; ++i) {
            crc = __crc32cb(crc, p[i]);
        }
        return ~crc;
    }
#endif
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint32_t crc = ~seed;
    const uint32_t * tbl = crc32c_table();
    for (size_t i = 0; i < len; ++i) {
        crc = tbl[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    }
    return ~crc;
}

page_key make_layout_seed(uint64_t model_fingerprint, uint64_t layout_fingerprint, uint32_t page_tokens) {
    uint64_t h0 = mix64(model_fingerprint ^ 0x243f6a8885a308d3ULL);
    uint64_t h1 = mix64(layout_fingerprint ^ (uint64_t(page_tokens) << 32) ^ 0x13198a2e03707344ULL);
    h0 ^= rotl64(h1, 27);
    h1 ^= rotl64(h0, 31);
    return { mix64(h0), mix64(h1) };
}

page_key chain_page_key(page_key parent, const int32_t * tokens, uint32_t count, uint32_t page_index) {
    uint64_t h0 = parent.hi ^ mix64(uint64_t(page_index) + 0x9e3779b97f4a7c15ULL);
    uint64_t h1 = parent.lo ^ mix64(uint64_t(count) * 0xbf58476d1ce4e5b9ULL);
    uint32_t i = 0;
    while (i + 1 < count) {
        const uint64_t pair = (uint64_t(uint32_t(tokens[i])) << 32) | uint64_t(uint32_t(tokens[i + 1]));
        h0 = mix64(h0 ^ pair);
        h1 = rotl64(h1 + h0, 19) ^ mix64(pair ^ uint64_t(i));
        i += 2;
    }
    if (i < count) {
        const uint64_t last = uint64_t(uint32_t(tokens[i])) | 0x8000000000000000ULL;
        h0 = mix64(h0 ^ last);
        h1 = rotl64(h1 + h0, 23);
    }
    page_key out { mix64(h0 ^ h1), mix64(h1 ^ rotl64(h0, 33)) };
    if (out.empty()) out.lo = 1;
    return out;
}

void kv_layout::finalize() {
    if (page_tokens == 0) {
        throw std::invalid_argument("flash_kv: page_tokens must be > 0");
    }
    uint64_t off = 0;
    uint64_t fp = mix64(uint64_t(page_tokens) ^ 0x517cc1b727220a95ULL);
    for (auto & b : kv_bindings) {
        b.page_offset = off;
        const uint64_t slice_bytes = uint64_t(b.row_bytes) * page_tokens;
        off += slice_bytes;
        const uint64_t t_type = b.tensor ? uint64_t(b.tensor->type) : 0ULL;
        fp = mix64(fp ^ ((uint64_t(b.layer) << 32) | (uint64_t(b.kind) << 24) | t_type));
        fp = mix64(fp ^ uint64_t(b.row_bytes));
    }
    kv_payload_bytes = off;
    page_stride_bytes = kv_payload_bytes > 0
        ? align_up_4k(kv_payload_bytes + sizeof(page_footer))
        : 0;

    uint64_t roff = 0;
    for (auto & rb : recurrent_bindings) {
        rb.sidecar_offset = roff;
        roff += rb.row_bytes;
        const uint64_t t_type = rb.tensor ? uint64_t(rb.tensor->type) : 0ULL;
        fp = mix64(fp ^ ((uint64_t(rb.layer) << 32) | (uint64_t(rb.kind) << 24) | t_type | 0x80000000ULL));
        fp = mix64(fp ^ uint64_t(rb.row_bytes));
    }
    recurrent_payload_bytes = roff;
    sidecar_stride_bytes = recurrent_payload_bytes > 0
        ? align_up_4k(recurrent_payload_bytes + sizeof(page_footer))
        : 0;
    layout_fingerprint = fp;
}

// ============================================================================
// kv_page_store::impl
// ============================================================================

struct kv_page_store::impl {
    struct ram_slot_meta {
        bool     occupied = false;
        page_key key;
        uint32_t pin_count = 0;
    };

    struct disk_slot_meta {
        bool     occupied  = false;
        bool     committed = false; // false while async write-behind is in flight
        page_key key;
    };

    struct write_job {
        bool     is_sidecar = false;
        page_key key;
        uint32_t ram_slot = UINT32_MAX; // UINT32_MAX => standalone_buf spill (non-blocking RAM-full write!)
        uint32_t disk_slot = 0;
        // Carries sidecar_buf (when is_sidecar) OR standalone 4 KiB-aligned page buffer (when ram_slot == UINT32_MAX).
        std::shared_ptr<pinned_buffer> buf;
    };

    struct ingest_job {
        bool                           is_sidecar  = false;
        std::shared_ptr<pinned_buffer> raw_buf;
        std::vector<page_key>          keys;
        uint32_t                       n_run_pages = 0;
        bool                           pre_packed  = false;
        bool                           from_pool   = false;
        page_key                       sidecar_key;
    };

    kv_store_config cfg;
    kv_layout       lay;
    page_key        seed_key;

    // Warm RAM KV page slab (4 KiB-aligned; CUDA-pinned if <= 256 MiB for zero-copy H2D)
    pinned_buffer              ram_arena;
    uint32_t                   n_ram_slots = 0;
    std::vector<ram_slot_meta> ram_meta;
    std::vector<uint32_t>      ram_free;
    index_arc                  ram_lru;
    bool                       lazy_nvme_offload = false;
    std::unordered_map<page_key, uint32_t, page_key_hash> ram_index;

    // Warm RAM recurrent sidecar cache (bounded small LRU)
    std::unordered_map<page_key, std::shared_ptr<pinned_buffer>, page_key_hash> ram_sidecars;
    std::deque<page_key> ram_sidecar_fifo;
    size_t max_ram_sidecars = 16;

    // Cold NVMe pool (`flashkv.pool`) + manifest (`flashkv.index`)
    std::unique_ptr<io_link>    nvme;
    std::string                 pool_path;
    std::string                 manifest_path;
    uint32_t                    n_disk_page_slots = 0;
    uint64_t                    disk_sidecar_base_offset = 0;
    uint32_t                    n_disk_sidecar_slots = 0;
    std::vector<disk_slot_meta> disk_page_meta;
    std::vector<uint32_t>       disk_page_free;
    index_lru                   disk_page_lru;
    std::unordered_map<page_key, uint32_t, page_key_hash> disk_page_index;

    std::vector<disk_slot_meta> disk_sidecar_meta;
    std::vector<uint32_t>       disk_sidecar_free;
    index_lru                   disk_sidecar_lru;
    std::unordered_map<page_key, uint32_t, page_key_hash> disk_sidecar_index;

    // Double-buffered CUDA-pinned staging buffers for 3-stage pipeline:
    //   NVMe io_uring -> nvme_stage[c&1] -> CPU repack -> dma_stage[c&1] -> Multi-GPU Async H2D
    pinned_buffer nvme_stage[2];
    pinned_buffer dma_stage[2];
    // Pre-allocated CUDA-pinned staging for hybrid recurrent sidecars (avoids cudaHostAlloc on hot path!)
    pinned_buffer sidecar_dma_stage;
    uint32_t      chunk_max_pages = 1;
    std::mutex    transfer_mutex; // serializes staging buffer use across concurrent slots

    // Background async NVMe write-behind thread
    mutable std::mutex          index_mutex;
    std::condition_variable     writer_cv;
    mutable std::condition_variable flush_cv;
    std::condition_variable     standalone_cv;
    std::deque<write_job>       write_queue;
    size_t                      inflight_writes = 0;
    size_t                      inflight_standalone_bytes = 0;
    size_t                      max_standalone_bytes = 64ULL << 20;
    bool                        stop_writer = false;
    std::thread                 writer_thread;

    // Non-blocking background ingest worker: offloads CPU strip-repacking, CRC32C,
    // and RAM/NVMe admission off the server's main inference thread!
    static constexpr size_t                        k_max_ingest_bufs = 4;
    size_t                                         ingest_stage_bytes = 0;
    mutable std::mutex                             ingest_mutex;
    std::condition_variable                        ingest_cv;
    mutable std::condition_variable                ingest_done_cv;
    std::condition_variable                        ingest_pool_cv;
    std::deque<ingest_job>                         ingest_queue;
    std::vector<std::shared_ptr<pinned_buffer>>    ingest_buf_pool;
    size_t                                         ingest_bufs_created = 0;
    size_t                                         inflight_ingest = 0;
    bool                                           stop_ingest = false;
    std::thread                                    ingest_thread;
    std::unordered_set<page_key, page_key_hash>    pending_ingest_keys;
    std::unordered_set<page_key, page_key_hash>    pending_sidecar_keys;

    // Telemetry
    std::atomic<uint64_t> stat_ram_hits{0};
    std::atomic<uint64_t> stat_disk_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_pages_saved{0};
    std::atomic<uint64_t> stat_pages_dedup{0};
    std::atomic<uint64_t> stat_pages_restored{0};
    std::atomic<uint64_t> stat_sidecars_saved{0};
    std::atomic<uint64_t> stat_sidecars_restored{0};
    std::atomic<uint64_t> stat_ram_evictions{0};
    std::atomic<uint64_t> stat_disk_evictions{0};
    std::atomic<uint64_t> stat_crc_errors{0};
    std::atomic<uint64_t> stat_restore_calls{0};
    std::atomic<uint64_t> stat_save_calls{0};
    std::atomic<uint64_t> stat_restore_ns{0};
    std::atomic<uint64_t> stat_save_d2h_ns{0};
    std::atomic<uint64_t> stat_tokens_restored{0};

    impl(const kv_store_config & config, kv_layout layout)
        : cfg(config), lay(std::move(layout)) {
        if (lay.page_stride_bytes == 0) {
            lay.finalize();
        }
        if (lay.page_stride_bytes == 0) {
            throw std::invalid_argument("flash_kv: layout has zero KV payload size");
        }
        seed_key = make_layout_seed(lay.model_fingerprint, lay.layout_fingerprint, lay.page_tokens);

        // 1. Allocate double-buffered CUDA-pinned staging buffers (default 4 x 16 MiB = 64 MiB).
        const uint64_t total_stage = std::max<uint64_t>(uint64_t(cfg.staging_mib) << 20, lay.page_stride_bytes * 4ULL);
        const uint64_t per_buf = align_up_4k(std::max<uint64_t>(total_stage / 4ULL, lay.page_stride_bytes));
        chunk_max_pages = uint32_t(std::clamp<uint64_t>(per_buf / lay.page_stride_bytes, 1ULL, 32ULL));
        const size_t stage_bytes = size_t(chunk_max_pages) * size_t(lay.page_stride_bytes);
        ingest_stage_bytes = stage_bytes;
        max_standalone_bytes = std::max<size_t>(64ULL << 20, size_t(cfg.staging_mib) << 21);
        for (int b = 0; b < 2; ++b) {
            nvme_stage[b] = pinned_buffer(stage_bytes, true);
            dma_stage[b]  = pinned_buffer(stage_bytes, true);
        }
        if (lay.has_recurrent() && lay.sidecar_stride_bytes > 0) {
            sidecar_dma_stage = pinned_buffer(size_t(lay.sidecar_stride_bytes), true);
        }

        // 2. Allocate Warm RAM slab (4 KiB-aligned; CUDA-pinned directly if <= 256 MiB for fast init).
        if (cfg.ram_budget_bytes >= lay.page_stride_bytes) {
            const uint64_t max_slots = std::min<uint64_t>(
                    cfg.ram_budget_bytes / lay.page_stride_bytes,
                    uint64_t(std::numeric_limits<uint32_t>::max() - 1));
            n_ram_slots = uint32_t(max_slots);
            const size_t ram_bytes = size_t(n_ram_slots) * size_t(lay.page_stride_bytes);
            const bool pin_ram = (ram_bytes <= (256ULL << 20));
            ram_arena = pinned_buffer(ram_bytes, pin_ram);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            if (!pin_ram && ram_arena) {
                ::madvise(ram_arena.data(), ram_arena.size(), MADV_HUGEPAGE);
            }
#endif
            ram_meta.resize(n_ram_slots);
            ram_free.reserve(n_ram_slots);
            for (uint32_t i = n_ram_slots; i > 0; --i) {
                ram_free.push_back(i - 1);
            }
            ram_lru.init(n_ram_slots);
        }
        if (const char * ev = std::getenv("ESE_FLASH_KV_LAZY_OFFLOAD")) {
            lazy_nvme_offload = (ev[0] != '\0' && std::strcmp(ev, "0") != 0);
        }

        // 3. Initialize Cold NVMe pool if `cfg.dir` is configured.
        if (!cfg.dir.empty() && cfg.disk_budget_bytes >= lay.page_stride_bytes) {
            namespace fs = std::filesystem;
            fs::create_directories(cfg.dir);
            pool_path     = (fs::path(cfg.dir) / "flashkv.pool").string();
            manifest_path = (fs::path(cfg.dir) / "flashkv.index").string();

            uint64_t sidecar_bytes_budget = 0;
            if (lay.has_recurrent() && lay.sidecar_stride_bytes > 0) {
                const uint64_t quarter = cfg.disk_budget_bytes / 4ULL;
                const uint64_t max_sc = std::min<uint64_t>(64ULL, quarter / lay.sidecar_stride_bytes);
                n_disk_sidecar_slots = uint32_t(std::max<uint64_t>(max_sc,
                        cfg.disk_budget_bytes >= lay.sidecar_stride_bytes * 2 ? 1ULL : 0ULL));
                sidecar_bytes_budget = uint64_t(n_disk_sidecar_slots) * lay.sidecar_stride_bytes;
            }
            const uint64_t page_bytes_budget = cfg.disk_budget_bytes > sidecar_bytes_budget
                ? (cfg.disk_budget_bytes - sidecar_bytes_budget) : 0;
            n_disk_page_slots = uint32_t(std::min<uint64_t>(
                    page_bytes_budget / lay.page_stride_bytes,
                    uint64_t(std::numeric_limits<uint32_t>::max() - 1)));
            disk_sidecar_base_offset = uint64_t(n_disk_page_slots) * lay.page_stride_bytes;
            const uint64_t exact_pool_bytes = disk_sidecar_base_offset + sidecar_bytes_budget;

            if (n_disk_page_slots > 0) {
                io_link_config io_cfg;
                io_cfg.path = pool_path;
                io_cfg.capacity_bytes = exact_pool_bytes;
                io_cfg.queue_depth = cfg.queue_depth;
                io_cfg.max_coalesce_bytes = 262144;
                io_cfg.use_direct_io = cfg.use_direct_io;
                io_cfg.create_or_truncate = !cfg.persist_index;
                io_cfg.backend = cfg.backend;
                nvme = std::make_unique<io_link>(io_cfg);

                // Best-effort register nvme_stage[0..1] as fixed io_uring buffers!
                nvme->register_fixed_buffers({
                    { nvme_stage[0].data(), nvme_stage[0].size() },
                    { nvme_stage[1].data(), nvme_stage[1].size() },
                });

                disk_page_meta.resize(n_disk_page_slots);
                disk_page_lru.init(n_disk_page_slots);
                disk_sidecar_meta.resize(n_disk_sidecar_slots);
                disk_sidecar_lru.init(n_disk_sidecar_slots);

                bool reloaded = false;
                if (cfg.persist_index) {
                    reloaded = load_manifest_locked();
                }
                if (!reloaded) {
                    rebuild_disk_free_lists_locked();
                }

                stop_writer = false;
                writer_thread = std::thread([this]() { writer_loop(); });
            }
        }

        // 4. Start non-blocking background save-ingest worker (repacks D2H strips, computes
        //    CRC32C, and admits pages into RAM + async NVMe write queue off the main thread).
        stop_ingest = false;
        ingest_thread = std::thread([this]() { ingest_loop(); });
    }

    ~impl() {
        if (ingest_thread.joinable()) {
            drain_ingest();
            {
                std::lock_guard<std::mutex> lock(ingest_mutex);
                stop_ingest = true;
            }
            ingest_cv.notify_all();
            ingest_thread.join();
        }
        if (writer_thread.joinable()) {
            flush();
            {
                std::lock_guard<std::mutex> lock(index_mutex);
                stop_writer = true;
            }
            writer_cv.notify_all();
            writer_thread.join();
        }
        if (nvme && cfg.persist_index) {
            try {
                save_manifest();
            } catch (...) {
            }
        }
        if (nvme) {
            nvme->unregister_fixed_buffers();
            nvme.reset();
        }
    }

    uint8_t * ram_slot_ptr(uint32_t slot) {
        return ram_arena.data() + size_t(slot) * size_t(lay.page_stride_bytes);
    }

    const uint8_t * ram_slot_ptr(uint32_t slot) const {
        return ram_arena.data() + size_t(slot) * size_t(lay.page_stride_bytes);
    }

    uint64_t disk_page_offset(uint32_t slot) const {
        return uint64_t(slot) * lay.page_stride_bytes;
    }

    uint64_t disk_sidecar_offset(uint32_t slot) const {
        return disk_sidecar_base_offset + uint64_t(slot) * lay.sidecar_stride_bytes;
    }

    void stamp_footer(uint8_t * slot_buf, uint64_t stride, uint64_t payload_bytes,
            page_key key, uint32_t flags) const {
        page_footer ft;
        ft.magic = k_page_magic;
        ft.flags = flags;
        ft.key_hi = key.hi;
        ft.key_lo = key.lo;
        ft.payload_bytes = uint32_t(payload_bytes);
        ft.checksum = cfg.verify_crc ? crc32c(slot_buf, size_t(payload_bytes)) : 0u;
        const size_t pad_off = size_t(payload_bytes);
        if (stride > pad_off + sizeof(page_footer)) {
            std::memset(slot_buf + pad_off, 0, size_t(stride) - pad_off - sizeof(page_footer));
        }
        std::memcpy(slot_buf + size_t(stride) - sizeof(page_footer), &ft, sizeof(ft));
    }

    bool verify_footer(const uint8_t * slot_buf, uint64_t stride, uint64_t expected_payload,
            page_key expected_key, uint32_t expected_flags) const {
        page_footer ft;
        std::memcpy(&ft, slot_buf + size_t(stride) - sizeof(page_footer), sizeof(ft));
        if (ft.magic != k_page_magic || ft.flags != expected_flags ||
                ft.key_hi != expected_key.hi || ft.key_lo != expected_key.lo ||
                ft.payload_bytes != uint32_t(expected_payload)) {
            return false;
        }
        if (cfg.verify_crc) {
            const uint32_t actual = crc32c(slot_buf, size_t(expected_payload));
            if (actual != ft.checksum) {
                return false;
            }
        }
        return true;
    }

    void rebuild_disk_free_lists_locked() {
        disk_page_index.clear();
        disk_page_free.clear();
        disk_page_lru.clear();
        disk_page_meta.assign(n_disk_page_slots, {});
        for (uint32_t i = n_disk_page_slots; i > 0; --i) {
            disk_page_free.push_back(i - 1);
        }
        disk_sidecar_index.clear();
        disk_sidecar_free.clear();
        disk_sidecar_lru.clear();
        disk_sidecar_meta.assign(n_disk_sidecar_slots, {});
        for (uint32_t i = n_disk_sidecar_slots; i > 0; --i) {
            disk_sidecar_free.push_back(i - 1);
        }
    }

    // Allocate or ARC-evict an unpinned RAM slot. Returns UINT32_MAX if all slots pinned or RAM=0.
    // Under Eviction-Aware Lazy NVMe Offload (ESE_FLASH_KV_LAZY_OFFLOAD=1), proven-reusable T2
    // victims that are not yet persisted on NVMe are spilled asynchronously upon eviction while
    // one-shot T1 pages are dropped cleanly with zero SSD write amplification.
    uint32_t alloc_ram_slot_locked() {
        if (n_ram_slots == 0) return UINT32_MAX;
        if (!ram_free.empty()) {
            const uint32_t s = ram_free.back();
            ram_free.pop_back();
            return s;
        }
        auto pick_from = [&](index_lru & list) -> uint32_t {
            uint32_t cur = list.tail;
            while (cur != index_lru::k_none) {
                if (ram_meta[cur].pin_count == 0) {
                    return cur;
                }
                cur = list.nodes[cur].prev;
            }
            return index_lru::k_none;
        };
        const bool prefer_t1 = (ram_lru.t1_size > 0 && ram_lru.t1_size >= ram_lru.target_t1);
        uint32_t victim = prefer_t1 ? pick_from(ram_lru.t1) : pick_from(ram_lru.t2);
        if (victim == index_lru::k_none) {
            victim = prefer_t1 ? pick_from(ram_lru.t2) : pick_from(ram_lru.t1);
        }
        if (victim != index_lru::k_none) {
            const uint8_t from_list = ram_lru.slot_list[victim];
            ram_lru.unlink(victim);
            if (ram_meta[victim].occupied) {
                const page_key ev_key = ram_meta[victim].key;
                if (lazy_nvme_offload && from_list == 2u && nvme &&
                    disk_page_index.find(ev_key) == disk_page_index.end() &&
                    inflight_standalone_bytes < max_standalone_bytes) {
                    const uint32_t ds = alloc_disk_page_slot_locked();
                    if (ds != UINT32_MAX) {
                        auto spill = std::make_shared<pinned_buffer>(size_t(lay.page_stride_bytes), false);
                        std::memcpy(spill->data(), ram_slot_ptr(victim), size_t(lay.page_stride_bytes));
                        disk_page_meta[ds] = { true, false, ev_key };
                        disk_page_index[ev_key] = ds;
                        inflight_standalone_bytes += lay.page_stride_bytes;
                        write_queue.push_back({ false, ev_key, UINT32_MAX, ds, std::move(spill) });
                        writer_cv.notify_one();
                    }
                }
                ram_lru.record_eviction_ghost(from_list, ev_key);
                ram_index.erase(ev_key);
                ram_meta[victim].occupied = false;
                stat_ram_evictions.fetch_add(1, std::memory_order_relaxed);
            }
            return victim;
        }
        return UINT32_MAX;
    }

    uint32_t alloc_disk_page_slot_locked() {
        if (n_disk_page_slots == 0) return UINT32_MAX;
        if (!disk_page_free.empty()) {
            const uint32_t s = disk_page_free.back();
            disk_page_free.pop_back();
            return s;
        }
        uint32_t cur = disk_page_lru.tail;
        while (cur != index_lru::k_none) {
            if (disk_page_meta[cur].committed) {
                disk_page_lru.unlink(cur);
                if (disk_page_meta[cur].occupied) {
                    disk_page_index.erase(disk_page_meta[cur].key);
                    disk_page_meta[cur].occupied = false;
                    disk_page_meta[cur].committed = false;
                    stat_disk_evictions.fetch_add(1, std::memory_order_relaxed);
                }
                return cur;
            }
            cur = disk_page_lru.nodes[cur].prev;
        }
        return UINT32_MAX;
    }

    uint32_t alloc_disk_sidecar_slot_locked() {
        if (n_disk_sidecar_slots == 0) return UINT32_MAX;
        if (!disk_sidecar_free.empty()) {
            const uint32_t s = disk_sidecar_free.back();
            disk_sidecar_free.pop_back();
            return s;
        }
        uint32_t cur = disk_sidecar_lru.tail;
        while (cur != index_lru::k_none) {
            if (disk_sidecar_meta[cur].committed) {
                disk_sidecar_lru.unlink(cur);
                if (disk_sidecar_meta[cur].occupied) {
                    disk_sidecar_index.erase(disk_sidecar_meta[cur].key);
                    disk_sidecar_meta[cur].occupied = false;
                    disk_sidecar_meta[cur].committed = false;
                }
                return cur;
            }
            cur = disk_sidecar_lru.nodes[cur].prev;
        }
        return UINT32_MAX;
    }

    void writer_loop() {
        std::vector<write_job> batch;
        batch.reserve(64);
        std::vector<io_request> reqs;
        reqs.reserve(64);

        while (true) {
            batch.clear();
            {
                std::unique_lock<std::mutex> lock(index_mutex);
                writer_cv.wait(lock, [this]() { return stop_writer || !write_queue.empty(); });
                if (stop_writer && write_queue.empty()) {
                    return;
                }
                while (!write_queue.empty() && batch.size() < 64) {
                    batch.push_back(std::move(write_queue.front()));
                    write_queue.pop_front();
                }
                inflight_writes += batch.size();
            }

            reqs.clear();
            for (const auto & j : batch) {
                if (j.is_sidecar) {
                    append_chunked_io(reqs,
                            disk_sidecar_offset(j.disk_slot),
                            j.buf->data(),
                            lay.sidecar_stride_bytes);
                } else if (j.ram_slot == UINT32_MAX) {
                    reqs.push_back({
                        disk_page_offset(j.disk_slot),
                        j.buf->data(),
                        uint32_t(lay.page_stride_bytes),
                    });
                } else {
                    reqs.push_back({
                        disk_page_offset(j.disk_slot),
                        ram_slot_ptr(j.ram_slot),
                        uint32_t(lay.page_stride_bytes),
                    });
                }
            }

            bool ok = true;
            try {
                auto h = nvme->submit_write(reqs);
                nvme->finish(h);
            } catch (...) {
                ok = false;
            }

            {
                std::lock_guard<std::mutex> lock(index_mutex);
                bool freed_standalone = false;
                for (const auto & j : batch) {
                    if (j.is_sidecar) {
                        auto & dm = disk_sidecar_meta[j.disk_slot];
                        if (ok && dm.occupied && dm.key == j.key) {
                            dm.committed = true;
                            disk_sidecar_lru.touch_mru(j.disk_slot);
                        } else if (!ok && dm.occupied && dm.key == j.key) {
                            disk_sidecar_index.erase(j.key);
                            dm = {};
                            disk_sidecar_free.push_back(j.disk_slot);
                        }
                    } else {
                        if (j.ram_slot == UINT32_MAX) {
                            if (inflight_standalone_bytes >= lay.page_stride_bytes) {
                                inflight_standalone_bytes -= lay.page_stride_bytes;
                            } else {
                                inflight_standalone_bytes = 0;
                            }
                            freed_standalone = true;
                        } else {
                            auto & rm = ram_meta[j.ram_slot];
                            if (rm.pin_count > 0) --rm.pin_count;
                        }
                        auto & dm = disk_page_meta[j.disk_slot];
                        if (ok && dm.occupied && dm.key == j.key) {
                            dm.committed = true;
                            disk_page_lru.touch_mru(j.disk_slot);
                        } else if (!ok && dm.occupied && dm.key == j.key) {
                            disk_page_index.erase(j.key);
                            dm = {};
                            disk_page_free.push_back(j.disk_slot);
                        }
                    }
                }
                inflight_writes -= batch.size();
                if (freed_standalone) {
                    standalone_cv.notify_all();
                }
                if (write_queue.empty() && inflight_writes == 0) {
                    flush_cv.notify_all();
                }
            }
        }
    }

    std::shared_ptr<pinned_buffer> acquire_ingest_buf() {
        std::unique_lock<std::mutex> lock(ingest_mutex);
        if (!ingest_buf_pool.empty()) {
            auto buf = std::move(ingest_buf_pool.back());
            ingest_buf_pool.pop_back();
            return buf;
        }
        if (ingest_bufs_created < k_max_ingest_bufs) {
            ++ingest_bufs_created;
            lock.unlock();
            return std::make_shared<pinned_buffer>(ingest_stage_bytes, true);
        }
        ingest_pool_cv.wait(lock, [this]() { return !ingest_buf_pool.empty(); });
        auto buf = std::move(ingest_buf_pool.back());
        ingest_buf_pool.pop_back();
        return buf;
    }

    void ingest_loop() {
        while (true) {
            ingest_job job;
            {
                std::unique_lock<std::mutex> lock(ingest_mutex);
                ingest_cv.wait(lock, [this]() { return stop_ingest || !ingest_queue.empty(); });
                if (stop_ingest && ingest_queue.empty()) {
                    return;
                }
                job = std::move(ingest_queue.front());
                ingest_queue.pop_front();
                ++inflight_ingest;
            }

            if (job.is_sidecar) {
                if (job.raw_buf) {
                    admit_sidecar(job.sidecar_key, std::move(job.raw_buf));
                }
                std::lock_guard<std::mutex> lock(index_mutex);
                pending_sidecar_keys.erase(job.sidecar_key);
            } else {
                const uint8_t * strip_base = job.raw_buf ? job.raw_buf->data() : nullptr;
                if (strip_base != nullptr) {
                    if (job.pre_packed) {
                        if (!job.keys.empty()) {
                            (void) admit_prepared_page(job.keys[0], strip_base, size_t(lay.kv_payload_bytes));
                        }
                    } else {
                        const uint32_t n_run_pages = job.n_run_pages;
                        const uint32_t n_run_rows  = n_run_pages * lay.page_tokens;
                        for (uint32_t rp = 0; rp < n_run_pages && rp < job.keys.size(); ++rp) {
                            (void) admit_page_in_place(job.keys[rp], [&](uint8_t * dst_page, size_t) {
                                size_t s_off = 0;
                                for (const auto & b : lay.kv_bindings) {
                                    const size_t page_slice = size_t(b.row_bytes) * lay.page_tokens;
                                    std::memcpy(dst_page + size_t(b.page_offset),
                                            strip_base + s_off + size_t(rp) * page_slice,
                                            page_slice);
                                    s_off += size_t(b.row_bytes) * n_run_rows;
                                }
                            });
                        }
                    }
                }
                std::lock_guard<std::mutex> lock(index_mutex);
                for (const auto & k : job.keys) {
                    pending_ingest_keys.erase(k);
                }
            }

            {
                std::lock_guard<std::mutex> lock(ingest_mutex);
                if (job.from_pool && job.raw_buf) {
                    ingest_buf_pool.push_back(std::move(job.raw_buf));
                    ingest_pool_cv.notify_one();
                }
                if (inflight_ingest > 0) --inflight_ingest;
                if (ingest_queue.empty() && inflight_ingest == 0) {
                    ingest_done_cv.notify_all();
                }
            }
        }
    }

    void drain_ingest() const {
        std::unique_lock<std::mutex> lock(ingest_mutex);
        ingest_done_cv.wait(lock, [this]() { return ingest_queue.empty() && inflight_ingest == 0; });
    }

    void flush() {
        drain_ingest();
        std::unique_lock<std::mutex> lock(index_mutex);
        flush_cv.wait(lock, [this]() { return write_queue.empty() && inflight_writes == 0; });
    }

    // Reserve a RAM slot (or fallback temp buffer) and publish a page written in-place
    // by `writer_fn(uint8_t * dst, size_t payload_bytes)` to avoid redundant host copies.
    template <typename WriterFn>
    bool admit_page_in_place(page_key key, WriterFn && writer_fn) {
        uint32_t rs = UINT32_MAX;
        {
            std::lock_guard<std::mutex> lock(index_mutex);
            if (ram_index.find(key) != ram_index.end()) {
                ram_lru.touch_mru(ram_index[key]);
                stat_pages_dedup.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (disk_page_index.find(key) != disk_page_index.end()) {
                stat_pages_dedup.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            rs = alloc_ram_slot_locked();
            if (rs != UINT32_MAX) {
                // Pin while filling outside the lock so no eviction can reclaim `rs`.
                ram_meta[rs] = { false, key, 1u };
            }
        }

        if (rs == UINT32_MAX) {
            if (!nvme) return false;
            {
                std::unique_lock<std::mutex> lock(index_mutex);
                standalone_cv.wait(lock, [this]() {
                    return stop_writer || inflight_standalone_bytes < max_standalone_bytes;
                });
            }
            auto tmp = std::make_shared<pinned_buffer>(size_t(lay.page_stride_bytes), false);
            writer_fn(tmp->data(), size_t(lay.kv_payload_bytes));
            stamp_footer(tmp->data(), lay.page_stride_bytes, lay.kv_payload_bytes, key, 0u);
            std::unique_lock<std::mutex> lock(index_mutex);
            if (ram_index.find(key) != ram_index.end() || disk_page_index.find(key) != disk_page_index.end()) {
                stat_pages_dedup.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            uint32_t ds = alloc_disk_page_slot_locked();
            if (ds == UINT32_MAX && (!write_queue.empty() || inflight_writes > 0)) {
                // Wait briefly for in-flight disk writes to commit so LRU can evict cleanly.
                flush_cv.wait(lock, [this]() { return write_queue.empty() && inflight_writes == 0; });
                ds = alloc_disk_page_slot_locked();
            }
            if (ds == UINT32_MAX) return false;
            disk_page_meta[ds] = { true, false, key };
            disk_page_index[key] = ds;
            inflight_standalone_bytes += lay.page_stride_bytes;
            write_queue.push_back({ false, key, UINT32_MAX, ds, std::move(tmp) });
            writer_cv.notify_one();
            stat_pages_saved.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        // Fill RAM slot directly (zero extra page_tmp copy) and compute CRC32C outside lock!
        uint8_t * dst = ram_slot_ptr(rs);
        writer_fn(dst, size_t(lay.kv_payload_bytes));
        stamp_footer(dst, lay.page_stride_bytes, lay.kv_payload_bytes, key, 0u);

        std::lock_guard<std::mutex> lock(index_mutex);
        if (ram_index.find(key) != ram_index.end() || disk_page_index.find(key) != disk_page_index.end()) {
            ram_meta[rs] = {};
            ram_free.push_back(rs);
            stat_pages_dedup.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        ram_meta[rs].occupied = true;
        ram_meta[rs].key = key;
        ram_index[key] = rs;
        ram_lru.admit(rs, key);
        stat_pages_saved.fetch_add(1, std::memory_order_relaxed);

        if (nvme && !lazy_nvme_offload) {
            const uint32_t ds = alloc_disk_page_slot_locked();
            if (ds != UINT32_MAX) {
                disk_page_meta[ds] = { true, false, key };
                disk_page_index[key] = ds;
                // Keep pin_count == 1 for the async writer thread!
                write_queue.push_back({ false, key, rs, ds, {} });
                writer_cv.notify_one();
                return true;
            }
        }
        if (ram_meta[rs].pin_count > 0) --ram_meta[rs].pin_count;
        return true;
    }

    // Admit a fully prepared page buffer into RAM + enqueue background NVMe write-behind.
    bool admit_prepared_page(page_key key, const uint8_t * payload, size_t payload_len) {
        if (payload_len != lay.kv_payload_bytes) return false;
        return admit_page_in_place(key, [&](uint8_t * dst, size_t len) {
            std::memcpy(dst, payload, len);
        });
    }

    void admit_sidecar(page_key key, std::shared_ptr<pinned_buffer> buf) {
        stamp_footer(buf->data(), lay.sidecar_stride_bytes, lay.recurrent_payload_bytes, key, k_flag_sidecar);
        std::lock_guard<std::mutex> lock(index_mutex);
        if (ram_sidecars.find(key) == ram_sidecars.end()) {
            if (ram_sidecars.size() >= max_ram_sidecars && !ram_sidecar_fifo.empty()) {
                ram_sidecars.erase(ram_sidecar_fifo.front());
                ram_sidecar_fifo.pop_front();
            }
            ram_sidecars[key] = buf;
            ram_sidecar_fifo.push_back(key);
        }
        stat_sidecars_saved.fetch_add(1, std::memory_order_relaxed);

        if (nvme && n_disk_sidecar_slots > 0 && disk_sidecar_index.find(key) == disk_sidecar_index.end()) {
            const uint32_t ds = alloc_disk_sidecar_slot_locked();
            if (ds != UINT32_MAX) {
                disk_sidecar_meta[ds] = { true, false, key };
                disk_sidecar_index[key] = ds;
                write_queue.push_back({ true, key, 0u, ds, std::move(buf) });
                writer_cv.notify_one();
            }
        }
    }

    bool has_sidecar_locked(page_key key) const {
        if (ram_sidecars.find(key) != ram_sidecars.end()) return true;
        auto it = disk_sidecar_index.find(key);
        return it != disk_sidecar_index.end() && disk_sidecar_meta[it->second].committed;
    }

    prefix_match_result match_prefix(const int32_t * tokens, size_t n_tokens, uint32_t start_page) const {
        prefix_match_result res;
        const uint32_t total_pages = uint32_t(n_tokens / lay.page_tokens);
        if (total_pages == 0 || start_page >= total_pages) {
            return res;
        }

        // Ensure any in-flight background prefix saves are published before matching.
        drain_ingest();

        // Compute Merkle chain keys [0 .. total_pages).
        std::vector<page_key> all_keys;
        all_keys.reserve(total_pages);
        page_key cur = seed_key;
        for (uint32_t p = 0; p < total_pages; ++p) {
            cur = chain_page_key(cur, tokens + size_t(p) * lay.page_tokens, lay.page_tokens, p);
            all_keys.push_back(cur);
        }

        std::unique_lock<std::mutex> lock(index_mutex);
        auto scan_prefix = [&](uint32_t & out_p, uint32_t & out_ram, uint32_t & out_disk,
                               uint32_t & out_hyb_end, uint32_t & out_hyb_ram, uint32_t & out_hyb_disk,
                               bool & saw_uncommitted) {
            out_p = start_page;
            out_ram = 0; out_disk = 0;
            out_hyb_end = 0; out_hyb_ram = 0; out_hyb_disk = 0;
            saw_uncommitted = false;
            for (; out_p < total_pages; ++out_p) {
                const page_key k = all_keys[out_p];
                if (ram_index.find(k) != ram_index.end()) {
                    ++out_ram;
                } else {
                    auto it = disk_page_index.find(k);
                    if (it != disk_page_index.end()) {
                        if (disk_page_meta[it->second].committed) {
                            ++out_disk;
                        } else {
                            saw_uncommitted = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (lay.has_recurrent()) {
                    if (has_sidecar_locked(k)) {
                        out_hyb_end  = out_p + 1;
                        out_hyb_ram  = out_ram;
                        out_hyb_disk = out_disk;
                    } else {
                        auto sit = disk_sidecar_index.find(k);
                        if (sit != disk_sidecar_index.end() && !disk_sidecar_meta[sit->second].committed) {
                            saw_uncommitted = true;
                        }
                    }
                }
            }
        };

        uint32_t p = start_page, ram_hits = 0, disk_hits = 0;
        uint32_t best_hybrid_end = 0, best_hybrid_ram = 0, best_hybrid_disk = 0;
        bool saw_uncommitted = false;
        scan_prefix(p, ram_hits, disk_hits, best_hybrid_end, best_hybrid_ram, best_hybrid_disk, saw_uncommitted);
        if (saw_uncommitted && (!write_queue.empty() || inflight_writes > 0)) {
            flush_cv.wait(lock, [this]() { return write_queue.empty() && inflight_writes == 0; });
            scan_prefix(p, ram_hits, disk_hits, best_hybrid_end, best_hybrid_ram, best_hybrid_disk, saw_uncommitted);
        }

        if (lay.has_recurrent()) {
            if (best_hybrid_end > start_page) {
                res.matched_pages = best_hybrid_end;
                res.ram_hit_pages = best_hybrid_ram;
                res.disk_hit_pages = best_hybrid_disk;
                res.has_recurrent_snap = true;
                res.keys.assign(all_keys.begin(), all_keys.begin() + best_hybrid_end);
            }
        } else {
            if (p > start_page) {
                res.matched_pages = p;
                res.ram_hit_pages = ram_hits;
                res.disk_hit_pages = disk_hits;
                res.keys.assign(all_keys.begin(), all_keys.begin() + p);
            }
        }
        return res;
    }

    size_t save_from_tensors(
            const int32_t * tokens,
            size_t n_tokens,
            const uint32_t * cell_indices,
            uint32_t start_page,
            int32_t recurrent_seq_slot) {
        const uint32_t total_pages = uint32_t(n_tokens / lay.page_tokens);
        if (total_pages == 0 || start_page >= total_pages) return 0;

        const uint64_t t0 = now_ns();
        stat_save_calls.fetch_add(1, std::memory_order_relaxed);

        // Compute Merkle keys [0 .. total_pages).
        std::vector<page_key> keys;
        keys.reserve(total_pages);
        page_key cur = seed_key;
        for (uint32_t p = 0; p < total_pages; ++p) {
            cur = chain_page_key(cur, tokens + size_t(p) * lay.page_tokens, lay.page_tokens, p);
            keys.push_back(cur);
        }

        // Identify which pages in [start_page .. total_pages) are NOT yet cached or pending ingest.
        // Reserve them in pending_ingest_keys upfront so back-to-back saves deduplicate 100%.
        std::vector<uint32_t> pages_to_save;
        bool need_sidecar = false;
        const page_key end_key = keys[total_pages - 1];
        {
            std::lock_guard<std::mutex> lock(index_mutex);
            for (uint32_t p = start_page; p < total_pages; ++p) {
                const page_key k = keys[p];
                if (ram_index.find(k) != ram_index.end() ||
                    disk_page_index.find(k) != disk_page_index.end() ||
                    pending_ingest_keys.find(k) != pending_ingest_keys.end()) {
                    stat_pages_dedup.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                pending_ingest_keys.insert(k);
                pages_to_save.push_back(p);
            }
            if (lay.has_recurrent() && recurrent_seq_slot >= 0 && sidecar_dma_stage) {
                if (!has_sidecar_locked(end_key) &&
                    pending_sidecar_keys.find(end_key) == pending_sidecar_keys.end()) {
                    pending_sidecar_keys.insert(end_key);
                    need_sidecar = true;
                }
            }
        }
        if (pages_to_save.empty() && !need_sidecar) {
            stat_save_d2h_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
            return 0;
        }

        std::lock_guard<std::mutex> xfer_lock(transfer_mutex);
        std::vector<uint8_t> split_scratch;
        std::vector<ggml_backend_t> touched;
        size_t newly_saved = 0;

        // Non-blocking save pipeline:
        // Main thread performs ONLY bulk async D2H into a pooled CUDA-pinned strip buffer
        // and immediately hands off strip-repacking, CRC32C, RAM admission, and io_uring
        // NVMe writes to the dedicated background ingest_thread + writer_thread!
        size_t idx = 0;
        while (idx < pages_to_save.size()) {
            const uint32_t p0 = pages_to_save[idx];
            const size_t tok0 = size_t(p0) * lay.page_tokens;
            auto page_is_contiguous = [&](uint32_t p) -> bool {
                const size_t base = size_t(p) * lay.page_tokens;
                const uint32_t c0 = cell_indices[base];
                for (uint32_t t = 1; t < lay.page_tokens; ++t) {
                    if (cell_indices[base + t] != c0 + t) return false;
                }
                return true;
            };

            if (page_is_contiguous(p0)) {
                size_t run_end = idx + 1;
                uint32_t expected_cell = cell_indices[tok0] + lay.page_tokens;
                while (run_end < pages_to_save.size() &&
                        (run_end - idx) < chunk_max_pages &&
                        pages_to_save[run_end] == pages_to_save[run_end - 1] + 1 &&
                        page_is_contiguous(pages_to_save[run_end]) &&
                        cell_indices[size_t(pages_to_save[run_end]) * lay.page_tokens] == expected_cell) {
                    expected_cell += lay.page_tokens;
                    ++run_end;
                }

                const uint32_t n_run_pages = uint32_t(run_end - idx);
                const uint32_t n_run_rows  = n_run_pages * lay.page_tokens;
                const uint32_t cell_start  = cell_indices[tok0];

                auto raw_strip = acquire_ingest_buf();
                touched.clear();
                uint8_t * strip_base = raw_strip->data();
                size_t strip_off = 0;
                for (const auto & b : lay.kv_bindings) {
                    const size_t strip_bytes = size_t(b.row_bytes) * n_run_rows;
                    tensor_get_rows_async(b, lay.split_backends, cell_start, n_run_rows,
                            strip_base + strip_off, split_scratch, touched);
                    strip_off += strip_bytes;
                }
                for (auto * bk : touched) {
                    ggml_backend_synchronize(bk);
                }

                ingest_job job;
                job.is_sidecar  = false;
                job.raw_buf     = std::move(raw_strip);
                job.n_run_pages = n_run_pages;
                job.pre_packed  = false;
                job.from_pool   = true;
                job.keys.reserve(n_run_pages);
                for (uint32_t rp = 0; rp < n_run_pages; ++rp) {
                    job.keys.push_back(keys[pages_to_save[idx + rp]]);
                }
                {
                    std::lock_guard<std::mutex> lk(ingest_mutex);
                    ingest_queue.push_back(std::move(job));
                }
                ingest_cv.notify_one();
                newly_saved += n_run_pages;
                idx = run_end;
            } else {
                // Disordered cells inside a single page: gather token-by-token into pooled buffer.
                auto raw_strip = acquire_ingest_buf();
                touched.clear();
                uint8_t * stage = raw_strip->data();
                for (const auto & b : lay.kv_bindings) {
                    for (uint32_t t = 0; t < lay.page_tokens; ++t) {
                        const uint32_t c = cell_indices[tok0 + t];
                        tensor_get_rows_async(b, lay.split_backends, c, 1,
                                stage + size_t(b.page_offset) + size_t(t) * b.row_bytes,
                                split_scratch, touched);
                    }
                }
                for (auto * bk : touched) {
                    ggml_backend_synchronize(bk);
                }

                ingest_job job;
                job.is_sidecar  = false;
                job.raw_buf     = std::move(raw_strip);
                job.n_run_pages = 1;
                job.pre_packed  = true;
                job.from_pool   = true;
                job.keys.push_back(keys[p0]);
                {
                    std::lock_guard<std::mutex> lk(ingest_mutex);
                    ingest_queue.push_back(std::move(job));
                }
                ingest_cv.notify_one();
                ++newly_saved;
                ++idx;
            }
        }

        // Save recurrent sidecar snapshot at the final full page boundary for hybrid models.
        if (need_sidecar) {
            touched.clear();
            for (const auto & rb : lay.recurrent_bindings) {
                recurrent_get_async(rb, recurrent_seq_slot,
                        sidecar_dma_stage.data() + size_t(rb.sidecar_offset),
                        split_scratch, touched);
            }
            for (auto * bk : touched) {
                ggml_backend_synchronize(bk);
            }
            auto sc_buf = std::make_shared<pinned_buffer>(size_t(lay.sidecar_stride_bytes), false);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            ::madvise(sc_buf->data(), sc_buf->size(), MADV_HUGEPAGE);
#endif
            std::memcpy(sc_buf->data(), sidecar_dma_stage.data(), size_t(lay.recurrent_payload_bytes));

            ingest_job job;
            job.is_sidecar  = true;
            job.raw_buf     = std::move(sc_buf);
            job.from_pool   = false;
            job.sidecar_key = end_key;
            {
                std::lock_guard<std::mutex> lk(ingest_mutex);
                ingest_queue.push_back(std::move(job));
            }
            ingest_cv.notify_one();
        }

        stat_save_d2h_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return newly_saved;
    }

    bool restore_to_tensors(
            const prefix_match_result & match,
            uint32_t start_page,
            uint32_t dst_cell_base,
            int32_t recurrent_seq_slot) {
        if (match.matched_pages <= start_page || match.keys.size() < match.matched_pages) {
            return false;
        }
        const uint64_t t0 = now_ns();
        stat_restore_calls.fetch_add(1, std::memory_order_relaxed);

        const uint32_t total_restore = match.matched_pages - start_page;

        // Build per-chunk plan: identify RAM hits (pinning them!) vs Cold NVMe disk slots.
        struct page_plan {
            page_key key;
            uint32_t ram_slot  = UINT32_MAX; // pinned while restoring if != UINT32_MAX
            uint32_t disk_slot = UINT32_MAX;
            uint32_t nvme_idx  = UINT32_MAX; // offset index inside nvme_stage[c & 1]
        };
        struct chunk_plan {
            uint32_t first_rel_page = 0;
            std::vector<page_plan> pages;
            std::vector<io_request> nvme_reqs;
            io_batch_handle nvme_handle;
        };

        std::vector<chunk_plan> chunks;
        {
            std::lock_guard<std::mutex> lock(index_mutex);
            for (uint32_t rel = 0; rel < total_restore; rel += chunk_max_pages) {
                const uint32_t cnt = std::min<uint32_t>(chunk_max_pages, total_restore - rel);
                chunk_plan ch;
                ch.first_rel_page = rel;
                ch.pages.reserve(cnt);
                for (uint32_t j = 0; j < cnt; ++j) {
                    const page_key k = match.keys[start_page + rel + j];
                    page_plan pp;
                    pp.key = k;
                    auto rit = ram_index.find(k);
                    if (rit != ram_index.end()) {
                        pp.ram_slot = rit->second;
                        ++ram_meta[pp.ram_slot].pin_count;
                        ram_lru.touch_mru(pp.ram_slot);
                    } else {
                        auto dit = disk_page_index.find(k);
                        if (dit != disk_page_index.end() && disk_page_meta[dit->second].committed) {
                            pp.disk_slot = dit->second;
                            disk_page_lru.touch_mru(pp.disk_slot);
                        } else {
                            // Page evicted between match_prefix() and restore_to_tensors():
                            // unpin everything acquired so far and fail cleanly!
                            for (auto & c : chunks) {
                                for (auto & p : c.pages) {
                                    if (p.ram_slot != UINT32_MAX) --ram_meta[p.ram_slot].pin_count;
                                }
                            }
                            for (auto & p : ch.pages) {
                                if (p.ram_slot != UINT32_MAX) --ram_meta[p.ram_slot].pin_count;
                            }
                            stat_misses.fetch_add(1, std::memory_order_relaxed);
                            return false;
                        }
                    }
                    ch.pages.push_back(pp);
                }
                chunks.push_back(std::move(ch));
            }
        }

        // RAII guard to guarantee all pinned RAM slots are unpinned on any exit path.
        struct unpin_guard {
            impl * self;
            std::vector<chunk_plan> & chunks;
            ~unpin_guard() {
                std::lock_guard<std::mutex> lock(self->index_mutex);
                for (auto & c : chunks) {
                    for (auto & p : c.pages) {
                        if (p.ram_slot != UINT32_MAX && self->ram_meta[p.ram_slot].pin_count > 0) {
                            --self->ram_meta[p.ram_slot].pin_count;
                            p.ram_slot = UINT32_MAX;
                        }
                    }
                }
            }
        } guard{ this, chunks };

        std::lock_guard<std::mutex> xfer_lock(transfer_mutex);

        auto submit_chunk_nvme = [&](size_t c_idx) {
            auto & ch = chunks[c_idx];
            ch.nvme_reqs.clear();
            uint8_t * buf = nvme_stage[c_idx & 1].data();
            uint32_t cold_i = 0;
            for (auto & pp : ch.pages) {
                if (pp.ram_slot == UINT32_MAX && pp.disk_slot != UINT32_MAX) {
                    pp.nvme_idx = cold_i;
                    ch.nvme_reqs.push_back({
                        disk_page_offset(pp.disk_slot),
                        buf + size_t(cold_i) * size_t(lay.page_stride_bytes),
                        uint32_t(lay.page_stride_bytes),
                    });
                    ++cold_i;
                }
            }
            if (!ch.nvme_reqs.empty() && nvme) {
                ch.nvme_handle = nvme->submit_read(ch.nvme_reqs);
            }
        };

        // Look up hybrid recurrent sidecar BEFORE starting KV chunk loop so cold NVMe
        // sidecar reads overlap directly with KV page GPU H2D DMA!
        std::shared_ptr<pinned_buffer> sc_ram_buf;
        uint32_t sc_disk_slot = UINT32_MAX;
        page_key sc_end_key;
        std::vector<io_request> sc_nvme_reqs;
        io_batch_handle sc_nvme_handle;
        if (lay.has_recurrent() && recurrent_seq_slot >= 0) {
            sc_end_key = match.keys[match.matched_pages - 1];
            std::lock_guard<std::mutex> lock(index_mutex);
            auto rit = ram_sidecars.find(sc_end_key);
            if (rit != ram_sidecars.end()) {
                sc_ram_buf = rit->second;
            } else {
                auto dit = disk_sidecar_index.find(sc_end_key);
                if (dit != disk_sidecar_index.end() && disk_sidecar_meta[dit->second].committed) {
                    sc_disk_slot = dit->second;
                    disk_sidecar_lru.touch_mru(sc_disk_slot);
                }
            }
        }

        // Kick off lookahead NVMe read for chunk 0 immediately!
        if (!chunks.empty()) {
            submit_chunk_nvme(0);
        }
        // If hybrid sidecar is cold on NVMe and only 1 KV chunk exists, kick it off now too!
        bool sc_submitted = false;
        auto maybe_submit_sidecar_nvme = [&]() {
            if (!sc_submitted && !sc_ram_buf && sc_disk_slot != UINT32_MAX && nvme && sidecar_dma_stage) {
                sc_nvme_reqs.clear();
                append_chunked_io(sc_nvme_reqs,
                        disk_sidecar_offset(sc_disk_slot),
                        sidecar_dma_stage.data(),
                        lay.sidecar_stride_bytes);
                sc_nvme_handle = nvme->submit_read(sc_nvme_reqs);
                sc_submitted = true;
            }
        };
        if (chunks.size() <= 1) {
            maybe_submit_sidecar_nvme();
        }

        std::vector<uint8_t> split_scratch;
        std::vector<ggml_backend_t> prev_touched[2];
        bool ok = true;
        uint64_t restored_ram = 0;
        uint64_t restored_disk = 0;

        for (size_t c = 0; c < chunks.size(); ++c) {
            auto & ch = chunks[c];
            const size_t slot_parity = c & 1;

            // 1. Kick off chunk c+1 NVMe read into the other parity buffer RIGHT NOW
            //    so NVMe reads chunk c+1 in parallel while we repack & DMA chunk c!
            if (c + 1 < chunks.size() && ok) {
                submit_chunk_nvme(c + 1);
            } else if (ok) {
                // Last KV chunk already in flight: overlap cold hybrid sidecar NVMe read with chunk c GPU DMA!
                maybe_submit_sidecar_nvme();
            }

            // 2. Finish chunk c's NVMe read.
            if (ch.nvme_handle.valid()) {
                try {
                    nvme->finish(ch.nvme_handle);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) continue;

            // 3. Verify integrity of cold NVMe pages (hardware SSE4.2 CRC32C @ >20 GB/s).
            const uint8_t * nvme_buf = nvme_stage[slot_parity].data();
            for (auto & pp : ch.pages) {
                if (pp.nvme_idx != UINT32_MAX) {
                    const uint8_t * raw = nvme_buf + size_t(pp.nvme_idx) * size_t(lay.page_stride_bytes);
                    if (!verify_footer(raw, lay.page_stride_bytes, lay.kv_payload_bytes, pp.key, 0u)) {
                        stat_crc_errors.fetch_add(1, std::memory_order_relaxed);
                        ok = false;
                        break;
                    }
                    ++restored_disk;
                } else {
                    ++restored_ram;
                }
            }
            if (!ok) continue;

            // 4. Before overwriting dma_stage[slot_parity], wait only for the prior
            //    chunk that used THIS same parity buffer (chunk c-2).
            for (auto * bk : prev_touched[slot_parity]) {
                ggml_backend_synchronize(bk);
            }
            prev_touched[slot_parity].clear();

            // 5. Repack each layer strip into CUDA-pinned dma_stage[slot_parity] and
            //    IMMEDIATELY fire async H2D so all GPUs start DMAing during CPU repack!
            const uint32_t n_ch_pages = uint32_t(ch.pages.size());
            const uint32_t n_ch_rows  = n_ch_pages * lay.page_tokens;
            const uint32_t dst_cell   = dst_cell_base + ch.first_rel_page * lay.page_tokens;
            uint8_t * dma_buf = dma_stage[slot_parity].data();

            size_t strip_off = 0;
            for (const auto & b : lay.kv_bindings) {
                const size_t page_slice = size_t(b.row_bytes) * lay.page_tokens;
                const size_t strip_bytes = size_t(b.row_bytes) * n_ch_rows;
                for (uint32_t j = 0; j < n_ch_pages; ++j) {
                    const auto & pp = ch.pages[j];
                    const uint8_t * src_page = (pp.ram_slot != UINT32_MAX)
                        ? ram_slot_ptr(pp.ram_slot)
                        : (nvme_buf + size_t(pp.nvme_idx) * size_t(lay.page_stride_bytes));
                    std::memcpy(dma_buf + strip_off + size_t(j) * page_slice,
                            src_page + size_t(b.page_offset),
                            page_slice);
                }
                tensor_set_rows_async(b, lay.split_backends, dst_cell, n_ch_rows,
                        dma_buf + strip_off, split_scratch, prev_touched[slot_parity]);
                strip_off += strip_bytes;
            }

            // 6. Promote cold NVMe pages into Warm RAM while GPU H2D runs asynchronously!
            if (n_ram_slots > 0) {
                std::lock_guard<std::mutex> lock(index_mutex);
                for (const auto & pp : ch.pages) {
                    if (pp.nvme_idx == UINT32_MAX) continue;
                    if (ram_index.find(pp.key) != ram_index.end()) continue;
                    const uint32_t rs = alloc_ram_slot_locked();
                    if (rs == UINT32_MAX) break;
                    const uint8_t * raw = nvme_buf + size_t(pp.nvme_idx) * size_t(lay.page_stride_bytes);
                    std::memcpy(ram_slot_ptr(rs), raw, size_t(lay.page_stride_bytes));
                    ram_meta[rs] = { true, pp.key, 0u };
                    ram_index[pp.key] = rs;
                    ram_lru.admit(rs, pp.key);
                }
            }
        }

        // Finish any overlapped cold hybrid sidecar NVMe read & launch its multi-GPU H2D!
        std::vector<ggml_backend_t> sc_touched;
        if (sc_nvme_handle.valid()) {
            try {
                nvme->finish(sc_nvme_handle);
            } catch (...) {
                ok = false;
            }
        }
        if (ok && lay.has_recurrent() && recurrent_seq_slot >= 0) {
            const uint8_t * sc_pinned_src = nullptr;
            if (sc_ram_buf) {
                if (sidecar_dma_stage) {
                    // Copy from warm RAM into CUDA-pinned sidecar_dma_stage for 22 GB/s async H2D!
                    std::memcpy(sidecar_dma_stage.data(), sc_ram_buf->data(), size_t(lay.recurrent_payload_bytes));
                    sc_pinned_src = sidecar_dma_stage.data();
                } else {
                    sc_pinned_src = sc_ram_buf->data();
                }
            } else if (sc_submitted && sidecar_dma_stage) {
                if (verify_footer(sidecar_dma_stage.data(), lay.sidecar_stride_bytes,
                        lay.recurrent_payload_bytes, sc_end_key, k_flag_sidecar)) {
                    sc_pinned_src = sidecar_dma_stage.data();
                } else {
                    stat_crc_errors.fetch_add(1, std::memory_order_relaxed);
                    ok = false;
                }
            } else {
                ok = false;
            }

            if (ok && sc_pinned_src) {
                for (const auto & rb : lay.recurrent_bindings) {
                    recurrent_set_async(rb, recurrent_seq_slot,
                            sc_pinned_src + size_t(rb.sidecar_offset),
                            split_scratch, sc_touched);
                }
                // While sidecar async H2D runs on GPUs, promote cold sidecar into Warm RAM!
                if (!sc_ram_buf && sc_submitted) {
                    auto warm = std::make_shared<pinned_buffer>(size_t(lay.sidecar_stride_bytes), false);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                    ::madvise(warm->data(), warm->size(), MADV_HUGEPAGE);
#endif
                    std::memcpy(warm->data(), sidecar_dma_stage.data(), size_t(lay.sidecar_stride_bytes));
                    std::lock_guard<std::mutex> lock(index_mutex);
                    if (ram_sidecars.size() >= max_ram_sidecars && !ram_sidecar_fifo.empty()) {
                        ram_sidecars.erase(ram_sidecar_fifo.front());
                        ram_sidecar_fifo.pop_front();
                    }
                    ram_sidecars[sc_end_key] = std::move(warm);
                    ram_sidecar_fifo.push_back(sc_end_key);
                }
                stat_sidecars_restored.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // Wait for any remaining GPU H2D DMA (both KV parity buffers and sidecar).
        for (int p = 0; p < 2; ++p) {
            for (auto * bk : prev_touched[p]) {
                ggml_backend_synchronize(bk);
            }
        }
        for (auto * bk : sc_touched) {
            ggml_backend_synchronize(bk);
        }

        if (ok) {
            stat_ram_hits.fetch_add(restored_ram, std::memory_order_relaxed);
            stat_disk_hits.fetch_add(restored_disk, std::memory_order_relaxed);
            stat_pages_restored.fetch_add(total_restore, std::memory_order_relaxed);
            stat_tokens_restored.fetch_add(uint64_t(total_restore) * lay.page_tokens, std::memory_order_relaxed);
        }
        stat_restore_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return ok;
    }

    bool get_raw_page(page_key key, uint8_t * dst_payload, size_t payload_len) {
        if (payload_len != lay.kv_payload_bytes || !dst_payload) return false;
        drain_ingest();
        uint32_t disk_slot = UINT32_MAX;
        {
            std::lock_guard<std::mutex> lock(index_mutex);
            auto rit = ram_index.find(key);
            if (rit != ram_index.end()) {
                const uint32_t rs = rit->second;
                ram_lru.touch_mru(rs);
                std::memcpy(dst_payload, ram_slot_ptr(rs), payload_len);
                stat_ram_hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            auto dit = disk_page_index.find(key);
            if (dit != disk_page_index.end() && disk_page_meta[dit->second].committed) {
                disk_slot = dit->second;
                disk_page_lru.touch_mru(disk_slot);
            }
        }
        if (disk_slot == UINT32_MAX || !nvme) {
            stat_misses.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        std::lock_guard<std::mutex> xfer_lock(transfer_mutex);
        uint8_t * buf = nvme_stage[0].data();
        io_request req = { disk_page_offset(disk_slot), buf, uint32_t(lay.page_stride_bytes) };
        try {
            nvme->read_sync(&req, 1);
        } catch (...) {
            return false;
        }
        if (!verify_footer(buf, lay.page_stride_bytes, payload_len, key, 0u)) {
            stat_crc_errors.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        std::memcpy(dst_payload, buf, payload_len);
        stat_disk_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    struct manifest_header {
        uint32_t magic;
        uint32_t version;
        uint64_t model_fingerprint;
        uint64_t layout_fingerprint;
        uint32_t page_tokens;
        uint32_t n_page_entries;
        uint64_t page_stride_bytes;
        uint64_t sidecar_stride_bytes;
        uint32_t n_sidecar_entries;
        uint32_t n_disk_page_slots;
        uint32_t n_disk_sidecar_slots;
        uint32_t entries_crc32c;
    };

    struct manifest_entry {
        uint64_t key_hi;
        uint64_t key_lo;
        uint32_t disk_slot;
        uint32_t reserved;
    };

    bool save_manifest() {
        if (!nvme || manifest_path.empty()) return false;
        flush();
        nvme->sync_data();

        std::vector<manifest_entry> page_entries;
        std::vector<manifest_entry> sc_entries;
        {
            std::lock_guard<std::mutex> lock(index_mutex);
            // Walk LRU from tail (oldest) -> head (newest) so reloading restores exact LRU order!
            for (uint32_t cur = disk_page_lru.tail; cur != index_lru::k_none; cur = disk_page_lru.nodes[cur].prev) {
                const auto & m = disk_page_meta[cur];
                if (m.occupied && m.committed) {
                    page_entries.push_back({ m.key.hi, m.key.lo, cur, 0u });
                }
            }
            for (uint32_t cur = disk_sidecar_lru.tail; cur != index_lru::k_none; cur = disk_sidecar_lru.nodes[cur].prev) {
                const auto & m = disk_sidecar_meta[cur];
                if (m.occupied && m.committed) {
                    sc_entries.push_back({ m.key.hi, m.key.lo, cur, 0u });
                }
            }
        }

        uint32_t crc = 0;
        if (!page_entries.empty()) {
            crc = crc32c(page_entries.data(), page_entries.size() * sizeof(manifest_entry), crc);
        }
        if (!sc_entries.empty()) {
            crc = crc32c(sc_entries.data(), sc_entries.size() * sizeof(manifest_entry), crc);
        }

        manifest_header hdr = {};
        hdr.magic                = k_manifest_magic;
        hdr.version              = k_manifest_ver;
        hdr.model_fingerprint    = lay.model_fingerprint;
        hdr.layout_fingerprint   = lay.layout_fingerprint;
        hdr.page_tokens          = lay.page_tokens;
        hdr.n_page_entries       = uint32_t(page_entries.size());
        hdr.page_stride_bytes    = lay.page_stride_bytes;
        hdr.sidecar_stride_bytes = lay.sidecar_stride_bytes;
        hdr.n_sidecar_entries    = uint32_t(sc_entries.size());
        hdr.n_disk_page_slots    = n_disk_page_slots;
        hdr.n_disk_sidecar_slots = n_disk_sidecar_slots;
        hdr.entries_crc32c       = crc;

        const std::string tmp_path = manifest_path + ".tmp";
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!page_entries.empty()) {
            out.write(reinterpret_cast<const char *>(page_entries.data()),
                    std::streamsize(page_entries.size() * sizeof(manifest_entry)));
        }
        if (!sc_entries.empty()) {
            out.write(reinterpret_cast<const char *>(sc_entries.data()),
                    std::streamsize(sc_entries.size() * sizeof(manifest_entry)));
        }
        out.flush();
        if (!out.good()) return false;
        out.close();

        std::error_code ec;
        std::filesystem::rename(tmp_path, manifest_path, ec);
        return !ec;
    }

    bool load_manifest_locked() {
        std::ifstream in(manifest_path, std::ios::binary);
        if (!in) return false;
        manifest_header hdr = {};
        in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!in.good()) return false;
        if (hdr.magic != k_manifest_magic || hdr.version != k_manifest_ver ||
                hdr.model_fingerprint != lay.model_fingerprint ||
                hdr.layout_fingerprint != lay.layout_fingerprint ||
                hdr.page_tokens != lay.page_tokens ||
                hdr.page_stride_bytes != lay.page_stride_bytes ||
                hdr.sidecar_stride_bytes != lay.sidecar_stride_bytes ||
                hdr.n_disk_page_slots != n_disk_page_slots ||
                hdr.n_disk_sidecar_slots != n_disk_sidecar_slots ||
                hdr.n_page_entries > n_disk_page_slots ||
                hdr.n_sidecar_entries > n_disk_sidecar_slots) {
            return false;
        }
        std::vector<manifest_entry> page_entries(hdr.n_page_entries);
        std::vector<manifest_entry> sc_entries(hdr.n_sidecar_entries);
        if (!page_entries.empty()) {
            in.read(reinterpret_cast<char *>(page_entries.data()),
                    std::streamsize(page_entries.size() * sizeof(manifest_entry)));
        }
        if (!sc_entries.empty()) {
            in.read(reinterpret_cast<char *>(sc_entries.data()),
                    std::streamsize(sc_entries.size() * sizeof(manifest_entry)));
        }
        if (!in.good()) return false;

        uint32_t crc = 0;
        if (!page_entries.empty()) {
            crc = crc32c(page_entries.data(), page_entries.size() * sizeof(manifest_entry), crc);
        }
        if (!sc_entries.empty()) {
            crc = crc32c(sc_entries.data(), sc_entries.size() * sizeof(manifest_entry), crc);
        }
        if (crc != hdr.entries_crc32c) return false;

        disk_page_index.clear();
        disk_page_meta.assign(n_disk_page_slots, {});
        disk_page_lru.clear();
        std::vector<uint8_t> used_page(n_disk_page_slots, 0);
        for (const auto & e : page_entries) {
            if (e.disk_slot >= n_disk_page_slots || used_page[e.disk_slot]) return false;
            used_page[e.disk_slot] = 1;
            const page_key k { e.key_hi, e.key_lo };
            disk_page_meta[e.disk_slot] = { true, true, k };
            disk_page_index[k] = e.disk_slot;
            disk_page_lru.touch_mru(e.disk_slot);
        }
        disk_page_free.clear();
        for (uint32_t i = n_disk_page_slots; i > 0; --i) {
            if (!used_page[i - 1]) disk_page_free.push_back(i - 1);
        }

        disk_sidecar_index.clear();
        disk_sidecar_meta.assign(n_disk_sidecar_slots, {});
        disk_sidecar_lru.clear();
        std::vector<uint8_t> used_sc(n_disk_sidecar_slots, 0);
        for (const auto & e : sc_entries) {
            if (e.disk_slot >= n_disk_sidecar_slots || used_sc[e.disk_slot]) return false;
            used_sc[e.disk_slot] = 1;
            const page_key k { e.key_hi, e.key_lo };
            disk_sidecar_meta[e.disk_slot] = { true, true, k };
            disk_sidecar_index[k] = e.disk_slot;
            disk_sidecar_lru.touch_mru(e.disk_slot);
        }
        disk_sidecar_free.clear();
        for (uint32_t i = n_disk_sidecar_slots; i > 0; --i) {
            if (!used_sc[i - 1]) disk_sidecar_free.push_back(i - 1);
        }
        return true;
    }

    void clear() {
        flush();
        std::lock_guard<std::mutex> lock(index_mutex);
        ram_index.clear();
        ram_meta.assign(n_ram_slots, {});
        ram_free.clear();
        for (uint32_t i = n_ram_slots; i > 0; --i) ram_free.push_back(i - 1);
        ram_lru.clear();
        ram_sidecars.clear();
        ram_sidecar_fifo.clear();
        if (nvme) {
            rebuild_disk_free_lists_locked();
        }
    }
};

kv_page_store::kv_page_store(const kv_store_config & config, kv_layout layout)
    : impl_(std::make_unique<impl>(config, std::move(layout))) {}

kv_page_store::~kv_page_store() = default;

prefix_match_result kv_page_store::match_prefix(
        const int32_t * tokens, size_t n_tokens, uint32_t start_page) const {
    return impl_->match_prefix(tokens, n_tokens, start_page);
}

size_t kv_page_store::save_from_tensors(
        const int32_t * tokens, size_t n_tokens,
        const uint32_t * cell_indices, uint32_t start_page, int32_t recurrent_seq_slot) {
    return impl_->save_from_tensors(tokens, n_tokens, cell_indices, start_page, recurrent_seq_slot);
}

bool kv_page_store::restore_to_tensors(
        const prefix_match_result & match, uint32_t start_page,
        uint32_t dst_cell_base, int32_t recurrent_seq_slot) {
    return impl_->restore_to_tensors(match, start_page, dst_cell_base, recurrent_seq_slot);
}

bool kv_page_store::put_raw_page(page_key key, const uint8_t * payload, size_t payload_len) {
    return impl_->admit_prepared_page(key, payload, payload_len);
}

bool kv_page_store::get_raw_page(page_key key, uint8_t * dst_payload, size_t payload_len) {
    return impl_->get_raw_page(key, dst_payload, payload_len);
}

bool kv_page_store::has_page(page_key key) const {
    impl_->drain_ingest();
    std::lock_guard<std::mutex> lock(impl_->index_mutex);
    if (impl_->ram_index.find(key) != impl_->ram_index.end()) return true;
    auto it = impl_->disk_page_index.find(key);
    return it != impl_->disk_page_index.end() && impl_->disk_page_meta[it->second].committed;
}

void kv_page_store::flush() {
    impl_->flush();
}

bool kv_page_store::save_manifest() {
    return impl_->save_manifest();
}

void kv_page_store::clear() {
    impl_->clear();
}

const kv_layout & kv_page_store::layout() const {
    return impl_->lay;
}

kv_store_stats kv_page_store::stats() const {
    kv_store_stats s;
    s.page_tokens            = impl_->lay.page_tokens;
    s.page_stride_bytes      = impl_->lay.page_stride_bytes;
    s.sidecar_stride_bytes   = impl_->lay.sidecar_stride_bytes;
    s.ram_capacity_pages     = impl_->n_ram_slots;
    s.disk_capacity_pages    = impl_->n_disk_page_slots;
    s.disk_capacity_sidecars = impl_->n_disk_sidecar_slots;
    {
        std::lock_guard<std::mutex> lock(impl_->ingest_mutex);
        s.pending_writes = impl_->ingest_queue.size() + impl_->inflight_ingest;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->index_mutex);
        s.ram_resident_pages     = impl_->ram_index.size();
        s.disk_resident_pages    = impl_->disk_page_index.size();
        s.disk_resident_sidecars = impl_->disk_sidecar_index.size();
        s.pending_writes        += impl_->write_queue.size() + impl_->inflight_writes;
    }
    s.ram_hits            = impl_->stat_ram_hits.load(std::memory_order_relaxed);
    s.disk_hits           = impl_->stat_disk_hits.load(std::memory_order_relaxed);
    s.misses              = impl_->stat_misses.load(std::memory_order_relaxed);
    s.pages_saved         = impl_->stat_pages_saved.load(std::memory_order_relaxed);
    s.pages_dedup_skipped = impl_->stat_pages_dedup.load(std::memory_order_relaxed);
    s.pages_restored      = impl_->stat_pages_restored.load(std::memory_order_relaxed);
    s.sidecars_saved      = impl_->stat_sidecars_saved.load(std::memory_order_relaxed);
    s.sidecars_restored   = impl_->stat_sidecars_restored.load(std::memory_order_relaxed);
    s.ram_evictions       = impl_->stat_ram_evictions.load(std::memory_order_relaxed);
    s.disk_evictions      = impl_->stat_disk_evictions.load(std::memory_order_relaxed);
    s.crc_errors          = impl_->stat_crc_errors.load(std::memory_order_relaxed);
    s.restore_calls       = impl_->stat_restore_calls.load(std::memory_order_relaxed);
    s.save_calls          = impl_->stat_save_calls.load(std::memory_order_relaxed);
    s.restore_total_ns    = impl_->stat_restore_ns.load(std::memory_order_relaxed);
    s.save_d2h_total_ns   = impl_->stat_save_d2h_ns.load(std::memory_order_relaxed);
    s.tokens_restored     = impl_->stat_tokens_restored.load(std::memory_order_relaxed);
    s.nvme_enabled        = impl_->nvme != nullptr;
    s.staging_cuda_pinned = impl_->nvme_stage[0].is_cuda_pinned();
    if (impl_->nvme) {
        s.io = impl_->nvme->stats();
    }
    return s;
}

} // namespace llama_flash_kv
