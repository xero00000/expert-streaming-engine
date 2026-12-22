#include "llama-flash-kv-nvme-stream.h"
#include "llama-flash-kv-sparse.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#include <process.h>
static unsigned long flash_kv_get_pid() { return (unsigned long) _getpid(); }
#else
#include <unistd.h>
static unsigned long flash_kv_get_pid() { return (unsigned long) getpid(); }
#endif

namespace llama_flash_kv {

namespace {

constexpr uint64_t k_max_chunk_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB per io_request (32-bit length safe)

inline uint64_t align_down_4k(uint64_t value) {
    return value & ~uint64_t(k_block_align - 1);
}

void push_chunked_requests(
        std::vector<io_request> & reqs,
        uint64_t file_off,
        uint8_t * buf_ptr,
        uint64_t total_len) {
    uint64_t done = 0;
    while (done < total_len) {
        const uint32_t chunk = (uint32_t) std::min<uint64_t>(k_max_chunk_bytes, total_len - done);
        reqs.push_back(io_request{ file_off + done, buf_ptr + done, chunk });
        done += chunk;
    }
}

// Build minimal merged 4 KiB-aligned NVMe read requests for one plane (K or V),
// covering both the H2D read window [h2d_off .. h2d_off + h2d_bytes) and any
// unaligned 4 KiB head/tail sectors overlapping [wr_off .. wr_off + wr_bytes)
// so that subsequent D2H writeback produces a 100% intact 4 KiB-aligned write.
void append_plane_reads(
        uint64_t plane_nvme_off,
        uint64_t plane_aligned_limit,
        uint64_t valid_bytes,
        uint8_t * dst_base,
        size_t h2d_off,
        size_t h2d_bytes,
        size_t wr_off,
        size_t wr_bytes,
        std::vector<io_request> & reqs) {
    if (!dst_base || plane_aligned_limit == 0) {
        return;
    }

    struct span {
        uint64_t a;
        uint64_t b;
    };
    span raw[3];
    int n_raw = 0;

    if (h2d_bytes > 0) {
        const uint64_t a = align_down_4k((uint64_t) h2d_off);
        const uint64_t b = std::min(plane_aligned_limit, align_up_4k((uint64_t) h2d_off + (uint64_t) h2d_bytes));
        if (b > a) {
            raw[n_raw++] = { a, b };
        }
    }

    if (wr_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) wr_off);
        const uint64_t w_end   = std::min(plane_aligned_limit, align_up_4k((uint64_t) wr_off + (uint64_t) wr_bytes));
        if ((uint64_t) wr_off > w_start && w_start + k_block_align <= plane_aligned_limit) {
            raw[n_raw++] = { w_start, w_start + k_block_align };
        }
        if ((uint64_t) wr_off + (uint64_t) wr_bytes < w_end && w_end >= k_block_align) {
            const uint64_t tail_a = w_end - k_block_align;
            raw[n_raw++] = { tail_a, w_end };
        }
    }

    if (n_raw == 0) {
        return;
    }

    std::sort(raw, raw + n_raw, [](const span & x, const span & y) {
        return x.a < y.a || (x.a == y.a && x.b < y.b);
    });

    span merged[3];
    int n_merged = 0;
    for (int i = 0; i < n_raw; ++i) {
        if (n_merged > 0 && raw[i].a <= merged[n_merged - 1].b) {
            merged[n_merged - 1].b = std::max(merged[n_merged - 1].b, raw[i].b);
        } else {
            merged[n_merged++] = raw[i];
        }
    }

    for (int i = 0; i < n_merged; ++i) {
        const uint64_t a = merged[i].a;
        const uint64_t b = merged[i].b;
        const uint64_t read_end = std::min(b, valid_bytes);
        if (a < read_end) {
            push_chunked_requests(reqs, plane_nvme_off + a, dst_base + a, read_end - a);
        }
        const uint64_t zero_start = std::max(a, read_end);
        if (zero_start < b) {
            std::memset(dst_base + zero_start, 0, (size_t) (b - zero_start));
        }
    }
}

struct merged_span {
    uint64_t a = 0;
    uint64_t b = 0;
    size_t   bounce_off = 0;
};

void build_merged_miss_spans(
        const std::vector<std::pair<uint32_t, int32_t>> & misses,
        size_t page_bytes,
        uint64_t plane_bytes,
        uint64_t plane_aligned,
        uint64_t valid_bytes,
        std::vector<merged_span> & out_spans,
        size_t & io_bounce_cursor) {
    out_spans.clear();
    if (page_bytes == 0 || plane_bytes == 0 || valid_bytes == 0 || misses.empty()) {
        return;
    }
    for (const auto & mv : misses) {
        const uint64_t p_off = (uint64_t) mv.first * (uint64_t) page_bytes;
        if (p_off >= plane_bytes) continue;
        const uint64_t p_end    = std::min(plane_bytes, p_off + (uint64_t) page_bytes);
        const uint64_t a        = align_down_4k(p_off);
        const uint64_t b        = std::min(plane_aligned, align_up_4k(p_end));
        const uint64_t read_end = std::min(b, valid_bytes);
        if (a >= read_end) continue;

        if (!out_spans.empty() && a <= out_spans.back().b) {
            out_spans.back().b = std::max(out_spans.back().b, read_end);
        } else {
            out_spans.push_back({ a, read_end, 0 });
        }
    }
    for (auto & sp : out_spans) {
        sp.bounce_off = io_bounce_cursor;
        io_bounce_cursor += (size_t) (sp.b - sp.a);
    }
}

void unpack_missed_pages_from_bounce(
        const std::vector<std::pair<uint32_t, int32_t>> & misses,
        const std::vector<merged_span> & spans,
        const uint8_t * bounce_base,
        uint8_t * cache_base,
        size_t page_bytes,
        uint64_t plane_bytes) {
    if (page_bytes == 0 || !cache_base || misses.empty()) {
        return;
    }
    size_t sp_idx = 0;
    for (const auto & mv : misses) {
        const uint32_t p = mv.first;
        const int32_t  c = mv.second;
        uint8_t * dst = cache_base + (size_t) c * page_bytes;
        const uint64_t p_off = (uint64_t) p * (uint64_t) page_bytes;
        if (p_off >= plane_bytes) {
            std::memset(dst, 0, page_bytes);
            continue;
        }
        const uint64_t p_end = std::min(plane_bytes, p_off + (uint64_t) page_bytes);
        const size_t   p_len = (size_t) (p_end - p_off);

        while (sp_idx < spans.size() && spans[sp_idx].b <= p_off) {
            ++sp_idx;
        }

        size_t copied = 0;
        if (sp_idx < spans.size() && spans[sp_idx].a <= p_off && spans[sp_idx].b > p_off) {
            const auto & sp = spans[sp_idx];
            const uint64_t avail_end = std::min(p_end, sp.b);
            copied = (size_t) (avail_end - p_off);
            const size_t src_off = sp.bounce_off + (size_t) (p_off - sp.a);
            std::memcpy(dst, bounce_base + src_off, copied);
        }
        if (copied < page_bytes) {
            std::memset(dst + copied, 0, page_bytes - copied);
        }
        (void) p_len;
    }
}

// Prepare a 4 KiB-aligned write request inside a layer's cached tail sector buffer,
// reusing cached sectors on sequential decode writes (zero NVMe read-modify-write)
// and falling back to a single 4 KiB read only when touching a genuinely uncached pre-existing sector.
void prepare_tail_sector_write(
        io_link & io,
        uint64_t plane_nvme_off,
        uint64_t plane_aligned,
        uint64_t valid_bytes,
        size_t wr_off,
        const uint8_t * data,
        size_t wr_bytes,
        pinned_buffer & tail_sec,
        uint64_t & tail_off,
        size_t & tail_len,
        bool & tail_valid,
        std::vector<io_request> & out_wreqs,
        uint64_t & out_new_valid) {
    out_new_valid = valid_bytes;
    if (wr_bytes == 0 || !data || plane_aligned == 0 || !tail_sec) {
        return;
    }
    const uint64_t w_start = align_down_4k((uint64_t) wr_off);
    const uint64_t w_end   = std::min(plane_aligned, align_up_4k((uint64_t) wr_off + (uint64_t) wr_bytes));
    if (w_end <= w_start) {
        return;
    }
    const size_t w_len = (size_t) (w_end - w_start);
    if (w_len > tail_sec.size()) {
        throw std::runtime_error("nvme_live_streamer: sparse write exceeds tail sector buffer capacity");
    }

    // Fast path: [w_start, w_end) is already resident inside our cached tail sector buffer.
    if (tail_valid && w_start >= tail_off && w_end <= tail_off + tail_len) {
        const size_t rel_w   = (size_t) (wr_off - tail_off);
        const size_t rel_sec = (size_t) (w_start - tail_off);
        std::memcpy(tail_sec.data() + rel_w, data, wr_bytes);
        push_chunked_requests(out_wreqs, plane_nvme_off + w_start, tail_sec.data() + rel_sec, w_len);
        out_new_valid = std::max(valid_bytes, w_end);
        return;
    }

    // Build the new [w_start, w_end) window in a small temporary copy so overlapping old tail sectors
    // can be preserved without aliasing or issuing an NVMe read.
    std::vector<uint8_t> old_sec;
    const uint64_t old_off   = tail_off;
    const size_t   old_len   = tail_len;
    const bool     had_old   = tail_valid && old_len > 0;
    if (had_old) {
        old_sec.assign(tail_sec.data(), tail_sec.data() + old_len);
    }

    std::vector<io_request> rreqs;
    for (uint64_t s = w_start; s < w_end; s += k_block_align) {
        uint8_t * dst_sec = tail_sec.data() + (size_t) (s - w_start);
        const bool fully_covered = ((uint64_t) wr_off <= s && (uint64_t) wr_off + (uint64_t) wr_bytes >= s + k_block_align);
        if (fully_covered) {
            continue;
        }
        if (had_old && s >= old_off && s + k_block_align <= old_off + old_len) {
            std::memcpy(dst_sec, old_sec.data() + (size_t) (s - old_off), k_block_align);
        } else if (s < valid_bytes) {
            rreqs.push_back(io_request{ plane_nvme_off + s, dst_sec, (uint32_t) k_block_align });
        } else {
            std::memset(dst_sec, 0, k_block_align);
        }
    }
    if (!rreqs.empty()) {
        io.read_sync(rreqs.data(), rreqs.size());
    }

    std::memcpy(tail_sec.data() + (size_t) (wr_off - w_start), data, wr_bytes);
    tail_off   = w_start;
    tail_len   = w_len;
    tail_valid = true;

    push_chunked_requests(out_wreqs, plane_nvme_off + w_start, tail_sec.data(), w_len);
    out_new_valid = std::max(valid_bytes, w_end);
}

std::atomic<uint64_t> g_swap_seq{0};

} // namespace

nvme_live_streamer::nvme_live_streamer(const nvme_live_stream_config & config) {
    if (config.swap_dir.empty()) {
        throw std::invalid_argument("nvme_live_streamer: swap_dir must not be empty");
    }
    int split_tier_override = -1; // -1=auto, 0=off, 1=on
    if (const char * ev = std::getenv("ESE_FLASH_KV_SPLIT_TIER")) {
        if (ev[0] != '\0') {
            split_tier_override = (std::strcmp(ev, "0") == 0) ? 0 : 1;
        }
    }
    split_tier_k_ram_ = config.split_tier_k_ram || (split_tier_override == 1);
    if (!split_tier_k_ram_ && split_tier_override != 0 && !config.layers.empty()) {
        size_t total_k_ram = 0;
        for (const auto & lay : config.layers) {
            total_k_ram += align_up_4k(lay.k_bytes);
        }
        // Auto-enable Split-Tier (K in pinned RAM, V on NVMe) for real long-context workloads
        // (>= 64 MiB K plane) when full K fits comfortably in <= 25% of available host RAM.
        size_t avail_ram = 0;
#ifdef __linux__
        if (FILE * f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    avail_ram = (size_t) kb * 1024u;
                    break;
                }
            }
            std::fclose(f);
        }
#endif
        if (avail_ram > 0 && total_k_ram >= (64ULL << 20) && total_k_ram <= avail_ram / 4u) {
            split_tier_k_ram_ = true;
        }
    }

    if (config.layers.empty()) {
        throw std::invalid_argument("nvme_live_streamer: layers must not be empty");
    }

    const uint32_t n_slots = std::max<uint32_t>(1u, config.n_host_slots);

    int32_t max_layer_idx = -1;
    uint64_t cur_off = 0;
    size_t max_k_aligned = 0;
    size_t max_v_aligned = 0;

    layers_.reserve(config.layers.size());
    for (const auto & lay : config.layers) {
        if (lay.layer_idx < 0) {
            throw std::invalid_argument("nvme_live_streamer: negative layer_idx");
        }
        layer_slot ls;
        ls.layer_idx  = lay.layer_idx;
        ls.k_bytes    = lay.k_bytes;
        ls.k_aligned  = align_up_4k(lay.k_bytes);
        ls.k_nvme_off = cur_off;
        cur_off += ls.k_aligned;

        ls.v_bytes    = lay.v_bytes;
        ls.v_aligned  = align_up_4k(lay.v_bytes);
        ls.v_nvme_off = cur_off;
        cur_off += ls.v_aligned;

        max_k_aligned = std::max<size_t>(max_k_aligned, (size_t) ls.k_aligned);
        max_v_aligned = std::max<size_t>(max_v_aligned, (size_t) ls.v_aligned);
        max_layer_idx = std::max(max_layer_idx, lay.layer_idx);
        layers_.push_back(ls);
    }

    if (cur_off == 0) {
        throw std::invalid_argument("nvme_live_streamer: total NVMe layer bytes is 0");
    }

    layer_to_entry_.assign((size_t) max_layer_idx + 1u, -1);
    for (size_t i = 0; i < layers_.size(); ++i) {
        layer_to_entry_[(size_t) layers_[i].layer_idx] = (int32_t) i;
    }

    slot_k_stride_ = max_k_aligned;
    slot_v_stride_ = max_v_aligned;
    swap_bytes_    = cur_off;

    const size_t slot_bytes = slot_k_stride_ + slot_v_stride_;
    slots_.resize(n_slots);
    bool all_pinned = true;
    std::vector<std::pair<void *, size_t>> reg_bufs;
    reg_bufs.reserve(n_slots);
    for (uint32_t s = 0; s < n_slots; ++s) {
        slots_[s].buf = pinned_buffer(slot_bytes, /*prefer_cuda_pinned=*/true);
        if (!slots_[s].buf) {
            throw std::runtime_error("nvme_live_streamer: failed to allocate pinned host staging slot");
        }
        std::memset(slots_[s].buf.data(), 0, slot_bytes);
        all_pinned = all_pinned && slots_[s].buf.is_cuda_pinned();
        reg_bufs.emplace_back(slots_[s].buf.data(), slot_bytes);
        host_ring_bytes_ += slot_bytes;
    }
    cuda_pinned_ = all_pinned;

    std::error_code ec;
    std::filesystem::create_directories(config.swap_dir, ec);
    const uint64_t seq = g_swap_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    std::filesystem::path dir_path(config.swap_dir);
    swap_path_ = (dir_path / ("ese_flash_kv_swap_" + std::to_string(flash_kv_get_pid()) + "_" + std::to_string(seq) + ".bin")).string();

    bool want_sqpoll = config.use_sqpoll;
    if (const char * sq_env = std::getenv("ESE_FLASH_KV_SQPOLL")) {
        if (std::strcmp(sq_env, "1") == 0) {
            want_sqpoll = true;
        } else if (std::strcmp(sq_env, "0") == 0) {
            want_sqpoll = false;
        }
    }

    io_link_config io_cfg;
    io_cfg.path               = swap_path_;
    io_cfg.capacity_bytes     = swap_bytes_;
    io_cfg.queue_depth        = std::max<uint32_t>(4u, config.queue_depth);
    io_cfg.max_coalesce_bytes = config.max_coalesce_bytes;
    io_cfg.use_direct_io      = config.use_direct_io;
    io_cfg.use_sqpoll         = want_sqpoll;
    io_cfg.create_or_truncate = true;
    io_cfg.backend            = config.backend;

    io_ = std::make_unique<io_link>(io_cfg);
    // Best-effort fixed buffer registration for zero-GUP Linux io_uring DMA.
    (void) io_->register_fixed_buffers(reg_bufs);

    worker_ = std::thread(&nvme_live_streamer::worker_loop, this);
}

nvme_live_streamer::~nvme_live_streamer() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        shutdown_ = true;
        pass_aborted_ = true;
    }
    cv_worker_.notify_all();
    cv_ready_.notify_all();
    cv_done_.notify_all();
    cv_sparse_fetch_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (io_) {
        io_->unregister_fixed_buffers();
        io_.reset();
    }
    if (!swap_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(swap_path_, ec);
    }
}

void nvme_live_streamer::attach_sparse_index(
        sparse_page_index * sparse,
        uint32_t page_tokens,
        uint32_t top_k_pages,
        const std::vector<nvme_sparse_layer_config> & sparse_layers) {
    wait_pending_io();
    std::lock_guard<std::mutex> lock(mtx_);

    sparse_ = sparse;
    sparse_page_tokens_ = std::max<uint32_t>(1u, page_tokens);
    sparse_top_k_pages_ = top_k_pages;
    sparse_caches_.clear();
    layer_to_sparse_cache_.assign(layer_to_entry_.size(), -1);
    sparse_cache_bytes_ = 0;

    if (!sparse_ || top_k_pages == 0 || sparse_layers.empty()) {
        return;
    }

    uint32_t env_cache_pages = 0;
    if (const char * env = std::getenv("ESE_FLASH_KV_NVME_SPARSE_CACHE_PAGES")) {
        const int v = std::atoi(env);
        if (v > 0) {
            env_cache_pages = (uint32_t) v;
        }
    }

    sparse_caches_.reserve(sparse_layers.size());
    for (const auto & sc : sparse_layers) {
        const int32_t entry = find_layer_entry(sc.layer_idx);
        if (entry < 0 || sc.n_rows == 0 || sc.k_row_bytes == 0) {
            continue;
        }
        sparse_layer_cache lc;
        lc.layer_idx    = sc.layer_idx;
        lc.layer_entry  = entry;
        lc.k_row_bytes  = sc.k_row_bytes;
        lc.v_row_bytes  = sc.v_row_bytes;
        lc.page_k_bytes = (size_t) sparse_page_tokens_ * sc.k_row_bytes;
        lc.page_v_bytes = (size_t) sparse_page_tokens_ * sc.v_row_bytes;
        lc.n_rows       = sc.n_rows;
        lc.n_pages      = (sc.n_rows + sparse_page_tokens_ - 1u) / sparse_page_tokens_;

        uint32_t desired = env_cache_pages > 0
                ? env_cache_pages
                : std::max<uint32_t>(top_k_pages + 32u, top_k_pages * 2u);
        desired = std::max<uint32_t>(desired, top_k_pages);
        lc.cache_pages = std::min<uint32_t>(desired, lc.n_pages);
        lc.split_tier_k_ram = split_tier_k_ram_;

        const uint32_t k_pages_alloc = lc.split_tier_k_ram ? lc.n_pages : lc.cache_pages;
        const size_t k_buf_bytes = (size_t) align_up_4k((uint64_t) k_pages_alloc * (uint64_t) lc.page_k_bytes);
        lc.k_buf = pinned_buffer(k_buf_bytes, /*prefer_cuda_pinned=*/true);
        if (!lc.k_buf && lc.split_tier_k_ram) {
            // Graceful fallback to compact LRU K cache if system RAM cannot pin full K plane.
            lc.split_tier_k_ram = false;
            const size_t fb_bytes = (size_t) align_up_4k((uint64_t) lc.cache_pages * (uint64_t) lc.page_k_bytes);
            lc.k_buf = pinned_buffer(fb_bytes, /*prefer_cuda_pinned=*/true);
        }
        if (!lc.k_buf) {
            throw std::runtime_error("nvme_live_streamer: failed to allocate sparse K page cache");
        }
        std::memset(lc.k_buf.data(), 0, lc.k_buf.size());
        sparse_cache_bytes_ += lc.k_buf.size();
        if (lc.split_tier_k_ram) {
            lc.k_page_valid.assign(lc.n_pages, 0u);
        }

        if (lc.page_v_bytes > 0) {
            const size_t v_buf_bytes = (size_t) align_up_4k((uint64_t) lc.cache_pages * (uint64_t) lc.page_v_bytes);
            lc.v_buf = pinned_buffer(v_buf_bytes, /*prefer_cuda_pinned=*/true);
            if (!lc.v_buf) {
                throw std::runtime_error("nvme_live_streamer: failed to allocate sparse V page cache");
            }
            std::memset(lc.v_buf.data(), 0, lc.v_buf.size());
            sparse_cache_bytes_ += lc.v_buf.size();
        }

        const size_t tail_k_cap = (size_t) align_up_4k(std::max<uint64_t>(lc.k_row_bytes, k_block_align) + 2u * k_block_align);
        lc.tail_k_sec = pinned_buffer(tail_k_cap, /*prefer_cuda_pinned=*/false);
        std::memset(lc.tail_k_sec.data(), 0, lc.tail_k_sec.size());
        sparse_cache_bytes_ += lc.tail_k_sec.size();

        if (lc.v_row_bytes > 0) {
            const size_t tail_v_cap = (size_t) align_up_4k(std::max<uint64_t>(lc.v_row_bytes, k_block_align) + 2u * k_block_align);
            lc.tail_v_sec = pinned_buffer(tail_v_cap, /*prefer_cuda_pinned=*/false);
            std::memset(lc.tail_v_sec.data(), 0, lc.tail_v_sec.size());
            sparse_cache_bytes_ += lc.tail_v_sec.size();
        }

        lc.slot_to_page.assign(lc.cache_pages, -1);
        lc.page_to_slot.assign(lc.n_pages, -1);
        lc.slot_last_used.assign(lc.cache_pages, 0);

        layer_to_sparse_cache_[(size_t) sc.layer_idx] = (int32_t) sparse_caches_.size();
        sparse_caches_.push_back(std::move(lc));
    }

    if (!sparse_caches_.empty()) {
        constexpr size_t k_initial_bounce = 4u * 1024u * 1024u;
        sparse_miss_bounce_ = pinned_buffer(k_initial_bounce, /*prefer_cuda_pinned=*/false);
        sparse_cache_bytes_ += sparse_miss_bounce_.size();
    }
}

void nvme_live_streamer::rebuild_sparse_rows(int32_t layer_idx, uint32_t row_start, uint32_t n_rows) {
    if (!sparse_ || n_rows == 0) {
        return;
    }
    wait_pending_io();
    const int32_t sc_idx = find_sparse_cache_entry(layer_idx);
    if (sc_idx < 0) {
        return;
    }
    const sparse_layer_cache & lc = sparse_caches_[(size_t) sc_idx];
    if (lc.k_row_bytes == 0 || row_start >= lc.n_rows) {
        return;
    }
    const uint32_t clamped_end = std::min<uint32_t>(lc.n_rows, row_start + n_rows);
    const uint32_t first_p     = row_start / sparse_page_tokens_;
    const uint32_t last_p      = (clamped_end - 1u) / sparse_page_tokens_;
    const uint32_t aligned_r0  = first_p * sparse_page_tokens_;
    const uint32_t aligned_end = std::min<uint32_t>(lc.n_rows, std::max<uint32_t>(clamped_end, (last_p + 1u) * sparse_page_tokens_));
    const uint32_t total_rows  = std::min<uint32_t>(clamped_end, aligned_end) - aligned_r0;
    if (total_rows == 0) {
        return;
    }

    sparse_->invalidate_pages(layer_idx, first_p, last_p);
    invalidate_sparse_layer_range(layer_idx, aligned_r0, total_rows);

    // Chunk on page boundaries (~4 MiB per read) so even a 1M-token rebuild uses tiny RAM.
    const uint32_t chunk_pages = std::max<uint32_t>(1u, (uint32_t) ((4u * 1024u * 1024u) / std::max<size_t>(1u, lc.page_k_bytes)));
    const uint32_t chunk_rows  = chunk_pages * sparse_page_tokens_;
    std::vector<uint8_t> buf((size_t) std::min<uint32_t>(total_rows, chunk_rows) * lc.k_row_bytes);

    uint32_t done = 0;
    while (done < total_rows) {
        const uint32_t take = std::min<uint32_t>(chunk_rows, total_rows - done);
        const uint32_t r0   = aligned_r0 + done;
        const size_t nbytes = (size_t) take * lc.k_row_bytes;
        read_layer_bytes(layer_idx, /*is_v=*/false, (size_t) r0 * lc.k_row_bytes, buf.data(), nbytes);
        sparse_->update_rows_external(layer_idx, buf.data(), r0, take, r0);
        done += take;
    }
}

int32_t nvme_live_streamer::find_layer_entry(int32_t layer_idx) const {
    if (layer_idx < 0 || (size_t) layer_idx >= layer_to_entry_.size()) {
        return -1;
    }
    return layer_to_entry_[(size_t) layer_idx];
}

int32_t nvme_live_streamer::find_sparse_cache_entry(int32_t layer_idx) const {
    if (layer_idx < 0 || (size_t) layer_idx >= layer_to_sparse_cache_.size()) {
        return -1;
    }
    return layer_to_sparse_cache_[(size_t) layer_idx];
}

void nvme_live_streamer::invalidate_sparse_layer_cache(int32_t layer_idx) {
    const int32_t sc_idx = find_sparse_cache_entry(layer_idx);
    if (sc_idx < 0) return;
    auto & lc = sparse_caches_[(size_t) sc_idx];
    std::fill(lc.slot_to_page.begin(), lc.slot_to_page.end(), -1);
    std::fill(lc.page_to_slot.begin(), lc.page_to_slot.end(), -1);
    std::fill(lc.slot_last_used.begin(), lc.slot_last_used.end(), 0);
    if (lc.split_tier_k_ram) {
        std::fill(lc.k_page_valid.begin(), lc.k_page_valid.end(), 0u);
    }
    lc.tail_k_valid = false;
    lc.tail_v_valid = false;
}

void nvme_live_streamer::invalidate_sparse_layer_range(int32_t layer_idx, uint32_t row_start, uint32_t n_rows) {
    if (n_rows == 0) return;
    const int32_t sc_idx = find_sparse_cache_entry(layer_idx);
    if (sc_idx < 0) return;
    auto & lc = sparse_caches_[(size_t) sc_idx];
    const uint32_t first_p = row_start / sparse_page_tokens_;
    const uint32_t last_p  = std::min<uint32_t>(lc.n_pages - 1u, (row_start + n_rows - 1u) / sparse_page_tokens_);
    for (uint32_t p = first_p; p <= last_p; ++p) {
        const int32_t s = lc.page_to_slot[p];
        if (s >= 0) {
            lc.slot_to_page[(size_t) s]   = -1;
            lc.slot_last_used[(size_t) s] = 0;
            lc.page_to_slot[p]            = -1;
        }
        if (lc.split_tier_k_ram && p < lc.k_page_valid.size()) {
            lc.k_page_valid[p] = 0u;
        }
    }
    lc.tail_k_valid = false;
    lc.tail_v_valid = false;
}

bool nvme_live_streamer::has_layer(int32_t layer_idx) const {
    return find_layer_entry(layer_idx) >= 0;
}

void nvme_live_streamer::begin_pass(std::vector<nvme_stream_step_plan> steps) {
    wait_pending_io();

    std::lock_guard<std::mutex> lock(mtx_);
    io_error_.clear();
    pass_aborted_ = false;
    pass_steps_.clear();
    pass_steps_.reserve(steps.size());

    const uint32_t n_slots = (uint32_t) slots_.size();
    for (auto & slot : slots_) {
        slot.state           = ring_state::free_slot;
        slot.owner_step      = -1;
        slot.inflight_io     = {};
        slot.pending_k_valid = 0;
        slot.pending_v_valid = 0;
    }

    size_t dense_ordinal = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
        active_step st;
        st.plan             = steps[i];
        st.layer_entry_idx  = find_layer_entry(steps[i].layer_idx);
        st.sparse_cache_idx = find_sparse_cache_entry(steps[i].layer_idx);
        if (st.layer_entry_idx < 0) {
            throw std::invalid_argument("nvme_live_streamer::begin_pass: layer_idx not registered");
        }
        if (st.plan.use_sparse_decode) {
            if (st.sparse_cache_idx < 0 || sparse_ == nullptr) {
                throw std::invalid_argument("nvme_live_streamer::begin_pass: sparse decode requested on unattached layer");
            }
            st.host_slot = -1;
        } else {
            st.host_slot = (int32_t) (dense_ordinal++ % n_slots);
        }
        pass_steps_.push_back(std::move(st));
    }

    next_prefetch_   = 0;
    remaining_steps_ = pass_steps_.size();
    cv_worker_.notify_one();
}

void nvme_live_streamer::wait_pending_io() {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_done_.wait(lock, [this]() {
        bool any_busy = sparse_fetch_.pending;
        if (!any_busy) {
            for (const auto & s : slots_) {
                if (s.state == ring_state::reading || s.state == ring_state::writing) {
                    any_busy = true;
                    break;
                }
            }
        }
        if (!any_busy) {
            for (const auto & st : pass_steps_) {
                if (st.sparse_writing) {
                    any_busy = true;
                    break;
                }
            }
        }
        return (remaining_steps_ == 0 || pass_aborted_ || !io_error_.empty()) && !any_busy;
    });
    if (!io_error_.empty()) {
        const std::string err = io_error_;
        io_error_.clear();
        throw std::runtime_error("nvme_live_streamer I/O error: " + err);
    }
}

void nvme_live_streamer::abort_pass() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        pass_aborted_ = true;
    }
    cv_worker_.notify_all();
    cv_ready_.notify_all();
    cv_sparse_fetch_.notify_all();
    std::unique_lock<std::mutex> lock(mtx_);
    cv_done_.wait(lock, [this]() {
        if (sparse_fetch_.pending) return false;
        for (const auto & s : slots_) {
            if (s.state == ring_state::reading || s.state == ring_state::writing) {
                return false;
            }
        }
        for (const auto & st : pass_steps_) {
            if (st.sparse_writing) {
                return false;
            }
        }
        return true;
    });
    for (auto & s : slots_) {
        s.state       = ring_state::free_slot;
        s.owner_step  = -1;
        s.inflight_io = {};
    }
    pass_steps_.clear();
    next_prefetch_   = 0;
    remaining_steps_ = 0;
    pass_aborted_    = false;
}

bool nvme_live_streamer::prepare_h2d(int32_t step_idx, bool nonblocking, void ** out_host_k, void ** out_host_v) {
    std::unique_lock<std::mutex> lock(mtx_);
    if (step_idx < 0 || (size_t) step_idx >= pass_steps_.size()) {
        throw std::out_of_range("nvme_live_streamer::prepare_h2d: invalid step_idx");
    }
    if (nonblocking) {
        if (!io_error_.empty()) {
            throw std::runtime_error("nvme_live_streamer I/O error: " + io_error_);
        }
        if (!pass_steps_[(size_t) step_idx].ready) {
            return false;
        }
    } else {
        cv_ready_.wait(lock, [this, step_idx]() {
            return pass_steps_[(size_t) step_idx].ready || pass_aborted_ || !io_error_.empty() || shutdown_;
        });
        if (!io_error_.empty()) {
            throw std::runtime_error("nvme_live_streamer I/O error: " + io_error_);
        }
        if (pass_aborted_ || shutdown_) {
            return false;
        }
    }

    const int32_t r = pass_steps_[(size_t) step_idx].host_slot;
    const layer_slot & lay = layers_[(size_t) pass_steps_[(size_t) step_idx].layer_entry_idx];
    uint8_t * base = slots_[(size_t) r].buf.data();
    if (out_host_k) {
        *out_host_k = lay.k_bytes > 0 ? base : nullptr;
    }
    if (out_host_v) {
        *out_host_v = lay.v_bytes > 0 ? (base + slot_k_stride_) : nullptr;
    }
    return true;
}

void nvme_live_streamer::execute_sparse_fetch_blocking(std::vector<io_request> reqs) {
    if (reqs.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mtx_);
        sparse_fetch_.reqs        = std::move(reqs);
        sparse_fetch_.inflight_io = {};
        sparse_fetch_.err.clear();
        sparse_fetch_.done        = false;
        sparse_fetch_.pending     = true;
    }
    cv_worker_.notify_one();

    std::unique_lock<std::mutex> lock(mtx_);
    cv_sparse_fetch_.wait(lock, [this]() {
        return sparse_fetch_.done || shutdown_ || pass_aborted_;
    });
    const std::string err = sparse_fetch_.err;
    sparse_fetch_.done = false;
    sparse_fetch_.err.clear();
    if (!err.empty()) {
        throw std::runtime_error("nvme_live_streamer sparse fetch error: " + err);
    }
}

void nvme_live_streamer::select_sparse(
        int32_t step_idx,
        const void * q_host,
        size_t q_nbytes,
        void ** out_host_k,
        void ** out_host_v,
        struct ggml_flash_kv_copy_span * out_k_spans,
        int32_t * out_n_k_spans,
        struct ggml_flash_kv_copy_span * out_v_spans,
        int32_t * out_n_v_spans,
        int32_t max_spans) {
    if (step_idx < 0 || (size_t) step_idx >= pass_steps_.size()) {
        throw std::out_of_range("nvme_live_streamer::select_sparse: invalid step_idx");
    }
    active_step & st = pass_steps_[(size_t) step_idx];
    if (st.sparse_cache_idx < 0 || sparse_ == nullptr) {
        throw std::runtime_error("nvme_live_streamer::select_sparse: layer has no sparse cache");
    }

    const layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    sparse_layer_cache & lc = sparse_caches_[(size_t) st.sparse_cache_idx];

    sparse_->select_pages_for_query(
            st.plan.layer_idx, q_host, q_nbytes,
            st.plan.sparse_total_pages, st.plan.sparse_top_k_pages,
            st.plan.sparse_sink_pages, st.plan.sparse_recent_pages,
            sparse_sel_scratch_);

    const uint32_t n_sel = (uint32_t) sparse_sel_scratch_.size();
    if (n_sel > lc.cache_pages) {
        throw std::runtime_error("nvme_live_streamer::select_sparse: selected pages exceed sparse host cache capacity");
    }

    sparse_slot_scratch_.assign(n_sel, -1);
    const uint64_t step_clock = ++lc.lru_clock;

    uint64_t hits   = 0;
    uint64_t misses = 0;

    // Pass 1: Pin all currently resident selected pages for this step.
    for (uint32_t i = 0; i < n_sel; ++i) {
        const uint32_t p = sparse_sel_scratch_[i];
        const int32_t c  = (p < lc.n_pages) ? lc.page_to_slot[p] : -1;
        if (c >= 0) {
            lc.slot_last_used[(size_t) c] = step_clock;
            sparse_slot_scratch_[i] = c;
            ++hits;
        }
    }

    // Pass 2: Allocate LRU victim slots for missed pages (never evicting slots pinned at step_clock).
    std::vector<std::pair<uint32_t, int32_t>> miss_list;
    miss_list.reserve(n_sel - (uint32_t) hits);
    for (uint32_t i = 0; i < n_sel; ++i) {
        if (sparse_slot_scratch_[i] >= 0) continue;
        const uint32_t p = sparse_sel_scratch_[i];

        int32_t victim = -1;
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (uint32_t c = 0; c < lc.cache_pages; ++c) {
            if (lc.slot_last_used[c] >= step_clock) continue;
            if (lc.slot_to_page[c] < 0) {
                victim = (int32_t) c;
                break;
            }
            if (lc.slot_last_used[c] < best_lru) {
                best_lru = lc.slot_last_used[c];
                victim   = (int32_t) c;
            }
        }
        if (victim < 0) {
            throw std::runtime_error("nvme_live_streamer::select_sparse: failed to find LRU victim slot");
        }
        const int32_t old_p = lc.slot_to_page[(size_t) victim];
        if (old_p >= 0) {
            lc.page_to_slot[(size_t) old_p] = -1;
        }
        lc.slot_to_page[(size_t) victim]   = (int32_t) p;
        lc.page_to_slot[p]                 = victim;
        lc.slot_last_used[(size_t) victim] = step_clock;
        sparse_slot_scratch_[i]            = victim;
        miss_list.emplace_back(p, victim);
        ++misses;
    }

    // Pass 3: Fetch missed pages from NVMe in a single merged/coalesced io_uring batch.
    // Under Split-Tier K-in-RAM / V-on-NVMe, K pages are direct-mapped in lc.k_buf; steady-state
    // misses skip NVMe K reads completely and fetch ONLY Top-K V pages (~2x fewer NVMe bytes/IOPS!).
    std::vector<std::pair<uint32_t, int32_t>> k_miss_list;
    if (lc.split_tier_k_ram) {
        for (uint32_t i = 0; i < n_sel; ++i) {
            const uint32_t p = sparse_sel_scratch_[i];
            if (p < lc.n_pages) {
                if (lc.k_page_valid[p]) {
                    stat_split_tier_k_hits_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    k_miss_list.emplace_back(p, (int32_t) p);
                }
            }
        }
    }
    if (!miss_list.empty() || !k_miss_list.empty()) {
        std::sort(miss_list.begin(), miss_list.end(),
                  [](const auto & a, const auto & b) { return a.first < b.first; });
        if (!k_miss_list.empty()) {
            std::sort(k_miss_list.begin(), k_miss_list.end(),
                      [](const auto & a, const auto & b) { return a.first < b.first; });
        }

        const auto & k_fetch_list = lc.split_tier_k_ram ? k_miss_list : miss_list;
        std::vector<merged_span> k_spans_io;
        std::vector<merged_span> v_spans_io;
        size_t bounce_needed = 0;
        if (!k_fetch_list.empty()) {
            build_merged_miss_spans(k_fetch_list, lc.page_k_bytes, lay.k_bytes, lay.k_aligned, lay.k_valid_bytes, k_spans_io, bounce_needed);
        }
        if (!miss_list.empty()) {
            build_merged_miss_spans(miss_list, lc.page_v_bytes, lay.v_bytes, lay.v_aligned, lay.v_valid_bytes, v_spans_io, bounce_needed);
        }

        if (bounce_needed > 0) {
            if (!sparse_miss_bounce_ || sparse_miss_bounce_.size() < bounce_needed) {
                const size_t new_cap = (size_t) align_up_4k(bounce_needed);
                const size_t old_cap = sparse_miss_bounce_ ? sparse_miss_bounce_.size() : 0;
                sparse_miss_bounce_ = pinned_buffer(new_cap, /*prefer_cuda_pinned=*/false);
                if (!sparse_miss_bounce_) {
                    throw std::runtime_error("nvme_live_streamer: failed to grow sparse miss bounce buffer");
                }
                sparse_cache_bytes_ += (sparse_miss_bounce_.size() > old_cap ? sparse_miss_bounce_.size() - old_cap : 0);
            }
            uint8_t * bptr = sparse_miss_bounce_.data();
            std::vector<io_request> reqs;
            reqs.reserve(k_spans_io.size() + v_spans_io.size());
            for (const auto & sp : k_spans_io) {
                push_chunked_requests(reqs, lay.k_nvme_off + sp.a, bptr + sp.bounce_off, sp.b - sp.a);
            }
            for (const auto & sp : v_spans_io) {
                push_chunked_requests(reqs, lay.v_nvme_off + sp.a, bptr + sp.bounce_off, sp.b - sp.a);
            }
            execute_sparse_fetch_blocking(std::move(reqs));
        }

        const uint8_t * bptr = sparse_miss_bounce_ ? sparse_miss_bounce_.data() : nullptr;
        if (!k_fetch_list.empty()) {
            unpack_missed_pages_from_bounce(k_fetch_list, k_spans_io, bptr, lc.k_buf.data(), lc.page_k_bytes, lay.k_bytes);
            if (lc.split_tier_k_ram) {
                for (const auto & kv : k_miss_list) {
                    if (kv.first < lc.k_page_valid.size()) {
                        lc.k_page_valid[kv.first] = 1u;
                    }
                }
            }
        }
        if (!miss_list.empty() && lc.v_buf && lc.page_v_bytes > 0) {
            unpack_missed_pages_from_bounce(miss_list, v_spans_io, bptr, lc.v_buf.data(), lc.page_v_bytes, lay.v_bytes);
        }
    }

    if (out_host_k) *out_host_k = lc.k_buf.data();
    if (out_host_v) *out_host_v = (lc.v_buf && lc.page_v_bytes > 0) ? lc.v_buf.data() : nullptr;

    // Pass 4: Emit coalesced H2D copy spans from the CUDA-pinned sparse page cache into VRAM staging.
    // Reserve 1 span slot for the SIZE_MAX D2H write-offset sentinel so CUDA D2H lands in c_open.
    const int32_t span_cap = std::max<int32_t>(0, max_spans - 1);
    int32_t nk = 0;
    int32_t nv = 0;
    const uint32_t last_page_prior_rows = st.plan.write_row % sparse_page_tokens_;

    if (lc.split_tier_k_ram) {
        // K is direct-mapped in lc.k_buf (slot == page_id): coalesce contiguous page_id runs.
        uint32_t ik = 0;
        while (ik < n_sel) {
            const uint32_t dst_start_page = ik;
            const uint32_t src_start_page = sparse_sel_scratch_[ik];
            uint32_t run_end = ik + 1;
            while (run_end < n_sel && sparse_sel_scratch_[run_end] == src_start_page + (run_end - ik)) {
                ++run_end;
            }
            uint32_t n_rows = (run_end - ik) * sparse_page_tokens_;
            if (run_end == n_sel) {
                n_rows = (run_end - ik - 1u) * sparse_page_tokens_ + last_page_prior_rows;
            }
            if (n_rows > 0 && lc.k_row_bytes > 0 && nk < span_cap) {
                const size_t dst_row = (size_t) dst_start_page * sparse_page_tokens_;
                const size_t src_row = (size_t) src_start_page * sparse_page_tokens_;
                out_k_spans[nk++] = { dst_row * lc.k_row_bytes, src_row * lc.k_row_bytes, (size_t) n_rows * lc.k_row_bytes };
            }
            ik = run_end;
        }
        // V uses the compact LRU slot mapping: coalesce contiguous slot runs.
        uint32_t iv = 0;
        while (iv < n_sel) {
            const uint32_t dst_start_page = iv;
            const int32_t  src_start_slot = sparse_slot_scratch_[iv];
            uint32_t run_end = iv + 1;
            while (run_end < n_sel && sparse_slot_scratch_[run_end] == src_start_slot + (int32_t) (run_end - iv)) {
                ++run_end;
            }
            uint32_t n_rows = (run_end - iv) * sparse_page_tokens_;
            if (run_end == n_sel) {
                n_rows = (run_end - iv - 1u) * sparse_page_tokens_ + last_page_prior_rows;
            }
            if (n_rows > 0 && lc.v_row_bytes > 0 && nv < span_cap) {
                const size_t dst_row = (size_t) dst_start_page * sparse_page_tokens_;
                const size_t src_row = (size_t) src_start_slot * sparse_page_tokens_;
                out_v_spans[nv++] = { dst_row * lc.v_row_bytes, src_row * lc.v_row_bytes, (size_t) n_rows * lc.v_row_bytes };
            }
            iv = run_end;
        }
    } else {
        uint32_t i = 0;
        while (i < n_sel) {
            const uint32_t dst_start_page = i;
            const int32_t  src_start_slot = sparse_slot_scratch_[i];
            uint32_t run_end = i + 1;
            while (run_end < n_sel && sparse_slot_scratch_[run_end] == src_start_slot + (int32_t) (run_end - i)) {
                ++run_end;
            }
            uint32_t n_rows = (run_end - i) * sparse_page_tokens_;
            if (run_end == n_sel) {
                n_rows = (run_end - i - 1u) * sparse_page_tokens_ + last_page_prior_rows;
            }
            if (n_rows > 0) {
                const size_t dst_row = (size_t) dst_start_page * sparse_page_tokens_;
                const size_t src_row = (size_t) src_start_slot * sparse_page_tokens_;
                if (lc.k_row_bytes > 0 && nk < span_cap) {
                    out_k_spans[nk++] = { dst_row * lc.k_row_bytes, src_row * lc.k_row_bytes, (size_t) n_rows * lc.k_row_bytes };
                }
                if (lc.v_row_bytes > 0 && nv < span_cap) {
                    out_v_spans[nv++] = { dst_row * lc.v_row_bytes, src_row * lc.v_row_bytes, (size_t) n_rows * lc.v_row_bytes };
                }
            }
            i = run_end;
        }
    }

    // Locate c_open (resident slot of the active open page receiving D2H writeback for write_row)
    // and emit SIZE_MAX sentinel spans carrying the exact compact cache write offsets.
    const uint32_t open_page = st.plan.write_row / sparse_page_tokens_;
    const int32_t  c_open    = (open_page < lc.n_pages) ? lc.page_to_slot[open_page] : -1;
    st.sparse_open_slot      = c_open;

    if (c_open >= 0) {
        const size_t row_in_page = (size_t) (st.plan.write_row % sparse_page_tokens_);
        if (lc.k_row_bytes > 0 && nk < max_spans) {
            const size_t k_slot = lc.split_tier_k_ram ? (size_t) open_page : (size_t) c_open;
            const size_t cache_wr_k = k_slot * lc.page_k_bytes + row_in_page * lc.k_row_bytes;
            out_k_spans[nk++] = { std::numeric_limits<size_t>::max(), cache_wr_k, 0 };
            if (lc.split_tier_k_ram && open_page < lc.k_page_valid.size()) {
                lc.k_page_valid[open_page] = 1u;
            }
        }
        if (lc.v_row_bytes > 0 && nv < max_spans) {
            const size_t cache_wr_v = (size_t) c_open * lc.page_v_bytes + row_in_page * lc.v_row_bytes;
            out_v_spans[nv++] = { std::numeric_limits<size_t>::max(), cache_wr_v, 0 };
        }
    }

    if (out_n_k_spans) *out_n_k_spans = nk;
    if (out_n_v_spans) *out_n_v_spans = nv;

    sparse_->record_spans_emitted((uint64_t) std::max<int32_t>(0, nk - (c_open >= 0 ? 1 : 0)));
    stat_sparse_steps_.fetch_add(1, std::memory_order_relaxed);
    stat_sparse_hits_.fetch_add(hits, std::memory_order_relaxed);
    stat_sparse_misses_.fetch_add(misses, std::memory_order_relaxed);
}

void nvme_live_streamer::on_d2h_done(int32_t step_idx) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (step_idx >= 0 && (size_t) step_idx < pass_steps_.size()) {
            auto & st = pass_steps_[(size_t) step_idx];
            if (st.plan.use_sparse_decode && st.sparse_open_slot >= 0 && st.sparse_cache_idx >= 0) {
                const auto & lc = sparse_caches_[(size_t) st.sparse_cache_idx];
                const size_t row_in_page = (size_t) (st.plan.write_row % sparse_page_tokens_);
                if (st.plan.write_k_bytes > 0 && lc.k_buf) {
                    const size_t k_slot = lc.split_tier_k_ram
                        ? (size_t) (st.plan.write_row / sparse_page_tokens_)
                        : (size_t) st.sparse_open_slot;
                    const size_t off = k_slot * lc.page_k_bytes + row_in_page * lc.k_row_bytes;
                    st.sparse_write_k.resize(st.plan.write_k_bytes);
                    std::memcpy(st.sparse_write_k.data(), lc.k_buf.data() + off, st.plan.write_k_bytes);
                }
                if (st.plan.write_v_bytes > 0 && lc.v_buf) {
                    const size_t off = (size_t) st.sparse_open_slot * lc.page_v_bytes + row_in_page * lc.v_row_bytes;
                    st.sparse_write_v.resize(st.plan.write_v_bytes);
                    std::memcpy(st.sparse_write_v.data(), lc.v_buf.data() + off, st.plan.write_v_bytes);
                }
            }
            st.d2h_done = true;
        }
    }
    cv_worker_.notify_one();
}

int nvme_live_streamer::c_prepare_h2d(
        void * user_data,
        int32_t step_idx,
        int nonblocking,
        void ** out_host_k,
        void ** out_host_v) {
    auto * self = static_cast<nvme_live_streamer *>(user_data);
    return self->prepare_h2d(step_idx, nonblocking != 0, out_host_k, out_host_v) ? 1 : 0;
}

void nvme_live_streamer::c_on_d2h_done(void * user_data, int32_t step_idx) {
    auto * self = static_cast<nvme_live_streamer *>(user_data);
    self->on_d2h_done(step_idx);
}

void nvme_live_streamer::c_select_sparse(
        void * user_data,
        int32_t step_idx,
        const void * q_host,
        size_t q_nbytes,
        void ** out_host_k,
        void ** out_host_v,
        struct ggml_flash_kv_copy_span * out_k_spans,
        int32_t * out_n_k_spans,
        struct ggml_flash_kv_copy_span * out_v_spans,
        int32_t * out_n_v_spans,
        int32_t max_spans) {
    auto * self = static_cast<nvme_live_streamer *>(user_data);
    self->select_sparse(
            step_idx, q_host, q_nbytes, out_host_k, out_host_v,
            out_k_spans, out_n_k_spans, out_v_spans, out_n_v_spans, max_spans);
}

void nvme_live_streamer::submit_read_step(int32_t step_idx, host_ring_slot & slot) {
    const active_step & st = pass_steps_[(size_t) step_idx];
    const layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    uint8_t * k_base = slot.buf.data();
    uint8_t * v_base = slot.buf.data() + slot_k_stride_;

    std::vector<io_request> reqs;
    reqs.reserve(8);

    if (lay.k_bytes > 0) {
        append_plane_reads(
                lay.k_nvme_off, lay.k_aligned, lay.k_valid_bytes, k_base,
                st.plan.h2d_k_off, st.plan.h2d_k_bytes,
                st.plan.write_k_off, st.plan.write_k_bytes,
                reqs);
    }
    if (lay.v_bytes > 0) {
        append_plane_reads(
                lay.v_nvme_off, lay.v_aligned, lay.v_valid_bytes, v_base,
                st.plan.h2d_v_off, st.plan.h2d_v_bytes,
                st.plan.write_v_off, st.plan.write_v_bytes,
                reqs);
    }

    slot.inflight_io = reqs.empty() ? io_batch_handle{} : io_->submit_read(reqs.data(), reqs.size());
}

void nvme_live_streamer::submit_write_step(int32_t step_idx, host_ring_slot & slot) {
    const active_step & st = pass_steps_[(size_t) step_idx];
    const layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    uint8_t * k_base = slot.buf.data();
    uint8_t * v_base = slot.buf.data() + slot_k_stride_;

    std::vector<io_request> reqs;
    reqs.reserve(4);

    uint64_t new_k_valid = lay.k_valid_bytes;
    uint64_t new_v_valid = lay.v_valid_bytes;

    if (lay.k_bytes > 0 && st.plan.write_k_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) st.plan.write_k_off);
        const uint64_t w_end   = std::min(lay.k_aligned, align_up_4k((uint64_t) st.plan.write_k_off + (uint64_t) st.plan.write_k_bytes));
        if (w_end > w_start) {
            push_chunked_requests(reqs, lay.k_nvme_off + w_start, k_base + w_start, w_end - w_start);
            new_k_valid = std::max(new_k_valid, w_end);
        }
    }
    if (lay.v_bytes > 0 && st.plan.write_v_bytes > 0) {
        const uint64_t w_start = align_down_4k((uint64_t) st.plan.write_v_off);
        const uint64_t w_end   = std::min(lay.v_aligned, align_up_4k((uint64_t) st.plan.write_v_off + (uint64_t) st.plan.write_v_bytes));
        if (w_end > w_start) {
            push_chunked_requests(reqs, lay.v_nvme_off + w_start, v_base + w_start, w_end - w_start);
            new_v_valid = std::max(new_v_valid, w_end);
        }
    }

    slot.pending_k_valid = new_k_valid;
    slot.pending_v_valid = new_v_valid;
    slot.inflight_io = reqs.empty() ? io_batch_handle{} : io_->submit_write(reqs.data(), reqs.size());

    // Zero-extra-I/O sparse descriptor indexing overlapped directly with in-flight NVMe DMA writeback!
    if (sparse_ != nullptr && st.sparse_cache_idx >= 0 && st.plan.write_n_rows > 0 && st.plan.write_k_bytes > 0) {
        sparse_->update_rows_external(st.plan.layer_idx, k_base, st.plan.write_row, st.plan.write_n_rows, 0u);
        invalidate_sparse_layer_range(st.plan.layer_idx, st.plan.write_row, st.plan.write_n_rows);
        auto & lc = sparse_caches_[(size_t) st.sparse_cache_idx];
        if (lc.split_tier_k_ram && lc.k_buf &&
            st.plan.write_k_off + st.plan.write_k_bytes <= lc.k_buf.size()) {
            std::memcpy(lc.k_buf.data() + st.plan.write_k_off, k_base + st.plan.write_k_off, st.plan.write_k_bytes);
            const uint32_t first_p = st.plan.write_row / sparse_page_tokens_;
            const uint32_t last_p  = std::min<uint32_t>(lc.n_pages - 1u, (st.plan.write_row + st.plan.write_n_rows - 1u) / sparse_page_tokens_);
            for (uint32_t p = first_p; p <= last_p; ++p) {
                lc.k_page_valid[p] = 1u;
            }
        }
    }
}

void nvme_live_streamer::submit_sparse_write_step(int32_t step_idx) {
    active_step & st = pass_steps_[(size_t) step_idx];
    const layer_slot & lay = layers_[(size_t) st.layer_entry_idx];
    sparse_layer_cache & lc = sparse_caches_[(size_t) st.sparse_cache_idx];

    if (sparse_ != nullptr && st.plan.write_n_rows > 0 && !st.sparse_write_k.empty()) {
        sparse_->update_rows_external(
                st.plan.layer_idx, st.sparse_write_k.data(),
                st.plan.write_row, st.plan.write_n_rows, st.plan.write_row);
    }

    std::vector<io_request> wreqs;
    wreqs.reserve(4);
    uint64_t new_k_valid = lay.k_valid_bytes;
    uint64_t new_v_valid = lay.v_valid_bytes;

    if (lay.k_bytes > 0 && !st.sparse_write_k.empty()) {
        prepare_tail_sector_write(
                *io_, lay.k_nvme_off, lay.k_aligned, lay.k_valid_bytes,
                st.plan.write_k_off, st.sparse_write_k.data(), st.sparse_write_k.size(),
                lc.tail_k_sec, lc.tail_k_off, lc.tail_k_len, lc.tail_k_valid,
                wreqs, new_k_valid);
    }
    if (lay.v_bytes > 0 && !st.sparse_write_v.empty()) {
        prepare_tail_sector_write(
                *io_, lay.v_nvme_off, lay.v_aligned, lay.v_valid_bytes,
                st.plan.write_v_off, st.sparse_write_v.data(), st.sparse_write_v.size(),
                lc.tail_v_sec, lc.tail_v_off, lc.tail_v_len, lc.tail_v_valid,
                wreqs, new_v_valid);
    }

    st.sparse_new_k_valid = new_k_valid;
    st.sparse_new_v_valid = new_v_valid;
    st.sparse_write_io = wreqs.empty() ? io_batch_handle{} : io_->submit_write(wreqs.data(), wreqs.size());
}

void nvme_live_streamer::worker_loop() {
    std::vector<std::pair<int32_t, int32_t>> to_write;
    std::vector<std::pair<int32_t, int32_t>> to_read;
    std::vector<int32_t>                     to_sparse_write;

    while (true) {
        to_write.clear();
        to_read.clear();
        to_sparse_write.clear();
        bool start_sparse_fetch = false;
        std::vector<io_request> fetch_reqs;

        // Phase 1: Claim all eligible new work under lock without blocking.
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (shutdown_) {
                return;
            }

            if (sparse_fetch_.pending && !sparse_fetch_.inflight_io.valid() && !sparse_fetch_.done) {
                start_sparse_fetch = true;
                fetch_reqs = sparse_fetch_.reqs;
            }

            if (!pass_aborted_ && io_error_.empty()) {
                // Priority 1A: All completed dense D2H steps waiting for NVMe writeback.
                for (size_t r = 0; r < slots_.size(); ++r) {
                    auto & slot = slots_[r];
                    if (slot.state == ring_state::ready_for_gpu && slot.owner_step >= 0 &&
                        pass_steps_[(size_t) slot.owner_step].d2h_done &&
                        !pass_steps_[(size_t) slot.owner_step].written) {
                        slot.state = ring_state::writing;
                        to_write.emplace_back(slot.owner_step, (int32_t) r);
                    }
                }

                // Priority 1B: All completed sparse D2H steps waiting for async tail writeback.
                for (size_t i = 0; i < pass_steps_.size(); ++i) {
                    auto & st = pass_steps_[i];
                    if (st.plan.use_sparse_decode && st.d2h_done && !st.written && !st.sparse_writing) {
                        st.sparse_writing = true;
                        to_sparse_write.push_back((int32_t) i);
                    }
                }

                // Priority 2: Multi-layer lookahead prefetches across ALL free dense ring slots!
                while (next_prefetch_ < pass_steps_.size()) {
                    const auto & cand = pass_steps_[next_prefetch_];
                    if (cand.plan.use_sparse_decode) {
                        ++next_prefetch_;
                        continue;
                    }
                    const int32_t r = cand.host_slot;
                    const int32_t lay_entry = cand.layer_entry_idx;
                    bool same_layer_busy = false;
                    for (const auto & slot : slots_) {
                        if (slot.state != ring_state::free_slot && slot.owner_step >= 0 &&
                            pass_steps_[(size_t) slot.owner_step].layer_entry_idx == lay_entry) {
                            same_layer_busy = true;
                            break;
                        }
                    }
                    if (!same_layer_busy && slots_[(size_t) r].state == ring_state::free_slot) {
                        const int32_t read_step = (int32_t) next_prefetch_++;
                        slots_[(size_t) r].state      = ring_state::reading;
                        slots_[(size_t) r].owner_step = read_step;
                        to_read.emplace_back(read_step, r);
                    } else {
                        break;
                    }
                }
            }
        }

        // Phase 2: Submit ALL claimed batches concurrently into io_uring (outside mtx_!).
        bool made_progress = false;

        if (start_sparse_fetch) {
            std::string err;
            io_batch_handle h;
            try {
                h = io_->submit_read(fetch_reqs.data(), fetch_reqs.size());
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            if (!err.empty() || !h.valid()) {
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    sparse_fetch_.err     = err;
                    sparse_fetch_.pending = false;
                    sparse_fetch_.done    = true;
                }
                cv_sparse_fetch_.notify_all();
                cv_done_.notify_all();
                made_progress = true;
            } else {
                sparse_fetch_.inflight_io = h;
                made_progress = true;
            }
        }

        for (const auto & ws : to_write) {
            const int32_t step_idx = ws.first;
            const int32_t slot_idx = ws.second;
            std::string err;
            try {
                submit_write_step(step_idx, slots_[(size_t) slot_idx]);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            if (!err.empty() || !slots_[(size_t) slot_idx].inflight_io.valid()) {
                if (err.empty()) {
                    auto & lay = layers_[(size_t) pass_steps_[(size_t) step_idx].layer_entry_idx];
                    lay.k_valid_bytes = slots_[(size_t) slot_idx].pending_k_valid;
                    lay.v_valid_bytes = slots_[(size_t) slot_idx].pending_v_valid;
                }
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (!err.empty() && io_error_.empty()) {
                        io_error_ = err;
                    }
                    pass_steps_[(size_t) step_idx].written = true;
                    if (remaining_steps_ > 0) --remaining_steps_;
                    slots_[(size_t) slot_idx].state      = ring_state::free_slot;
                    slots_[(size_t) slot_idx].owner_step = -1;
                }
                cv_done_.notify_all();
                cv_ready_.notify_all();
                made_progress = true;
            } else {
                made_progress = true;
            }
        }

        for (const int32_t step_idx : to_sparse_write) {
            std::string err;
            try {
                submit_sparse_write_step(step_idx);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            auto & st = pass_steps_[(size_t) step_idx];
            if (!err.empty() || !st.sparse_write_io.valid()) {
                if (err.empty()) {
                    auto & lay = layers_[(size_t) st.layer_entry_idx];
                    lay.k_valid_bytes = st.sparse_new_k_valid;
                    lay.v_valid_bytes = st.sparse_new_v_valid;
                }
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (!err.empty() && io_error_.empty()) {
                        io_error_ = err;
                    }
                    st.sparse_writing = false;
                    st.written        = true;
                    if (remaining_steps_ > 0) --remaining_steps_;
                }
                cv_done_.notify_all();
                made_progress = true;
            } else {
                made_progress = true;
            }
        }

        for (const auto & rs : to_read) {
            const int32_t step_idx = rs.first;
            const int32_t slot_idx = rs.second;
            std::string err;
            try {
                submit_read_step(step_idx, slots_[(size_t) slot_idx]);
            } catch (const std::exception & ex) {
                err = ex.what();
            }
            if (!err.empty() || !slots_[(size_t) slot_idx].inflight_io.valid()) {
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (!err.empty() && io_error_.empty()) {
                        io_error_ = err;
                        slots_[(size_t) slot_idx].state      = ring_state::free_slot;
                        slots_[(size_t) slot_idx].owner_step = -1;
                    } else {
                        slots_[(size_t) slot_idx].state = ring_state::ready_for_gpu;
                        pass_steps_[(size_t) step_idx].ready = true;
                    }
                }
                cv_ready_.notify_all();
                cv_done_.notify_all();
                made_progress = true;
            } else {
                made_progress = true;
            }
        }

        // Phase 3: Poll & complete ALL finished in-flight batches across sparse fetch, dense ring, & sparse writes.
        bool any_inflight = false;
        bool any_completed = false;

        if (sparse_fetch_.inflight_io.valid()) {
            if (io_->poll(sparse_fetch_.inflight_io)) {
                std::string err;
                try {
                    io_->finish(sparse_fetch_.inflight_io);
                } catch (const std::exception & ex) {
                    err = ex.what();
                }
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    sparse_fetch_.err     = err;
                    sparse_fetch_.pending = false;
                    sparse_fetch_.done    = true;
                }
                cv_sparse_fetch_.notify_all();
                cv_done_.notify_all();
                any_completed = true;
            } else {
                any_inflight = true;
            }
        }

        for (size_t r = 0; r < slots_.size(); ++r) {
            auto & slot = slots_[r];
            if (!slot.inflight_io.valid()) continue;
            if (io_->poll(slot.inflight_io)) {
                const int32_t step_idx  = slot.owner_step;
                const bool    was_write = (slot.state == ring_state::writing);
                std::string err;
                try {
                    io_->finish(slot.inflight_io);
                } catch (const std::exception & ex) {
                    err = ex.what();
                }
                if (was_write) {
                    if (err.empty() && step_idx >= 0) {
                        auto & lay = layers_[(size_t) pass_steps_[(size_t) step_idx].layer_entry_idx];
                        lay.k_valid_bytes = slot.pending_k_valid;
                        lay.v_valid_bytes = slot.pending_v_valid;
                    }
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        if (!err.empty() && io_error_.empty()) {
                            io_error_ = err;
                        }
                        if (step_idx >= 0) {
                            pass_steps_[(size_t) step_idx].written = true;
                        }
                        if (remaining_steps_ > 0) --remaining_steps_;
                        slot.state      = ring_state::free_slot;
                        slot.owner_step = -1;
                    }
                    cv_done_.notify_all();
                    cv_ready_.notify_all();
                } else {
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        if (!err.empty() && io_error_.empty()) {
                            io_error_ = err;
                            slot.state      = ring_state::free_slot;
                            slot.owner_step = -1;
                        } else if (pass_aborted_) {
                            slot.state      = ring_state::free_slot;
                            slot.owner_step = -1;
                        } else {
                            slot.state = ring_state::ready_for_gpu;
                            if (step_idx >= 0) {
                                pass_steps_[(size_t) step_idx].ready = true;
                            }
                        }
                    }
                    cv_ready_.notify_all();
                    cv_done_.notify_all();
                }
                any_completed = true;
            } else {
                any_inflight = true;
            }
        }

        for (size_t i = 0; i < pass_steps_.size(); ++i) {
            auto & st = pass_steps_[i];
            if (!st.sparse_write_io.valid()) continue;
            if (io_->poll(st.sparse_write_io)) {
                std::string err;
                try {
                    io_->finish(st.sparse_write_io);
                } catch (const std::exception & ex) {
                    err = ex.what();
                }
                if (err.empty()) {
                    auto & lay = layers_[(size_t) st.layer_entry_idx];
                    lay.k_valid_bytes = st.sparse_new_k_valid;
                    lay.v_valid_bytes = st.sparse_new_v_valid;
                }
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    if (!err.empty() && io_error_.empty()) {
                        io_error_ = err;
                    }
                    st.sparse_writing = false;
                    st.written        = true;
                    if (remaining_steps_ > 0) --remaining_steps_;
                }
                cv_done_.notify_all();
                any_completed = true;
            } else {
                any_inflight = true;
            }
        }

        if (any_completed || made_progress) {
            continue;
        }

        // Phase 4: Wait either for the very next physical NVMe CQE (when I/O is in flight)
        // or sleep on cv_worker_ until new pass / D2H / sparse fetch work arrives.
        if (any_inflight) {
            try {
                (void) io_->wait_any_completion();
            } catch (const std::exception & ex) {
                std::lock_guard<std::mutex> lock(mtx_);
                if (io_error_.empty()) {
                    io_error_ = ex.what();
                }
            }
            continue;
        }

        std::unique_lock<std::mutex> lock(mtx_);
        cv_worker_.wait(lock, [this]() {
            if (shutdown_) {
                return true;
            }
            if (sparse_fetch_.pending && !sparse_fetch_.done) {
                return true;
            }
            if (pass_aborted_ || !io_error_.empty()) {
                return false;
            }
            for (const auto & slot : slots_) {
                if (slot.state == ring_state::ready_for_gpu && slot.owner_step >= 0 &&
                    pass_steps_[(size_t) slot.owner_step].d2h_done &&
                    !pass_steps_[(size_t) slot.owner_step].written) {
                    return true;
                }
            }
            for (const auto & st : pass_steps_) {
                if (st.plan.use_sparse_decode && st.d2h_done && !st.written && !st.sparse_writing) {
                    return true;
                }
            }
            if (next_prefetch_ < pass_steps_.size()) {
                const auto & cand = pass_steps_[next_prefetch_];
                if (cand.plan.use_sparse_decode) {
                    return true;
                }
                const int32_t r = cand.host_slot;
                const int32_t lay_entry = cand.layer_entry_idx;
                bool same_layer_busy = false;
                for (const auto & slot : slots_) {
                    if (slot.state != ring_state::free_slot && slot.owner_step >= 0 &&
                        pass_steps_[(size_t) slot.owner_step].layer_entry_idx == lay_entry) {
                        same_layer_busy = true;
                        break;
                    }
                }
                if (!same_layer_busy && slots_[(size_t) r].state == ring_state::free_slot) {
                    return true;
                }
            }
            return false;
        });
    }
}

void nvme_live_streamer::clear_all() {
    wait_pending_io();
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto & lay : layers_) {
        lay.k_valid_bytes = 0;
        lay.v_valid_bytes = 0;
    }
    for (auto & lc : sparse_caches_) {
        std::fill(lc.slot_to_page.begin(), lc.slot_to_page.end(), -1);
        std::fill(lc.page_to_slot.begin(), lc.page_to_slot.end(), -1);
        std::fill(lc.slot_last_used.begin(), lc.slot_last_used.end(), 0);
        lc.tail_k_valid = false;
        lc.tail_v_valid = false;
    }
}

void nvme_live_streamer::read_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, void * dst, size_t nbytes) {
    if (nbytes == 0 || !dst) {
        return;
    }
    wait_pending_io();
    const int32_t entry = find_layer_entry(layer_idx);
    if (entry < 0) {
        throw std::invalid_argument("nvme_live_streamer::read_layer_bytes: invalid layer_idx");
    }
    const layer_slot & lay = layers_[(size_t) entry];
    const uint64_t plane_off   = is_v ? lay.v_nvme_off    : lay.k_nvme_off;
    const uint64_t plane_bytes = is_v ? lay.v_bytes       : lay.k_bytes;
    const uint64_t plane_align = is_v ? lay.v_aligned     : lay.k_aligned;
    const uint64_t valid_bytes = is_v ? lay.v_valid_bytes : lay.k_valid_bytes;
    if ((uint64_t) byte_off + (uint64_t) nbytes > plane_bytes) {
        throw std::out_of_range("nvme_live_streamer::read_layer_bytes: range exceeds layer size");
    }

    uint8_t * scratch = slots_[0].buf.data();
    const size_t scratch_cap = align_down_4k(slots_[0].buf.size());
    uint8_t * out_ptr = static_cast<uint8_t *>(dst);

    size_t done = 0;
    while (done < nbytes) {
        const uint64_t cur_off  = (uint64_t) byte_off + (uint64_t) done;
        const uint64_t a        = align_down_4k(cur_off);
        const size_t   lead     = (size_t) (cur_off - a);
        const size_t   max_take = scratch_cap - lead;
        const size_t   take     = std::min(nbytes - done, max_take);
        const uint64_t b        = std::min(plane_align, align_up_4k(cur_off + take));

        const uint64_t read_end = std::min(b, valid_bytes);
        if (a < read_end) {
            std::vector<io_request> reqs;
            push_chunked_requests(reqs, plane_off + a, scratch, read_end - a);
            io_->read_sync(reqs.data(), reqs.size());
        }
        const uint64_t zero_start = std::max(a, read_end);
        if (zero_start < b) {
            std::memset(scratch + (size_t) (zero_start - a), 0, (size_t) (b - zero_start));
        }

        std::memcpy(out_ptr + done, scratch + lead, take);
        done += take;
    }
}

void nvme_live_streamer::write_layer_bytes(int32_t layer_idx, bool is_v, size_t byte_off, const void * src, size_t nbytes) {
    if (nbytes == 0 || !src) {
        return;
    }
    wait_pending_io();
    const int32_t entry = find_layer_entry(layer_idx);
    if (entry < 0) {
        throw std::invalid_argument("nvme_live_streamer::write_layer_bytes: invalid layer_idx");
    }
    layer_slot & lay = layers_[(size_t) entry];
    const uint64_t plane_off   = is_v ? lay.v_nvme_off    : lay.k_nvme_off;
    const uint64_t plane_bytes = is_v ? lay.v_bytes       : lay.k_bytes;
    const uint64_t plane_align = is_v ? lay.v_aligned     : lay.k_aligned;
    uint64_t & valid_bytes     = is_v ? lay.v_valid_bytes : lay.k_valid_bytes;
    if ((uint64_t) byte_off + (uint64_t) nbytes > plane_bytes) {
        throw std::out_of_range("nvme_live_streamer::write_layer_bytes: range exceeds layer size");
    }

    uint8_t * scratch = slots_[0].buf.data();
    const size_t scratch_cap = align_down_4k(slots_[0].buf.size());
    const uint8_t * in_ptr = static_cast<const uint8_t *>(src);

    size_t done = 0;
    while (done < nbytes) {
        const uint64_t cur_off  = (uint64_t) byte_off + (uint64_t) done;
        const uint64_t a        = align_down_4k(cur_off);
        const size_t   lead     = (size_t) (cur_off - a);
        const size_t   max_take = scratch_cap - lead;
        const size_t   take     = std::min(nbytes - done, max_take);
        const uint64_t b        = std::min(plane_align, align_up_4k(cur_off + take));

        // Preserve unaligned head / tail bytes inside [a, b).
        std::vector<io_request> rreqs;
        if (lead > 0) {
            if (a < valid_bytes) {
                rreqs.push_back(io_request{ plane_off + a, scratch, (uint32_t) k_block_align });
            } else {
                std::memset(scratch, 0, k_block_align);
            }
        }
        const uint64_t end_off = cur_off + take;
        if (end_off < b) {
            const uint64_t tail_a = b - k_block_align;
            if (tail_a != a || lead == 0) {
                if (tail_a < valid_bytes) {
                    rreqs.push_back(io_request{ plane_off + tail_a, scratch + (size_t) (tail_a - a), (uint32_t) k_block_align });
                } else {
                    std::memset(scratch + (size_t) (tail_a - a), 0, k_block_align);
                }
            }
        }
        if (!rreqs.empty()) {
            io_->read_sync(rreqs.data(), rreqs.size());
        }

        std::memcpy(scratch + lead, in_ptr + done, take);

        std::vector<io_request> wreqs;
        push_chunked_requests(wreqs, plane_off + a, scratch, b - a);
        io_->write_sync(wreqs.data(), wreqs.size());
        valid_bytes = std::max(valid_bytes, b);

        done += take;
    }

    invalidate_sparse_layer_cache(layer_idx);
}

void nvme_live_streamer::copy_layer_bytes(int32_t layer_idx, bool is_v, size_t src_off, size_t dst_off, size_t nbytes) {
    if (nbytes == 0 || src_off == dst_off) {
        return;
    }
    std::vector<uint8_t> tmp(nbytes);
    read_layer_bytes(layer_idx, is_v, src_off, tmp.data(), nbytes);
    write_layer_bytes(layer_idx, is_v, dst_off, tmp.data(), nbytes);
}

nvme_live_stream_stats nvme_live_streamer::stats() const {
    nvme_live_stream_stats out;
    out.n_nvme_layers      = (uint32_t) layers_.size();
    out.n_host_slots       = (uint32_t) slots_.size();
    out.swap_bytes         = swap_bytes_;
    out.host_ring_bytes    = host_ring_bytes_;
    out.sparse_cache_bytes = sparse_cache_bytes_;
    out.sparse_steps          = stat_sparse_steps_.load(std::memory_order_relaxed);
    out.sparse_hits           = stat_sparse_hits_.load(std::memory_order_relaxed);
    out.sparse_misses         = stat_sparse_misses_.load(std::memory_order_relaxed);
    out.split_tier_k_ram_hits = stat_split_tier_k_hits_.load(std::memory_order_relaxed);
    out.cuda_pinned           = cuda_pinned_;
    if (io_) {
        out.io = io_->stats();
    }
    return out;
}

} // namespace llama_flash_kv
