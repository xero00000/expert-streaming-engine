#include "llama-flash-kv.h"

#include "ggml.h"
#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace llama_flash_kv;

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

void fill_bytes(uint8_t * dst, size_t len, uint64_t seed) {
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        dst[i] = uint8_t((s * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

struct mock_kv_env {
    ggml_context * ctx = nullptr;
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_t> buffers;
    std::vector<ggml_tensor *> k_tensors;
    std::vector<ggml_tensor *> v_tensors;
    std::vector<ggml_tensor *> s_tensors;
    uint32_t n_layers = 0;
    uint32_t kv_size = 0;
    uint32_t row_elems = 0;
    bool hybrid = false;

    mock_kv_env(uint32_t layers, uint32_t cells, uint32_t elems, bool with_recurrent, bool use_cuda)
        : n_layers(layers), kv_size(cells), row_elems(elems), hybrid(with_recurrent) {
        ggml_init_params p = {
            /* mem_size */ (layers * 4u + 8u) * ggml_tensor_overhead(),
            /* mem_buffer */ nullptr,
            /* no_alloc */ true,
        };
        ctx = ggml_init(p);
        CHECK(ctx != nullptr);

#ifdef GGML_USE_CUDA
        if (use_cuda && ggml_backend_cuda_get_device_count() > 0) {
            const int ndev = std::min(ggml_backend_cuda_get_device_count(), 3);
            for (int d = 0; d < ndev; ++d) {
                auto * bk = ggml_backend_cuda_init(d, nullptr, nullptr);
                if (bk) backends.push_back(bk);
            }
        }
#else
        (void) use_cuda;
#endif
        if (backends.empty()) {
            backends.push_back(ggml_backend_cpu_init());
        }

        // Create K, V (and optional recurrent S) distributed across available backends.
        for (uint32_t il = 0; il < n_layers; ++il) {
            k_tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, row_elems, kv_size));
            v_tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, row_elems, kv_size));
            if (hybrid && (il % 2 == 0)) {
                s_tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 4));
            } else {
                s_tensors.push_back(nullptr);
            }
        }

        // Allocate per backend cleanly.
        for (size_t b = 0; b < backends.size(); ++b) {
            std::vector<ggml_tensor *> group;
            size_t total = 0;
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[b]);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            for (uint32_t il = 0; il < n_layers; ++il) {
                if ((il % backends.size()) != b) continue;
                group.push_back(k_tensors[il]);
                group.push_back(v_tensors[il]);
                if (s_tensors[il]) group.push_back(s_tensors[il]);
            }
            for (auto * t : group) {
                total = (total + align - 1) & ~(align - 1);
                total += ggml_backend_buft_get_alloc_size(buft, t);
            }
            if (total == 0) continue;
            auto * buf = ggml_backend_buft_alloc_buffer(buft, total);
            CHECK(buf != nullptr);
            uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
            size_t off = 0;
            for (auto * t : group) {
                off = (off + align - 1) & ~(align - 1);
                t->buffer = buf;
                t->data = base + off;
                off += ggml_backend_buft_get_alloc_size(buft, t);
            }
            buffers.push_back(buf);
        }
    }

    ~mock_kv_env() {
        for (auto * buf : buffers) ggml_backend_buffer_free(buf);
        for (auto * bk : backends) ggml_backend_free(bk);
        if (ctx) ggml_free(ctx);
    }

    kv_layout make_layout(uint64_t model_fp, uint32_t page_tokens) const {
        kv_layout lay;
        lay.model_fingerprint = model_fp;
        lay.page_tokens = page_tokens;
        for (uint32_t il = 0; il < n_layers; ++il) {
            ggml_backend_t bk = backends[il % backends.size()];
            lay.kv_bindings.push_back({
                k_tensors[il], bk, il, 0,
                uint32_t(ggml_row_size(k_tensors[il]->type, row_elems)), kv_size, 0,
            });
            lay.kv_bindings.push_back({
                v_tensors[il], bk, il, 1,
                uint32_t(ggml_row_size(v_tensors[il]->type, row_elems)), kv_size, 0,
            });
            if (s_tensors[il]) {
                lay.recurrent_bindings.push_back({
                    s_tensors[il], bk, il, 0,
                    uint32_t(ggml_row_size(s_tensors[il]->type, s_tensors[il]->ne[0])), 0,
                });
            }
        }
        lay.finalize();
        return lay;
    }
};

void test_standard_3tier_and_persistence(const std::string & dir, bool use_cuda) {
    constexpr uint32_t k_layers = 6;
    constexpr uint32_t k_cells = 1024;
    constexpr uint32_t k_elems = 512; // 1024 B/row F16 -> 16 tok * 12 tensors = 192 KiB/page!
    constexpr uint32_t k_page_tokens = 16;

    mock_kv_env env(k_layers, k_cells, k_elems, false, use_cuda);
    auto lay = env.make_layout(0x1122334455667788ULL, k_page_tokens);
    CHECK(lay.page_stride_bytes % k_block_align == 0);
    CHECK(!lay.has_recurrent());

    // Populate 640 tokens (40 pages) with deterministic unique data per (layer, K/V, token).
    constexpr size_t n_tok = 640;
    std::vector<int32_t> tokens(n_tok);
    std::vector<uint32_t> cells(n_tok);
    for (size_t i = 0; i < n_tok; ++i) {
        tokens[i] = int32_t(100 + i * 3);
        cells[i]  = uint32_t(i);
    }

    std::vector<std::vector<uint8_t>> ref_k(k_layers), ref_v(k_layers);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, k_elems);
    for (uint32_t il = 0; il < k_layers; ++il) {
        ref_k[il].resize(n_tok * row_bytes);
        ref_v[il].resize(n_tok * row_bytes);
        fill_bytes(ref_k[il].data(), ref_k[il].size(), 10000 + il);
        fill_bytes(ref_v[il].data(), ref_v[il].size(), 20000 + il);
        ggml_backend_tensor_set(env.k_tensors[il], ref_k[il].data(), 0, ref_k[il].size());
        ggml_backend_tensor_set(env.v_tensors[il], ref_v[il].data(), 0, ref_v[il].size());
    }

    // Small RAM budget (only 8 pages!) + larger NVMe budget (128 pages!) to force
    // real RAM eviction -> Cold NVMe pipelined restore!
    kv_store_config cfg;
    cfg.dir = dir;
    cfg.page_tokens = k_page_tokens;
    cfg.ram_budget_bytes = lay.page_stride_bytes * 8;
    cfg.disk_budget_bytes = lay.page_stride_bytes * 128;
    cfg.staging_mib = 16;
    cfg.persist_index = true;
    cfg.use_direct_io = true;

    {
        kv_page_store store(cfg, lay);

        // Save all 40 pages (32 get evicted from 8-page RAM tier, all 40 persisted on NVMe!).
        const size_t saved = store.save_from_tensors(tokens.data(), tokens.size(), cells.data(), 0);
        CHECK(saved == 40);

        // Repeat save must deduplicate 100%!
        store.flush();
        const size_t saved2 = store.save_from_tensors(tokens.data(), tokens.size(), cells.data(), 0);
        CHECK(saved2 == 0);

        // Zero out all KV tensors to prove restore actually writes back bit-exact bytes!
        std::vector<uint8_t> zeros(n_tok * row_bytes, 0);
        for (uint32_t il = 0; il < k_layers; ++il) {
            ggml_backend_tensor_set(env.k_tensors[il], zeros.data(), 0, zeros.size());
            ggml_backend_tensor_set(env.v_tensors[il], zeros.data(), 0, zeros.size());
        }

        // Diverge token at position 500 (inside page 31 -> exact prefix match must be 31 pages = 496 tokens!).
        auto query_tokens = tokens;
        query_tokens[500] ^= 0x12345;
        auto m = store.match_prefix(query_tokens.data(), query_tokens.size(), 0);
        CHECK(m.matched_pages == 31);
        CHECK(m.disk_hit_pages > 0); // most of [0..30] were evicted from 8-page RAM -> NVMe!

        // Restore pages [0..31) starting at non-zero destination cell 128!
        CHECK(store.restore_to_tensors(m, 0, 128));
        std::vector<uint8_t> got(31 * k_page_tokens * row_bytes);
        for (uint32_t il = 0; il < k_layers; ++il) {
            ggml_backend_tensor_get(env.k_tensors[il], got.data(), 128 * row_bytes, got.size());
            CHECK(std::memcmp(got.data(), ref_k[il].data(), got.size()) == 0);
            ggml_backend_tensor_get(env.v_tensors[il], got.data(), 128 * row_bytes, got.size());
            CHECK(std::memcmp(got.data(), ref_v[il].data(), got.size()) == 0);
        }

        auto st = store.stats();
        CHECK(st.crc_errors == 0);
        CHECK(st.disk_hits > 0);
        CHECK(st.pages_restored == 31);
        std::printf("PASS [3-tier cuda=%d backends=%zu direct=%d pinned=%d]: "
                    "saved=%llu dedup=%llu ram_hits=%llu disk_hits=%llu ram_evict=%llu\n",
                    int(use_cuda), env.backends.size(), int(st.io.direct_io_active),
                    int(st.staging_cuda_pinned),
                    (unsigned long long) st.pages_saved,
                    (unsigned long long) st.pages_dedup_skipped,
                    (unsigned long long) st.ram_hits,
                    (unsigned long long) st.disk_hits,
                    (unsigned long long) st.ram_evictions);
    }

    // Reopen store from disk WITHOUT re-saving — verify persistent manifest reload + bit-exact cold restore!
    {
        kv_page_store reopened(cfg, lay);
        auto m = reopened.match_prefix(tokens.data(), tokens.size(), 0);
        CHECK(m.matched_pages == 40);
        CHECK(m.ram_hit_pages == 0 && m.disk_hit_pages == 40);

        std::vector<uint8_t> zeros(n_tok * row_bytes, 0);
        for (uint32_t il = 0; il < k_layers; ++il) {
            ggml_backend_tensor_set(env.k_tensors[il], zeros.data(), 0, zeros.size());
            ggml_backend_tensor_set(env.v_tensors[il], zeros.data(), 0, zeros.size());
        }

        // Delta restore test: pretend first 10 pages are already in VRAM, restore [10..40)!
        CHECK(reopened.restore_to_tensors(m, 10, 160));
        std::vector<uint8_t> got(30 * k_page_tokens * row_bytes);
        for (uint32_t il = 0; il < k_layers; ++il) {
            ggml_backend_tensor_get(env.k_tensors[il], got.data(), 160 * row_bytes, got.size());
            CHECK(std::memcmp(got.data(), ref_k[il].data() + 160 * row_bytes, got.size()) == 0);
            ggml_backend_tensor_get(env.v_tensors[il], got.data(), 160 * row_bytes, got.size());
            CHECK(std::memcmp(got.data(), ref_v[il].data() + 160 * row_bytes, got.size()) == 0);
        }
        std::printf("PASS [manifest persist + delta restore]: 30/40 cold NVMe pages verified bit-exact\n");
    }

    // Corrupt 1 byte on disk and verify CRC32C detects it instead of loading corrupt KV!
    {
        const std::string pool_file = (std::filesystem::path(dir) / "flashkv.pool").string();
        std::fstream f(pool_file, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(f.good());
        char b = 0;
        f.seekg(64);
        f.read(&b, 1);
        b ^= 0x55;
        f.seekp(64);
        f.write(&b, 1);
        f.close();

        kv_page_store corrupt_store(cfg, lay);
        auto m = corrupt_store.match_prefix(tokens.data(), tokens.size(), 0);
        CHECK(m.matched_pages == 40);
        CHECK(!corrupt_store.restore_to_tensors(m, 0, 0));
        CHECK(corrupt_store.stats().crc_errors >= 1);
        std::printf("PASS [CRC32C tamper detection]: corrupted NVMe page cleanly rejected\n");
    }
}

void test_hybrid_recurrent_sidecars(const std::string & dir, bool use_cuda) {
    mock_kv_env env(4, 256, 256, true, use_cuda);
    auto lay = env.make_layout(0xCAFEBABE12345678ULL, 16);
    CHECK(lay.has_recurrent());

    constexpr size_t n_tok = 64; // 4 pages
    std::vector<int32_t> tokens(n_tok);
    std::vector<uint32_t> cells(n_tok);
    for (size_t i = 0; i < n_tok; ++i) {
        tokens[i] = int32_t(500 + i);
        cells[i] = uint32_t(i);
    }

    const size_t kv_row = ggml_row_size(GGML_TYPE_F16, 256);
    const size_t s_row  = ggml_row_size(GGML_TYPE_F32, 1024);
    std::vector<uint8_t> ref_s0(s_row), ref_s2(s_row);
    fill_bytes(ref_s0.data(), s_row, 7777);
    fill_bytes(ref_s2.data(), s_row, 8888);
    ggml_backend_tensor_set(env.s_tensors[0], ref_s0.data(), 1 * s_row, s_row); // slot 1
    ggml_backend_tensor_set(env.s_tensors[2], ref_s2.data(), 1 * s_row, s_row);

    std::vector<uint8_t> kv_pat(n_tok * kv_row);
    fill_bytes(kv_pat.data(), kv_pat.size(), 9999);
    for (uint32_t il = 0; il < 4; ++il) {
        ggml_backend_tensor_set(env.k_tensors[il], kv_pat.data(), 0, kv_pat.size());
        ggml_backend_tensor_set(env.v_tensors[il], kv_pat.data(), 0, kv_pat.size());
    }

    kv_store_config cfg;
    cfg.dir = dir;
    cfg.page_tokens = 16;
    cfg.ram_budget_bytes = lay.page_stride_bytes * 8;
    cfg.disk_budget_bytes = lay.page_stride_bytes * 32 + lay.sidecar_stride_bytes * 8;
    cfg.persist_index = true;

    {
        kv_page_store store(cfg, lay);
        CHECK(store.save_from_tensors(tokens.data(), tokens.size(), cells.data(), 0, /*recurrent_seq_slot=*/1) == 4);
        store.flush();
    }

    // Reopen fresh from NVMe (empty RAM!) and restore into a DIFFERENT slot (slot 2)!
    {
        kv_page_store store(cfg, lay);
        // Querying 3 pages (48 tokens) has NO sidecar at page 3, so hybrid match must be 0.
        auto m3 = store.match_prefix(tokens.data(), 48, 0);
        CHECK(m3.matched_pages == 0);

        // Querying >= 64 tokens matches page 4 where the recurrent sidecar exists!
        auto m4 = store.match_prefix(tokens.data(), 64, 0);
        CHECK(m4.matched_pages == 4 && m4.has_recurrent_snap);

        std::vector<uint8_t> zeros(s_row, 0);
        ggml_backend_tensor_set(env.s_tensors[0], zeros.data(), 2 * s_row, s_row);
        ggml_backend_tensor_set(env.s_tensors[2], zeros.data(), 2 * s_row, s_row);

        CHECK(store.restore_to_tensors(m4, 0, 0, /*recurrent_seq_slot=*/2));
        std::vector<uint8_t> got0(s_row), got2(s_row);
        ggml_backend_tensor_get(env.s_tensors[0], got0.data(), 2 * s_row, s_row);
        ggml_backend_tensor_get(env.s_tensors[2], got2.data(), 2 * s_row, s_row);
        CHECK(std::memcmp(got0.data(), ref_s0.data(), s_row) == 0);
        CHECK(std::memcmp(got2.data(), ref_s2.data(), s_row) == 0);
        std::printf("PASS [hybrid recurrent sidecar NVMe persist + restore]: exact match\n");
    }
}

// Item #10B test: Non-blocking background ingest + RAM-0 spill + immediate
// zero-flush read-after-write consistency & back-to-back dedup while saves are in flight!
void test_nonblocking_background_saves(const std::string & dir, bool use_cuda) {
    constexpr uint32_t k_layers = 6;
    constexpr uint32_t k_cells  = 1024;
    constexpr uint32_t k_elems  = 512;
    constexpr uint32_t k_pt     = 16;
    constexpr size_t   n_tok    = 1024; // 64 pages = 12 MiB

    mock_kv_env env(k_layers, k_cells, k_elems, false, use_cuda);
    auto lay = env.make_layout(0xABCDEF0123456789ULL, k_pt);

    std::vector<int32_t> tokens(n_tok);
    std::vector<uint32_t> cells(n_tok);
    for (size_t i = 0; i < n_tok; ++i) {
        tokens[i] = int32_t(7000 + i);
        cells[i]  = uint32_t(i);
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, k_elems);
    std::vector<std::vector<uint8_t>> ref_k(k_layers), ref_v(k_layers);
    for (uint32_t il = 0; il < k_layers; ++il) {
        ref_k[il].resize(n_tok * row_bytes);
        ref_v[il].resize(n_tok * row_bytes);
        fill_bytes(ref_k[il].data(), ref_k[il].size(), 50000 + il);
        fill_bytes(ref_v[il].data(), ref_v[il].size(), 60000 + il);
        ggml_backend_tensor_set(env.k_tensors[il], ref_k[il].data(), 0, ref_k[il].size());
        ggml_backend_tensor_set(env.v_tensors[il], ref_v[il].data(), 0, ref_v[il].size());
    }

    // Zero RAM budget (forces 100% standalone async spill path!) to prove zero sync NVMe writes
    // and immediate match_prefix() + restore_to_tensors() consistency WITHOUT manual flush()!
    kv_store_config cfg;
    cfg.dir = dir;
    cfg.page_tokens = k_pt;
    cfg.ram_budget_bytes = 0;
    cfg.disk_budget_bytes = lay.page_stride_bytes * 128;
    cfg.staging_mib = 16;
    cfg.persist_index = false;
    cfg.use_direct_io = true;

    kv_page_store store(cfg, lay);
    const size_t saved1 = store.save_from_tensors(tokens.data(), tokens.size(), cells.data(), 0);
    CHECK(saved1 == 64);

    // Immediate duplicate save BEFORE flush() must deduplicate 100% via pending_ingest_keys!
    const size_t saved2 = store.save_from_tensors(tokens.data(), tokens.size(), cells.data(), 0);
    CHECK(saved2 == 0);

    // Overwrite live KV tensors IMMEDIATELY after save_from_tensors returns (simulating instant
    // server slot reuse!) to prove D2H snapshot completed before return while ingest runs async!
    std::vector<uint8_t> poison(n_tok * row_bytes, 0xEE);
    for (uint32_t il = 0; il < k_layers; ++il) {
        ggml_backend_tensor_set(env.k_tensors[il], poison.data(), 0, poison.size());
        ggml_backend_tensor_set(env.v_tensors[il], poison.data(), 0, poison.size());
    }

    // Call match_prefix() directly WITHOUT flush() -> must transparently drain & match all 64 pages!
    auto m = store.match_prefix(tokens.data(), tokens.size(), 0);
    CHECK(m.matched_pages == 64);
    CHECK(store.restore_to_tensors(m, 0, 0));

    std::vector<uint8_t> got(n_tok * row_bytes);
    for (uint32_t il = 0; il < k_layers; ++il) {
        ggml_backend_tensor_get(env.k_tensors[il], got.data(), 0, got.size());
        CHECK(std::memcmp(got.data(), ref_k[il].data(), got.size()) == 0);
        ggml_backend_tensor_get(env.v_tensors[il], got.data(), 0, got.size());
        CHECK(std::memcmp(got.data(), ref_v[il].data(), got.size()) == 0);
    }
    CHECK(store.stats().crc_errors == 0);
    std::printf("PASS [non-blocking background save cuda=%d + RAM-0 async spill + instant slot reuse]: 64/64 pages bit-exact\n",
                use_cuda ? 1 : 0);
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "ese_test_flash_kv";
    std::error_code ec;
    fs::remove_all(base, ec);

    // Run on CPU tensors first, then CUDA multi-GPU tensors if CUDA is enabled!
    test_standard_3tier_and_persistence((base / "cpu_std").string(), false);
    test_hybrid_recurrent_sidecars((base / "cpu_hyb").string(), false);
    test_nonblocking_background_saves((base / "cpu_async").string(), false);
#ifdef GGML_USE_CUDA
    if (ggml_backend_cuda_get_device_count() > 0) {
        test_standard_3tier_and_persistence((base / "cuda_std").string(), true);
        test_hybrid_recurrent_sidecars((base / "cuda_hyb").string(), true);
        test_nonblocking_background_saves((base / "cuda_async").string(), true);
    }
#endif

    fs::remove_all(base, ec);
    std::printf("test-flash-kv: ALL PASSED\n");
    return 0;
}
