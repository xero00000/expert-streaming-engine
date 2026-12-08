#include "llama-flash-kv-io.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace llama_flash_kv;

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

void fill_pattern(uint8_t * dst, size_t len, uint64_t seed) {
    uint64_t * words = reinterpret_cast<uint64_t *>(dst);
    const size_t n = len / sizeof(uint64_t);
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        words[i] = s * 0x2545F4914F6CDD1DULL;
    }
}

void run_backend_tests(const std::string & pool_path, io_backend backend, bool direct_io) {
    constexpr size_t k_page = 65536; // 64 KiB
    constexpr size_t k_pages = 64;   // 4 MiB
    constexpr uint64_t k_cap = k_page * k_pages;

    io_link_config cfg;
    cfg.path = pool_path;
    cfg.capacity_bytes = k_cap;
    cfg.queue_depth = 32;
    cfg.max_coalesce_bytes = 262144;
    cfg.use_direct_io = direct_io;
    cfg.create_or_truncate = true;
    cfg.backend = backend;

    io_link link(cfg);
    auto st0 = link.stats();
    CHECK(st0.capacity_bytes == k_cap);
    if (backend == io_backend::pread_pwrite) {
        CHECK(st0.active_backend == io_backend::pread_pwrite);
    }

    pinned_buffer wr_buf(k_cap, true);
    pinned_buffer rd_buf(k_cap, true);
    CHECK(wr_buf && rd_buf);
    CHECK(is_aligned_4k_ptr(wr_buf.data()));
    CHECK(is_aligned_4k_ptr(rd_buf.data()));

    // Register small fixed buffer region (best-effort; allowed to return false under low RLIMIT_MEMLOCK)
    const bool fixed_ok = link.register_fixed_buffers({
        { wr_buf.data(), 1024 * 1024 },
        { rd_buf.data(), 1024 * 1024 },
    });
    (void) fixed_ok;

    for (size_t i = 0; i < k_pages; ++i) {
        fill_pattern(wr_buf.data() + i * k_page, k_page, 1000 + i);
    }

    // 1. Test 2-phase concurrent write batches + coalescing!
    // Batch A writes pages [0..31] contiguously (should coalesce into 256 KiB ops!).
    // Batch B writes pages [32..63] concurrently before Batch A finishes!
    std::vector<io_request> req_a, req_b;
    for (size_t i = 0; i < 32; ++i) {
        req_a.push_back({ i * k_page, wr_buf.data() + i * k_page, uint32_t(k_page) });
        req_b.push_back({ (32 + i) * k_page, wr_buf.data() + (32 + i) * k_page, uint32_t(k_page) });
    }
    auto h_wa = link.submit_write(req_a);
    auto h_wb = link.submit_write(req_b);
    CHECK(h_wa.valid() && h_wb.valid());
    CHECK(h_wa.logical_ops == 32 && h_wa.physical_ops == 8); // 32 * 64KiB -> 8 * 256KiB!
    CHECK(h_wb.logical_ops == 32 && h_wb.physical_ops == 8);
    link.finish(h_wa);
    link.finish(h_wb);
    CHECK(!h_wa.valid() && !h_wb.valid());

    // 2. Test non-contiguous scattered random reads across 2 concurrent batches!
    std::memset(rd_buf.data(), 0, k_cap);
    std::vector<io_request> r_a, r_b;
    for (size_t i = 0; i < 32; ++i) {
        const size_t p_even = (i * 7) % 32;
        const size_t p_odd  = 32 + ((i * 11) % 32);
        r_a.push_back({ p_even * k_page, rd_buf.data() + p_even * k_page, uint32_t(k_page) });
        r_b.push_back({ p_odd  * k_page, rd_buf.data() + p_odd  * k_page, uint32_t(k_page) });
    }
    auto h_ra = link.submit_read(r_a);
    auto h_rb = link.submit_read(r_b);
    link.finish(h_rb); // finish out of submission order!
    link.finish(h_ra);
    CHECK(std::memcmp(wr_buf.data(), rd_buf.data(), k_cap) == 0);

    // 3. Test 4 KiB granular random reads & writes inside pages.
    std::vector<io_request> r4k;
    pinned_buffer small_buf(4096 * 16, false);
    for (size_t i = 0; i < 16; ++i) {
        r4k.push_back({ i * 4096 * 17, small_buf.data() + i * 4096, 4096 });
    }
    link.read_sync(r4k.data(), r4k.size());
    for (size_t i = 0; i < 16; ++i) {
        CHECK(std::memcmp(small_buf.data() + i * 4096, wr_buf.data() + i * 4096 * 17, 4096) == 0);
    }

    // 4. Test validation rejects misaligned / OOB requests cleanly.
    bool threw = false;
    try {
        io_request bad = { 1024, rd_buf.data(), 4096 };
        link.read_sync(&bad, 1);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        io_request oob = { k_cap, rd_buf.data(), 4096 };
        link.read_sync(&oob, 1);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    CHECK(threw);

    link.sync_data();
    auto st = link.stats();
    CHECK(st.errors == 0);
    CHECK(st.write_bytes == k_cap);
    CHECK(st.read_bytes == k_cap + 4096 * 16);
    CHECK(st.coalesced_ops >= 48);

    std::printf("PASS [%s direct=%d nocow=%d fixed_file=%d fixed_buf=%d pinned=%d]: "
                "read=%lluB write=%lluB coalesced=%llu\n",
                io_backend_name(st.active_backend),
                int(st.direct_io_active), int(st.nocow_enabled),
                int(st.fixed_file_reg), int(st.fixed_bufs_reg),
                int(wr_buf.is_cuda_pinned()),
                (unsigned long long) st.read_bytes,
                (unsigned long long) st.write_bytes,
                (unsigned long long) st.coalesced_ops);

    // 5. Reopen WITHOUT truncate to verify persistence.
    cfg.create_or_truncate = false;
    io_link link2(cfg);
    pinned_buffer rd2(k_page, false);
    io_request check_req = { 17 * k_page, rd2.data(), uint32_t(k_page) };
    link2.read_sync(&check_req, 1);
    CHECK(std::memcmp(rd2.data(), wr_buf.data() + 17 * k_page, k_page) == 0);
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "ese_test_flash_kv_io";
    fs::create_directories(tmp_dir);
    const std::string p1 = (tmp_dir / "pool_auto.bin").string();
    const std::string p2 = (tmp_dir / "pool_pread.bin").string();

    run_backend_tests(p1, io_backend::auto_select, true);
    run_backend_tests(p2, io_backend::pread_pwrite, false);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    std::printf("test-flash-kv-io: ALL PASSED\n");
    return 0;
}
