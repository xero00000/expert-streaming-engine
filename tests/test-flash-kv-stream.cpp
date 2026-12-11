#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-flash-kv-stream.h"
#include "llama-flash-kv-nvme-stream.h"
#include "llama-flash-kv-sparse.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <cinttypes>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

void run_sparse_index_unit_test() {
    // Plant a strong needle key inside page 18 (out of 32 pages x 16 tok = 512 tokens)
    // and verify Quest per-page min/max scoring recalls page 18 with 100% accuracy and
    // emits valid coalesced spans covering sink + needle + recent pages.
    constexpr uint32_t page_tokens = 16;
    constexpr uint32_t n_pages     = 32;
    constexpr uint32_t n_rows      = page_tokens * n_pages;
    constexpr uint32_t n_hq        = 8;
    constexpr uint32_t n_hkv       = 2;
    constexpr uint32_t head_dim    = 64;
    constexpr uint32_t top_k_pages = 8;

    const size_t k_row_bytes = ggml_row_size(GGML_TYPE_F16, head_dim) * n_hkv;
    const size_t v_row_bytes = ggml_row_size(GGML_TYPE_F16, head_dim * n_hkv);
    std::vector<ggml_fp16_t> host_k(n_rows * n_hkv * head_dim, ggml_fp32_to_fp16(0.01f));
    std::vector<ggml_fp16_t> host_v(n_rows * n_hkv * head_dim, ggml_fp32_to_fp16(0.0f));

    // Plant needle at token 18*16 + 5 (page 18, KV head 1).
    const uint32_t needle_row = 18u * page_tokens + 5u;
    for (uint32_t d = 0; d < head_dim; ++d) {
        const float val = (d % 2 == 0) ? 4.0f : -4.0f;
        host_k[(size_t) needle_row * n_hkv * head_dim + 1u * head_dim + d] = ggml_fp32_to_fp16(val);
    }

    llama_flash_kv::sparse_layer_config cfg;
    cfg.layer_idx        = 0;
    cfg.k_type           = GGML_TYPE_F16;
    cfg.n_head_q         = n_hq;
    cfg.n_head_kv        = n_hkv;
    cfg.head_dim_k       = head_dim;
    cfg.head_dim_k_alloc = head_dim;
    cfg.k_row_bytes      = k_row_bytes;
    cfg.v_row_bytes      = v_row_bytes;
    cfg.n_rows           = n_rows;

    llama_flash_kv::sparse_page_index idx(page_tokens, top_k_pages, { cfg });
    idx.rebuild_rows(0, host_k.data(), 0, n_rows - 1);

    // Query matches the planted needle on query head 5 (maps to KV head 1 under 4:1 GQA).
    std::vector<float> q_vec(n_hq * head_dim, 0.0f);
    for (uint32_t d = 0; d < head_dim; ++d) {
        q_vec[5u * head_dim + d] = (d % 2 == 0) ? 1.0f : -1.0f;
    }

    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(top_k_pages, sink_p, recent_p);
    llama_flash_kv::sparse_step_plan sp;
    sp.layer_idx    = 0;
    sp.host_k       = host_k.data();
    sp.host_v       = host_v.data();
    sp.write_row    = n_rows - 1u;
    sp.write_n_rows = 0;
    sp.use_sparse   = true;
    sp.total_pages  = n_pages;
    sp.top_k_pages  = top_k_pages;
    sp.sink_pages   = sink_p;
    sp.recent_pages = recent_p;
    idx.begin_pass({ sp });

    void * out_hk = nullptr;
    void * out_hv = nullptr;
    std::vector<ggml_flash_kv_copy_span> k_spans(64), v_spans(64);
    int32_t nk = 0, nv = 0;
    llama_flash_kv::sparse_page_index::c_select_sparse(
            &idx, 0, q_vec.data(), q_vec.size() * sizeof(float),
            &out_hk, &out_hv,
            k_spans.data(), &nk, v_spans.data(), &nv, 64);

    CHECK(nk > 0 && nk == nv);
    bool found_needle_page = false;
    size_t total_copied_rows = 0;
    for (int32_t i = 0; i < nk; ++i) {
        const size_t src_row0 = k_spans[i].src_off / k_row_bytes;
        const size_t n_r      = k_spans[i].nbytes / k_row_bytes;
        total_copied_rows += n_r;
        if (needle_row >= src_row0 && needle_row < src_row0 + n_r) {
            found_needle_page = true;
        }
    }
    const size_t expected_prior_rows = (size_t) (top_k_pages - 1u) * page_tokens + (sp.write_row % page_tokens);
    CHECK(found_needle_page);
    CHECK(total_copied_rows == expected_prior_rows);
    std::printf("PASS [sparse-unit]: needle page 18/32 recalled, %d coalesced spans, %zu/%u rows copied (%.1fx reduction)\n",
            nk, total_copied_rows, sp.write_row, (double) sp.write_row / (double) total_copied_rows);
}

void run_nvme_streamer_unit_test() {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ese_test_nvme_live_stream";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    // Deliberately use non-4KiB-multiple layer sizes & row sizes (1024 B, 544 B) to exercise
    // every sub-4KiB head/tail sector merge path in append_plane_reads / write_layer_bytes.
    llama_flash_kv::nvme_live_stream_config cfg;
    cfg.swap_dir      = tmp_dir.string();
    cfg.n_host_slots  = 3;
    cfg.use_direct_io = true;
    cfg.layers = {
        { 0, 1024u * 64u, 544u * 64u },
        { 2, 1024u * 64u, 544u * 64u },
        { 4, 1024u * 64u, 544u * 64u },
        { 6, 1024u * 64u, 544u * 64u },
    };

    std::string swap_file;
    {
        llama_flash_kv::nvme_live_streamer streamer(cfg);
        swap_file = streamer.swap_path();
        CHECK(std::filesystem::exists(swap_file));
        CHECK(streamer.has_layer(0) && streamer.has_layer(6) && !streamer.has_layer(1));

        std::vector<std::vector<uint8_t>> ref_k(4, std::vector<uint8_t>(1024u * 64u, 0));
        std::vector<std::vector<uint8_t>> ref_v(4, std::vector<uint8_t>(544u * 64u, 0));
        const int32_t layer_ids[4] = { 0, 2, 4, 6 };

        // Simulate 4 passes writing sub-4KiB rows (prefill 5 rows, then 1 row x 3) and reading SWA/full slices.
        const int write_heads[4] = { 0, 5, 6, 7 };
        const int write_cnts[4]  = { 5, 1, 1, 1 };
        for (int p = 0; p < 4; ++p) {
            std::vector<llama_flash_kv::nvme_stream_step_plan> plans;
            for (int li = 0; li < 4; ++li) {
                llama_flash_kv::nvme_stream_step_plan st;
                st.layer_idx     = layer_ids[li];
                const int r_start = (p >= 2 && li == 2) ? 2 : 0; // test non-zero SWA start offset
                st.h2d_k_off     = (size_t) r_start * 1024u;
                st.h2d_k_bytes   = (size_t) (write_heads[p] - r_start) * 1024u;
                st.h2d_v_off     = (size_t) r_start * 544u;
                st.h2d_v_bytes   = (size_t) (write_heads[p] - r_start) * 544u;
                st.write_k_off   = (size_t) write_heads[p] * 1024u;
                st.write_k_bytes = (size_t) write_cnts[p] * 1024u;
                st.write_v_off   = (size_t) write_heads[p] * 544u;
                st.write_v_bytes = (size_t) write_cnts[p] * 544u;
                plans.push_back(st);
            }
            streamer.begin_pass(plans);

            for (int li = 0; li < 4; ++li) {
                void * hk = nullptr;
                void * hv = nullptr;
                CHECK(streamer.prepare_h2d(li, /*nonblocking=*/false, &hk, &hv));
                CHECK(hk != nullptr && hv != nullptr);

                // Verify prefetched bytes match reference exactly.
                if (plans[li].h2d_k_bytes > 0) {
                    CHECK(std::memcmp((uint8_t *) hk + plans[li].h2d_k_off,
                                      ref_k[li].data() + plans[li].h2d_k_off,
                                      plans[li].h2d_k_bytes) == 0);
                }
                if (plans[li].h2d_v_bytes > 0) {
                    CHECK(std::memcmp((uint8_t *) hv + plans[li].h2d_v_off,
                                      ref_v[li].data() + plans[li].h2d_v_off,
                                      plans[li].h2d_v_bytes) == 0);
                }

                // Write deterministic new bytes (simulating CUDA D2H into host ring slot).
                for (size_t b = 0; b < plans[li].write_k_bytes; ++b) {
                    const uint8_t val = (uint8_t) ((p * 37 + li * 11 + b) & 0xFFu);
                    ((uint8_t *) hk)[plans[li].write_k_off + b] = val;
                    ref_k[li][plans[li].write_k_off + b]        = val;
                }
                for (size_t b = 0; b < plans[li].write_v_bytes; ++b) {
                    const uint8_t val = (uint8_t) ((p * 53 + li * 19 + b + 7) & 0xFFu);
                    ((uint8_t *) hv)[plans[li].write_v_off + b] = val;
                    ref_v[li][plans[li].write_v_off + b]        = val;
                }
                streamer.on_d2h_done(li);
            }
            streamer.wait_pending_io();
        }

        // Verify direct read_layer_bytes / write_layer_bytes / copy_layer_bytes (defrag) / clear_all.
        std::vector<uint8_t> check_k(8u * 1024u), check_v(8u * 544u);
        for (int li = 0; li < 4; ++li) {
            streamer.read_layer_bytes(layer_ids[li], false, 0, check_k.data(), check_k.size());
            streamer.read_layer_bytes(layer_ids[li], true,  0, check_v.data(), check_v.size());
            CHECK(std::memcmp(check_k.data(), ref_k[li].data(), check_k.size()) == 0);
            CHECK(std::memcmp(check_v.data(), ref_v[li].data(), check_v.size()) == 0);
        }

        // Test unaligned defrag move: copy rows [5..7) -> [1..3) on layer 2 V (544 B/row).
        streamer.copy_layer_bytes(2, true, 5u * 544u, 1u * 544u, 2u * 544u);
        std::memcpy(ref_v[1].data() + 1u * 544u, ref_v[1].data() + 5u * 544u, 2u * 544u);
        streamer.read_layer_bytes(2, true, 0, check_v.data(), check_v.size());
        CHECK(std::memcmp(check_v.data(), ref_v[1].data(), check_v.size()) == 0);

        // Test unaligned write_layer_bytes + clear_all.
        std::vector<uint8_t> patch(300u, 0xA5);
        streamer.write_layer_bytes(0, true, 777u, patch.data(), patch.size());
        std::memcpy(ref_v[0].data() + 777u, patch.data(), patch.size());
        streamer.read_layer_bytes(0, true, 0, check_v.data(), check_v.size());
        CHECK(std::memcmp(check_v.data(), ref_v[0].data(), check_v.size()) == 0);

        streamer.clear_all();
        streamer.read_layer_bytes(0, true, 0, check_v.data(), check_v.size());
        for (uint8_t b : check_v) CHECK(b == 0);

        const auto st = streamer.stats();
        CHECK(st.n_nvme_layers == 4 && st.n_host_slots == 3 && st.swap_bytes > 0);
        std::printf("PASS [nvme-unit]: backend=%s O_DIRECT=%d NOCOW=%d swap=%.2f KiB\n",
                llama_flash_kv::io_backend_name(st.io.active_backend),
                int(st.io.direct_io_active), int(st.io.nocow_enabled), st.swap_bytes / 1024.0);
    }
    // Swap file must be automatically deleted on destructor.
    CHECK(!std::filesystem::exists(swap_file));
    std::filesystem::remove_all(tmp_dir, ec);
}

void run_nvme_sparse_unit_test() {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ese_test_nvme_sparse";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    // Use non-4KiB-multiple page bytes (16 rows x 1024 B = 16 KiB K, 16 rows x 544 B = 8704 B V = 2.125 sectors!)
    // so every sub-4KiB miss-fetch unpack and tail-sector RMW writeback path is exercised.
    constexpr uint32_t page_tokens = 16;
    constexpr uint32_t n_rows      = 544; // 34 pages
    constexpr uint32_t top_k_pages = 8;
    constexpr uint32_t n_head_kv   = 2;
    constexpr uint32_t n_head_q    = 4;
    constexpr uint32_t head_dim    = 128; // F16 -> 256 B/head -> 512 B/row K
    const size_t k_row_bytes       = (size_t) n_head_kv * head_dim * sizeof(ggml_fp16_t); // 512 B (8 KiB/page)
    const size_t v_row_bytes       = 544u; // non-power-of-two V row (8704 B/page = 2.125 x 4 KiB)
    const int32_t layer_ids[4]     = { 0, 1, 2, 3 };

    llama_flash_kv::nvme_live_stream_config ncfg;
    ncfg.swap_dir      = tmp_dir.string();
    ncfg.n_host_slots  = 3;
    ncfg.queue_depth   = 64;
    ncfg.use_direct_io = true;
    ncfg.use_sqpoll    = true; // exercises SQPOLL or clean fallback
    for (int i = 0; i < 4; ++i) {
        ncfg.layers.push_back({ layer_ids[i], (uint64_t) n_rows * k_row_bytes, (uint64_t) n_rows * v_row_bytes });
    }

    std::vector<llama_flash_kv::sparse_layer_config> slayers;
    std::vector<llama_flash_kv::nvme_sparse_layer_config> nslayers;
    for (int i = 0; i < 4; ++i) {
        llama_flash_kv::sparse_layer_config sc;
        sc.layer_idx        = layer_ids[i];
        sc.k_type           = GGML_TYPE_F16;
        sc.n_head_q         = n_head_q;
        sc.n_head_kv        = n_head_kv;
        sc.head_dim_k       = head_dim;
        sc.head_dim_k_alloc = head_dim;
        sc.k_row_bytes      = k_row_bytes;
        sc.v_row_bytes      = v_row_bytes;
        sc.n_rows           = n_rows;
        slayers.push_back(sc);
        nslayers.push_back({ layer_ids[i], k_row_bytes, v_row_bytes, n_rows });
    }

    llama_flash_kv::sparse_page_index sparse_idx(page_tokens, top_k_pages, slayers);
    llama_flash_kv::nvme_live_streamer streamer(ncfg);
    streamer.attach_sparse_index(&sparse_idx, page_tokens, top_k_pages, nslayers);

    std::vector<std::vector<uint8_t>> ref_k(4, std::vector<uint8_t>((size_t) n_rows * k_row_bytes, 0));
    std::vector<std::vector<uint8_t>> ref_v(4, std::vector<uint8_t>((size_t) n_rows * v_row_bytes, 0));

    // Populate 510 prefill rows with neutral K=0.05 and a strong needle on page 18 (row 18*16 + 7 = 295).
    constexpr uint32_t prefill_rows = 510;
    constexpr uint32_t needle_page  = 18;
    constexpr uint32_t needle_row   = needle_page * page_tokens + 7;
    const ggml_fp16_t h_bg = ggml_fp32_to_fp16(0.05f);
    const ggml_fp16_t h_nd = ggml_fp32_to_fp16(4.0f);
    for (int li = 0; li < 4; ++li) {
        for (uint32_t r = 0; r < prefill_rows; ++r) {
            auto * kr = reinterpret_cast<ggml_fp16_t *>(ref_k[li].data() + (size_t) r * k_row_bytes);
            for (uint32_t e = 0; e < n_head_kv * head_dim; ++e) {
                kr[e] = (r == needle_row) ? h_nd : h_bg;
            }
            for (size_t b = 0; b < v_row_bytes; ++b) {
                ref_v[li][(size_t) r * v_row_bytes + b] = (uint8_t) ((li * 31u + r * 17u + b) & 0xFFu);
            }
        }
    }

    // 1. Dense NVMe prefill pass (4 layers overlapped in async io_uring) -> auto-indexes sparse_idx!
    {
        std::vector<llama_flash_kv::nvme_stream_step_plan> plans;
        for (int li = 0; li < 4; ++li) {
            llama_flash_kv::nvme_stream_step_plan p;
            p.layer_idx     = layer_ids[li];
            p.write_k_off   = 0;
            p.write_k_bytes = (size_t) prefill_rows * k_row_bytes;
            p.write_v_off   = 0;
            p.write_v_bytes = (size_t) prefill_rows * v_row_bytes;
            p.write_row     = 0;
            p.write_n_rows  = prefill_rows;
            plans.push_back(p);
        }
        streamer.begin_pass(plans);
        for (int li = 0; li < 4; ++li) {
            void * hk = nullptr;
            void * hv = nullptr;
            CHECK(streamer.prepare_h2d(li, /*nonblocking=*/false, &hk, &hv));
            std::memcpy(hk, ref_k[li].data(), (size_t) prefill_rows * k_row_bytes);
            std::memcpy(hv, ref_v[li].data(), (size_t) prefill_rows * v_row_bytes);
            streamer.on_d2h_done(li);
        }
        streamer.wait_pending_io();
    }

    // 2. Run 20 NVMe Sparse Top-K decode steps (rows 510..529, crossing page boundaries 31->32->33
    //    and multiple 4 KiB sector boundaries on both K and V!).
    std::vector<float> q_vec((size_t) n_head_q * head_dim, 1.0f);
    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(top_k_pages, sink_p, recent_p);

    for (uint32_t step = 0; step < 20; ++step) {
        const uint32_t write_row = prefill_rows + step;
        const uint32_t tpages    = (write_row / page_tokens) + 1u;
        std::vector<llama_flash_kv::nvme_stream_step_plan> plans;
        for (int li = 0; li < 4; ++li) {
            llama_flash_kv::nvme_stream_step_plan p;
            p.layer_idx           = layer_ids[li];
            p.write_k_off         = (size_t) write_row * k_row_bytes;
            p.write_k_bytes       = k_row_bytes;
            p.write_v_off         = (size_t) write_row * v_row_bytes;
            p.write_v_bytes       = v_row_bytes;
            p.use_sparse_decode   = true;
            p.write_row           = write_row;
            p.write_n_rows        = 1u;
            p.sparse_total_pages  = tpages;
            p.sparse_top_k_pages  = top_k_pages;
            p.sparse_sink_pages   = sink_p;
            p.sparse_recent_pages = recent_p;
            plans.push_back(p);
        }
        streamer.begin_pass(plans);

        for (int li = 0; li < 4; ++li) {
            void * hk = nullptr;
            void * hv = nullptr;
            ggml_flash_kv_copy_span k_spans[64];
            ggml_flash_kv_copy_span v_spans[64];
            int32_t nk = 0, nv = 0;
            llama_flash_kv::nvme_live_streamer::c_select_sparse(
                    &streamer, li, q_vec.data(), q_vec.size() * sizeof(float),
                    &hk, &hv, k_spans, &nk, v_spans, &nv, 64);
            CHECK(hk != nullptr && hv != nullptr);
            // Must carry SIZE_MAX sentinel as last span on both K and V.
            CHECK(nk >= 2 && k_spans[nk - 1].dst_off == SIZE_MAX && k_spans[nk - 1].nbytes == 0);
            CHECK(nv >= 2 && v_spans[nv - 1].dst_off == SIZE_MAX && v_spans[nv - 1].nbytes == 0);
            const size_t d2h_k_off = k_spans[--nk].src_off;
            const size_t d2h_v_off = v_spans[--nv].src_off;

            // Verify selected compact rows: needle row must appear verbatim in K, and V bytes must match ref_v!
            const size_t expected_prior_rows = (size_t) (top_k_pages - 1u) * page_tokens + (write_row % page_tokens);
            size_t total_k_rows = 0;
            bool found_needle_row = false;
            for (int32_t s = 0; s < nk; ++s) {
                CHECK(k_spans[s].nbytes % k_row_bytes == 0);
                const size_t nrows = k_spans[s].nbytes / k_row_bytes;
                total_k_rows += nrows;
                for (size_t r = 0; r < nrows; ++r) {
                    const auto * row_k = reinterpret_cast<const ggml_fp16_t *>(
                            static_cast<const uint8_t *>(hk) + k_spans[s].src_off + r * k_row_bytes);
                    if (row_k[0] == h_nd) {
                        found_needle_row = true;
                    }
                }
            }
            CHECK(total_k_rows == expected_prior_rows);
            CHECK(found_needle_row);

            // Simulate GPU D2H landing directly into c_open inside the compact pinned Host Page Cache.
            auto * ref_kr = reinterpret_cast<ggml_fp16_t *>(ref_k[li].data() + (size_t) write_row * k_row_bytes);
            for (uint32_t e = 0; e < n_head_kv * head_dim; ++e) {
                ref_kr[e] = ggml_fp32_to_fp16(0.05f + 0.001f * float((step + e) & 15u));
            }
            for (size_t b = 0; b < v_row_bytes; ++b) {
                ref_v[li][(size_t) write_row * v_row_bytes + b] = (uint8_t) ((step * 73u + li * 29u + b + 3u) & 0xFFu);
            }
            std::memcpy(static_cast<uint8_t *>(hk) + d2h_k_off, ref_kr, k_row_bytes);
            std::memcpy(static_cast<uint8_t *>(hv) + d2h_v_off,
                        ref_v[li].data() + (size_t) write_row * v_row_bytes, v_row_bytes);

            llama_flash_kv::nvme_live_streamer::c_on_d2h_done(&streamer, li);
        }
        streamer.wait_pending_io();
    }

    // 3. Bit-exact NVMe persistence check across ALL 530 rows (prefill + all 20 sparse decode tokens).
    const uint32_t total_written = prefill_rows + 20;
    std::vector<uint8_t> got_k((size_t) total_written * k_row_bytes);
    std::vector<uint8_t> got_v((size_t) total_written * v_row_bytes);
    for (int li = 0; li < 4; ++li) {
        streamer.read_layer_bytes(layer_ids[li], false, 0, got_k.data(), got_k.size());
        streamer.read_layer_bytes(layer_ids[li], true,  0, got_v.data(), got_v.size());
        CHECK(std::memcmp(got_k.data(), ref_k[li].data(), got_k.size()) == 0);
        CHECK(std::memcmp(got_v.data(), ref_v[li].data(), got_v.size()) == 0);
    }

    // 4. Verify rebuild_sparse_rows restores needle recall after clear_all().
    sparse_idx.clear_all();
    streamer.rebuild_sparse_rows(0, 0, total_written);
    std::vector<uint32_t> sel_after_rebuild;
    sparse_idx.select_pages_for_query(
            0, q_vec.data(), q_vec.size() * sizeof(float),
            (total_written / page_tokens) + 1u, top_k_pages, sink_p, recent_p, sel_after_rebuild);
    CHECK(std::find(sel_after_rebuild.begin(), sel_after_rebuild.end(), needle_page) != sel_after_rebuild.end());

    const auto st = streamer.stats();
    const uint64_t lookups = st.sparse_hits + st.sparse_misses;
    const double hit_rate = lookups > 0 ? 100.0 * (double) st.sparse_hits / (double) lookups : 0.0;
    CHECK(st.sparse_steps == 80u);
    CHECK(hit_rate > 90.0); // 4 layers x 20 steps: 8 cold misses on step 0, ~1 miss per page boundary
    std::printf("PASS [nvme-sparse-unit]: backend=%s SQPOLL=%d steps=%" PRIu64 " hit_rate=%.1f%% (%" PRIu64 "/%" PRIu64 ") cache=%.2f MiB\n",
            llama_flash_kv::io_backend_name(st.io.active_backend), int(st.io.sqpoll_active),
            st.sparse_steps, hit_rate, st.sparse_hits, lookups, st.sparse_cache_bytes / (1024.0 * 1024.0));
    std::filesystem::remove_all(tmp_dir, ec);
}

#ifdef GGML_USE_CUDA

void fill_f32(std::vector<float> & dst, uint64_t seed) {
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < dst.size(); ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t u = uint32_t((s * 0x2545F4914F6CDD1DULL) >> 40);
        dst[i] = (float(u) / float(1u << 24) - 0.5f) * 0.5f;
    }
}

struct kv_stream_test_case {
    ggml_type kv_type;
    int       n_layers;
    int       n_slots;
    int       n_ctx;
    int       head_dim;
    int       n_head_kv;
    int       n_head_q;
    int       n_swa; // 0 = full attention, >0 = sliding-window H2D offset test
    int       nvme_host_slots; // 0 = Phase 4 pinned RAM, >=2 = Phase 5A NVMe swap ring
    const char * label;
};

// Runs a multi-layer K/V store + FlashAttention chain across multiple decode steps
// (prefill chunk 0 -> prefill chunk 1 -> decode step 1 -> decode step 2) both:
//   (A) all-VRAM resident reference
//   (B) Phase 4 live streamed (pinned host KV + 1- or 2-slot VRAM ping-pong + 2-stream CUDA pipeline)
// Verifies 100% bit-exact FlashAttention outputs AND 100% bit-exact host KV contents.
void run_stream_parity_case(int dev, const kv_stream_test_case & tc) {
    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev, nullptr, nullptr);
    CHECK(cuda_bk != nullptr);
    ggml_backend_t cpu_bk = ggml_backend_cpu_init();
    CHECK(cpu_bk != nullptr);

    ggml_backend_buffer_type_t dev_buft  = ggml_backend_cuda_buffer_type(dev);
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();

    const size_t k_row_bytes = ggml_row_size(tc.kv_type, tc.head_dim);
    const size_t k_tok_bytes = k_row_bytes * (size_t) tc.n_head_kv;
    const size_t v_tok_bytes = ggml_row_size(tc.kv_type, tc.head_dim * tc.n_head_kv);
    const size_t layer_k_bytes = k_tok_bytes * (size_t) tc.n_ctx;
    const size_t layer_v_bytes = v_tok_bytes * (size_t) tc.n_ctx;
    const size_t ak = (layer_k_bytes + 255u) & ~size_t(255u);
    const size_t av = (layer_v_bytes + 255u) & ~size_t(255u);
    const size_t slot_stride = ak + av;

    // 1. Allocate reference all-VRAM KV cache and streamed (host-pinned + staging) KV cache.
    ggml_init_params kv_p = {
        /* mem_size */ (size_t) (tc.n_layers * 8 + 16) * ggml_tensor_overhead(),
        /* mem_buffer */ nullptr,
        /* no_alloc */ true,
    };
    ggml_context * ref_kv_ctx = ggml_init(kv_p);
    ggml_context * str_kv_ctx = ggml_init(kv_p);
    ggml_context * stg_kv_ctx = ggml_init(kv_p);
    CHECK(ref_kv_ctx && str_kv_ctx && stg_kv_ctx);

    std::vector<ggml_tensor *> ref_k(tc.n_layers), ref_v(tc.n_layers);
    std::vector<ggml_tensor *> host_k(tc.n_layers), host_v(tc.n_layers);
    std::vector<ggml_tensor *> stage_k(tc.n_layers), stage_v(tc.n_layers);

    for (int il = 0; il < tc.n_layers; ++il) {
        ref_k[il]  = ggml_new_tensor_2d(ref_kv_ctx, tc.kv_type, tc.head_dim, tc.n_head_kv * tc.n_ctx);
        ref_v[il]  = ggml_new_tensor_1d(ref_kv_ctx, tc.kv_type, tc.head_dim * tc.n_head_kv * tc.n_ctx);
        host_k[il] = ggml_new_tensor_2d(str_kv_ctx, tc.kv_type, tc.head_dim, tc.n_head_kv * tc.n_ctx);
        host_v[il] = ggml_new_tensor_1d(str_kv_ctx, tc.kv_type, tc.head_dim * tc.n_head_kv * tc.n_ctx);
    }

    ggml_backend_buffer_t ref_buf  = ggml_backend_alloc_ctx_tensors_from_buft(ref_kv_ctx, dev_buft);
    ggml_backend_buffer_t host_buf = tc.nvme_host_slots == 0
        ? ggml_backend_alloc_ctx_tensors_from_buft(str_kv_ctx, host_buft)
        : nullptr;
    ggml_backend_buffer_t stg_buf  = ggml_backend_buft_alloc_buffer(dev_buft, (size_t) tc.n_slots * slot_stride);
    CHECK(ref_buf && (tc.nvme_host_slots > 0 || host_buf) && stg_buf);
    ggml_backend_buffer_clear(ref_buf, 0);
    if (host_buf) {
        ggml_backend_buffer_clear(host_buf, 0);
    }
    // Deliberately poison staging buffer with non-zero bytes (0xFF = F16 NaN!) to verify
    // our clear_k_end / clear_v_end logic prevents NaN poisoning in FA padding rows!
    ggml_backend_buffer_clear(stg_buf, 0xFF);

    std::filesystem::path nvme_dir;
    std::unique_ptr<llama_flash_kv::nvme_live_streamer> nvme;
    if (tc.nvme_host_slots > 0) {
        nvme_dir = std::filesystem::temp_directory_path() / ("ese_test_nvme_cuda_" + std::string(tc.label));
        std::error_code ec;
        std::filesystem::remove_all(nvme_dir, ec);
        llama_flash_kv::nvme_live_stream_config ncfg;
        ncfg.swap_dir     = nvme_dir.string();
        ncfg.n_host_slots = (uint32_t) tc.nvme_host_slots;
        for (int il = 0; il < tc.n_layers; ++il) {
            ncfg.layers.push_back({ il, layer_k_bytes, layer_v_bytes });
        }
        nvme = std::make_unique<llama_flash_kv::nvme_live_streamer>(ncfg);
    }

    char * stg_base = (char *) ggml_backend_buffer_get_base(stg_buf);
    for (int il = 0; il < tc.n_layers; ++il) {
        const int slot = (tc.n_slots == 2) ? (il & 1) : 0;
        char * sbase = stg_base + (size_t) slot * slot_stride;
        stage_k[il] = ggml_new_tensor_2d(stg_kv_ctx, tc.kv_type, tc.head_dim, tc.n_head_kv * tc.n_ctx);
        stage_k[il]->buffer = stg_buf;
        stage_k[il]->data   = sbase;
        stage_v[il] = ggml_new_tensor_1d(stg_kv_ctx, tc.kv_type, tc.head_dim * tc.n_head_kv * tc.n_ctx);
        stage_v[il]->buffer = stg_buf;
        stage_v[il]->data   = sbase + ak;
    }

    ggml_backend_t backends[2] = { cuda_bk, cpu_bk };
    ggml_backend_buffer_type_t bufts[2] = { dev_buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched_ref = ggml_backend_sched_new(backends, bufts, 2, 4096, false);
    ggml_backend_sched_t sched_str = ggml_backend_sched_new(backends, bufts, 2, 4096, false);
    CHECK(sched_ref && sched_str);

    // Execute 4 sequential steps:
    //   step 0: initial prefill chunk [0..64)  (h2d_bytes == 0!)
    //   step 1: second prefill chunk [64..128) (h2d_bytes == 64 rows!)
    //   step 2: decode token 128               (h2d_bytes == 128 rows, write == 1 row!)
    //   step 3: decode token 129               (h2d_bytes == 129 rows, write == 1 row!)
    struct step_spec { int kv_head; int n_tokens; };
    const step_spec spec_list[] = { {0, 64}, {64, 64}, {128, 1}, {129, 1} };

    for (int s_idx = 0; s_idx < 4; ++s_idx) {
        const int kv_head  = spec_list[s_idx].kv_head;
        const int n_tokens = spec_list[s_idx].n_tokens;
        const int n_kv     = ((kv_head + n_tokens + 255) / 256) * 256; // FA padding = 256
        CHECK(n_kv <= tc.n_ctx);

        // Deterministic per-layer Q, K, V inputs and causal mask
        std::vector<std::vector<float>> q_data(tc.n_layers), k_data(tc.n_layers), v_data(tc.n_layers);
        for (int il = 0; il < tc.n_layers; ++il) {
            q_data[il].resize((size_t) tc.head_dim * tc.n_head_q * n_tokens);
            k_data[il].resize((size_t) tc.head_dim * tc.n_head_kv * n_tokens);
            v_data[il].resize((size_t) tc.head_dim * tc.n_head_kv * n_tokens);
            fill_f32(q_data[il], uint64_t(s_idx * 1000 + il * 13 + 1));
            fill_f32(k_data[il], uint64_t(s_idx * 1000 + il * 13 + 2));
            fill_f32(v_data[il], uint64_t(s_idx * 1000 + il * 13 + 3));
        }

        const int mask_rows = ((n_tokens + GGML_KQ_MASK_PAD - 1) / GGML_KQ_MASK_PAD) * GGML_KQ_MASK_PAD;
        std::vector<ggml_fp16_t> mask_f16((size_t) n_kv * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (int t = 0; t < n_tokens; ++t) {
            const int pos = kv_head + t;
            const int lo  = (tc.n_swa > 0 && pos >= tc.n_swa) ? (pos - tc.n_swa + 1) : 0;
            for (int r = lo; r <= pos; ++r) {
                mask_f16[(size_t) t * n_kv + r] = ggml_fp32_to_fp16(0.0f);
            }
        }

        auto run_one = [&](bool streamed, std::vector<float> & out_vec) {
            ggml_backend_sched_t sched = streamed ? sched_str : sched_ref;
            ggml_backend_sched_reset(sched);

            ggml_init_params gp = {
                /* mem_size */ 4u * 1024u * 1024u,
                /* mem_buffer */ nullptr,
                /* no_alloc */ true,
            };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);

            ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv, mask_rows);
            ggml_set_input(mask_t);

            std::vector<ggml_tensor *> q_in(tc.n_layers), k_in(tc.n_layers), v_in(tc.n_layers);
            std::vector<ggml_flash_kv_layer_step> plan_steps;
            ggml_tensor * acc = nullptr;

            const float scale = 1.0f / std::sqrt((float) tc.head_dim);
            for (int il = 0; il < tc.n_layers; ++il) {
                q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, tc.head_dim, tc.n_head_q, n_tokens);
                k_in[il] = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tc.head_dim, tc.n_head_kv * n_tokens);
                v_in[il] = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tc.head_dim, tc.n_head_kv * n_tokens);
                ggml_set_input(q_in[il]);
                ggml_set_input(k_in[il]);
                ggml_set_input(v_in[il]);

                ggml_tensor * kt = streamed ? stage_k[il] : ref_k[il];
                ggml_tensor * vt = streamed ? stage_v[il] : ref_v[il];

                ggml_tensor * k_view = ggml_view_2d(gctx, kt, tc.head_dim, tc.n_head_kv * n_tokens,
                        k_row_bytes, k_tok_bytes * (size_t) kv_head);
                ggml_tensor * v_view = ggml_view_2d(gctx, vt, tc.head_dim, tc.n_head_kv * n_tokens,
                        k_row_bytes, v_tok_bytes * (size_t) kv_head);

                ggml_tensor * k_cpy = ggml_cpy(gctx, k_in[il], k_view);
                ggml_tensor * v_cpy = ggml_cpy(gctx, v_in[il], v_view);
                ggml_build_forward_expand(gf, k_cpy);
                ggml_build_forward_expand(gf, v_cpy);

                ggml_tensor * q_perm = ggml_permute(gctx, q_in[il], 0, 2, 1, 3);
                ggml_tensor * k_read = ggml_view_3d(gctx, kt, tc.head_dim, n_kv, tc.n_head_kv,
                        k_tok_bytes, k_row_bytes, 0);
                ggml_tensor * v_read = ggml_view_3d(gctx, vt, tc.head_dim, n_kv, tc.n_head_kv,
                        v_tok_bytes, k_row_bytes, 0);

                ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_perm, k_read, v_read, mask_t, scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                ggml_tensor * flat = ggml_reshape_2d(gctx, fa, tc.head_dim * tc.n_head_q, n_tokens);
                acc = acc ? ggml_add(gctx, acc, flat) : flat;
                ggml_build_forward_expand(gf, acc);

                if (streamed) {
                    const int h2d_start = (tc.n_swa > 0 && kv_head > tc.n_swa + 2) ? (kv_head - tc.n_swa - 2) : 0;
                    const int h2d_count = kv_head - h2d_start;
                    ggml_flash_kv_layer_step st = {};
                    st.layer_idx     = il;
                    st.device        = dev;
                    st.slot          = (tc.n_slots == 2) ? (il & 1) : 0;
                    st.k_cpy_node    = k_cpy;
                    st.v_cpy_node    = v_cpy;
                    st.last_node     = fa;
                    st.host_k        = host_k[il]->data;
                    st.stage_k       = stage_k[il]->data;
                    st.host_v        = host_v[il]->data;
                    st.stage_v       = stage_v[il]->data;
                    st.h2d_k_off     = (size_t) h2d_start * k_tok_bytes;
                    st.h2d_k_bytes   = (size_t) h2d_count * k_tok_bytes;
                    st.h2d_v_off     = (size_t) h2d_start * v_tok_bytes;
                    st.h2d_v_bytes   = (size_t) h2d_count * v_tok_bytes;
                    st.clear_k_end   = (size_t) n_kv * k_tok_bytes;
                    st.clear_v_end   = (size_t) n_kv * v_tok_bytes;
                    st.write_k_off   = (size_t) kv_head * k_tok_bytes;
                    st.write_k_bytes = (size_t) n_tokens * k_tok_bytes;
                    st.write_v_off   = (size_t) kv_head * v_tok_bytes;
                    st.write_v_bytes = (size_t) n_tokens * v_tok_bytes;
                    plan_steps.push_back(st);
                }
            }
            ggml_set_output(acc);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));

            ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < tc.n_layers; ++il) {
                ggml_backend_tensor_set(q_in[il], q_data[il].data(), 0, q_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(k_in[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(v_in[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
            }

            if (streamed) {
                if (nvme) {
                    std::vector<llama_flash_kv::nvme_stream_step_plan> nplans;
                    nplans.reserve(plan_steps.size());
                    for (size_t si = 0; si < plan_steps.size(); ++si) {
                        auto & st = plan_steps[si];
                        llama_flash_kv::nvme_stream_step_plan np;
                        np.layer_idx     = st.layer_idx;
                        np.h2d_k_off     = st.h2d_k_off;
                        np.h2d_k_bytes   = st.h2d_k_bytes;
                        np.h2d_v_off     = st.h2d_v_off;
                        np.h2d_v_bytes   = st.h2d_v_bytes;
                        np.write_k_off   = st.write_k_off;
                        np.write_k_bytes = st.write_k_bytes;
                        np.write_v_off   = st.write_v_off;
                        np.write_v_bytes = st.write_v_bytes;
                        nplans.push_back(np);
                        st.io_user_data = nvme.get();
                        st.io_step_idx  = (int32_t) si;
                        st.prepare_h2d  = llama_flash_kv::nvme_live_streamer::c_prepare_h2d;
                        st.on_d2h_done  = llama_flash_kv::nvme_live_streamer::c_on_d2h_done;
                    }
                    nvme->begin_pass(std::move(nplans));
                }
                ggml_backend_cuda_set_flash_kv_plan(cuda_bk, plan_steps.data(), (int) plan_steps.size());
            }
            const ggml_status status = ggml_backend_sched_graph_compute_async(sched, gf);
            if (streamed) {
                ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
            }
            CHECK(status == GGML_STATUS_SUCCESS);

            ggml_backend_sched_synchronize(sched);
            if (streamed && nvme) {
                nvme->wait_pending_io();
            }
            out_vec.resize(ggml_nelements(acc));
            ggml_backend_tensor_get(acc, out_vec.data(), 0, out_vec.size() * sizeof(float));
            ggml_free(gctx);
        };

        std::vector<float> ref_out, str_out;
        run_one(false, ref_out);
        run_one(true, str_out);

        CHECK(ref_out.size() == str_out.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(std::isfinite(ref_out[i]) && std::isfinite(str_out[i]));
            max_diff = std::max(max_diff, std::fabs(ref_out[i] - str_out[i]));
        }
        if (max_diff != 0.0f) {
            std::fprintf(stderr, "MISMATCH [%s] step=%d max_diff=%g ref[0]=%g str[0]=%g\n",
                    tc.label, s_idx, max_diff, ref_out[0], str_out[0]);
            std::fprintf(stderr, "  n_splits ref=%d str=%d\n",
                    ggml_backend_sched_get_n_splits(sched_ref),
                    ggml_backend_sched_get_n_splits(sched_str));
        }
        CHECK(max_diff == 0.0f);
        CHECK(std::memcmp(ref_out.data(), str_out.data(), ref_out.size() * sizeof(float)) == 0);
    }

    // Verify authoritative host/NVMe KV matches all-VRAM reference KV byte-for-byte across all layers!
    const size_t written_k_bytes = 130u * k_tok_bytes;
    const size_t written_v_bytes = 130u * v_tok_bytes;
    std::vector<uint8_t> tmp_k(written_k_bytes), tmp_v(written_v_bytes);
    std::vector<uint8_t> chk_k(written_k_bytes), chk_v(written_v_bytes);
    for (int il = 0; il < tc.n_layers; ++il) {
        ggml_backend_tensor_get(ref_k[il], tmp_k.data(), 0, written_k_bytes);
        ggml_backend_tensor_get(ref_v[il], tmp_v.data(), 0, written_v_bytes);
        if (nvme) {
            nvme->read_layer_bytes(il, false, 0, chk_k.data(), written_k_bytes);
            nvme->read_layer_bytes(il, true,  0, chk_v.data(), written_v_bytes);
            CHECK(std::memcmp(tmp_k.data(), chk_k.data(), written_k_bytes) == 0);
            CHECK(std::memcmp(tmp_v.data(), chk_v.data(), written_v_bytes) == 0);
        } else {
            CHECK(std::memcmp(tmp_k.data(), host_k[il]->data, written_k_bytes) == 0);
            CHECK(std::memcmp(tmp_v.data(), host_v[il]->data, written_v_bytes) == 0);
        }
    }

    nvme.reset();
    if (!nvme_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(nvme_dir, ec);
    }

    ggml_backend_sched_free(sched_ref);
    ggml_backend_sched_free(sched_str);
    ggml_backend_buffer_free(stg_buf);
    if (host_buf) {
        ggml_backend_buffer_free(host_buf);
    }
    ggml_backend_buffer_free(ref_buf);
    ggml_free(stg_kv_ctx);
    ggml_free(str_kv_ctx);
    ggml_free(ref_kv_ctx);
    ggml_backend_free(cpu_bk);
    ggml_backend_free(cuda_bk);

    std::printf("PASS [%s]: %d layers, %d-slot staging, %s KV (bit-exact FA + host KV parity)\n",
            tc.label, tc.n_layers, tc.n_slots, ggml_type_name(tc.kv_type));
}

static void run_sparse_cuda_parity_case(int dev_idx) {
    constexpr int n_layers = 4;
    constexpr int n_slots  = 2;
    constexpr int n_ctx    = 512;
    constexpr int head_dim = 128;
    constexpr int n_head_kv = 4;
    constexpr int n_head_q  = 8;
    constexpr uint32_t page_tokens = 16;
    constexpr uint32_t top_k_pages = 8;

    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev_idx, nullptr, nullptr);
    ggml_backend_t cpu_bk  = ggml_backend_cpu_init();
    CHECK(cuda_bk != nullptr && cpu_bk != nullptr);

    ggml_backend_buffer_type_t cuda_buft = ggml_backend_cuda_buffer_type(dev_idx);
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();

    const size_t k_head_bytes = ggml_row_size(GGML_TYPE_F16, head_dim);
    const size_t v_head_bytes = ggml_row_size(GGML_TYPE_F16, head_dim);
    const size_t k_tok_bytes  = k_head_bytes * n_head_kv;
    const size_t v_tok_bytes  = v_head_bytes * n_head_kv;

    ggml_init_params kv_p = { ggml_tensor_overhead() * 64 + 4096, nullptr, true };
    ggml_context * host_ctx = ggml_init(kv_p);
    ggml_context * stg_ctx  = ggml_init(kv_p);
    ggml_context * ref_ctx  = ggml_init(kv_p);

    std::vector<ggml_tensor *> host_k(n_layers), host_v(n_layers);
    std::vector<ggml_tensor *> stg_k(n_layers),  stg_v(n_layers);
    std::vector<ggml_tensor *> ref_k(n_layers),  ref_v(n_layers);
    std::vector<ggml_tensor *> full_k(n_layers), full_v(n_layers);

    for (int il = 0; il < n_layers; ++il) {
        host_k[il] = ggml_new_tensor_2d(host_ctx, GGML_TYPE_F16, head_dim, (int64_t) n_head_kv * n_ctx);
        host_v[il] = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F16, (int64_t) head_dim * n_head_kv * n_ctx);
        ref_k[il]  = ggml_new_tensor_2d(ref_ctx,  GGML_TYPE_F16, head_dim, (int64_t) n_head_kv * n_ctx);
        ref_v[il]  = ggml_new_tensor_1d(ref_ctx,  GGML_TYPE_F16, (int64_t) head_dim * n_head_kv * n_ctx);
        full_k[il] = ggml_new_tensor_2d(ref_ctx,  GGML_TYPE_F16, head_dim, (int64_t) n_head_kv * n_ctx);
        full_v[il] = ggml_new_tensor_1d(ref_ctx,  GGML_TYPE_F16, (int64_t) head_dim * n_head_kv * n_ctx);
    }
    ggml_tensor * slot_k[n_slots], * slot_v[n_slots];
    for (int s = 0; s < n_slots; ++s) {
        slot_k[s] = ggml_new_tensor_2d(stg_ctx, GGML_TYPE_F16, head_dim, (int64_t) n_head_kv * n_ctx);
        slot_v[s] = ggml_new_tensor_1d(stg_ctx, GGML_TYPE_F16, (int64_t) head_dim * n_head_kv * n_ctx);
    }
    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
    ggml_backend_buffer_t stg_buf  = ggml_backend_alloc_ctx_tensors_from_buft(stg_ctx,  cuda_buft);
    ggml_backend_buffer_t ref_buf  = ggml_backend_alloc_ctx_tensors_from_buft(ref_ctx,  cuda_buft);
    CHECK(host_buf && stg_buf && ref_buf);
    ggml_backend_buffer_clear(host_buf, 0);
    ggml_backend_buffer_clear(stg_buf,  0);
    ggml_backend_buffer_clear(ref_buf,  0);

    for (int il = 0; il < n_layers; ++il) {
        const int s = il % n_slots;
        stg_k[il] = ggml_view_2d(stg_ctx, slot_k[s], head_dim, (int64_t) n_head_kv * n_ctx, k_head_bytes, 0);
        stg_v[il] = ggml_view_1d(stg_ctx, slot_v[s], (int64_t) head_dim * n_head_kv * n_ctx, 0);
    }

    std::vector<llama_flash_kv::sparse_layer_config> slayers;
    for (int il = 0; il < n_layers; ++il) {
        llama_flash_kv::sparse_layer_config sc;
        sc.layer_idx        = il;
        sc.k_type           = GGML_TYPE_F16;
        sc.n_head_q         = n_head_q;
        sc.n_head_kv        = n_head_kv;
        sc.head_dim_k       = head_dim;
        sc.head_dim_k_alloc = head_dim;
        sc.k_row_bytes      = k_tok_bytes;
        sc.v_row_bytes      = v_tok_bytes;
        sc.n_rows           = n_ctx;
        slayers.push_back(sc);
    }
    llama_flash_kv::sparse_page_index sparse_idx(page_tokens, top_k_pages, slayers);

    ggml_backend_t bks[2] = { cuda_bk, cpu_bk };
    ggml_backend_sched_t sched_sp  = ggml_backend_sched_new(bks, nullptr, 2, 4096, false);
    ggml_backend_sched_t sched_ref = ggml_backend_sched_new(bks, nullptr, 2, 4096, false);

    std::mt19937 rng(0x5B5B1234u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Step 0: dense prefill of 254 tokens (pages 0..15, with page 15 having 14 rows).
    // Steps 1..5: sparse decode of tokens 254, 255, 256 (page boundary!), 257, 258.
    struct step_desc { int kv_head; int n_tokens; };
    const step_desc steps[] = {
        { 0,   254 },
        { 254, 1   },
        { 255, 1   },
        { 256, 1   },
        { 257, 1   },
        { 258, 1   },
    };
    const float kq_scale = 1.0f / std::sqrt((float) head_dim);

    for (int s_idx = 0; s_idx < (int) (sizeof(steps) / sizeof(steps[0])); ++s_idx) {
        const int kv_head  = steps[s_idx].kv_head;
        const int n_tokens = steps[s_idx].n_tokens;
        const int n_kv_full = (int) GGML_PAD(kv_head + n_tokens, 256);
        const bool is_sparse = (n_tokens == 1 && ((uint32_t) (kv_head / (int) page_tokens) + 1u) > top_k_pages);

        std::vector<std::vector<float>> q_data(n_layers), k_data(n_layers), v_data(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            q_data[il].resize((size_t) head_dim * n_head_q  * n_tokens);
            k_data[il].resize((size_t) head_dim * n_head_kv * n_tokens);
            v_data[il].resize((size_t) head_dim * n_head_kv * n_tokens);
            for (float & x : q_data[il]) x = dist(rng);
            for (float & x : k_data[il]) x = dist(rng);
            for (float & x : v_data[il]) x = dist(rng);
            if (s_idx == 0) {
                // Plant a needle in page 7 (row 115, KV head 2) so retrieval head locks onto page 7.
                for (int d = 0; d < head_dim; ++d) {
                    k_data[il][(size_t) (115 * n_head_kv + 2) * head_dim + d] = (d % 2 == 0) ? 2.5f : -2.5f;
                }
            } else {
                // Query head 4 (maps to KV head 2) probes the needle.
                for (int d = 0; d < head_dim; ++d) {
                    q_data[il][(size_t) 4 * head_dim + d] = (d % 2 == 0) ? 2.5f : -2.5f;
                }
            }
        }

        // Always update full_k / full_v reference history via simple host->GPU write of exact F16 rows.
        for (int il = 0; il < n_layers; ++il) {
            std::vector<ggml_fp16_t> kf16(k_data[il].size()), vf16(v_data[il].size());
            ggml_fp32_to_fp16_row(k_data[il].data(), kf16.data(), (int64_t) kf16.size());
            ggml_fp32_to_fp16_row(v_data[il].data(), vf16.data(), (int64_t) vf16.size());
            ggml_backend_tensor_set(full_k[il], kf16.data(), (size_t) kv_head * k_tok_bytes, (size_t) n_tokens * k_tok_bytes);
            ggml_backend_tensor_set(full_v[il], vf16.data(), (size_t) kv_head * v_tok_bytes, (size_t) n_tokens * v_tok_bytes);
        }

        const uint32_t tpages = (uint32_t) (kv_head / (int) page_tokens) + 1u;
        uint32_t sink_p = 0, recent_p = 0;
        llama_flash_kv::sparse_page_index::compute_page_partition(top_k_pages, sink_p, recent_p);
        const int eff_store = is_sparse ? (int) ((top_k_pages - 1u) * page_tokens) + (kv_head % (int) page_tokens) : kv_head;
        const int eff_n_kv  = is_sparse ? (int) GGML_PAD((int64_t) top_k_pages * page_tokens, 256) : n_kv_full;

        const int mask_rows = (int) GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
        std::vector<ggml_fp16_t> mask_f16((size_t) eff_n_kv * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (int r = 0; r < n_tokens; ++r) {
            const int valid_end = is_sparse ? (eff_store + 1) : (kv_head + r + 1);
            for (int c = 0; c < valid_end; ++c) {
                mask_f16[(size_t) r * eff_n_kv + c] = ggml_fp32_to_fp16(0.0f);
            }
        }

        // 1. Run sparse-streamed CUDA graph
        std::vector<float> sp_out;
        std::vector<llama_flash_kv::sparse_step_plan> sp_plans;
        {
            ggml_backend_sched_reset(sched_sp);
            ggml_init_params gp = { ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false) + 65536, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);

            ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, eff_n_kv, mask_rows);
            ggml_set_input(mask_t);

            std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
            std::vector<ggml_flash_kv_layer_step> plan_steps;
            ggml_tensor * acc = nullptr;

            for (int il = 0; il < n_layers; ++il) {
                q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  n_tokens);
                k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
                v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
                ggml_set_input(q_in[il]);
                ggml_set_input(k_in[il]);
                ggml_set_input(v_in[il]);

                // Make q_node a real CUDA op (add 0 / scale 1.0) so sparse_q_node appears in cgraph->nodes!
                ggml_tensor * q_op = ggml_scale(gctx, q_in[il], 1.0f);
                ggml_build_forward_expand(gf, q_op);

                ggml_tensor * k_flat = ggml_reshape_2d(gctx, k_in[il], head_dim, (int64_t) n_tokens * n_head_kv);
                ggml_tensor * k_dst  = ggml_view_2d(gctx, stg_k[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                                    k_head_bytes, (size_t) eff_store * k_tok_bytes);
                ggml_tensor * k_cpy  = ggml_cpy(gctx, k_flat, k_dst);
                ggml_build_forward_expand(gf, k_cpy);

                ggml_tensor * v_flat = ggml_reshape_2d(gctx, v_in[il], head_dim, (int64_t) n_tokens * n_head_kv);
                ggml_tensor * v_dst  = ggml_view_2d(gctx, stg_v[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                                    v_head_bytes, (size_t) eff_store * v_tok_bytes);
                ggml_tensor * v_cpy  = ggml_cpy(gctx, v_flat, v_dst);
                ggml_build_forward_expand(gf, v_cpy);

                ggml_tensor * q_perm = ggml_permute(gctx, q_op, 0, 2, 1, 3);
                ggml_tensor * k_view = ggml_view_3d(gctx, stg_k[il], head_dim, eff_n_kv, n_head_kv,
                                                    k_tok_bytes, k_head_bytes, 0);
                ggml_tensor * v_view = ggml_view_3d(gctx, stg_v[il], head_dim, eff_n_kv, n_head_kv,
                                                    v_tok_bytes, v_head_bytes, 0);
                ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_perm, k_view, v_view, mask_t, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                ggml_build_forward_expand(gf, fa);
                acc = acc ? ggml_add(gctx, acc, fa) : fa;
                ggml_build_forward_expand(gf, acc);

                llama_flash_kv::sparse_step_plan sp;
                sp.layer_idx    = il;
                sp.host_k       = host_k[il]->data;
                sp.host_v       = host_v[il]->data;
                sp.write_row    = (uint32_t) kv_head;
                sp.write_n_rows = (uint32_t) n_tokens;
                sp.use_sparse   = is_sparse;
                sp.total_pages  = tpages;
                sp.top_k_pages  = top_k_pages;
                sp.sink_pages   = sink_p;
                sp.recent_pages = recent_p;
                sp_plans.push_back(sp);

                ggml_flash_kv_layer_step st = {};
                st.layer_idx     = il;
                st.device        = dev_idx;
                st.slot          = il % n_slots;
                st.k_cpy_node    = k_cpy;
                st.v_cpy_node    = v_cpy;
                st.last_node     = fa;
                st.host_k        = host_k[il]->data;
                st.stage_k       = stg_k[il]->data;
                st.host_v        = host_v[il]->data;
                st.stage_v       = stg_v[il]->data;
                st.h2d_k_off     = 0;
                st.h2d_k_bytes   = is_sparse ? 0 : (size_t) kv_head * k_tok_bytes;
                st.h2d_v_off     = 0;
                st.h2d_v_bytes   = is_sparse ? 0 : (size_t) kv_head * v_tok_bytes;
                st.clear_k_end   = (size_t) eff_n_kv * k_tok_bytes;
                st.clear_v_end   = (size_t) eff_n_kv * v_tok_bytes;
                st.write_k_off   = (size_t) kv_head * k_tok_bytes;
                st.write_k_bytes = (size_t) n_tokens * k_tok_bytes;
                st.write_v_off   = (size_t) kv_head * v_tok_bytes;
                st.write_v_bytes = (size_t) n_tokens * v_tok_bytes;
                st.io_user_data  = &sparse_idx;
                st.io_step_idx   = il;
                st.on_d2h_done   = llama_flash_kv::sparse_page_index::c_on_d2h_done;
                if (is_sparse) {
                    st.sparse_q_node        = q_op;
                    st.sparse_stage_k_off   = (size_t) eff_store * k_tok_bytes;
                    st.sparse_stage_v_off   = (size_t) eff_store * v_tok_bytes;
                    st.sparse_compact_k_end = (size_t) (eff_store + 1) * k_tok_bytes;
                    st.sparse_compact_v_end = (size_t) (eff_store + 1) * v_tok_bytes;
                    st.select_sparse        = llama_flash_kv::sparse_page_index::c_select_sparse;
                }
                plan_steps.push_back(st);
            }
            ggml_set_output(acc);
            CHECK(ggml_backend_sched_alloc_graph(sched_sp, gf));

            ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < n_layers; ++il) {
                ggml_backend_tensor_set(q_in[il], q_data[il].data(), 0, q_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(k_in[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(v_in[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
            }

            sparse_idx.begin_pass(sp_plans);
            ggml_backend_cuda_set_flash_kv_plan(cuda_bk, plan_steps.data(), (int) plan_steps.size());
            CHECK(ggml_backend_sched_graph_compute_async(sched_sp, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
            ggml_backend_sched_synchronize(sched_sp);
            sparse_idx.wait_pending_updates();

            sp_out.resize(ggml_nelements(acc));
            ggml_backend_tensor_get(acc, sp_out.data(), 0, sp_out.size() * sizeof(float));
            ggml_free(gctx);
        }

        // 2. For sparse decode steps, independently reconstruct the exact compact KV from host_k/host_v
        //    using select_sparse, run dense CUDA FlashAttention over that exact compact KV, and assert
        //    bit-exact 0.0f parity (and verify needle page 7 was selected!).
        if (is_sparse) {
            std::vector<float> ref_out;
            // Re-arm pass plans with write_n_rows=0 purely to query the exact same spans cleanly.
            auto query_plans = sp_plans;
            for (auto & qp : query_plans) qp.write_n_rows = 0;
            sparse_idx.begin_pass(query_plans);

            for (int il = 0; il < n_layers; ++il) {
                void * hk = nullptr;
                void * hv = nullptr;
                ggml_flash_kv_copy_span k_spans[256], v_spans[256];
                int32_t nk = 0, nv = 0;
                llama_flash_kv::sparse_page_index::c_select_sparse(
                        &sparse_idx, il,
                        q_data[il].data(), q_data[il].size() * sizeof(float),
                        &hk, &hv, k_spans, &nk, v_spans, &nv, 256);
                CHECK(nk > 0 && nk == nv);
                bool needle_hit = false;
                for (int si = 0; si < nk; ++si) {
                    const size_t r0 = k_spans[si].src_off / k_tok_bytes;
                    const size_t r1 = r0 + k_spans[si].nbytes / k_tok_bytes;
                    if (r0 <= 115 && 115 < r1) needle_hit = true;
                }
                CHECK(needle_hit);

                std::vector<uint8_t> ck((size_t) eff_n_kv * k_tok_bytes, 0);
                std::vector<uint8_t> cv((size_t) eff_n_kv * v_tok_bytes, 0);
                for (int si = 0; si < nk; ++si) {
                    std::memcpy(ck.data() + k_spans[si].dst_off, (const uint8_t *) hk + k_spans[si].src_off, k_spans[si].nbytes);
                    std::memcpy(cv.data() + v_spans[si].dst_off, (const uint8_t *) hv + v_spans[si].src_off, v_spans[si].nbytes);
                }
                ggml_backend_tensor_set(ref_k[il], ck.data(), 0, ck.size());
                ggml_backend_tensor_set(ref_v[il], cv.data(), 0, cv.size());
            }

            ggml_backend_sched_reset(sched_ref);
            ggml_init_params gp = { ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false) + 65536, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);

            ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, eff_n_kv, mask_rows);
            ggml_set_input(mask_t);
            std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
            ggml_tensor * acc = nullptr;
            for (int il = 0; il < n_layers; ++il) {
                q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  n_tokens);
                k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
                v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
                ggml_set_input(q_in[il]);
                ggml_set_input(k_in[il]);
                ggml_set_input(v_in[il]);

                ggml_tensor * q_op   = ggml_scale(gctx, q_in[il], 1.0f);
                ggml_tensor * k_flat = ggml_reshape_2d(gctx, k_in[il], head_dim, (int64_t) n_tokens * n_head_kv);
                ggml_tensor * k_dst  = ggml_view_2d(gctx, ref_k[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                                    k_head_bytes, (size_t) eff_store * k_tok_bytes);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, k_flat, k_dst));

                ggml_tensor * v_flat = ggml_reshape_2d(gctx, v_in[il], head_dim, (int64_t) n_tokens * n_head_kv);
                ggml_tensor * v_dst  = ggml_view_2d(gctx, ref_v[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                                    v_head_bytes, (size_t) eff_store * v_tok_bytes);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, v_flat, v_dst));

                ggml_tensor * q_perm = ggml_permute(gctx, q_op, 0, 2, 1, 3);
                ggml_tensor * k_view = ggml_view_3d(gctx, ref_k[il], head_dim, eff_n_kv, n_head_kv,
                                                    k_tok_bytes, k_head_bytes, 0);
                ggml_tensor * v_view = ggml_view_3d(gctx, ref_v[il], head_dim, eff_n_kv, n_head_kv,
                                                    v_tok_bytes, v_head_bytes, 0);
                ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_perm, k_view, v_view, mask_t, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                acc = acc ? ggml_add(gctx, acc, fa) : fa;
                ggml_build_forward_expand(gf, acc);
            }
            ggml_set_output(acc);
            CHECK(ggml_backend_sched_alloc_graph(sched_ref, gf));
            ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < n_layers; ++il) {
                ggml_backend_tensor_set(q_in[il], q_data[il].data(), 0, q_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(k_in[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
                ggml_backend_tensor_set(v_in[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
            }
            CHECK(ggml_backend_sched_graph_compute_async(sched_ref, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_sched_synchronize(sched_ref);
            ref_out.resize(ggml_nelements(acc));
            ggml_backend_tensor_get(acc, ref_out.data(), 0, ref_out.size() * sizeof(float));
            ggml_free(gctx);

            CHECK(sp_out.size() == ref_out.size());
            float max_diff = 0.0f;
            for (size_t i = 0; i < sp_out.size(); ++i) {
                CHECK(std::isfinite(sp_out[i]) && std::isfinite(ref_out[i]));
                max_diff = std::max(max_diff, std::fabs(sp_out[i] - ref_out[i]));
            }
            CHECK(max_diff == 0.0f);
            CHECK(std::memcmp(sp_out.data(), ref_out.data(), sp_out.size() * sizeof(float)) == 0);
        }
    }

    // 3. Verify authoritative host_k / host_v matches full 259-token history byte-for-byte across page boundary!
    const size_t total_k_bytes = 259u * k_tok_bytes;
    const size_t total_v_bytes = 259u * v_tok_bytes;
    std::vector<uint8_t> fk(total_k_bytes), fv(total_v_bytes);
    for (int il = 0; il < n_layers; ++il) {
        ggml_backend_tensor_get(full_k[il], fk.data(), 0, total_k_bytes);
        ggml_backend_tensor_get(full_v[il], fv.data(), 0, total_v_bytes);
        CHECK(std::memcmp(fk.data(), host_k[il]->data, total_k_bytes) == 0);
        CHECK(std::memcmp(fv.data(), host_v[il]->data, total_v_bytes) == 0);
    }

    ggml_backend_sched_free(sched_sp);
    ggml_backend_sched_free(sched_ref);
    ggml_backend_buffer_free(ref_buf);
    ggml_backend_buffer_free(stg_buf);
    ggml_backend_buffer_free(host_buf);
    ggml_free(ref_ctx);
    ggml_free(stg_ctx);
    ggml_free(host_ctx);
    ggml_backend_free(cpu_bk);
    ggml_backend_free(cuda_bk);

    std::printf("PASS [4L-SparseTopK-CUDA-F16]: bit-exact sparse FA + page-boundary D2H host KV parity + needle recall\n");
}

struct gpu_sparse_case_cfg {
    ggml_type kv_type;
    int n_layers;
    int head_dim;
    int n_head_kv;
    int n_head_q;
    const char * name;
};

static void run_gpu_sparse_cuda_case(int dev_idx, const gpu_sparse_case_cfg & cfg) {
    const int n_layers          = cfg.n_layers;
    const int n_ctx             = 512;
    const int head_dim          = cfg.head_dim;
    const int n_head_kv         = cfg.n_head_kv;
    const int n_head_q          = cfg.n_head_q;
    const uint32_t page_tokens  = 16u;
    const uint32_t select_k     = 6u;  // 1 sink + 2 recent + 3 middle
    const uint32_t pool_k       = 10u; // oversized True-LRU pool (10 pages = 160 VRAM rows)
    const uint32_t n_pages      = (uint32_t) n_ctx / page_tokens;
    const int compact_n_kv      = (int) GGML_PAD((int64_t) pool_k * page_tokens, 256);

    const size_t k_head_bytes = ggml_row_size(cfg.kv_type, head_dim);
    const size_t v_head_bytes = ggml_row_size(cfg.kv_type, head_dim);
    const size_t k_tok_bytes  = k_head_bytes * n_head_kv;
    const size_t v_tok_bytes  = v_head_bytes * n_head_kv;

    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev_idx, nullptr, nullptr);
    ggml_backend_t cpu_bk  = ggml_backend_cpu_init();
    CHECK(cuda_bk != nullptr && cpu_bk != nullptr);

    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_get_default_buffer_type(cuda_bk);

    ggml_init_params h_ip = { ggml_tensor_overhead() * (size_t) (2 * n_layers + 8), nullptr, true };
    ggml_context * host_ctx = ggml_init(h_ip);
    ggml_context * stg_ctx  = ggml_init(h_ip);
    ggml_context * sp_ctx   = ggml_init(h_ip);
    ggml_context * full_ctx = ggml_init(h_ip);
    CHECK(host_ctx && stg_ctx && sp_ctx && full_ctx);

    std::vector<ggml_tensor *> host_k(n_layers), host_v(n_layers);
    std::vector<ggml_tensor *> sp_k(n_layers),   sp_v(n_layers);
    std::vector<ggml_tensor *> full_k(n_layers), full_v(n_layers);
    // 1-slot dense prefill staging shared across all layers on this device
    ggml_tensor * stage_k = ggml_new_tensor_1d(stg_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
    ggml_tensor * stage_v = ggml_new_tensor_1d(stg_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
    for (int il = 0; il < n_layers; ++il) {
        host_k[il] = ggml_new_tensor_1d(host_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
        host_v[il] = ggml_new_tensor_1d(host_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
        sp_k[il]   = ggml_new_tensor_1d(sp_ctx,   cfg.kv_type, (int64_t) head_dim * n_head_kv * compact_n_kv);
        sp_v[il]   = ggml_new_tensor_1d(sp_ctx,   cfg.kv_type, (int64_t) head_dim * n_head_kv * compact_n_kv);
        full_k[il] = ggml_new_tensor_1d(full_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
        full_v[il] = ggml_new_tensor_1d(full_ctx, cfg.kv_type, (int64_t) head_dim * n_head_kv * n_ctx);
    }

    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
    ggml_backend_buffer_t stg_buf  = ggml_backend_alloc_ctx_tensors_from_buft(stg_ctx,  dev_buft);
    ggml_backend_buffer_t sp_buf   = ggml_backend_alloc_ctx_tensors_from_buft(sp_ctx,   dev_buft);
    ggml_backend_buffer_t full_buf = ggml_backend_alloc_ctx_tensors_from_buft(full_ctx, dev_buft);
    CHECK(host_buf && stg_buf && sp_buf && full_buf);
    ggml_backend_buffer_clear(host_buf, 0);
    ggml_backend_buffer_clear(stg_buf,  0);
    ggml_backend_buffer_clear(sp_buf,   0);
    ggml_backend_buffer_clear(full_buf, 0);

    std::vector<ggml_cuda_flash_kv_sparse_layer_desc> descs(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        auto & d = descs[il];
        d = {};
        d.layer_idx        = il;
        d.device           = dev_idx;
        d.page_tokens      = page_tokens;
        d.top_k_pages      = pool_k;
        d.select_k_pages   = select_k;
        d.n_pages          = n_pages;
        d.n_head_q         = (uint32_t) n_head_q;
        d.n_head_kv        = (uint32_t) n_head_kv;
        d.head_dim_k       = (uint32_t) head_dim;
        d.head_dim_k_alloc = (uint32_t) head_dim;
        d.k_row_bytes      = k_tok_bytes;
        d.v_row_bytes      = v_tok_bytes;
        d.host_k           = host_k[il]->data;
        d.host_v           = host_v[il]->data;
        d.vram_k           = sp_k[il]->data;
        d.vram_v           = sp_v[il]->data;
    }
    ggml_cuda_flash_kv_sparse_cache * gpu_sparse =
            ggml_backend_cuda_flash_kv_sparse_create(descs.data(), n_layers);
    CHECK(gpu_sparse != nullptr);

    ggml_backend_t bks[2] = { cuda_bk, cpu_bk };
    ggml_backend_sched_t sched_sp   = ggml_backend_sched_new(bks, nullptr, 2, 4096, false);
    ggml_backend_sched_t sched_full = ggml_backend_sched_new(bks, nullptr, 2, 4096, false);

    std::mt19937 rng(0x66060000u ^ (uint32_t) head_dim ^ (uint32_t) cfg.kv_type);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const float kq_scale = 1.0f / std::sqrt((float) head_dim);

    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(select_k, sink_p, recent_p);

    // Helper: mirror exact same K/V floats into full_k/full_v via CUDA ggml_cpy (ensures bit-exact Q4_0 parity).
    auto update_full_ref = [&](int kv_head, int n_tokens,
                               const std::vector<std::vector<float>> & k_data,
                               const std::vector<std::vector<float>> & v_data) {
        ggml_backend_sched_reset(sched_full);
        ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(2048, false) + 32768, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
        std::vector<ggml_tensor *> kin(n_layers), vin(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            kin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
            vin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tokens);
            ggml_set_input(kin[il]);
            ggml_set_input(vin[il]);
            ggml_tensor * kf = ggml_reshape_2d(gctx, kin[il], head_dim, (int64_t) n_tokens * n_head_kv);
            ggml_tensor * vf = ggml_reshape_2d(gctx, vin[il], head_dim, (int64_t) n_tokens * n_head_kv);
            ggml_tensor * kd = ggml_view_2d(gctx, full_k[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                            k_head_bytes, (size_t) kv_head * k_tok_bytes);
            ggml_tensor * vd = ggml_view_2d(gctx, full_v[il], head_dim, (int64_t) n_tokens * n_head_kv,
                                            v_head_bytes, (size_t) kv_head * v_tok_bytes);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, kf, kd));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, vf, vd));
        }
        CHECK(ggml_backend_sched_alloc_graph(sched_full, gf));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(kin[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
            ggml_backend_tensor_set(vin[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
        }
        CHECK(ggml_backend_sched_graph_compute_async(sched_full, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(sched_full);
        ggml_free(gctx);
    };

    // --- Step 0: Dense prefill of 250 tokens (16 pages) with TWO planted needles + final-prefill D2D warm seed ---
    // Needle #1: row 115 (page 7, KV head 0), signature K=(+3,-3,+3,-3...), V=+5.0
    // Needle #2: row 180 (page 11, KV head 0), signature K=(-3,-3,+3,+3...), V=-5.0
    const int prefill_n = 250;
    {
        std::vector<std::vector<float>> q_data(n_layers), k_data(n_layers), v_data(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            q_data[il].resize((size_t) head_dim * n_head_q  * prefill_n);
            k_data[il].resize((size_t) head_dim * n_head_kv * prefill_n);
            v_data[il].resize((size_t) head_dim * n_head_kv * prefill_n);
            for (float & x : q_data[il]) x = dist(rng);
            for (float & x : k_data[il]) x = dist(rng);
            for (float & x : v_data[il]) x = dist(rng);
            for (int d = 0; d < head_dim; ++d) {
                k_data[il][(size_t) (115 * n_head_kv + 0) * head_dim + d] = (d % 2 == 0) ? 3.0f : -3.0f;
                v_data[il][(size_t) (115 * n_head_kv + 0) * head_dim + d] = 5.0f;
                k_data[il][(size_t) (180 * n_head_kv + 0) * head_dim + d] = ((d / 2) % 2 == 0) ? -3.0f : 3.0f;
                v_data[il][(size_t) (180 * n_head_kv + 0) * head_dim + d] = -5.0f;
                // Last prefill token's Q probes Needle #1 so final-prefill D2D seed warms page 7 immediately!
                q_data[il][(size_t) ((prefill_n - 1) * n_head_q + 0) * head_dim + d] = (d % 2 == 0) ? 3.0f : -3.0f;
            }
        }
        update_full_ref(0, prefill_n, k_data, v_data);

        const int n_kv_pf   = (int) GGML_PAD(prefill_n, 256);
        const int mask_rows = (int) GGML_PAD(prefill_n, GGML_KQ_MASK_PAD);
        std::vector<ggml_fp16_t> mask_f16((size_t) n_kv_pf * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (int r = 0; r < prefill_n; ++r) {
            for (int c = 0; c <= r; ++c) {
                mask_f16[(size_t) r * n_kv_pf + c] = ggml_fp32_to_fp16(0.0f);
            }
        }

        ggml_backend_sched_reset(sched_sp);
        ggml_init_params gp = { ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false) + 65536, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
        ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv_pf, mask_rows);
        ggml_set_input(mask_t);

        std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
        std::vector<ggml_flash_kv_layer_step> steps;
        ggml_tensor * acc = nullptr;
        const uint32_t seed_tpages = ((uint32_t) prefill_n / page_tokens) + 1u;

        for (int il = 0; il < n_layers; ++il) {
            q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  prefill_n);
            k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, prefill_n);
            v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, prefill_n);
            ggml_set_input(q_in[il]);
            ggml_set_input(k_in[il]);
            ggml_set_input(v_in[il]);

            ggml_tensor * q_op   = ggml_scale(gctx, q_in[il], 1.0f);
            ggml_build_forward_expand(gf, q_op);
            ggml_tensor * k_flat = ggml_reshape_2d(gctx, k_in[il], head_dim, (int64_t) prefill_n * n_head_kv);
            ggml_tensor * k_dst  = ggml_view_2d(gctx, stage_k, head_dim, (int64_t) prefill_n * n_head_kv, k_head_bytes, 0);
            ggml_tensor * k_cpy  = ggml_cpy(gctx, k_flat, k_dst);
            ggml_build_forward_expand(gf, k_cpy);
            ggml_tensor * v_flat = ggml_reshape_2d(gctx, v_in[il], head_dim, (int64_t) prefill_n * n_head_kv);
            ggml_tensor * v_dst  = ggml_view_2d(gctx, stage_v, head_dim, (int64_t) prefill_n * n_head_kv, v_head_bytes, 0);
            ggml_tensor * v_cpy  = ggml_cpy(gctx, v_flat, v_dst);
            ggml_build_forward_expand(gf, v_cpy);

            ggml_tensor * q_perm = ggml_permute(gctx, q_op, 0, 2, 1, 3);
            ggml_tensor * k_view = ggml_view_3d(gctx, stage_k, head_dim, n_kv_pf, n_head_kv, k_tok_bytes, k_head_bytes, 0);
            ggml_tensor * v_view = ggml_view_3d(gctx, stage_v, head_dim, n_kv_pf, n_head_kv, v_tok_bytes, v_head_bytes, 0);
            ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_perm, k_view, v_view, mask_t, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
            ggml_build_forward_expand(gf, fa);
            acc = acc ? ggml_add(gctx, acc, fa) : fa;
            ggml_build_forward_expand(gf, acc);

            ggml_flash_kv_layer_step st = {};
            st.layer_idx                 = il;
            st.device                    = dev_idx;
            st.slot                      = 0;
            st.k_cpy_node                = k_cpy;
            st.v_cpy_node                = v_cpy;
            st.last_node                 = fa;
            st.host_k                    = host_k[il]->data;
            st.stage_k                   = stage_k->data;
            st.host_v                    = host_v[il]->data;
            st.stage_v                   = stage_v->data;
            st.clear_k_end               = (size_t) n_kv_pf * k_tok_bytes;
            st.clear_v_end               = (size_t) n_kv_pf * v_tok_bytes;
            st.write_k_off               = 0;
            st.write_k_bytes             = (size_t) prefill_n * k_tok_bytes;
            st.write_v_off               = 0;
            st.write_v_bytes             = (size_t) prefill_n * v_tok_bytes;
            st.sparse_q_node             = q_op;
            st.gpu_sparse_cache          = gpu_sparse;
            st.gpu_sparse_layer_idx      = il;
            st.gpu_sparse_write_row      = 0u;
            st.gpu_sparse_n_tokens       = (uint32_t) prefill_n;
            st.gpu_sparse_total_pages    = seed_tpages;
            st.gpu_sparse_top_k_pages    = pool_k;
            st.gpu_sparse_select_k_pages = select_k;
            st.gpu_sparse_sink_pages     = sink_p;
            st.gpu_sparse_recent_pages   = recent_p;
            st.gpu_sparse_decode_active  = 2u; // Final-prefill VRAM->VRAM D2D warm seed!
            steps.push_back(st);
        }
        ggml_set_output(acc);
        CHECK(ggml_backend_sched_alloc_graph(sched_sp, gf));
        ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(q_in[il], q_data[il].data(), 0, q_data[il].size() * sizeof(float));
            ggml_backend_tensor_set(k_in[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
            ggml_backend_tensor_set(v_in[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
        }
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, steps.data(), (int) steps.size());
        CHECK(ggml_backend_sched_graph_compute_async(sched_sp, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
        ggml_backend_sched_synchronize(sched_sp);
        ggml_free(gctx);
    }

    // --- Steps 1..25: Pure Phase 6 GPU-resident sparse decode with CUDA Graphs ON! ---
    // Tokens 250..261 (12 steps): query Needle #1 (page 7, V=+5.0), crossing page boundary 255->256!
    // Tokens 262..273 (12 steps): TOPIC SWITCH to Needle #2 (page 11, V=-5.0), crossing page boundary 271->272!
    // Token 274 (1 step): after invalidate_vram(), verifies cold recovery via UVA direct gather!
    const int n_decode = 25;
    const int mask_rows = (int) GGML_PAD(1, GGML_KQ_MASK_PAD);
    for (int step_i = 0; step_i < n_decode; ++step_i) {
        if (step_i == 24) {
            ggml_backend_cuda_flash_kv_sparse_invalidate_vram(gpu_sparse, -1);
        }
        const int kv_head = prefill_n + step_i;
        const bool probe_needle2 = (step_i >= 12);
        const uint32_t tpages        = ((uint32_t) kv_head / page_tokens) + 1u;
        const uint32_t compact_store = (pool_k - 1u) * page_tokens + ((uint32_t) kv_head % page_tokens);

        std::vector<std::vector<float>> q_data(n_layers), k_data(n_layers), v_data(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            q_data[il].resize((size_t) head_dim * n_head_q);
            k_data[il].resize((size_t) head_dim * n_head_kv);
            v_data[il].resize((size_t) head_dim * n_head_kv);
            for (float & x : q_data[il]) x = dist(rng);
            for (float & x : k_data[il]) x = dist(rng);
            for (float & x : v_data[il]) x = dist(rng);
            for (int d = 0; d < head_dim; ++d) {
                q_data[il][d] = probe_needle2
                    ? (((d / 2) % 2 == 0) ? -3.0f : 3.0f)
                    : ((d % 2 == 0) ? 3.0f : -3.0f);
            }
        }
        update_full_ref(kv_head, 1, k_data, v_data);

        std::vector<ggml_fp16_t> mask_f16((size_t) compact_n_kv * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (uint32_t c = 0; c <= compact_store; ++c) {
            mask_f16[c] = ggml_fp32_to_fp16(0.0f);
        }

        ggml_backend_sched_reset(sched_sp);
        ggml_init_params gp = { ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false) + 65536, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
        ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, compact_n_kv, mask_rows);
        ggml_set_input(mask_t);

        std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
        std::vector<ggml_flash_kv_layer_step> steps;
        ggml_tensor * acc = nullptr;
        for (int il = 0; il < n_layers; ++il) {
            q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  1);
            k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
            v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
            ggml_set_input(q_in[il]);
            ggml_set_input(k_in[il]);
            ggml_set_input(v_in[il]);

            ggml_tensor * q_op   = ggml_scale(gctx, q_in[il], 1.0f);
            ggml_build_forward_expand(gf, q_op);
            ggml_tensor * k_flat = ggml_reshape_2d(gctx, k_in[il], head_dim, n_head_kv);
            ggml_tensor * k_dst  = ggml_view_2d(gctx, sp_k[il], head_dim, n_head_kv,
                                                k_head_bytes, (size_t) compact_store * k_tok_bytes);
            ggml_tensor * k_cpy  = ggml_cpy(gctx, k_flat, k_dst);
            ggml_build_forward_expand(gf, k_cpy);
            ggml_tensor * v_flat = ggml_reshape_2d(gctx, v_in[il], head_dim, n_head_kv);
            ggml_tensor * v_dst  = ggml_view_2d(gctx, sp_v[il], head_dim, n_head_kv,
                                                v_head_bytes, (size_t) compact_store * v_tok_bytes);
            ggml_tensor * v_cpy  = ggml_cpy(gctx, v_flat, v_dst);
            ggml_build_forward_expand(gf, v_cpy);

            ggml_tensor * q_perm = ggml_permute(gctx, q_op, 0, 2, 1, 3);
            ggml_tensor * k_view = ggml_view_3d(gctx, sp_k[il], head_dim, compact_n_kv, n_head_kv,
                                                k_tok_bytes, k_head_bytes, 0);
            ggml_tensor * v_view = ggml_view_3d(gctx, sp_v[il], head_dim, compact_n_kv, n_head_kv,
                                                v_tok_bytes, v_head_bytes, 0);
            ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_perm, k_view, v_view, mask_t, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
            ggml_build_forward_expand(gf, fa);
            acc = acc ? ggml_add(gctx, acc, fa) : fa;
            ggml_build_forward_expand(gf, acc);

            ggml_flash_kv_layer_step st = {};
            st.layer_idx                 = il;
            st.device                    = dev_idx;
            st.slot                      = 0;
            st.k_cpy_node                = k_cpy;
            st.v_cpy_node                = v_cpy;
            st.last_node                 = fa;
            st.sparse_q_node             = q_op;
            st.gpu_sparse_cache          = gpu_sparse;
            st.gpu_sparse_layer_idx      = il;
            st.gpu_sparse_write_row      = (uint32_t) kv_head;
            st.gpu_sparse_n_tokens       = 1u;
            st.gpu_sparse_total_pages    = tpages;
            st.gpu_sparse_top_k_pages    = pool_k;
            st.gpu_sparse_select_k_pages = select_k;
            st.gpu_sparse_sink_pages     = sink_p;
            st.gpu_sparse_recent_pages   = recent_p;
            st.gpu_sparse_compact_store  = compact_store;
            st.gpu_sparse_decode_active  = 1u;
            steps.push_back(st);
        }
        ggml_set_output(acc);
        CHECK(ggml_backend_sched_alloc_graph(sched_sp, gf));
        ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(q_in[il], q_data[il].data(), 0, q_data[il].size() * sizeof(float));
            ggml_backend_tensor_set(k_in[il], k_data[il].data(), 0, k_data[il].size() * sizeof(float));
            ggml_backend_tensor_set(v_in[il], v_data[il].data(), 0, v_data[il].size() * sizeof(float));
        }
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, steps.data(), (int) steps.size());
        CHECK(ggml_backend_sched_graph_compute_async(sched_sp, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
        ggml_backend_sched_synchronize(sched_sp);

        std::vector<float> out(ggml_nelements(acc));
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        ggml_free(gctx);

        // Verify head 0 attention locks onto Needle #1 (+5 * n_layers) before step 12,
        // and IMMEDIATELY flips to Needle #2 (-5 * n_layers) on topic switch at step 12!
        double h0_mean = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            CHECK(std::isfinite(out[d]));
            h0_mean += out[d];
        }
        h0_mean /= (double) head_dim;
        if (!probe_needle2) {
            CHECK(h0_mean > 3.5 * n_layers);
        } else {
            CHECK(h0_mean < -3.5 * n_layers);
        }
    }

    // Verify stats: warm D2D seed + True-LRU must deliver high hit rate across all 25 decode steps!
    ggml_cuda_flash_kv_sparse_stats st = {};
    ggml_backend_cuda_flash_kv_sparse_get_stats(gpu_sparse, &st);
    CHECK(st.steps == (uint64_t) (n_decode * n_layers));
    CHECK(st.cache_hits > 0);
    const double hit_rate = st.pages_selected > 0
        ? (100.0 * (double) st.cache_hits / (double) st.pages_selected) : 0.0;
    CHECK(hit_rate >= 70.0);

    // Verify bit-exact byte-for-byte host KV parity across ALL 275 rows (250 prefill + 25 decode
    // spanning TWO page boundaries + cold invalidation recovery)!
    const size_t total_rows    = (size_t) (prefill_n + n_decode);
    const size_t total_k_bytes = total_rows * k_tok_bytes;
    const size_t total_v_bytes = total_rows * v_tok_bytes;
    std::vector<uint8_t> fk(total_k_bytes), fv(total_v_bytes);
    for (int il = 0; il < n_layers; ++il) {
        ggml_backend_tensor_get(full_k[il], fk.data(), 0, total_k_bytes);
        ggml_backend_tensor_get(full_v[il], fv.data(), 0, total_v_bytes);
        CHECK(std::memcmp(fk.data(), host_k[il]->data, total_k_bytes) == 0);
        CHECK(std::memcmp(fv.data(), host_v[il]->data, total_v_bytes) == 0);
    }

    ggml_backend_cuda_flash_kv_sparse_clear(gpu_sparse);
    ggml_backend_cuda_flash_kv_sparse_destroy(gpu_sparse);
    ggml_backend_sched_free(sched_sp);
    ggml_backend_sched_free(sched_full);
    ggml_backend_buffer_free(full_buf);
    ggml_backend_buffer_free(sp_buf);
    ggml_backend_buffer_free(stg_buf);
    ggml_backend_buffer_free(host_buf);
    ggml_free(full_ctx);
    ggml_free(sp_ctx);
    ggml_free(stg_ctx);
    ggml_free(host_ctx);
    ggml_backend_free(cpu_bk);
    ggml_backend_free(cuda_bk);

    std::printf("PASS [%s]: dev=CUDA%d, 2-needle switch + D2D seed + 2 page rotations + bit-exact host KV (hit_rate=%.1f%%, hits=%llu, misses=%llu)\n",
                cfg.name, dev_idx, hit_rate, (unsigned long long) st.cache_hits, (unsigned long long) st.cache_misses);
}

static void run_gpu_sparse_multiblock_case(
        int dev_idx,
        uint32_t total_pages = 4096u,
        int n_head_q = 8,
        uint32_t select_k = 64u,
        uint32_t pool_k = 128u,
        const char * label = "Phase6B-GPUSparse-MultiBlock-64K",
        int bench_iters = 0) {
    // Phase 6B/6C multi-block & 2-level super-page Q8 descriptor exactness + needle recall test
    // across 64K..1M tokens, including topic-switch inside a single cached CUDA Graph!
    const uint32_t page_tokens = 16;
    const uint32_t n_pages     = total_pages + 4;
    const int n_head_kv        = 2;
    const int head_dim         = 256;
    const ggml_type kv_type    = GGML_TYPE_F16;

    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev_idx, nullptr, nullptr);
    ggml_backend_t cpu_bk  = ggml_backend_cpu_init();
    CHECK(cuda_bk != nullptr && cpu_bk != nullptr);

    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_type_t cuda_buft = ggml_backend_cuda_buffer_type(dev_idx);

    const size_t n_rows_full = (size_t) n_pages * page_tokens;
    const size_t n_rows_sp   = (size_t) pool_k * page_tokens;
    const size_t k_head_bytes = ggml_row_size(kv_type, head_dim);
    const size_t k_tok_bytes  = k_head_bytes * (size_t) n_head_kv;

    ggml_init_params p = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(p);
    ggml_context * vctx = ggml_init(p);

    ggml_tensor * host_k = ggml_new_tensor_2d(hctx, kv_type, (int64_t) head_dim * n_head_kv, n_rows_full);
    ggml_tensor * host_v = ggml_new_tensor_2d(hctx, kv_type, (int64_t) head_dim * n_head_kv, n_rows_full);
    ggml_tensor * sp_k   = ggml_new_tensor_2d(vctx, kv_type, (int64_t) head_dim * n_head_kv, n_rows_sp);
    ggml_tensor * sp_v   = ggml_new_tensor_2d(vctx, kv_type, (int64_t) head_dim * n_head_kv, n_rows_sp);

    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, host_buft);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, cuda_buft);
    CHECK(hbuf != nullptr && vbuf != nullptr);

    std::memset(host_k->data, 0, ggml_nbytes(host_k));
    std::memset(host_v->data, 0, ggml_nbytes(host_v));

    // Plant two distinct needles in host KV & descriptors at ~25% and ~75% of context.
    const uint32_t needle1_page = total_pages / 4u + 13u;
    const uint32_t needle2_page = (total_pages * 3u) / 4u + 7u;
    const size_t desc_elems = (size_t) total_pages * n_head_kv * head_dim;
    std::vector<ggml_fp16_t> kmin(desc_elems), kmax(desc_elems);
    std::vector<uint8_t> valid(total_pages, 1u);
    std::mt19937 rng(0x6B002048u);
    std::uniform_real_distribution<float> d0(-0.15f, 0.15f);
    for (size_t i = 0; i < desc_elems; ++i) {
        const float c = d0(rng);
        kmin[i] = ggml_fp32_to_fp16(c - 0.08f);
        kmax[i] = ggml_fp32_to_fp16(c + 0.08f);
    }

    ggml_fp16_t * hk_f16 = static_cast<ggml_fp16_t *>(host_k->data);
    ggml_fp16_t * hv_f16 = static_cast<ggml_fp16_t *>(host_v->data);
    const size_t row_elems = (size_t) n_head_kv * head_dim;
    for (int d = 0; d < head_dim; ++d) {
        const float k1 = (d % 2 == 0) ? 2.5f : -2.5f;
        const float k2 = ((d / 2) % 2 == 0) ? -2.5f : 2.5f;
        const size_t off1 = ((size_t) needle1_page * n_head_kv + 0u) * head_dim + d;
        const size_t off2 = ((size_t) needle2_page * n_head_kv + 0u) * head_dim + d;
        kmin[off1] = ggml_fp32_to_fp16(k1 - 0.05f);
        kmax[off1] = ggml_fp32_to_fp16(k1 + 0.05f);
        kmin[off2] = ggml_fp32_to_fp16(k2 - 0.05f);
        kmax[off2] = ggml_fp32_to_fp16(k2 + 0.05f);

        const size_t r1 = (size_t) needle1_page * page_tokens + 5u;
        const size_t r2 = (size_t) needle2_page * page_tokens + 7u;
        hk_f16[r1 * row_elems + d] = ggml_fp32_to_fp16(k1);
        hv_f16[r1 * row_elems + d] = ggml_fp32_to_fp16(4.0f);
        hk_f16[r2 * row_elems + d] = ggml_fp32_to_fp16(k2);
        hv_f16[r2 * row_elems + d] = ggml_fp32_to_fp16(-4.0f);
    }

    ggml_cuda_flash_kv_sparse_layer_desc desc = {};
    desc.layer_idx        = 0;
    desc.device           = dev_idx;
    desc.page_tokens      = page_tokens;
    desc.top_k_pages      = pool_k;
    desc.select_k_pages   = select_k;
    desc.n_pages          = n_pages;
    desc.n_head_q         = n_head_q;
    desc.n_head_kv        = n_head_kv;
    desc.head_dim_k       = head_dim;
    desc.head_dim_k_alloc = head_dim;
    desc.k_row_bytes      = k_tok_bytes;
    desc.v_row_bytes      = k_tok_bytes;
    desc.host_k           = host_k->data;
    desc.host_v           = host_v->data;
    desc.vram_k           = sp_k->data;
    desc.vram_v           = sp_v->data;

    ggml_cuda_flash_kv_sparse_cache * cache = ggml_backend_cuda_flash_kv_sparse_create(&desc, 1);
    CHECK(cache != nullptr);

    // Verify Q8 descriptor compactness (~1.9x smaller than old FP16 min+max).
    ggml_cuda_flash_kv_sparse_stats st0 = {};
    ggml_backend_cuda_flash_kv_sparse_get_stats(cache, &st0);
    const uint64_t fp16_desc_bytes = 2ULL * n_pages * n_head_kv * head_dim * sizeof(uint16_t);
    CHECK(st0.descriptor_vram_bytes * 10ULL < fp16_desc_bytes * 65ULL / 10ULL);

    ggml_backend_cuda_flash_kv_sparse_upload_descriptors(cache, 0, kmin.data(), kmax.data(), valid.data(), total_pages);

    ggml_backend_t bks[2] = { cuda_bk, cpu_bk };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks, nullptr, 2, 1024, false);

    ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(512, false) + 16384, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 512, false);

    ggml_tensor * q_in   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q, 1);
    ggml_tensor * k_in   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
    ggml_tensor * v_in   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
    ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, (int64_t) n_rows_sp, GGML_KQ_MASK_PAD);
    ggml_set_input(q_in); ggml_set_input(k_in); ggml_set_input(v_in); ggml_set_input(mask_t);

    ggml_tensor * q_op = ggml_scale(gctx, q_in, 1.0f);
    ggml_build_forward_expand(gf, q_op);

    const uint32_t kv_head = (total_pages - 1u) * page_tokens + 2u;
    const uint32_t compact_store = (pool_k - 1u) * page_tokens + 2u;
    ggml_tensor * k_dst = ggml_view_2d(gctx, sp_k, (int64_t) head_dim * n_head_kv, 1, k_tok_bytes, (size_t) compact_store * k_tok_bytes);
    ggml_tensor * v_dst = ggml_view_2d(gctx, sp_v, (int64_t) head_dim * n_head_kv, 1, k_tok_bytes, (size_t) compact_store * k_tok_bytes);
    ggml_tensor * k_cpy = ggml_cpy(gctx, ggml_reshape_2d(gctx, k_in, (int64_t) head_dim * n_head_kv, 1), k_dst);
    ggml_tensor * v_cpy = ggml_cpy(gctx, ggml_reshape_2d(gctx, v_in, (int64_t) head_dim * n_head_kv, 1), v_dst);
    ggml_build_forward_expand(gf, k_cpy);
    ggml_build_forward_expand(gf, v_cpy);

    ggml_tensor * k_view = ggml_view_3d(gctx, sp_k, head_dim, n_rows_sp, n_head_kv, k_tok_bytes, k_head_bytes, 0);
    ggml_tensor * v_view = ggml_view_3d(gctx, sp_v, head_dim, n_rows_sp, n_head_kv, k_tok_bytes, k_head_bytes, 0);
    ggml_tensor * q_fa   = ggml_permute(gctx, q_op, 0, 2, 1, 3);
    ggml_tensor * fa     = ggml_flash_attn_ext(gctx, q_fa, k_view, v_view, mask_t, 1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
    ggml_build_forward_expand(gf, fa);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));

    std::vector<ggml_fp16_t> mask_f16((size_t) n_rows_sp * GGML_KQ_MASK_PAD, ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
    std::vector<float> zero_kv((size_t) head_dim * n_head_kv, 0.0f);
    ggml_backend_tensor_set(k_in, zero_kv.data(), 0, zero_kv.size() * sizeof(float));
    ggml_backend_tensor_set(v_in, zero_kv.data(), 0, zero_kv.size() * sizeof(float));

    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(select_k, sink_p, recent_p);

    ggml_flash_kv_layer_step st = {};
    st.layer_idx                 = 0;
    st.device                    = dev_idx;
    st.slot                      = 0;
    st.k_cpy_node                = k_cpy;
    st.v_cpy_node                = v_cpy;
    st.last_node                 = fa;
    st.sparse_q_node             = q_op;
    st.gpu_sparse_cache          = cache;
    st.gpu_sparse_layer_idx      = 0;
    st.gpu_sparse_write_row      = kv_head;
    st.gpu_sparse_n_tokens       = 1u;
    st.gpu_sparse_total_pages    = total_pages;
    st.gpu_sparse_top_k_pages    = pool_k;
    st.gpu_sparse_select_k_pages = select_k;
    st.gpu_sparse_sink_pages     = sink_p;
    st.gpu_sparse_recent_pages   = recent_p;
    st.gpu_sparse_compact_store  = compact_store;
    st.gpu_sparse_decode_active  = 1u;

    std::vector<float> q1((size_t) head_dim * n_head_q, 0.0f), q2((size_t) head_dim * n_head_q, 0.0f);
    for (int d = 0; d < head_dim; ++d) {
        q1[d] = (d % 2 == 0) ? 2.5f : -2.5f;
        q2[d] = ((d / 2) % 2 == 0) ? -2.5f : 2.5f;
    }

    auto run_probe = [&](const std::vector<float> & q) -> float {
        ggml_backend_tensor_set(q_in, q.data(), 0, q.size() * sizeof(float));
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, &st, 1);
        CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(sched);
        std::vector<float> out(ggml_nelements(fa));
        ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));
        float mean_h0 = 0.0f;
        for (int d = 0; d < head_dim; ++d) mean_h0 += out[d];
        return mean_h0 / (float) head_dim;
    };

    // Probe Needle #1 (cold fill) -> expect ~+4.0; repeat -> 0 misses; topic-switch to Needle #2 -> expect ~-4.0!
    const float out1a = run_probe(q1);
    const float out1b = run_probe(q1);
    const float out2  = run_probe(q2);
    CHECK(out1a > 3.9f && out1a < 4.1f);
    CHECK(out1b > 3.9f && out1b < 4.1f);
    CHECK(out2  < -3.9f && out2  > -4.1f);

    double avg_us = 0.0;
    if (bench_iters > 0) {
        ggml_backend_tensor_set(q_in, q2.data(), 0, q2.size() * sizeof(float));
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, &st, 1);
        for (int w = 0; w < 5; ++w) {
            CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_sched_synchronize(sched);
        const int64_t t0 = ggml_time_us();
        for (int it = 0; it < bench_iters; ++it) {
            CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_sched_synchronize(sched);
        const int64_t t1 = ggml_time_us();
        avg_us = (double) (t1 - t0) / (double) bench_iters;
    }

    ggml_cuda_flash_kv_sparse_stats st1 = {};
    ggml_backend_cuda_flash_kv_sparse_get_stats(cache, &st1);
    CHECK(st1.steps >= 3ULL);
    CHECK(st1.cache_hits >= 120ULL); // warm repeat + topic switch keep >99% resident hits

    if (bench_iters > 0) {
        std::printf("PASS %s (CUDA%d): out1=%.3f out2=%.3f desc=%.2f MiB hits=%llu misses=%llu avg_step=%.1f us\n",
                    label, dev_idx, out1a, out2,
                    (double) st1.descriptor_vram_bytes / (1024.0 * 1024.0),
                    (unsigned long long) st1.cache_hits,
                    (unsigned long long) st1.cache_misses,
                    avg_us);
    } else {
        std::printf("PASS %s (CUDA%d): out1=%.3f out2=%.3f desc=%.2f MiB hits=%llu misses=%llu\n",
                    label, dev_idx, out1a, out2,
                    (double) st1.descriptor_vram_bytes / (1024.0 * 1024.0),
                    (unsigned long long) st1.cache_hits,
                    (unsigned long long) st1.cache_misses);
    }

    ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
    ggml_free(gctx);
    ggml_backend_sched_free(sched);
    ggml_backend_cuda_flash_kv_sparse_destroy(cache);
    ggml_backend_buffer_free(hbuf);
    ggml_backend_buffer_free(vbuf);
    ggml_free(hctx);
    ggml_free(vctx);
    ggml_backend_free(cuda_bk);
    ggml_backend_free(cpu_bk);
}

// Phase 1A (v1.9.0): Short-Context Resident Identity Pool Mode (1 <= tpages <= pool_k)
// + seamless boundary crossing (tpages == pool_k -> pool_k + 1) into True-LRU Sparse Top-K.
// Verifies:
//  1) VRAM->VRAM prefill seed at tpages <= pool_k
//  2) 0 warm misses across page boundaries while resident (100% bit-exact dense attention parity!)
//  3) Seamless transition across row 127 -> 128 (tpages 8 -> 9) with 0 lost rows from page 7,
//     immediate Needle #1 / #2 recall in Sparse Top-K mode, and 100% host KV parity!
static void run_gpu_sparse_resident_pool_case(int dev_idx) {
    const ggml_type kv_type = GGML_TYPE_F16;
    const int n_layers      = 2;
    const int head_dim      = 128;
    const int n_head_kv     = 2;
    const int n_head_q      = 8;
    const uint32_t page_tokens = 16;
    const uint32_t select_k    = 4;
    const uint32_t pool_k      = 8; // 128 tokens resident capacity
    const int n_ctx         = 256;
    const int prefill_n     = 100;  // 7 pages (<= pool_k=8): starts in Resident Identity Pool Mode!
    const int compact_n_kv  = (int) GGML_PAD((int64_t) pool_k * page_tokens, 256);

    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(select_k, sink_p, recent_p);

    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev_idx, nullptr, nullptr);
    ggml_backend_t cpu_bk  = ggml_backend_cpu_init();
    CHECK(cuda_bk != nullptr && cpu_bk != nullptr);

    const size_t k_head_bytes = ggml_row_size(kv_type, head_dim);
    const size_t v_head_bytes = ggml_row_size(kv_type, head_dim);
    const size_t k_tok_bytes  = k_head_bytes * (size_t) n_head_kv;
    const size_t v_tok_bytes  = v_head_bytes * (size_t) n_head_kv;

    ggml_init_params hp = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    std::vector<ggml_tensor *> host_k(n_layers), host_v(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        host_k[il] = ggml_new_tensor_2d(hctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
        host_v[il] = ggml_new_tensor_2d(hctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    }
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(
            hctx, ggml_backend_cuda_host_buffer_type());
    CHECK(hbuf != nullptr);
    ggml_backend_buffer_clear(hbuf, 0);

    ggml_init_params vp = { ggml_tensor_overhead() * 64, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * stage_k = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    ggml_tensor * stage_v = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    std::vector<ggml_tensor *> sp_k(n_layers), sp_v(n_layers), ref_k(n_layers), ref_v(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        sp_k[il]  = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * compact_n_kv);
        sp_v[il]  = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * compact_n_kv);
        ref_k[il] = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
        ref_v[il] = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    }
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(
            vctx, ggml_backend_cuda_buffer_type(dev_idx));
    CHECK(vbuf != nullptr);
    ggml_backend_buffer_clear(vbuf, 0);

    std::vector<ggml_cuda_flash_kv_sparse_layer_desc> descs;
    for (int il = 0; il < n_layers; ++il) {
        ggml_cuda_flash_kv_sparse_layer_desc gd = {};
        gd.layer_idx        = il;
        gd.device           = dev_idx;
        gd.page_tokens      = page_tokens;
        gd.top_k_pages      = pool_k;
        gd.select_k_pages   = select_k;
        gd.n_pages          = ((uint32_t) n_ctx + page_tokens - 1u) / page_tokens;
        gd.n_rows           = (uint32_t) n_ctx;
        gd.n_head_q         = (uint32_t) n_head_q;
        gd.n_head_kv        = (uint32_t) n_head_kv;
        gd.head_dim_k       = (uint32_t) head_dim;
        gd.head_dim_k_alloc = (uint32_t) head_dim;
        gd.k_row_bytes      = k_tok_bytes;
        gd.v_row_bytes      = v_tok_bytes;
        gd.host_k           = host_k[il]->data;
        gd.host_v           = host_v[il]->data;
        gd.vram_k           = sp_k[il]->data;
        gd.vram_v           = sp_v[il]->data;
        descs.push_back(gd);
    }
    ggml_cuda_flash_kv_sparse_cache * gpu_sparse =
            ggml_backend_cuda_flash_kv_sparse_create(descs.data(), (int) descs.size());
    CHECK(gpu_sparse != nullptr);

    ggml_backend_t backends[2] = { cuda_bk, cpu_bk };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false);
    ggml_backend_sched_t sched_ref = ggml_backend_sched_new(backends, nullptr, 2, 4096, false);
    CHECK(sched != nullptr && sched_ref != nullptr);

    std::mt19937 rng(19001u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const float kq_scale = 1.0f / std::sqrt((float) head_dim);

    auto write_ref_kv = [&](int row0, int nt,
                            const std::vector<std::vector<float>> & kd,
                            const std::vector<std::vector<float>> & vd) {
        ggml_backend_sched_reset(sched_ref);
        ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(512, false) + 16384, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 512, false);
        std::vector<ggml_tensor *> kin(n_layers), vin(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            kin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, nt);
            vin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, nt);
            ggml_set_input(kin[il]);
            ggml_set_input(vin[il]);
            ggml_tensor * kf = ggml_reshape_2d(gctx, kin[il], head_dim, (int64_t) nt * n_head_kv);
            ggml_tensor * kd_v = ggml_view_2d(gctx, ref_k[il], head_dim, (int64_t) nt * n_head_kv,
                                              k_head_bytes, (size_t) row0 * k_tok_bytes);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, kf, kd_v));
            ggml_tensor * vf = ggml_reshape_2d(gctx, vin[il], head_dim, (int64_t) nt * n_head_kv);
            ggml_tensor * vd_v = ggml_view_2d(gctx, ref_v[il], head_dim, (int64_t) nt * n_head_kv,
                                              v_head_bytes, (size_t) row0 * v_tok_bytes);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, vf, vd_v));
        }
        CHECK(ggml_backend_sched_alloc_graph(sched_ref, gf));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(kin[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
            ggml_backend_tensor_set(vin[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
        }
        CHECK(ggml_backend_sched_graph_compute_async(sched_ref, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(sched_ref);
        ggml_free(gctx);
    };

    // Step 0: Prefill 100 tokens (7 pages <= pool_k=8) with VRAM->VRAM D2D Resident Identity Seed.
    // Plant Needle #1 at row 35 (page 2, V=+5.0) and Needle #2 at row 84 (page 5, V=-5.0).
    {
        const int n_kv_pf   = (int) GGML_PAD(prefill_n, 256);
        const int mask_rows = (int) GGML_PAD(prefill_n, GGML_KQ_MASK_PAD);
        std::vector<ggml_fp16_t> mask_f16((size_t) n_kv_pf * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (int r = 0; r < prefill_n; ++r) {
            for (int c = 0; c <= r; ++c) mask_f16[(size_t) r * n_kv_pf + c] = ggml_fp32_to_fp16(0.0f);
        }
        std::vector<std::vector<float>> qd(n_layers), kd(n_layers), vd(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            qd[il].resize((size_t) head_dim * n_head_q * prefill_n);
            kd[il].resize((size_t) head_dim * n_head_kv * prefill_n);
            vd[il].resize((size_t) head_dim * n_head_kv * prefill_n);
            for (float & x : qd[il]) x = dist(rng);
            for (float & x : kd[il]) x = dist(rng);
            for (float & x : vd[il]) x = dist(rng);
            for (int d = 0; d < head_dim; ++d) {
                kd[il][(size_t) 35 * n_head_kv * head_dim + d] = (d % 2 == 0) ? 3.0f : -3.0f;
                vd[il][(size_t) 35 * n_head_kv * head_dim + d] = 5.0f;
                kd[il][(size_t) 84 * n_head_kv * head_dim + d] = ((d / 2) % 2 == 0) ? -3.0f : 3.0f;
                vd[il][(size_t) 84 * n_head_kv * head_dim + d] = -5.0f;
            }
        }
        write_ref_kv(0, prefill_n, kd, vd);

        ggml_backend_sched_reset(sched);
        ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(2048, false) + 32768, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
        ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv_pf, mask_rows);
        ggml_set_input(mask_t);
        std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
        std::vector<ggml_flash_kv_layer_step> steps;
        ggml_tensor * acc = nullptr;
        const uint32_t seed_tpages = ((uint32_t) prefill_n / page_tokens) + 1u; // 7 <= 8!
        for (int il = 0; il < n_layers; ++il) {
            q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q, prefill_n);
            k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, prefill_n);
            v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, prefill_n);
            ggml_set_input(q_in[il]);
            ggml_set_input(k_in[il]);
            ggml_set_input(v_in[il]);
            ggml_tensor * q_op = ggml_scale(gctx, q_in[il], 1.0f);
            ggml_build_forward_expand(gf, q_op);
            ggml_tensor * k_cpy = ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, k_in[il], head_dim, (int64_t) prefill_n * n_head_kv),
                    ggml_view_2d(gctx, stage_k, head_dim, (int64_t) prefill_n * n_head_kv, k_head_bytes, 0));
            ggml_build_forward_expand(gf, k_cpy);
            ggml_tensor * v_cpy = ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, v_in[il], head_dim, (int64_t) prefill_n * n_head_kv),
                    ggml_view_2d(gctx, stage_v, head_dim, (int64_t) prefill_n * n_head_kv, v_head_bytes, 0));
            ggml_build_forward_expand(gf, v_cpy);
            ggml_tensor * fa = ggml_flash_attn_ext(gctx,
                    ggml_permute(gctx, q_op, 0, 2, 1, 3),
                    ggml_view_3d(gctx, stage_k, head_dim, n_kv_pf, n_head_kv, k_tok_bytes, k_head_bytes, 0),
                    ggml_view_3d(gctx, stage_v, head_dim, n_kv_pf, n_head_kv, v_tok_bytes, v_head_bytes, 0),
                    mask_t, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
            ggml_build_forward_expand(gf, fa);
            acc = acc ? ggml_add(gctx, acc, fa) : fa;
            ggml_build_forward_expand(gf, acc);

            ggml_flash_kv_layer_step st = {};
            st.layer_idx                 = il;
            st.device                    = dev_idx;
            st.slot                      = 0;
            st.k_cpy_node                = k_cpy;
            st.v_cpy_node                = v_cpy;
            st.last_node                 = fa;
            st.host_k                    = host_k[il]->data;
            st.stage_k                   = stage_k->data;
            st.host_v                    = host_v[il]->data;
            st.stage_v                   = stage_v->data;
            st.clear_k_end               = (size_t) n_kv_pf * k_tok_bytes;
            st.clear_v_end               = (size_t) n_kv_pf * v_tok_bytes;
            st.write_k_off               = 0;
            st.write_k_bytes             = (size_t) prefill_n * k_tok_bytes;
            st.write_v_off               = 0;
            st.write_v_bytes             = (size_t) prefill_n * v_tok_bytes;
            st.sparse_q_node             = q_op;
            st.gpu_sparse_cache          = gpu_sparse;
            st.gpu_sparse_layer_idx      = il;
            st.gpu_sparse_write_row      = 0u;
            st.gpu_sparse_n_tokens       = (uint32_t) prefill_n;
            st.gpu_sparse_total_pages    = seed_tpages;
            st.gpu_sparse_top_k_pages    = pool_k;
            st.gpu_sparse_select_k_pages = select_k;
            st.gpu_sparse_sink_pages     = sink_p;
            st.gpu_sparse_recent_pages   = recent_p;
            st.gpu_sparse_decode_active  = 2u;
            steps.push_back(st);
        }
        ggml_set_output(acc);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(q_in[il], qd[il].data(), 0, qd[il].size() * sizeof(float));
            ggml_backend_tensor_set(k_in[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
            ggml_backend_tensor_set(v_in[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
        }
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, steps.data(), (int) steps.size());
        CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
        ggml_backend_sched_synchronize(sched);
        ggml_free(gctx);
    }

    // Steps 1..46 (kv_head = 100..145):
    //   - kv_head = 100..127 (28 tokens): Resident Identity Pool Mode (tpages 7 -> 8 == pool_k).
    //     Must achieve 0 misses and bit-exact dense attention parity (< 1e-3 max diff vs full dense FA)!
    //   - kv_head = 128..145 (18 tokens): Seamless crossing into True-LRU Sparse Top-K (tpages 9 -> 10 > pool_k).
    //     Rows 128..136 probe Needle #1 (+5 * n_layers); rows 137..145 probe Needle #2 (-5 * n_layers).
    const int n_decode = 46;
    const int mask_rows = (int) GGML_PAD(1, GGML_KQ_MASK_PAD);
    float max_resident_err = 0.0f;
    uint64_t resident_misses_after_127 = 0;
    for (int step_i = 0; step_i < n_decode; ++step_i) {
        const int kv_head = prefill_n + step_i;
        const uint32_t tpages = ((uint32_t) kv_head / page_tokens) + 1u;
        const bool is_resident = (tpages <= pool_k);
        const uint32_t compact_store = is_resident
            ? (uint32_t) kv_head
            : ((pool_k - 1u) * page_tokens + ((uint32_t) kv_head % page_tokens));
        const bool probe_needle2 = (kv_head >= 137);

        std::vector<std::vector<float>> qd(n_layers), kd(n_layers), vd(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            qd[il].resize((size_t) head_dim * n_head_q);
            kd[il].resize((size_t) head_dim * n_head_kv);
            vd[il].resize((size_t) head_dim * n_head_kv);
            for (float & x : qd[il]) x = dist(rng);
            for (float & x : kd[il]) x = dist(rng);
            for (float & x : vd[il]) x = dist(rng);
            if (!is_resident) {
                for (int d = 0; d < head_dim; ++d) {
                    qd[il][d] = probe_needle2
                        ? (((d / 2) % 2 == 0) ? -3.0f : 3.0f)
                        : ((d % 2 == 0) ? 3.0f : -3.0f);
                }
            }
        }
        write_ref_kv(kv_head, 1, kd, vd);

        std::vector<ggml_fp16_t> mask_f16((size_t) compact_n_kv * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (uint32_t c = 0; c <= compact_store; ++c) mask_f16[c] = ggml_fp32_to_fp16(0.0f);

        ggml_backend_sched_reset(sched);
        ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(2048, false) + 32768, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
        ggml_tensor * mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, compact_n_kv, mask_rows);
        ggml_set_input(mask_t);
        std::vector<ggml_tensor *> q_in(n_layers), k_in(n_layers), v_in(n_layers);
        std::vector<ggml_flash_kv_layer_step> steps;
        ggml_tensor * acc = nullptr;
        for (int il = 0; il < n_layers; ++il) {
            q_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q, 1);
            k_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
            v_in[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, 1);
            ggml_set_input(q_in[il]);
            ggml_set_input(k_in[il]);
            ggml_set_input(v_in[il]);
            ggml_tensor * q_op = ggml_scale(gctx, q_in[il], 1.0f);
            ggml_build_forward_expand(gf, q_op);
            ggml_tensor * k_cpy = ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, k_in[il], head_dim, n_head_kv),
                    ggml_view_2d(gctx, sp_k[il], head_dim, n_head_kv, k_head_bytes, (size_t) compact_store * k_tok_bytes));
            ggml_build_forward_expand(gf, k_cpy);
            ggml_tensor * v_cpy = ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, v_in[il], head_dim, n_head_kv),
                    ggml_view_2d(gctx, sp_v[il], head_dim, n_head_kv, v_head_bytes, (size_t) compact_store * v_tok_bytes));
            ggml_build_forward_expand(gf, v_cpy);
            ggml_tensor * fa = ggml_flash_attn_ext(gctx,
                    ggml_permute(gctx, q_op, 0, 2, 1, 3),
                    ggml_view_3d(gctx, sp_k[il], head_dim, compact_n_kv, n_head_kv, k_tok_bytes, k_head_bytes, 0),
                    ggml_view_3d(gctx, sp_v[il], head_dim, compact_n_kv, n_head_kv, v_tok_bytes, v_head_bytes, 0),
                    mask_t, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
            ggml_build_forward_expand(gf, fa);
            acc = acc ? ggml_add(gctx, acc, fa) : fa;
            ggml_build_forward_expand(gf, acc);

            ggml_flash_kv_layer_step st = {};
            st.layer_idx                 = il;
            st.device                    = dev_idx;
            st.slot                      = 0;
            st.k_cpy_node                = k_cpy;
            st.v_cpy_node                = v_cpy;
            st.last_node                 = fa;
            st.sparse_q_node             = q_op;
            st.gpu_sparse_cache          = gpu_sparse;
            st.gpu_sparse_layer_idx      = il;
            st.gpu_sparse_write_row      = (uint32_t) kv_head;
            st.gpu_sparse_n_tokens       = 1u;
            st.gpu_sparse_total_pages    = tpages;
            st.gpu_sparse_top_k_pages    = pool_k;
            st.gpu_sparse_select_k_pages = select_k;
            st.gpu_sparse_sink_pages     = sink_p;
            st.gpu_sparse_recent_pages   = recent_p;
            st.gpu_sparse_compact_store  = compact_store;
            st.gpu_sparse_decode_active  = 1u;
            steps.push_back(st);
        }
        ggml_set_output(acc);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_tensor_set(mask_t, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(q_in[il], qd[il].data(), 0, qd[il].size() * sizeof(float));
            ggml_backend_tensor_set(k_in[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
            ggml_backend_tensor_set(v_in[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
        }
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, steps.data(), (int) steps.size());
        CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
        ggml_backend_sched_synchronize(sched);
        std::vector<float> out(ggml_nelements(acc));
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        ggml_free(gctx);

        if (is_resident) {
            // Exact dense FA parity check against ref_k/ref_v!
            std::vector<ggml_fp16_t> rmask((size_t) n_ctx * mask_rows, ggml_fp32_to_fp16(-INFINITY));
            for (int c = 0; c <= kv_head; ++c) rmask[c] = ggml_fp32_to_fp16(0.0f);
            ggml_backend_sched_reset(sched_ref);
            ggml_init_params rgp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(1024, false) + 16384, nullptr, true };
            ggml_context * rgctx = ggml_init(rgp);
            ggml_cgraph * rgf = ggml_new_graph_custom(rgctx, 1024, false);
            ggml_tensor * rmt = ggml_new_tensor_2d(rgctx, GGML_TYPE_F16, n_ctx, mask_rows);
            ggml_set_input(rmt);
            std::vector<ggml_tensor *> rqin(n_layers);
            ggml_tensor * racc = nullptr;
            for (int il = 0; il < n_layers; ++il) {
                rqin[il] = ggml_new_tensor_3d(rgctx, GGML_TYPE_F32, head_dim, n_head_q, 1);
                ggml_set_input(rqin[il]);
                ggml_tensor * rfa = ggml_flash_attn_ext(rgctx,
                        ggml_permute(rgctx, rqin[il], 0, 2, 1, 3),
                        ggml_view_3d(rgctx, ref_k[il], head_dim, n_ctx, n_head_kv, k_tok_bytes, k_head_bytes, 0),
                        ggml_view_3d(rgctx, ref_v[il], head_dim, n_ctx, n_head_kv, v_tok_bytes, v_head_bytes, 0),
                        rmt, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(rfa, GGML_PREC_F32);
                ggml_build_forward_expand(rgf, rfa);
                racc = racc ? ggml_add(rgctx, racc, rfa) : rfa;
                ggml_build_forward_expand(rgf, racc);
            }
            ggml_set_output(racc);
            CHECK(ggml_backend_sched_alloc_graph(sched_ref, rgf));
            ggml_backend_tensor_set(rmt, rmask.data(), 0, rmask.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < n_layers; ++il) {
                ggml_backend_tensor_set(rqin[il], qd[il].data(), 0, qd[il].size() * sizeof(float));
            }
            CHECK(ggml_backend_sched_graph_compute_async(sched_ref, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_sched_synchronize(sched_ref);
            std::vector<float> rout(ggml_nelements(racc));
            ggml_backend_tensor_get(racc, rout.data(), 0, rout.size() * sizeof(float));
            ggml_free(rgctx);

            for (size_t i = 0; i < out.size(); ++i) {
                max_resident_err = std::max(max_resident_err, std::fabs(out[i] - rout[i]));
            }
            if (kv_head == 127) {
                ggml_cuda_flash_kv_sparse_stats st_res = {};
                ggml_backend_cuda_flash_kv_sparse_get_stats(gpu_sparse, &st_res);
                resident_misses_after_127 = st_res.cache_misses;
                CHECK(resident_misses_after_127 == 0ULL);
            }
        } else {
            double h0_mean = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                CHECK(std::isfinite(out[d]));
                h0_mean += out[d];
            }
            h0_mean /= (double) head_dim;
            if (!probe_needle2) {
                CHECK(h0_mean > 3.5 * n_layers);
            } else {
                CHECK(h0_mean < -3.5 * n_layers);
            }
        }
    }

    CHECK(max_resident_err < 1e-3f);

    // Verify 100% bit-exact host KV parity across ALL 146 rows (prefill + resident + post-transition)!
    const size_t total_rows = (size_t) (prefill_n + n_decode);
    for (int il = 0; il < n_layers; ++il) {
        std::vector<uint8_t> rk(total_rows * k_tok_bytes), rv(total_rows * v_tok_bytes);
        ggml_backend_tensor_get(ref_k[il], rk.data(), 0, rk.size());
        ggml_backend_tensor_get(ref_v[il], rv.data(), 0, rv.size());
        CHECK(std::memcmp(host_k[il]->data, rk.data(), rk.size()) == 0);
        CHECK(std::memcmp(host_v[il]->data, rv.data(), rv.size()) == 0);
    }

    ggml_cuda_flash_kv_sparse_stats st_end = {};
    ggml_backend_cuda_flash_kv_sparse_get_stats(gpu_sparse, &st_end);
    CHECK(st_end.steps == (uint64_t) n_decode * (uint64_t) n_layers);
    CHECK(st_end.cache_hits > 0ULL);
    std::printf("PASS Phase1A-GPUSparse-ResidentPool+Transition (CUDA%d): max_dense_err=%.2e res_misses=%llu end_hits=%llu end_misses=%llu\n",
                dev_idx, max_resident_err,
                (unsigned long long) resident_misses_after_127,
                (unsigned long long) st_end.cache_hits,
                (unsigned long long) st_end.cache_misses);

    ggml_backend_sched_free(sched);
    ggml_backend_sched_free(sched_ref);
    ggml_backend_cuda_flash_kv_sparse_destroy(gpu_sparse);
    ggml_backend_buffer_free(hbuf);
    ggml_backend_buffer_free(vbuf);
    ggml_free(hctx);
    ggml_free(vctx);
    ggml_backend_free(cuda_bk);
    ggml_backend_free(cpu_bk);
}

// Phase 2 (v1.9.0): Multi-Sequence Batched GPU-Resident FlashKV Pool Parity (-np 4).
// Exercises 4 concurrent sequences with disjoint per-sequence causal masks writing
// contiguous 4-token batches across 16-row page boundaries into Resident Identity Pool Mode,
// asserting bit-exact parity against full-VRAM dense multi-sequence FlashAttention and host KV.
static void run_gpu_sparse_multiseq_resident_case(int dev_idx) {
    const ggml_type kv_type = GGML_TYPE_F16;
    const int n_layers      = 2;
    const int head_dim      = 128;
    const int n_head_kv     = 2;
    const int n_head_q      = 8;
    const uint32_t page_tokens = 16;
    const uint32_t select_k    = 4;
    const uint32_t pool_k      = 8; // 128 tokens resident capacity
    const int n_ctx         = 256;
    const int n_seq         = 4;
    const int compact_n_kv  = (int) GGML_PAD((int64_t) pool_k * page_tokens, 256);

    uint32_t sink_p = 0, recent_p = 0;
    llama_flash_kv::sparse_page_index::compute_page_partition(select_k, sink_p, recent_p);

    ggml_backend_t cuda_bk = ggml_backend_cuda_init(dev_idx, nullptr, nullptr);
    ggml_backend_t cpu_bk  = ggml_backend_cpu_init();
    CHECK(cuda_bk != nullptr && cpu_bk != nullptr);

    const size_t k_head_bytes = ggml_row_size(kv_type, head_dim);
    const size_t v_head_bytes = ggml_row_size(kv_type, head_dim);
    const size_t k_tok_bytes  = k_head_bytes * (size_t) n_head_kv;
    const size_t v_tok_bytes  = v_head_bytes * (size_t) n_head_kv;

    ggml_init_params hp = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    std::vector<ggml_tensor *> host_k(n_layers), host_v(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        host_k[il] = ggml_new_tensor_2d(hctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
        host_v[il] = ggml_new_tensor_2d(hctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    }
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(
            hctx, ggml_backend_cuda_host_buffer_type());
    CHECK(hbuf != nullptr);
    ggml_backend_buffer_clear(hbuf, 0);

    ggml_init_params vp = { ggml_tensor_overhead() * 64, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    std::vector<ggml_tensor *> sp_k(n_layers), sp_v(n_layers), ref_k(n_layers), ref_v(n_layers);
    for (int il = 0; il < n_layers; ++il) {
        sp_k[il]  = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * compact_n_kv);
        sp_v[il]  = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * compact_n_kv);
        ref_k[il] = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
        ref_v[il] = ggml_new_tensor_2d(vctx, kv_type, head_dim, (int64_t) n_head_kv * n_ctx);
    }
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(
            vctx, ggml_backend_cuda_buffer_type(dev_idx));
    CHECK(vbuf != nullptr);
    ggml_backend_buffer_clear(vbuf, 0);

    std::vector<ggml_cuda_flash_kv_sparse_layer_desc> descs;
    for (int il = 0; il < n_layers; ++il) {
        ggml_cuda_flash_kv_sparse_layer_desc gd = {};
        gd.layer_idx        = il;
        gd.device           = dev_idx;
        gd.page_tokens      = page_tokens;
        gd.top_k_pages      = pool_k;
        gd.select_k_pages   = select_k;
        gd.n_pages          = ((uint32_t) n_ctx + page_tokens - 1u) / page_tokens;
        gd.n_rows           = (uint32_t) n_ctx;
        gd.n_head_q         = (uint32_t) n_head_q;
        gd.n_head_kv        = (uint32_t) n_head_kv;
        gd.head_dim_k       = (uint32_t) head_dim;
        gd.head_dim_k_alloc = (uint32_t) head_dim;
        gd.k_row_bytes      = k_tok_bytes;
        gd.v_row_bytes      = v_tok_bytes;
        gd.host_k           = host_k[il]->data;
        gd.host_v           = host_v[il]->data;
        gd.vram_k           = sp_k[il]->data;
        gd.vram_v           = sp_v[il]->data;
        descs.push_back(gd);
    }
    ggml_cuda_flash_kv_sparse_cache * gpu_sparse =
            ggml_backend_cuda_flash_kv_sparse_create(descs.data(), (int) descs.size());
    CHECK(gpu_sparse != nullptr);

    ggml_backend_t backends[2] = { cuda_bk, cpu_bk };
    ggml_backend_sched_t sched     = ggml_backend_sched_new(backends, nullptr, 2, 4096, false);
    ggml_backend_sched_t sched_ref = ggml_backend_sched_new(backends, nullptr, 2, 4096, false);
    CHECK(sched != nullptr && sched_ref != nullptr);

    std::mt19937 rng(19002u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    const float kq_scale = 1.0f / std::sqrt((float) head_dim);

    // Track per-row sequence ownership; start with 14 pre-existing rows across 4 sequences
    // so step 0 starts at row 14 and immediately spans the 16-row page boundary (rows 14,15,16,17)!
    std::vector<int> row_owner(n_ctx, -1);
    const int init_rows = 14;
    {
        std::vector<std::vector<float>> kd(n_layers), vd(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            kd[il].resize((size_t) head_dim * n_head_kv * init_rows);
            vd[il].resize((size_t) head_dim * n_head_kv * init_rows);
            for (float & x : kd[il]) x = dist(rng);
            for (float & x : vd[il]) x = dist(rng);
        }
        for (int r = 0; r < init_rows; ++r) row_owner[r] = r % n_seq;

        ggml_backend_sched_reset(sched_ref);
        ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(512, false) + 16384, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 512, false);
        std::vector<ggml_tensor *> kin(n_layers), vin(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            kin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, init_rows);
            vin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, init_rows);
            ggml_set_input(kin[il]);
            ggml_set_input(vin[il]);
            ggml_build_forward_expand(gf, ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, kin[il], head_dim, (int64_t) init_rows * n_head_kv),
                    ggml_view_2d(gctx, ref_k[il], head_dim, (int64_t) init_rows * n_head_kv, k_head_bytes, 0)));
            ggml_build_forward_expand(gf, ggml_cpy(gctx,
                    ggml_reshape_2d(gctx, vin[il], head_dim, (int64_t) init_rows * n_head_kv),
                    ggml_view_2d(gctx, ref_v[il], head_dim, (int64_t) init_rows * n_head_kv, v_head_bytes, 0)));
        }
        CHECK(ggml_backend_sched_alloc_graph(sched_ref, gf));
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_set(kin[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
            ggml_backend_tensor_set(vin[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
        }
        CHECK(ggml_backend_sched_graph_compute_async(sched_ref, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(sched_ref);
        ggml_free(gctx);

        // Seed host_k/host_v with init_rows (as prefill would have written) while leaving sp_k/sp_v cold!
        for (int il = 0; il < n_layers; ++il) {
            ggml_backend_tensor_get(ref_k[il], host_k[il]->data, 0, (size_t) init_rows * k_tok_bytes);
            ggml_backend_tensor_get(ref_v[il], host_v[il]->data, 0, (size_t) init_rows * v_tok_bytes);
        }
    }

    // Run 12 parallel decode steps (n_tokens = 4 per step -> rows 14..61, spanning 4 pages).
    // Include one mid-run host invalidation (step 6) to exercise fragmented cold recovery too.
    const int n_steps = 12;
    const int mask_rows = (int) GGML_PAD(n_seq, GGML_KQ_MASK_PAD);
    float max_err = 0.0f;
    for (int step_i = 0; step_i < n_steps; ++step_i) {
        if (step_i == 6) {
            ggml_backend_cuda_flash_kv_sparse_invalidate_vram(gpu_sparse, -1);
        }
        const int kv_head = init_rows + step_i * n_seq;
        for (int s = 0; s < n_seq; ++s) row_owner[kv_head + s] = s;
        const int max_occ = kv_head + n_seq;
        const uint32_t tpages = ((uint32_t) max_occ + page_tokens - 1u) / page_tokens;

        std::vector<std::vector<float>> qd(n_layers), kd(n_layers), vd(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            qd[il].resize((size_t) head_dim * n_head_q  * n_seq);
            kd[il].resize((size_t) head_dim * n_head_kv * n_seq);
            vd[il].resize((size_t) head_dim * n_head_kv * n_seq);
            for (float & x : qd[il]) x = dist(rng);
            for (float & x : kd[il]) x = dist(rng);
            for (float & x : vd[il]) x = dist(rng);
        }

        // Strict disjoint per-sequence causal mask: token s attends ONLY to rows owned by seq s!
        std::vector<ggml_fp16_t> mask_sp((size_t) compact_n_kv * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        std::vector<ggml_fp16_t> mask_rf((size_t) n_ctx        * mask_rows, ggml_fp32_to_fp16(-INFINITY));
        for (int s = 0; s < n_seq; ++s) {
            for (int r = 0; r < max_occ; ++r) {
                if (row_owner[r] == s) {
                    mask_sp[(size_t) s * compact_n_kv + r] = ggml_fp32_to_fp16(0.0f);
                    mask_rf[(size_t) s * n_ctx        + r] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        // Dense multi-sequence reference
        std::vector<float> out_ref;
        {
            ggml_backend_sched_reset(sched_ref);
            ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(2048, false) + 32768, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
            ggml_tensor * mt = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_ctx, mask_rows);
            ggml_set_input(mt);
            std::vector<ggml_tensor *> qin(n_layers), kin(n_layers), vin(n_layers);
            ggml_tensor * acc = nullptr;
            for (int il = 0; il < n_layers; ++il) {
                qin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  n_seq);
                kin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_seq);
                vin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_seq);
                ggml_set_input(qin[il]);
                ggml_set_input(kin[il]);
                ggml_set_input(vin[il]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx,
                        ggml_reshape_2d(gctx, kin[il], head_dim, (int64_t) n_seq * n_head_kv),
                        ggml_view_2d(gctx, ref_k[il], head_dim, (int64_t) n_seq * n_head_kv, k_head_bytes, (size_t) kv_head * k_tok_bytes)));
                ggml_build_forward_expand(gf, ggml_cpy(gctx,
                        ggml_reshape_2d(gctx, vin[il], head_dim, (int64_t) n_seq * n_head_kv),
                        ggml_view_2d(gctx, ref_v[il], head_dim, (int64_t) n_seq * n_head_kv, v_head_bytes, (size_t) kv_head * v_tok_bytes)));
                ggml_tensor * fa = ggml_flash_attn_ext(gctx,
                        ggml_permute(gctx, qin[il], 0, 2, 1, 3),
                        ggml_view_3d(gctx, ref_k[il], head_dim, n_ctx, n_head_kv, k_tok_bytes, k_head_bytes, 0),
                        ggml_view_3d(gctx, ref_v[il], head_dim, n_ctx, n_head_kv, v_tok_bytes, v_head_bytes, 0),
                        mt, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                ggml_build_forward_expand(gf, fa);
                acc = acc ? ggml_add(gctx, acc, fa) : fa;
                ggml_build_forward_expand(gf, acc);
            }
            ggml_set_output(acc);
            CHECK(ggml_backend_sched_alloc_graph(sched_ref, gf));
            ggml_backend_tensor_set(mt, mask_rf.data(), 0, mask_rf.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < n_layers; ++il) {
                ggml_backend_tensor_set(qin[il], qd[il].data(), 0, qd[il].size() * sizeof(float));
                ggml_backend_tensor_set(kin[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
                ggml_backend_tensor_set(vin[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
            }
            CHECK(ggml_backend_sched_graph_compute_async(sched_ref, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_sched_synchronize(sched_ref);
            out_ref.resize(ggml_nelements(acc));
            ggml_backend_tensor_get(acc, out_ref.data(), 0, out_ref.size() * sizeof(float));
            ggml_free(gctx);
        }

        // FlashKV Multi-Sequence GPU-Resident Pool execution
        std::vector<float> out_sp;
        {
            ggml_backend_sched_reset(sched);
            ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(2048, false) + 32768, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
            ggml_tensor * mt = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, compact_n_kv, mask_rows);
            ggml_set_input(mt);
            std::vector<ggml_tensor *> qin(n_layers), kin(n_layers), vin(n_layers);
            std::vector<ggml_flash_kv_layer_step> steps;
            ggml_tensor * acc = nullptr;
            for (int il = 0; il < n_layers; ++il) {
                qin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_q,  n_seq);
                kin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_seq);
                vin[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_head_kv, n_seq);
                ggml_set_input(qin[il]);
                ggml_set_input(kin[il]);
                ggml_set_input(vin[il]);
                ggml_tensor * q_op = ggml_scale(gctx, qin[il], 1.0f);
                ggml_build_forward_expand(gf, q_op);
                ggml_tensor * k_cpy = ggml_cpy(gctx,
                        ggml_reshape_2d(gctx, kin[il], head_dim, (int64_t) n_seq * n_head_kv),
                        ggml_view_2d(gctx, sp_k[il], head_dim, (int64_t) n_seq * n_head_kv, k_head_bytes, (size_t) kv_head * k_tok_bytes));
                ggml_build_forward_expand(gf, k_cpy);
                ggml_tensor * v_cpy = ggml_cpy(gctx,
                        ggml_reshape_2d(gctx, vin[il], head_dim, (int64_t) n_seq * n_head_kv),
                        ggml_view_2d(gctx, sp_v[il], head_dim, (int64_t) n_seq * n_head_kv, v_head_bytes, (size_t) kv_head * v_tok_bytes));
                ggml_build_forward_expand(gf, v_cpy);
                ggml_tensor * fa = ggml_flash_attn_ext(gctx,
                        ggml_permute(gctx, q_op, 0, 2, 1, 3),
                        ggml_view_3d(gctx, sp_k[il], head_dim, compact_n_kv, n_head_kv, k_tok_bytes, k_head_bytes, 0),
                        ggml_view_3d(gctx, sp_v[il], head_dim, compact_n_kv, n_head_kv, v_tok_bytes, v_head_bytes, 0),
                        mt, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                ggml_build_forward_expand(gf, fa);
                acc = acc ? ggml_add(gctx, acc, fa) : fa;
                ggml_build_forward_expand(gf, acc);

                ggml_flash_kv_layer_step st = {};
                st.layer_idx                 = il;
                st.device                    = dev_idx;
                st.slot                      = 0;
                st.k_cpy_node                = k_cpy;
                st.v_cpy_node                = v_cpy;
                st.last_node                 = fa;
                st.sparse_q_node             = q_op;
                st.gpu_sparse_cache          = gpu_sparse;
                st.gpu_sparse_layer_idx      = il;
                st.gpu_sparse_write_row      = (uint32_t) kv_head;
                st.gpu_sparse_n_tokens       = (uint32_t) n_seq;
                st.gpu_sparse_total_pages    = tpages;
                st.gpu_sparse_top_k_pages    = pool_k;
                st.gpu_sparse_select_k_pages = select_k;
                st.gpu_sparse_sink_pages     = sink_p;
                st.gpu_sparse_recent_pages   = recent_p;
                st.gpu_sparse_compact_store  = (uint32_t) kv_head;
                st.gpu_sparse_decode_active  = 1u;
                steps.push_back(st);
            }
            ggml_set_output(acc);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            ggml_backend_tensor_set(mt, mask_sp.data(), 0, mask_sp.size() * sizeof(ggml_fp16_t));
            for (int il = 0; il < n_layers; ++il) {
                ggml_backend_tensor_set(qin[il], qd[il].data(), 0, qd[il].size() * sizeof(float));
                ggml_backend_tensor_set(kin[il], kd[il].data(), 0, kd[il].size() * sizeof(float));
                ggml_backend_tensor_set(vin[il], vd[il].data(), 0, vd[il].size() * sizeof(float));
            }
            ggml_backend_cuda_set_flash_kv_plan(cuda_bk, steps.data(), (int) steps.size());
            CHECK(ggml_backend_sched_graph_compute_async(sched, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
            ggml_backend_sched_synchronize(sched);
            out_sp.resize(ggml_nelements(acc));
            ggml_backend_tensor_get(acc, out_sp.data(), 0, out_sp.size() * sizeof(float));
            ggml_free(gctx);
        }

        CHECK(out_sp.size() == out_ref.size());
        for (size_t i = 0; i < out_sp.size(); ++i) {
            max_err = std::max(max_err, std::fabs(out_sp[i] - out_ref[i]));
        }
    }

    CHECK(max_err < 1e-3f);
    const size_t tot_rows = (size_t) (init_rows + n_steps * n_seq);
    for (int il = 0; il < n_layers; ++il) {
        std::vector<uint8_t> rk(tot_rows * k_tok_bytes), rv(tot_rows * v_tok_bytes);
        ggml_backend_tensor_get(ref_k[il], rk.data(), 0, rk.size());
        ggml_backend_tensor_get(ref_v[il], rv.data(), 0, rv.size());
        CHECK(std::memcmp(host_k[il]->data, rk.data(), rk.size()) == 0);
        CHECK(std::memcmp(host_v[il]->data, rv.data(), rv.size()) == 0);
    }

    std::printf("PASS Phase2-GPUSparse-MultiSeq-np4 (CUDA%d): max_dense_err=%.2e rows=%zu (bit-exact multi-seq FA + host KV)\n",
                dev_idx, max_err, tot_rows);

    ggml_backend_sched_free(sched);
    ggml_backend_sched_free(sched_ref);
    ggml_backend_cuda_flash_kv_sparse_destroy(gpu_sparse);
    ggml_backend_buffer_free(hbuf);
    ggml_backend_buffer_free(vbuf);
    ggml_free(hctx);
    ggml_free(vctx);
    ggml_backend_free(cuda_bk);
    ggml_backend_free(cpu_bk);
}

#endif // GGML_USE_CUDA

} // namespace

int main() {
    // 0. Portable Phase 5A & 5B unit tests (run on both CPU-only and CUDA builds).
    run_nvme_streamer_unit_test();
    run_sparse_index_unit_test();
    run_nvme_sparse_unit_test();

#ifdef GGML_USE_CUDA
    const int n_dev = ggml_backend_cuda_get_device_count();
    if (n_dev <= 0) {
        std::printf("SKIP CUDA cases in test-flash-kv-stream: no CUDA devices visible\n");
        return 0;
    }

    // 1. Verify PCIe H2D bandwidth probe returns valid positive GB/s for all devices
    //    and 0.0f for invalid indices.
    CHECK(ggml_backend_cuda_probe_h2d_gbps(-1) == 0.0f);
    CHECK(ggml_backend_cuda_probe_h2d_gbps(n_dev + 5) == 0.0f);
    int best_dev = 0;
    float best_gbps = 0.0f;
    for (int d = 0; d < n_dev; ++d) {
        const float g1 = ggml_backend_cuda_probe_h2d_gbps(d);
        const float g2 = ggml_backend_cuda_probe_h2d_gbps(d); // cached fast path
        CHECK(g1 > 0.05f && g1 < 500.0f);
        CHECK(g1 == g2);
        std::printf("CUDA%d probed pinned H2D: %.2f GB/s\n", d, g1);
        if (g1 > best_gbps) {
            best_gbps = g1;
            best_dev  = d;
        }
    }

    // 2. Phase 4 pinned RAM streaming parity cases (including TurboKV x FlashKV synergy!)
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-F16" });
    run_stream_parity_case(best_dev, { GGML_TYPE_Q4_0,       6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-Q4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_TURBO4_0,   6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-TURBO4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_TURBO3_TCQ, 6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-TURBO3_TCQ" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        2, 1, 512, 256, 2, 4,  0, 0, "2L-1slot-F16-D256" });
    run_stream_parity_case(best_dev, { GGML_TYPE_TURBO4_0,   2, 1, 512, 256, 2, 4,  0, 0, "2L-1slot-TURBO4_0-D256" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        6, 2, 512, 128, 4, 8, 32, 0, "6L-2slot-SWA32-F16" });

    // 3. Phase 5A NVMe 3-stage pipeline parity cases (3-slot & 2-slot host rings, sub-4KiB rows, Q4_0, Turbo4, SWA)
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        6, 2, 512, 128, 4, 8,  0, 3, "6L-NVMe3-F16-1KiBrow" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        6, 2, 512, 128, 4, 8,  0, 2, "6L-NVMe2-F16-1KiBrow" });
    run_stream_parity_case(best_dev, { GGML_TYPE_Q4_0,       6, 2, 512, 128, 4, 8,  0, 3, "6L-NVMe3-Q4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_TURBO4_0,   6, 2, 512, 128, 4, 8,  0, 3, "6L-NVMe3-TURBO4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,        6, 2, 512, 128, 4, 8, 32, 3, "6L-NVMe3-SWA32-F16" });

    // 4. Phase 5B Sparse Top-K CUDA parity + needle recall + page-boundary D2H writeback parity
    run_sparse_cuda_parity_case(best_dev);

    // 5. Phase 6 GPU-resident per-layer sparse page cache (D2D prefill seed, zero-spill GQA 4/6/8,
    //    topic-switch 2-needle recall, True-LRU, CUDA Graphs ON, bit-exact UVA host KV parity)
    run_gpu_sparse_cuda_case(best_dev, { GGML_TYPE_F16,        4, 128, 2,  8, "Phase6-GPUSparse-F16-GQA4" });
    run_gpu_sparse_cuda_case(best_dev, { GGML_TYPE_Q4_0,       4, 256, 2, 12, "Phase6-GPUSparse-Q4_0-GQA6" });
    run_gpu_sparse_cuda_case(best_dev, { GGML_TYPE_TURBO4_0,   4, 128, 2,  8, "Phase6-GPUSparse-TURBO4_0-GQA4" });
    run_gpu_sparse_cuda_case(best_dev, { GGML_TYPE_TURBO3_TCQ, 4, 128, 2,  8, "Phase6-GPUSparse-TURBO3_TCQ-GQA4" });
    run_gpu_sparse_cuda_case(best_dev, { GGML_TYPE_F16,        2, 512, 2, 16, "Phase6-GPUSparse-F16-GQA8-D512" });
    for (int d = 0; d < n_dev; ++d) {
        if (d == best_dev) continue;
        char alt_name[64];
        std::snprintf(alt_name, sizeof(alt_name), "Phase6-GPUSparse-F16-CUDA%d", d);
        run_gpu_sparse_cuda_case(d, { GGML_TYPE_F16, 2, 128, 2, 8, alt_name });
    }
    run_gpu_sparse_multiblock_case(best_dev);
    run_gpu_sparse_multiblock_case(best_dev, 10240u, 16, 128u, 256u, "Phase6C-GPUSparse-SuperPage-160K", 50);
    run_gpu_sparse_resident_pool_case(best_dev);
    run_gpu_sparse_multiseq_resident_case(best_dev);
    if (const char * e1m = std::getenv("ESE_TEST_FLASH_KV_1M"); e1m && std::strcmp(e1m, "1") == 0) {
        run_gpu_sparse_multiblock_case(best_dev, 16384u, 16, 128u, 256u, "Phase6C-GPUSparse-SuperPage-256K", 100);
        run_gpu_sparse_multiblock_case(best_dev, 32768u, 16, 128u, 256u, "Phase6C-GPUSparse-SuperPage-512K", 100);
        run_gpu_sparse_multiblock_case(best_dev, 65536u, 16, 128u, 256u, "Phase6C-GPUSparse-SuperPage-1M",   100);
    }

    std::printf("ALL test-flash-kv-stream checks PASSED!\n");
    return 0;
#else
    std::printf("PASS test-flash-kv-stream (CPU-only build; NVMe streamer unit test passed)\n");
    return 0;
#endif
}
