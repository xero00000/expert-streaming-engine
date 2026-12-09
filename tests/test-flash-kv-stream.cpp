#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-flash-kv-stream.h"
#include "llama-flash-kv-nvme-stream.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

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

#endif // GGML_USE_CUDA

} // namespace

int main() {
    // 0. Portable Phase 5A NVMe live streamer unit test (runs on both CPU-only and CUDA builds).
    run_nvme_streamer_unit_test();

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

    // 2. Phase 4 pinned RAM streaming parity cases
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-F16" });
    run_stream_parity_case(best_dev, { GGML_TYPE_Q4_0, 6, 2, 512, 128, 4, 8,  0, 0, "6L-2slot-Q4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  2, 1, 512, 256, 2, 4,  0, 0, "2L-1slot-F16-D256" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8, 32, 0, "6L-2slot-SWA32-F16" });

    // 3. Phase 5A NVMe 3-stage pipeline parity cases (3-slot & 2-slot host rings, sub-4KiB rows, Q4_0, SWA)
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8,  0, 3, "6L-NVMe3-F16-1KiBrow" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8,  0, 2, "6L-NVMe2-F16-1KiBrow" });
    run_stream_parity_case(best_dev, { GGML_TYPE_Q4_0, 6, 2, 512, 128, 4, 8,  0, 3, "6L-NVMe3-Q4_0" });
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8, 32, 3, "6L-NVMe3-SWA32-F16" });

    std::printf("ALL test-flash-kv-stream checks PASSED!\n");
    return 0;
#else
    std::printf("PASS test-flash-kv-stream (CPU-only build; NVMe streamer unit test passed)\n");
    return 0;
#endif
}
