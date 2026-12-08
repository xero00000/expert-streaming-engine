#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-flash-kv-stream.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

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
    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(str_kv_ctx, host_buft);
    ggml_backend_buffer_t stg_buf  = ggml_backend_buft_alloc_buffer(dev_buft, (size_t) tc.n_slots * slot_stride);
    CHECK(ref_buf && host_buf && stg_buf);
    ggml_backend_buffer_clear(ref_buf, 0);
    ggml_backend_buffer_clear(host_buf, 0);
    // Deliberately poison staging buffer with non-zero bytes (0xFF = F16 NaN!) to verify
    // our clear_k_end / clear_v_end logic prevents NaN poisoning in FA padding rows!
    ggml_backend_buffer_clear(stg_buf, 0xFF);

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
                ggml_backend_cuda_set_flash_kv_plan(cuda_bk, plan_steps.data(), (int) plan_steps.size());
            }
            const ggml_status status = ggml_backend_sched_graph_compute_async(sched, gf);
            if (streamed) {
                ggml_backend_cuda_set_flash_kv_plan(cuda_bk, nullptr, 0);
            }
            CHECK(status == GGML_STATUS_SUCCESS);

            ggml_backend_sched_synchronize(sched);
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

    // Verify authoritative host KV matches all-VRAM reference KV byte-for-byte across all layers!
    const size_t written_k_bytes = 130u * k_tok_bytes;
    const size_t written_v_bytes = 130u * v_tok_bytes;
    std::vector<uint8_t> tmp_k(written_k_bytes), tmp_v(written_v_bytes);
    for (int il = 0; il < tc.n_layers; ++il) {
        ggml_backend_tensor_get(ref_k[il], tmp_k.data(), 0, written_k_bytes);
        ggml_backend_tensor_get(ref_v[il], tmp_v.data(), 0, written_v_bytes);
        CHECK(std::memcmp(tmp_k.data(), host_k[il]->data, written_k_bytes) == 0);
        CHECK(std::memcmp(tmp_v.data(), host_v[il]->data, written_v_bytes) == 0);
    }

    ggml_backend_sched_free(sched_ref);
    ggml_backend_sched_free(sched_str);
    ggml_backend_buffer_free(stg_buf);
    ggml_backend_buffer_free(host_buf);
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
#ifdef GGML_USE_CUDA
    const int n_dev = ggml_backend_cuda_get_device_count();
    if (n_dev <= 0) {
        std::printf("SKIP test-flash-kv-stream: no CUDA devices visible\n");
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

    // 2. Test 2-slot ping-pong F16 KV across 6 layers
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8,  0, "6L-2slot-F16" });
    // 3. Test 2-slot ping-pong Q4_0 KV across 6 layers (quantized KV + FlashAttention!)
    run_stream_parity_case(best_dev, { GGML_TYPE_Q4_0, 6, 2, 512, 128, 4, 8,  0, "6L-2slot-Q4_0" });
    // 4. Test 1-slot streaming (2-layer GPU mode) with F16 KV
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  2, 1, 512, 256, 2, 4,  0, "2L-1slot-F16-D256" });
    // 5. Test SWA-windowed H2D offset (n_swa = 32 with poisoned staging buffer!)
    run_stream_parity_case(best_dev, { GGML_TYPE_F16,  6, 2, 512, 128, 4, 8, 32, "6L-2slot-SWA32-F16" });

    std::printf("ALL test-flash-kv-stream checks PASSED!\n");
    return 0;
#else
    std::printf("PASS test-flash-kv-stream (CPU-only build; CUDA streaming disabled cleanly)\n");
    return 0;
#endif
}
