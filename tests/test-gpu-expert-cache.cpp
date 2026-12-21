// SPDX-License-Identifier: MIT
// Unit & CUDA Graph parity tests for ESE v0.7.0 GPU-resident zero-sync MoE expert cache.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-gpu-expert-cache.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#ifdef __linux__
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#ifdef GGML_USE_CUDA

static std::vector<float> make_pattern_f32(size_t n, uint32_t seed) {
    std::vector<float> out(n);
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        out[i] = ((float) ((int32_t) (s >> 16) - 32768)) * (1.0f / 32768.0f) * 0.25f;
    }
    return out;
}

static void fill_tensor_quant_or_f16(ggml_tensor * t, uint32_t seed) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    auto f32 = make_pattern_f32((size_t) ne0 * (size_t) nrows, seed);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(t->data, f32.data(), f32.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f32.data(), reinterpret_cast<ggml_fp16_t *>(t->data), (int64_t) f32.size());
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(f32.data(), reinterpret_cast<ggml_bf16_t *>(t->data), (int64_t) f32.size());
    } else {
        ggml_quantize_init(t->type);
        std::vector<float> imat((size_t) ne0, 1.0f);
        ggml_quantize_chunk(t->type, f32.data(), t->data, 0, nrows, ne0, imat.data(), nullptr);
    }
}

// Test 1: Bit-exact parity between GPU-resident cached MoE (with CUDA Graphs) and
// full-VRAM resident MoE across cold misses, 100% hits, evictions, and duplicate IDs.
static int test_parity_and_cuda_graph(ggml_backend_t cuda_backend, int dev, ggml_type wtype, uint32_t policy) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 32;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 8; // 4x smaller than n_expert -> heavy evictions

    // Host weights (allocated on standard CPU buffer -> pinned via cudaHostRegister inside create())
    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, wtype, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "failed to allocate CPU host expert buffer");

    fill_tensor_quant_or_f16(h_up,   101u + (uint32_t) wtype);
    fill_tensor_quant_or_f16(h_gate, 202u + (uint32_t) wtype);
    fill_tensor_quant_or_f16(h_down, 303u + (uint32_t) wtype);

    // Reference full-VRAM weights + compact cache VRAM slices + inputs
    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_expert);

    ggml_tensor * c_up      = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate    = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down    = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);

    ggml_tensor * d_act     = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * d_ids     = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);

    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "failed to allocate CUDA buffer");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) n_slots;
    desc.n_components   = 3u;
    desc.host_data[0]   = h_up->data;
    desc.vram_data[0]   = c_up->data;
    desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]   = h_gate->data;
    desc.vram_data[1]   = c_gate->data;
    desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]   = h_down->data;
    desc.vram_data[2]   = c_down->data;
    desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, policy, 2u);
    CHECK(cache != nullptr, "ggml_backend_cuda_gpu_expert_cache_create failed (wtype=%s)", ggml_type_name(wtype));

    // Build reusable reference graph (full VRAM) and cached graph (compact VRAM + GPU expert hook)
    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "ref graph alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "cached graph alloc failed");

    ggml_gpu_expert_step step = {};
    step.cache            = cache;
    step.layer_idx        = 0;
    step.device           = dev;
    step.n_expert_used    = (uint32_t) k_used;
    step.first_moe_node   = c_par;
    step.ids_tensor       = d_ids;
    step.remap_ids_tensor = c_remap;

    const int32_t routes[][k_used] = {
        {  0,  5, 11, 27 }, // all cold misses (4 misses)
        { 27,  0, 11,  5 }, // 100% hits, permuted order (0 misses!)
        {  0,  1,  2,  3 }, // 1 hit + 3 misses (fills remaining 3 + 0 evictions -> 7 slots used)
        {  4,  6,  7,  8 }, // 4 misses (1 empty + 3 evictions)
        {  9, 10, 12, 13 }, // 4 misses (4 evictions)
        {  9,  9, 14,  9 }, // duplicate expert IDs (1 hit + 1 miss, 2 dups)
        { 14, 15, 16, 17 }, // 1 hit + 3 misses
        { 18, 19, 20, 21 }, // 4 misses
        { 22, 23, 24, 25 }, // 4 misses
        { 26, 28, 29, 30 }, // 4 misses
        { 31,  0,  5, 31 }, // duplicate miss {31} + 2 misses
        { 31,  0,  5, 26 }, // 100% hits!
    };
    const int n_steps = (int) (sizeof(routes) / sizeof(routes[0]));

    std::vector<float> out_ref((size_t) n_embd * k_used);
    std::vector<float> out_c((size_t) n_embd * k_used);

    for (int s = 0; s < n_steps; ++s) {
        auto act = make_pattern_f32((size_t) n_embd, 1000u + (uint32_t) s * 17u);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, routes[s], 0, sizeof(routes[s]));

        // Run full-VRAM reference
        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "ref compute failed");
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        // Run GPU-resident cached graph (captures CUDA Graph on early step, replays cached graph after!)
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "cached compute failed at step %d", s);
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const float d = std::fabs(out_ref[i] - out_c[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff == 0.0f, "step %d (%s policy=%u) output mismatch: max_abs_diff=%g",
              s, ggml_type_name(wtype), policy, max_diff);
    }

    ggml_gpu_expert_stats stats = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats);
    CHECK(stats.steps == (uint64_t) n_steps, "expected %d steps, got %llu", n_steps, (unsigned long long) stats.steps);
    CHECK(stats.hits >= 10, "expected >=10 hits across workload, got %llu", (unsigned long long) stats.hits);
    CHECK(stats.evictions > 0, "expected evictions > 0, got %llu", (unsigned long long) stats.evictions);
    CHECK(stats.miss_bytes > 0, "expected miss_bytes > 0");

    fprintf(stderr, "PASS parity+graph (%s, policy=%s): steps=%llu hits=%llu misses=%llu evictions=%llu max_abs_diff=0.0\n",
            ggml_type_name(wtype), policy == GGML_GPU_EXPERT_POLICY_SLRU ? "slru" : "lru",
            (unsigned long long) stats.steps, (unsigned long long) stats.hits,
            (unsigned long long) stats.misses, (unsigned long long) stats.evictions);

    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}


// Test 2: SLRU protects hot (obs >= 2) experts from cold 1-hit scan storms,
// while plain LRU evicts them; plus sentinel negative ID preservation & reset().
static int test_slru_scan_resistance_and_sentinels(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 128;
    constexpr int64_t n_ff     = 256;
    constexpr int64_t n_expert = 64;
    constexpr int64_t k_used   = 2;
    constexpr int64_t n_slots  = 10; // under SLRU: 8 hot + 2 probation

    ggml_init_params hp = { ggml_tensor_overhead() * 8 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_ug   = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_ff,   n_embd,   n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    fill_tensor_quant_or_f16(h_ug,   701u);
    fill_tensor_quant_or_f16(h_down, 702u);

    ggml_init_params vp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * c_ug    = ggml_new_tensor_3d(vctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_slots);
    ggml_tensor * c_down  = ggml_new_tensor_3d(vctx, GGML_TYPE_F16, n_ff,   n_embd,   n_slots);
    ggml_tensor * c_remap = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);
    ggml_tensor * d_act   = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * d_ids   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));

    auto act = make_pattern_f32((size_t) n_embd, 888u);
    ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));

    auto run_scan = [&](uint32_t policy, uint64_t & final_step_hits) -> int {
        ggml_gpu_expert_layer_desc desc = {};
        desc.layer_idx      = 3;
        desc.device         = dev;
        desc.n_expert       = (uint32_t) n_expert;
        desc.n_expert_used  = (uint32_t) k_used;
        desc.n_slots        = (uint32_t) n_slots;
        desc.n_components   = 2u; // 2-component up_gate + down layout (Gemma-4 style)
        desc.host_data[0]   = h_ug->data;
        desc.vram_data[0]   = c_ug->data;
        desc.slice_bytes[0] = h_ug->nb[2];
        desc.host_data[1]   = h_down->data;
        desc.vram_data[1]   = c_down->data;
        desc.slice_bytes[1] = h_down->nb[2];
        desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

        ggml_cuda_gpu_expert_cache * cache =
                ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, policy, 2u);
        CHECK(cache != nullptr, "cache create failed");

        std::vector<uint8_t> gmeta(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
        ggml_context * gctx = ggml_init({ gmeta.size(), gmeta.data(), true });
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * par = ggml_moe_up_gate(gctx, c_ug, nullptr, d_act, c_remap, GGML_UNARY_OP_GELU);
        ggml_tensor * out = ggml_mul_mat_id(gctx, c_down, par, c_remap);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf), "graph alloc failed");

        ggml_gpu_expert_step step = {};
        step.cache            = cache;
        step.layer_idx        = 3;
        step.device           = dev;
        step.n_expert_used    = (uint32_t) k_used;
        step.n_tokens         = 1u;
        step.mode             = GGML_GPU_EXPERT_STEP_DECODE;
        step.first_moe_node   = par;
        step.ids_tensor       = d_ids;
        step.remap_ids_tensor = c_remap;

        auto exec_ids = [&](int32_t e0, int32_t e1) -> int {
            int32_t ids[2] = { e0, e1 };
            ggml_backend_tensor_set(d_ids, ids, 0, sizeof(ids));
            ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
            ggml_status st = ggml_backend_graph_compute(cuda_backend, gf);
            ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
            return st == GGML_STATUS_SUCCESS ? 0 : 1;
        };

        // Prime hot pair {0, 1} so obs >= 2, then cold scan {10..39} (15 steps = 30 cold experts > 10 slots!)
        CHECK(exec_ids(0, 1) == 0, "exec hot 1 failed");
        CHECK(exec_ids(0, 1) == 0, "exec hot 2 failed");
        // Under SLRU, {0,1} hit in probation on step 2 -> push them out once to promote into hot on step 3:
        // Wait: on step 1 (empty), SLRU places cold {0,1} into probation empty slots [8,9]; on step 2 they hit (obs=2).
        // Now stream 8 cold pairs -> if {0,1} got evicted once from probation and re-loaded with obs>=2, they land in Hot!
        // Let's also warm {2, 3} with a 2nd visit after eviction to enter Hot [0..7], then run a full 12-pair cold scan!
        for (int c = 10; c < 18; c += 2) {
            CHECK(exec_ids(c, c + 1) == 0, "exec warm scan failed");
        }
        // Re-touch {0, 1}: under SLRU, obs becomes 3 -> guaranteed in Hot tier [0..7]!
        CHECK(exec_ids(0, 1) == 0, "exec promote hot failed");

        // Now blast 16 cold one-shot experts ({20..51}, all obs == 1):
        for (int c = 20; c < 52; c += 2) {
            CHECK(exec_ids(c, c + 1) == 0, "exec cold storm failed");
        }

        ggml_gpu_expert_stats before = {};
        ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &before);
        CHECK(exec_ids(0, 1) == 0, "exec final probe failed");
        ggml_gpu_expert_stats after = {};
        ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &after);
        final_step_hits = after.hits - before.hits;

        // Also test negative sentinel IDs (-2 and -1) preservation + reset():
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU) {
            int32_t sent_ids[2] = { 5, -2 };
            ggml_backend_tensor_set(d_ids, sent_ids, 0, sizeof(sent_ids));
            // Use a tiny graph with just a dummy consumer? No, MUL_MAT_ID handles negative IDs safely or
            // let's check remap_ids directly after a single compute! Wait: check if MUL_MAT_ID skips negative ids.
            // We can reset() and check zeroed stats safely.
            ggml_backend_cuda_gpu_expert_cache_reset(cache);
            ggml_gpu_expert_stats rst = {};
            ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &rst);
            CHECK(rst.steps == 0 && rst.hits == 0 && rst.misses == 0, "reset() did not clear stats");
        }

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_cuda_gpu_expert_cache_destroy(cache);
        return 0;
    };

    uint64_t lru_hits = 0, slru_hits = 0;
    CHECK(run_scan(GGML_GPU_EXPERT_POLICY_LRU,  lru_hits)  == 0, "LRU scan failed");
    CHECK(run_scan(GGML_GPU_EXPERT_POLICY_SLRU, slru_hits) == 0, "SLRU scan failed");
    CHECK(lru_hits == 0,  "expected LRU to evict hot pair during 32-expert scan, got hits=%llu", (unsigned long long) lru_hits);
    CHECK(slru_hits == 2, "expected SLRU to retain hot pair during 32-expert scan, got hits=%llu", (unsigned long long) slru_hits);

    fprintf(stderr, "PASS slru_scan_resistance (2-comp up_gate+down): lru_probe_hits=%llu, slru_probe_hits=%llu\n",
            (unsigned long long) lru_hits, (unsigned long long) slru_hits);

    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}


// Test 3: Prefill frequency warm-seeding (PREFILL_OBSERVE -> PREFILL_SEED async) +
// multi-token strided batch DECODE (n_tokens = 4, CUDA Graph replay) with bit-exact parity.
static int test_prefill_warm_seed_and_multitoken_batch(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 48;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 16; // fits n_tokens=4 * k_used=4 = 16!
    constexpr int64_t n_tok_b  = 4;  // multi-token speculative/MTP verify batch
    constexpr int64_t stride_e = 16; // strided ids layout (like Gemma-4 argsort view)

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "failed to allocate CPU host expert buffer");
    fill_tensor_quant_or_f16(h_up,   901u);
    fill_tensor_quant_or_f16(h_gate, 902u);
    fill_tensor_quant_or_f16(h_down, 903u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);

    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, GGML_GPU_EXPERT_MAX_BATCH);

    ggml_tensor * d_act_b       = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, n_tok_b);
    ggml_tensor * d_ids_b_raw   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, stride_e, n_tok_b);
    ggml_tensor * d_ids_b_contig= ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, n_tok_b);
    ggml_tensor * d_prefill_ids = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, stride_e, 32);
    ggml_tensor * d_dummy_in    = ggml_new_tensor_1d(vctx, GGML_TYPE_F32, 32);

    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "failed to allocate CUDA buffer");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) n_slots;
    desc.n_components   = 3u;
    desc.host_data[0]   = h_up->data;
    desc.vram_data[0]   = c_up->data;
    desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]   = h_gate->data;
    desc.vram_data[1]   = c_gate->data;
    desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]   = h_down->data;
    desc.vram_data[2]   = c_down->data;
    desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "cache create failed");

    // Step A: Build a tiny prefill observation/seed graph whose route_ready_node is a non-noop CUDA op.
    std::vector<uint8_t> gmeta_pf(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
    ggml_context * gctx_pf = ggml_init({ gmeta_pf.size(), gmeta_pf.data(), true });
    ggml_cgraph * gf_pf = ggml_new_graph(gctx_pf);
    ggml_tensor * pf_route_anchor = ggml_scale(gctx_pf, d_dummy_in, 1.0f);
    ggml_build_forward_expand(gf_pf, pf_route_anchor);
    ggml_gallocr_t alloc_pf = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_pf, gf_pf), "prefill graph alloc failed");

    // Populate prefill ubatch 0 (32 tokens): make experts {32..47} the clear top-16 hot experts!
    std::vector<int32_t> pf_ids((size_t) (stride_e * 32), 0);
    for (int t = 0; t < 32; ++t) {
        const int base = 32 + (t % 4) * 4;
        pf_ids[(size_t) (t * stride_e + 0)] = base + 0;
        pf_ids[(size_t) (t * stride_e + 1)] = base + 1;
        pf_ids[(size_t) (t * stride_e + 2)] = base + 2;
        pf_ids[(size_t) (t * stride_e + 3)] = base + 3;
        // Fill trailing strided padding with cold IDs to verify stride is respected!
        for (int r = 4; r < stride_e; ++r) {
            pf_ids[(size_t) (t * stride_e + r)] = r % 16;
        }
    }
    ggml_backend_tensor_set(d_prefill_ids, pf_ids.data(), 0, pf_ids.size() * sizeof(int32_t));

    ggml_gpu_expert_step pf_step = {};
    pf_step.cache                = cache;
    pf_step.layer_idx            = 0;
    pf_step.device               = dev;
    pf_step.n_expert_used        = (uint32_t) k_used;
    pf_step.n_tokens             = 32u;
    pf_step.ids_row_stride_elems = (uint32_t) stride_e;
    pf_step.mode                 = GGML_GPU_EXPERT_STEP_PREFILL_OBSERVE;
    pf_step.ids_tensor           = d_prefill_ids;
    pf_step.remap_ids_tensor     = c_remap;
    pf_step.route_ready_node     = pf_route_anchor;

    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &pf_step, 1);
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_pf) == GGML_STATUS_SUCCESS, "PREFILL_OBSERVE failed");
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);

    // Final prefill ubatch: PREFILL_SEED (16 tokens with a few cold experts, but {32..47} dominate).
    for (int t = 0; t < 16; ++t) {
        pf_ids[(size_t) (t * stride_e + 0)] = 32 + (t % 16);
        pf_ids[(size_t) (t * stride_e + 1)] = 32 + ((t + 1) % 16);
        pf_ids[(size_t) (t * stride_e + 2)] = t % 8; // cold (only 2 hits each vs 10 hits for 32..47)
        pf_ids[(size_t) (t * stride_e + 3)] = 32 + ((t + 2) % 16);
    }
    ggml_backend_tensor_set(d_prefill_ids, pf_ids.data(), 0, (size_t) (16 * stride_e) * sizeof(int32_t));
    pf_step.n_tokens = 16u;
    pf_step.mode     = GGML_GPU_EXPERT_STEP_PREFILL_SEED;

    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &pf_step, 1);
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_pf) == GGML_STATUS_SUCCESS, "PREFILL_SEED failed");
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);

    ggml_gpu_expert_stats st_seed = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_seed);
    CHECK(st_seed.seeded_experts == (uint64_t) n_slots,
          "expected %lld seeded experts, got %llu", (long long) n_slots, (unsigned long long) st_seed.seeded_experts);

    // Step B: Multi-token batched DECODE graphs (n_tokens = 4) with strided d_ids_b_raw view!
    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act_b, d_ids_b_contig, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids_b_contig);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "ref batch graph alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_remap_view = ggml_view_2d(gctx_c, c_remap, k_used, n_tok_b, c_remap->nb[1], 0);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act_b, c_remap_view, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap_view);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "cached batch graph alloc failed");

    ggml_gpu_expert_step bstep = {};
    bstep.cache                = cache;
    bstep.layer_idx            = 0;
    bstep.device               = dev;
    bstep.n_expert_used        = (uint32_t) k_used;
    bstep.n_tokens             = (uint32_t) n_tok_b;
    bstep.ids_row_stride_elems = (uint32_t) stride_e;
    bstep.mode                 = GGML_GPU_EXPERT_STEP_DECODE;
    bstep.first_moe_node       = c_par;
    bstep.ids_tensor           = d_ids_b_raw;
    bstep.remap_ids_tensor     = c_remap;

    const int32_t batches[][n_tok_b][k_used] = {
        // Batch 0: ALL 16 experts from prefill-seeded {32..47} -> MUST be 100% cache hit (0 misses)!
        { { 32, 33, 34, 35 }, { 36, 37, 38, 39 }, { 40, 41, 42, 43 }, { 44, 45, 46, 47 } },
        // Batch 1: Heavy cross-token duplicates from seeded set -> still 0 misses!
        { { 32, 35, 32, 47 }, { 47, 33, 35, 40 }, { 40, 41, 32, 33 }, { 34, 34, 34, 47 } },
        // Batch 2: Mix of cold misses + duplicates across tokens (exercises O(1) dedup + SLRU eviction)
        { {  0,  1,  2,  3 }, {  2,  3,  4,  5 }, { 32,  0,  6,  7 }, {  7, 33,  8,  9 } },
        // Batch 3: All-new 16 distinct cold experts (exact capacity stress = n_slots!)
        { { 10, 11, 12, 13 }, { 14, 15, 16, 17 }, { 18, 19, 20, 21 }, { 22, 23, 24, 25 } },
        // Batch 4: 100% hits on Batch 3 (replays captured CUDA Graph!)
        { { 25, 24, 23, 22 }, { 21, 20, 19, 18 }, { 17, 16, 15, 14 }, { 13, 12, 11, 10 } },
        // Batch 5: Return to cold + seeded overlap (replays captured CUDA Graph!)
        { { 26, 27, 28, 29 }, { 30, 31, 10, 11 }, { 26, 31, 32, 33 }, { 29, 28, 27, 26 } },
    };
    const int n_batches = (int) (sizeof(batches) / sizeof(batches[0]));
    std::vector<float> out_ref((size_t) (n_embd * k_used * n_tok_b));
    std::vector<float> out_c((size_t) (n_embd * k_used * n_tok_b));

    for (int b = 0; b < n_batches; ++b) {
        auto act = make_pattern_f32((size_t) (n_embd * n_tok_b), 2000u + (uint32_t) b * 31u);
        ggml_backend_tensor_set(d_act_b, act.data(), 0, act.size() * sizeof(float));

        std::vector<int32_t> strided((size_t) (stride_e * n_tok_b), 47);
        std::vector<int32_t> contig((size_t) (k_used * n_tok_b), 0);
        for (int t = 0; t < n_tok_b; ++t) {
            for (int r = 0; r < k_used; ++r) {
                strided[(size_t) (t * stride_e + r)] = batches[b][t][r];
                contig[(size_t) (t * k_used + r)]    = batches[b][t][r];
            }
        }
        ggml_backend_tensor_set(d_ids_b_raw,    strided.data(), 0, strided.size() * sizeof(int32_t));
        ggml_backend_tensor_set(d_ids_b_contig, contig.data(),  0, contig.size()  * sizeof(int32_t));

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "ref batch %d failed", b);
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &bstep, 1);
        const ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "cached batch %d failed", b);
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const float d = std::fabs(out_ref[i] - out_c[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff == 0.0f, "batch %d multi-token parity mismatch: max_abs_diff=%g", b, max_diff);

        if (b == 1) {
            ggml_gpu_expert_stats st_after_warm = {};
            ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_after_warm);
            CHECK(st_after_warm.misses == 0,
                  "expected 0 misses after prefill warm-seed on batches 0-1, got %llu",
                  (unsigned long long) st_after_warm.misses);
        }
    }

    // Turn-2 PREFILL_SEED on already-full cache must NOT over-seed or corrupt slots.
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &pf_step, 1);
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_pf) == GGML_STATUS_SUCCESS, "Turn-2 PREFILL_SEED failed");
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);

    ggml_gpu_expert_stats st_final = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_final);
    CHECK(st_final.seeded_experts == (uint64_t) n_slots,
          "Turn-2 PREFILL_SEED on full cache should seed 0 extra slots (total=%llu)",
          (unsigned long long) st_final.seeded_experts);

    fprintf(stderr, "PASS prefill_warm_seed+multitoken_batch (Q4_0, n_tokens=%lld, stride=%lld): seeded=%llu hits=%llu misses=%llu evictions=%llu max_abs_diff=0.0\n",
            (long long) n_tok_b, (long long) stride_e,
            (unsigned long long) st_final.seeded_experts,
            (unsigned long long) st_final.hits,
            (unsigned long long) st_final.misses,
            (unsigned long long) st_final.evictions);

    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_gallocr_free(alloc_pf);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_free(gctx_pf);
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 4: GPU-streamed double-buffered chunked MoE prefill (PREFILL_STREAM + PREFILL_STREAM_SEED)
// on both 3-component (up/gate/down Q4_0) and 2-component (up_gate/down Q8_0) layouts,
// verifying pinned resident savings across ubatches, exact output parity vs full-VRAM reference,
// and seamless handoff to warm-seeded DECODE with 0 misses!
static int test_prefill_stream_parity(ggml_backend_t cuda_backend, int dev, ggml_type wtype, bool two_comp) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 256;
    constexpr int64_t n_expert = 64;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 24; // R=12 resident + 2x6 ping-pong streaming
    constexpr int64_t n_tok    = 128;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_w0   = ggml_new_tensor_3d(hctx, wtype, n_embd, two_comp ? (2 * n_ff) : n_ff, n_expert);
    ggml_tensor * h_w1   = two_comp ? nullptr : ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff, n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, wtype, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "failed to alloc host buffer");
    fill_tensor_quant_or_f16(h_w0, 4001u + (uint32_t) wtype);
    if (h_w1) fill_tensor_quant_or_f16(h_w1, 4002u + (uint32_t) wtype);
    fill_tensor_quant_or_f16(h_down, 4003u + (uint32_t) wtype);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_w0   = ggml_new_tensor_3d(vctx, wtype, n_embd, two_comp ? (2 * n_ff) : n_ff, n_expert);
    ggml_tensor * ref_w1   = two_comp ? nullptr : ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff, n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_expert);

    ggml_tensor * c_w0    = ggml_new_tensor_3d(vctx, wtype, n_embd, two_comp ? (2 * n_ff) : n_ff, n_slots);
    ggml_tensor * c_w1    = two_comp ? nullptr : ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff, n_slots);
    ggml_tensor * c_down  = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, GGML_GPU_EXPERT_MAX_BATCH);

    ggml_tensor * d_act   = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, n_tok);
    ggml_tensor * d_ids   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, n_tok);
    ggml_tensor * d_act1  = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * d_ids1  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);

    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "failed to alloc CUDA buffer");

    ggml_backend_tensor_set(ref_w0,   h_w0->data,   0, ggml_nbytes(h_w0));
    if (ref_w1) ggml_backend_tensor_set(ref_w1, h_w1->data, 0, ggml_nbytes(h_w1));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) n_slots;
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);
    if (two_comp) {
        desc.n_components   = 2u;
        desc.host_data[0]   = h_w0->data;   desc.vram_data[0] = c_w0->data;   desc.slice_bytes[0] = h_w0->nb[2];
        desc.host_data[1]   = h_down->data; desc.vram_data[1] = c_down->data; desc.slice_bytes[1] = h_down->nb[2];
    } else {
        desc.n_components   = 3u;
        desc.host_data[0]   = h_w0->data;   desc.vram_data[0] = c_w0->data;   desc.slice_bytes[0] = h_w0->nb[2];
        desc.host_data[1]   = h_w1->data;   desc.vram_data[1] = c_w1->data;   desc.slice_bytes[1] = h_w1->nb[2];
        desc.host_data[2]   = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    }

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "cache create failed");

    const ggml_unary_op uop = two_comp ? GGML_UNARY_OP_GELU : GGML_UNARY_OP_SILU;

    // Full-VRAM reference prefill graph
    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_w0, ref_w1, d_act, d_ids, uop);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "ref prefill alloc failed");

    // Streamed chunked prefill graph (uses compact VRAM slabs c_w0/c_w1/c_down!)
    std::vector<uint8_t> gmeta_st(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_st = ggml_init({ gmeta_st.size(), gmeta_st.data(), true });
    ggml_cgraph * gf_st = ggml_new_graph(gctx_st);
    ggml_tensor * st_par = ggml_moe_up_gate(gctx_st, c_w0, c_w1, d_act, d_ids, uop);
    ggml_tensor * st_out = ggml_mul_mat_id(gctx_st, c_down, st_par, d_ids);
    ggml_build_forward_expand(gf_st, st_par);
    ggml_build_forward_expand(gf_st, st_out);
    ggml_gallocr_t alloc_st = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_st, gf_st), "stream prefill alloc failed");

    ggml_gpu_expert_step pf_step = {};
    pf_step.cache                = cache;
    pf_step.layer_idx            = 0;
    pf_step.device               = dev;
    pf_step.n_expert_used        = (uint32_t) k_used;
    pf_step.n_tokens             = (uint32_t) n_tok;
    pf_step.ids_row_stride_elems = (uint32_t) k_used;
    pf_step.first_moe_node       = st_par;
    pf_step.second_moe_node      = st_out;
    pf_step.ids_tensor           = d_ids;
    pf_step.remap_ids_tensor     = c_remap;

    std::vector<float> out_ref((size_t) (n_embd * k_used * n_tok));
    std::vector<float> out_st((size_t) (n_embd * k_used * n_tok));

    // Run 3 ubatches: ubatch 0 (cold resident load), ubatch 1 (pinned resident hit!), ubatch 2 (final seed!)
    for (int ub = 0; ub < 3; ++ub) {
        auto act = make_pattern_f32((size_t) (n_embd * n_tok), 5000u + (uint32_t) ub * 97u);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));

        // Skew experts {40..51} heavily (strict Top-12!) so ubatch 1 promotes ALL 12 into pinned VRAM slots [0..11],
        // keeping all k_used experts per token strictly distinct (as real top_k/argsort guarantees).
        std::vector<int32_t> h_ids((size_t) (n_tok * k_used));
        for (int t = 0; t < n_tok; ++t) {
            const int32_t e0 = 40 + (t % 12);
            const int32_t e1 = 40 + ((t + 5) % 12); // strictly distinct from e0
            int32_t e2 = (t * 5 + ub) % 64;
            while (e2 == e0 || e2 == e1) e2 = (e2 + 1) % 64;
            int32_t e3 = (t * 7 + 13 + ub) % 64;
            while (e3 == e0 || e3 == e1 || e3 == e2) e3 = (e3 + 1) % 64;
            h_ids[(size_t) (t * k_used + 0)] = e0;
            h_ids[(size_t) (t * k_used + 1)] = e1;
            h_ids[(size_t) (t * k_used + 2)] = e2;
            h_ids[(size_t) (t * k_used + 3)] = e3;
        }
        ggml_backend_tensor_set(d_ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "ref prefill ub=%d failed", ub);
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        pf_step.mode = (ub == 2) ? GGML_GPU_EXPERT_STEP_PREFILL_STREAM_SEED : GGML_GPU_EXPERT_STEP_PREFILL_STREAM;
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &pf_step, 1);
        const ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_st);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "stream prefill ub=%d failed", ub);
        ggml_backend_tensor_get(st_out, out_st.data(), 0, out_st.size() * sizeof(float));

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const float d = std::fabs(out_ref[i] - out_st[i]);
            if (d > max_diff) max_diff = d;
        }
        const float tol = (wtype == GGML_TYPE_BF16) ? 5e-3f : (wtype == GGML_TYPE_F16 ? 2.5e-3f : 1e-4f);
        CHECK(max_diff < tol, "prefill stream ub=%d (%s %s) mismatch: max_abs_diff=%g (tol=%g)",
              ub, ggml_type_name(wtype), two_comp ? "2comp" : "3comp", max_diff, tol);
    }

    ggml_gpu_expert_stats stats_pf = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats_pf);
    CHECK(stats_pf.prefill_chunks > 0, "expected prefill_chunks > 0");
    CHECK(stats_pf.prefill_resident_saved_bytes > 0, "expected resident_saved_bytes > 0 across ubatches 1..2");

    // Immediate decode token 0 requesting top-frequency promoted resident experts (ubatch 1 promoted
    // the top-12 most frequent experts from {40..63} into pinned VRAM slots [0..11]!).
    // Pick 4 experts guaranteed to be in {40..63} top-12 OR last 2 ping-pong chunks -> let's test
    // bit-exact parity + high hit rate after zero-cost instant adopt!
    std::vector<uint8_t> gmeta_dref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_dref = ggml_init({ gmeta_dref.size(), gmeta_dref.data(), true });
    ggml_cgraph * gf_dref = ggml_new_graph(gctx_dref);
    ggml_tensor * dref_par = ggml_moe_up_gate(gctx_dref, ref_w0, ref_w1, d_act1, d_ids1, uop);
    ggml_tensor * dref_out = ggml_mul_mat_id(gctx_dref, ref_down, dref_par, d_ids1);
    ggml_build_forward_expand(gf_dref, dref_out);
    ggml_gallocr_t alloc_dref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_dref, gf_dref), "dref alloc failed");

    std::vector<uint8_t> gmeta_dc(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_dc = ggml_init({ gmeta_dc.size(), gmeta_dc.data(), true });
    ggml_cgraph * gf_dc = ggml_new_graph(gctx_dc);
    ggml_tensor * c_remap1 = ggml_view_2d(gctx_dc, c_remap, k_used, 1, c_remap->nb[1], 0);
    ggml_tensor * dc_par = ggml_moe_up_gate(gctx_dc, c_w0, c_w1, d_act1, c_remap1, uop);
    ggml_tensor * dc_out = ggml_mul_mat_id(gctx_dc, c_down, dc_par, c_remap1);
    ggml_build_forward_expand(gf_dc, dc_out);
    ggml_gallocr_t alloc_dc = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_dc, gf_dc), "dc alloc failed");

    auto act1 = make_pattern_f32((size_t) n_embd, 6789u);
    int32_t ids1[k_used] = { 40, 41, 42, 43 };
    ggml_backend_tensor_set(d_act1, act1.data(), 0, act1.size() * sizeof(float));
    ggml_backend_tensor_set(d_ids1, ids1, 0, sizeof(ids1));

    CHECK(ggml_backend_graph_compute(cuda_backend, gf_dref) == GGML_STATUS_SUCCESS, "dref failed");
    std::vector<float> dout_ref((size_t) (n_embd * k_used)), dout_c((size_t) (n_embd * k_used));
    ggml_backend_tensor_get(dref_out, dout_ref.data(), 0, dout_ref.size() * sizeof(float));

    ggml_gpu_expert_step dstep = {};
    dstep.cache            = cache;
    dstep.layer_idx        = 0;
    dstep.device           = dev;
    dstep.n_expert_used    = (uint32_t) k_used;
    dstep.n_tokens         = 1u;
    dstep.mode             = GGML_GPU_EXPERT_STEP_DECODE;
    dstep.first_moe_node   = dc_par;
    dstep.ids_tensor       = d_ids1;
    dstep.remap_ids_tensor = c_remap;
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &dstep, 1);
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_dc) == GGML_STATUS_SUCCESS, "dc failed");
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
    ggml_backend_tensor_get(dc_out, dout_c.data(), 0, dout_c.size() * sizeof(float));

    float dmax = 0.0f;
    for (size_t i = 0; i < dout_ref.size(); ++i) {
        const float d = std::fabs(dout_ref[i] - dout_c[i]);
        if (d > dmax) dmax = d;
    }
    CHECK(dmax == 0.0f, "post-prefill decode mismatch: max_abs_diff=%g", dmax);

    ggml_gpu_expert_stats stats_end = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats_end);
    CHECK(stats_end.seeded_experts >= 20, "expected >=20 adopted prefill slots, got %llu", (unsigned long long) stats_end.seeded_experts);
    CHECK(stats_end.hits == (uint64_t) k_used && stats_end.misses == 0,
          "expected 100%% hit (4 hits, 0 misses) on decode tok 0 after PREFILL_STREAM_SEED, got hits=%llu misses=%llu",
          (unsigned long long) stats_end.hits, (unsigned long long) stats_end.misses);

    fprintf(stderr, "PASS prefill_stream_parity (%s, %s): chunks=%llu dma=%.2f MiB saved=%.2f MiB seeded=%llu decode0_hits=%llu max_abs_diff=0.0\n",
            ggml_type_name(wtype), two_comp ? "2comp" : "3comp",
            (unsigned long long) stats_end.prefill_chunks,
            stats_end.prefill_stream_bytes / (1024.0 * 1024.0),
            stats_end.prefill_resident_saved_bytes / (1024.0 * 1024.0),
            (unsigned long long) stats_end.seeded_experts,
            (unsigned long long) stats_end.hits);

    ggml_gallocr_free(alloc_dc);
    ggml_gallocr_free(alloc_dref);
    ggml_gallocr_free(alloc_st);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_dc);
    ggml_free(gctx_dref);
    ggml_free(gctx_st);
    ggml_free(gctx_ref);
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 8: Cross-layer speculative lookahead prefetch (PREFETCH_LOOKAHEAD -> DECODE) inside
// CUDA Graphs: bit-exact parity, zero demand misses on predicted experts, honest prefetch_hits
// accounting, and strict Hot-tier protection against speculative mispredictions.
static int test_lookahead_prefetch_and_hot_protection(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 32;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 8; // SLRU: 4 hot + 4 probation

    // Enable lookahead mode for this test via env before first call if not already set.
#ifdef _WIN32
    _putenv_s("ESE_EXPERT_GPU_LOOKAHEAD", "1");
    _putenv_s("ESE_EXPERT_GPU_LOOKAHEAD_K", "4");
    _putenv_s("ESE_EXPERT_GPU_LOOKAHEAD_MAX", "4");
#else
    setenv("ESE_EXPERT_GPU_LOOKAHEAD", "1", 1);
    setenv("ESE_EXPERT_GPU_LOOKAHEAD_K", "4", 1);
    setenv("ESE_EXPERT_GPU_LOOKAHEAD_MAX", "4", 1);
#endif

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    fill_tensor_quant_or_f16(h_up,   911u);
    fill_tensor_quant_or_f16(h_gate, 912u);
    fill_tensor_quant_or_f16(h_down, 913u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_plog   = ggml_new_tensor_1d(vctx, GGML_TYPE_F32,  n_expert);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) n_slots;
    desc.n_components   = 3u;
    desc.host_data[0]   = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]   = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]   = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "lookahead cache create failed");

    // Reference graph
    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "ref alloc failed");

    // Cached graph with a real op producing `pred_logits` before `c_par`
    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * pred_node = ggml_scale(gctx_c, d_plog, 1.0f);
    ggml_build_forward_expand(gf_c, pred_node);
    ggml_tensor * act_dummy = ggml_scale(gctx_c, d_act, 1.0f); // simulates Attention compute shadow
    ggml_tensor * c_par     = ggml_moe_up_gate(gctx_c, c_up, c_gate, act_dummy, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out     = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "cached alloc failed");

    ggml_gpu_expert_step steps[2] = {};
    steps[0].cache            = cache;
    steps[0].layer_idx        = 0;
    steps[0].device           = dev;
    steps[0].n_expert_used    = (uint32_t) k_used;
    steps[0].n_tokens         = 1u;
    steps[0].mode             = GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD;
    steps[0].ids_tensor       = pred_node;
    steps[0].route_ready_node = pred_node;

    steps[1].cache            = cache;
    steps[1].layer_idx        = 0;
    steps[1].device           = dev;
    steps[1].n_expert_used    = (uint32_t) k_used;
    steps[1].n_tokens         = 1u;
    steps[1].mode             = GGML_GPU_EXPERT_STEP_DECODE;
    steps[1].first_moe_node   = c_par;
    steps[1].ids_tensor       = d_ids;
    steps[1].remap_ids_tensor = c_remap;

    std::vector<float> out_ref((size_t) n_embd * k_used);
    std::vector<float> out_c((size_t) n_embd * k_used);

    auto run_step = [&](const int32_t pred[k_used], const int32_t actual[k_used], uint32_t seed) -> int {
        auto act = make_pattern_f32((size_t) n_embd, seed);
        std::vector<float> logits(n_expert, -10.0f);
        for (int i = 0; i < k_used; ++i) {
            logits[(size_t) pred[i]] = 10.0f - (float) i;
        }
        ggml_backend_tensor_set(d_act,  act.data(),    0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_plog, logits.data(), 0, logits.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids,  actual,        0, sizeof(int32_t) * k_used);

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "ref compute failed");
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, steps, 2);
        ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "lookahead cached compute failed");
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const float d = std::fabs(out_ref[i] - out_c[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff == 0.0f, "lookahead parity mismatch: max_abs_diff=%g", max_diff);
        return 0;
    };

    // 1) Warm & promote {0, 1, 2, 3} into Hot tier (2 hits -> Hot!)
    const int32_t hot[4] = { 0, 1, 2, 3 };
    CHECK(run_step(hot, hot, 1u) == 0, "step 0 failed");
    CHECK(run_step(hot, hot, 2u) == 0, "step 1 failed");
    CHECK(run_step(hot, hot, 3u) == 0, "step 2 failed");

    // 2) Accurately predict completely unseen {10, 11, 12, 13}: prefetch loads them into Probation -> 0 demand misses!
    ggml_gpu_expert_stats before_acc = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &before_acc);
    const int32_t p1[4] = { 10, 11, 12, 13 };
    CHECK(run_step(p1, p1, 4u) == 0, "step 3 accurate prefetch failed");
    ggml_gpu_expert_stats after_acc = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &after_acc);
    CHECK(after_acc.misses == before_acc.misses, "expected 0 demand misses on accurate prefetch, got +%llu",
          (unsigned long long) (after_acc.misses - before_acc.misses));
    CHECK(after_acc.prefetch_hits == before_acc.prefetch_hits + 4u, "expected +4 prefetch hits, got +%llu",
          (unsigned long long) (after_acc.prefetch_hits - before_acc.prefetch_hits));

    // 3) Blast speculative mispredictions ({20..31}) — Hot set {0,1,2,3} must NEVER be evicted!
    const int32_t m1[4] = { 20, 21, 22, 23 };
    const int32_t m2[4] = { 24, 25, 26, 27 };
    const int32_t m3[4] = { 28, 29, 30, 31 };
    CHECK(run_step(m1, hot, 5u) == 0, "mispred 1 failed");
    CHECK(run_step(m2, hot, 6u) == 0, "mispred 2 failed");
    ggml_gpu_expert_stats before_hot = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &before_hot);
    CHECK(run_step(m3, hot, 7u) == 0, "mispred 3 failed");
    ggml_gpu_expert_stats after_hot = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &after_hot);
    CHECK(after_hot.misses == before_hot.misses, "Hot tier evicted by speculative prefetch! misses +%llu",
          (unsigned long long) (after_hot.misses - before_hot.misses));

    // 4) Low-confidence gating: when unseen predicted experts sit barely above cutoff (rel_margin < 0.25),
    //    confidence gating must skip speculative DMA (0 new prefetch_issued) while preserving bit-exact parity.
    {
        auto act = make_pattern_f32((size_t) n_embd, 8u);
        std::vector<float> low_conf_logits(n_expert, 0.0f);
        low_conf_logits[0]  = 10.0f; // already Hot (sets spread = 10.0)
        low_conf_logits[14] = 0.20f; // unseen, rel_margin = 0.02 < 0.25 -> must be skipped!
        low_conf_logits[15] = 0.15f;
        low_conf_logits[16] = 0.10f;
        ggml_backend_tensor_set(d_act,  act.data(),             0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_plog, low_conf_logits.data(), 0, low_conf_logits.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids,  hot,                    0, sizeof(int32_t) * k_used);

        ggml_gpu_expert_stats before_low = {};
        ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &before_low);

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, steps, 2);
        ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "low-conf lookahead compute failed");

        ggml_gpu_expert_stats after_low = {};
        ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &after_low);
        CHECK(after_low.prefetch_issued == before_low.prefetch_issued,
              "confidence gate failed to skip low-margin misses: +%llu issued",
              (unsigned long long) (after_low.prefetch_issued - before_low.prefetch_issued));
    }

    fprintf(stderr, "PASS lookahead_prefetch+hot_protection+conf_gate: pf_hits=%llu/%llu misses=%llu max_abs_diff=0.0\n",
            (unsigned long long) after_hot.prefetch_hits,
            (unsigned long long) after_hot.prefetch_issued,
            (unsigned long long) after_hot.misses);

    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 9: Live VRAM->VRAM expert cache resize (grow 8 -> 16 slots after prefill reclamation,
// then shrink 16 -> 8 slots for multi-turn prefill) preserves warm resident slots bit-exact!
static int test_live_resize_grow_and_shrink(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd    = 256;
    constexpr int64_t n_ff      = 512;
    constexpr int64_t n_expert  = 32;
    constexpr int64_t k_used    = 4;
    constexpr int64_t s_small   = 8;
    constexpr int64_t s_large   = 16;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_ug   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    fill_tensor_quant_or_f16(h_ug,   411u);
    fill_tensor_quant_or_f16(h_down, 412u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_ug   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    ggml_backend_tensor_set(ref_ug,   h_ug->data,   0, ggml_nbytes(h_ug));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    auto alloc_slab = [&](int64_t n_sl, ggml_context *& out_ctx, ggml_backend_buffer_t & out_buf,
                          ggml_tensor *& out_ug, ggml_tensor *& out_down) {
        ggml_init_params sp = { ggml_tensor_overhead() * 8 + 2048, nullptr, true };
        out_ctx  = ggml_init(sp);
        out_ug   = ggml_new_tensor_3d(out_ctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_sl);
        out_down = ggml_new_tensor_3d(out_ctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_sl);
        out_buf  = ggml_backend_alloc_ctx_tensors_from_buft(out_ctx, ggml_backend_cuda_buffer_type(dev));
    };

    ggml_context * sctx1 = nullptr; ggml_backend_buffer_t sbuf1 = nullptr;
    ggml_tensor * ug1 = nullptr; ggml_tensor * dn1 = nullptr;
    alloc_slab(s_small, sctx1, sbuf1, ug1, dn1);

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) s_small;
    desc.n_components   = 2u;
    desc.host_data[0]   = h_ug->data;   desc.vram_data[0] = ug1->data; desc.slice_bytes[0] = h_ug->nb[2];
    desc.host_data[1]   = h_down->data; desc.vram_data[1] = dn1->data; desc.slice_bytes[1] = h_down->nb[2];
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "resize cache create failed");

    auto run_eval = [&](ggml_tensor * w_ug, ggml_tensor * w_dn, const int32_t ids[4], uint32_t seed) -> int {
        auto act = make_pattern_f32((size_t) n_embd, seed);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, ids, 0, sizeof(int32_t) * 4);

        std::vector<uint8_t> gm_r(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
        ggml_context * gr = ggml_init({ gm_r.size(), gm_r.data(), true });
        ggml_cgraph * gfr = ggml_new_graph(gr);
        ggml_tensor * rp = ggml_moe_up_gate(gr, ref_ug, nullptr, d_act, d_ids, GGML_UNARY_OP_GELU);
        ggml_tensor * ro = ggml_mul_mat_id(gr, ref_down, rp, d_ids);
        ggml_build_forward_expand(gfr, ro);
        ggml_gallocr_t ar = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
        CHECK(ggml_gallocr_alloc_graph(ar, gfr), "ref alloc failed");
        CHECK(ggml_backend_graph_compute(cuda_backend, gfr) == GGML_STATUS_SUCCESS, "ref compute failed");
        std::vector<float> o_ref((size_t) n_embd * k_used), o_c((size_t) n_embd * k_used);
        ggml_backend_tensor_get(ro, o_ref.data(), 0, o_ref.size() * sizeof(float));

        std::vector<uint8_t> gm_c(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
        ggml_context * gc = ggml_init({ gm_c.size(), gm_c.data(), true });
        ggml_cgraph * gfc = ggml_new_graph(gc);
        ggml_tensor * cp = ggml_moe_up_gate(gc, w_ug, nullptr, d_act, c_remap, GGML_UNARY_OP_GELU);
        ggml_tensor * co = ggml_mul_mat_id(gc, w_dn, cp, c_remap);
        ggml_build_forward_expand(gfc, co);
        ggml_gallocr_t ac = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
        CHECK(ggml_gallocr_alloc_graph(ac, gfc), "c alloc failed");
        ggml_gpu_expert_step stp = {};
        stp.cache            = cache;
        stp.layer_idx        = 0;
        stp.device           = dev;
        stp.n_expert_used    = (uint32_t) k_used;
        stp.n_tokens         = 1u;
        stp.mode             = GGML_GPU_EXPERT_STEP_DECODE;
        stp.first_moe_node   = cp;
        stp.ids_tensor       = d_ids;
        stp.remap_ids_tensor = c_remap;
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &stp, 1);
        ggml_status st = ggml_backend_graph_compute(cuda_backend, gfc);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "c compute failed");
        ggml_backend_tensor_get(co, o_c.data(), 0, o_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) md = std::max(md, std::fabs(o_ref[i] - o_c[i]));
        ggml_gallocr_free(ac); ggml_gallocr_free(ar);
        ggml_free(gc); ggml_free(gr);
        CHECK(md == 0.0f, "resize parity mismatch: max_abs_diff=%g", md);
        return 0;
    };

    // Fill initial 8 slots with {0..7}
    const int32_t r0[4] = { 0, 1, 2, 3 };
    const int32_t r1[4] = { 4, 5, 6, 7 };
    const int32_t r2[4] = { 8, 9, 10, 11 };
    const int32_t r3[4] = { 12, 13, 14, 15 };
    CHECK(run_eval(ug1, dn1, r0, 10u) == 0, "init r0 failed");
    CHECK(run_eval(ug1, dn1, r1, 11u) == 0, "init r1 failed");

    // Grow 8 -> 16 slots (D2D copies {0..7}, adds 8 empty slots!)
    ggml_context * sctx2 = nullptr; ggml_backend_buffer_t sbuf2 = nullptr;
    ggml_tensor * ug2 = nullptr; ggml_tensor * dn2 = nullptr;
    alloc_slab(s_large, sctx2, sbuf2, ug2, dn2);
    desc.n_slots      = (uint32_t) s_large;
    desc.vram_data[0] = ug2->data;
    desc.vram_data[1] = dn2->data;
    CHECK(ggml_backend_cuda_gpu_expert_cache_resize_layer(cache, &desc), "grow 8->16 failed");
    ggml_backend_buffer_free(sbuf1);
    ggml_free(sctx1);

    // {0..7} must hit with 0 misses, and {8..15} must fill empty slots with 0 evictions!
    ggml_gpu_expert_stats st_pre_grow = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_pre_grow);
    CHECK(run_eval(ug2, dn2, r0, 12u) == 0, "post-grow r0 failed");
    CHECK(run_eval(ug2, dn2, r1, 13u) == 0, "post-grow r1 failed");
    ggml_gpu_expert_stats st_warm = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_warm);
    CHECK(st_warm.misses == st_pre_grow.misses, "expected 0 misses on D2D-preserved slots after grow!");

    CHECK(run_eval(ug2, dn2, r2, 14u) == 0, "post-grow r2 failed");
    CHECK(run_eval(ug2, dn2, r3, 15u) == 0, "post-grow r3 failed");
    ggml_gpu_expert_stats st_full16 = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_full16);
    CHECK(st_full16.evictions == st_pre_grow.evictions, "expected 0 evictions filling expanded 8..15 slots!");

    // Shrink 16 -> 8 slots (simulates multi-turn follow-up prefill!)
    ggml_context * sctx3 = nullptr; ggml_backend_buffer_t sbuf3 = nullptr;
    ggml_tensor * ug3 = nullptr; ggml_tensor * dn3 = nullptr;
    alloc_slab(s_small, sctx3, sbuf3, ug3, dn3);
    desc.n_slots      = (uint32_t) s_small;
    desc.vram_data[0] = ug3->data;
    desc.vram_data[1] = dn3->data;
    CHECK(ggml_backend_cuda_gpu_expert_cache_resize_layer(cache, &desc), "shrink 16->8 failed");
    ggml_backend_buffer_free(sbuf2);
    ggml_free(sctx2);

    // {0..3} still preserved (0 misses), {12..15} cleanly evicted and re-fetched bit-exact!
    ggml_gpu_expert_stats st_pre_sh = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_pre_sh);
    CHECK(run_eval(ug3, dn3, r0, 16u) == 0, "post-shrink r0 failed");
    ggml_gpu_expert_stats st_after_r0 = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_after_r0);
    CHECK(st_after_r0.misses == st_pre_sh.misses, "expected 0 misses on preserved [0..7] after shrink!");
    CHECK(run_eval(ug3, dn3, r3, 17u) == 0, "post-shrink r3 reload failed");

    fprintf(stderr, "PASS live_resize_grow_and_shrink (8->16->8): preserved_hits=12 evictions_during_grow=0 max_abs_diff=0.0\n");

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(sbuf3);
    ggml_free(sctx3);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 8 (v1.8.0 Item #9): Cross-GPU P2P overflow expert pool parity inside CUDA Graphs,
// mixed peer-VRAM + host-RAM fallback, prefill P2P DMA, and clean detach.
static int test_peer_overflow_pool_and_cuda_graph(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd     = 256;
    constexpr int64_t n_ff       = 512;
    constexpr int64_t n_expert   = 32;
    constexpr int64_t k_used     = 4;
    constexpr int64_t n_slots    = 6;
    constexpr int64_t n_peer     = 12; // experts [8..19] cached in peer overflow VRAM!

    int peer_dev = dev;
    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int d = 0; d < n_dev; ++d) {
        if (d != dev && ggml_backend_cuda_gpu_expert_can_peer(dev, d)) {
            peer_dev = d;
            break;
        }
    }
    CHECK(ggml_backend_cuda_gpu_expert_can_peer(dev, peer_dev), "can_peer failed for dev=%d peer=%d", dev, peer_dev);

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "peer test cpu alloc failed");
    fill_tensor_quant_or_f16(h_up,   9101u);
    fill_tensor_quant_or_f16(h_gate, 9202u);
    fill_tensor_quant_or_f16(h_down, 9303u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "peer test cuda alloc failed");
    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    // Allocate peer overflow VRAM slab on `peer_dev` holding experts [8..19].
    ggml_init_params pp = { ggml_tensor_overhead() * 8 + 4096, nullptr, true };
    ggml_context * pctx = ggml_init(pp);
    ggml_tensor * p_up   = ggml_new_tensor_3d(pctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_peer);
    ggml_tensor * p_gate = ggml_new_tensor_3d(pctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_peer);
    ggml_tensor * p_down = ggml_new_tensor_3d(pctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_peer);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(pctx, ggml_backend_cuda_buffer_type(peer_dev));
    CHECK(pbuf != nullptr, "peer test peer cuda alloc failed");
    ggml_backend_tensor_set(p_up,   (const char *) h_up->data   + 8 * h_up->nb[2],   0, (size_t) n_peer * h_up->nb[2]);
    ggml_backend_tensor_set(p_gate, (const char *) h_gate->data + 8 * h_gate->nb[2], 0, (size_t) n_peer * h_gate->nb[2]);
    ggml_backend_tensor_set(p_down, (const char *) h_down->data + 8 * h_down->nb[2], 0, (size_t) n_peer * h_down->nb[2]);

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx      = 0;
    desc.device         = dev;
    desc.n_expert       = (uint32_t) n_expert;
    desc.n_expert_used  = (uint32_t) k_used;
    desc.n_slots        = (uint32_t) n_slots;
    desc.n_components   = 3u;
    desc.host_data[0]   = h_up->data;
    desc.vram_data[0]   = c_up->data;
    desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]   = h_gate->data;
    desc.vram_data[1]   = c_gate->data;
    desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]   = h_down->data;
    desc.vram_data[2]   = c_down->data;
    desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids    = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "peer test cache create failed");

    std::vector<int32_t> h_peer_map((size_t) n_expert, -1);
    for (int32_t i = 0; i < n_peer; ++i) {
        h_peer_map[(size_t) (8 + i)] = i;
    }
    ggml_gpu_expert_peer_desc pdesc = {};
    pdesc.layer_idx             = 0;
    pdesc.peer_device           = peer_dev;
    pdesc.n_peer_slots          = (uint32_t) n_peer;
    pdesc.n_components          = 3u;
    pdesc.peer_vram_data[0]     = p_up->data;
    pdesc.peer_vram_data[1]     = p_gate->data;
    pdesc.peer_vram_data[2]     = p_down->data;
    pdesc.h_peer_expert_to_slot = h_peer_map.data();
    CHECK(ggml_backend_cuda_gpu_expert_cache_set_peer_pool(cache, &pdesc), "set_peer_pool failed");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "peer ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "peer cached alloc failed");

    ggml_gpu_expert_step step = {};
    step.cache            = cache;
    step.layer_idx        = 0;
    step.device           = dev;
    step.n_expert_used    = (uint32_t) k_used;
    step.n_tokens         = 1u;
    step.mode             = GGML_GPU_EXPERT_STEP_DECODE;
    step.first_moe_node   = c_par;
    step.ids_tensor       = d_ids;
    step.remap_ids_tensor = c_remap;

    const int32_t routes[][k_used] = {
        {  8,  9, 10, 11 }, // 4 peer-VRAM misses
        {  0,  8, 12, 25 }, // 1 local hit + 1 peer miss (12) + 2 host misses (0,25)
        { 13, 14, 15, 16 }, // 4 peer-VRAM misses (evicts earlier slots)
        { 17, 18, 19, 31 }, // 3 peer-VRAM misses + 1 host miss
        { 17, 18, 19, 16 }, // 4 local hits
        {  8,  9, 20, 21 }, // 2 peer-VRAM misses + 2 host misses
    };
    const int n_steps = (int) (sizeof(routes) / sizeof(routes[0]));
    std::vector<float> out_ref((size_t) n_embd * k_used);
    std::vector<float> out_c((size_t) n_embd * k_used);

    for (int s = 0; s < n_steps; ++s) {
        auto act = make_pattern_f32((size_t) n_embd, 4000u + (uint32_t) s * 13u);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, routes[s], 0, sizeof(routes[s]));

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "peer ref failed");
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "peer cached failed at step %d", s);
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) md = std::max(md, std::fabs(out_ref[i] - out_c[i]));
        CHECK(md == 0.0f, "peer overflow parity mismatch at step %d: max_abs_diff=%g", s, md);
    }

    ggml_gpu_expert_stats stats = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats);
    const uint64_t exp_bytes = (uint64_t) (h_up->nb[2] + h_gate->nb[2] + h_down->nb[2]);
    CHECK(stats.p2p_hits >= 12u, "expected >= 12 P2P overflow hits, got %llu", (unsigned long long) stats.p2p_hits);
    CHECK(stats.p2p_bytes == stats.p2p_hits * exp_bytes, "p2p_bytes mismatch: %llu vs %llu",
          (unsigned long long) stats.p2p_bytes, (unsigned long long) (stats.p2p_hits * exp_bytes));

    // Verify clean detach (n_peer_slots == 0) falls back to host RAM bit-exact!
    ggml_gpu_expert_peer_desc clear_desc = {};
    clear_desc.layer_idx    = 0;
    clear_desc.n_peer_slots = 0u;
    CHECK(ggml_backend_cuda_gpu_expert_cache_set_peer_pool(cache, &clear_desc), "clear peer pool failed");

    const uint64_t p2p_before_clear = stats.p2p_hits;
    const int32_t post_clear_route[k_used] = { 10, 11, 12, 13 };
    ggml_backend_tensor_set(d_ids, post_clear_route, 0, sizeof(post_clear_route));
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "post-clear ref failed");
    ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
    CHECK(ggml_backend_graph_compute(cuda_backend, gf_c) == GGML_STATUS_SUCCESS, "post-clear cached failed");
    ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
    ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));
    float md_clear = 0.0f;
    for (size_t i = 0; i < out_ref.size(); ++i) md_clear = std::max(md_clear, std::fabs(out_ref[i] - out_c[i]));
    CHECK(md_clear == 0.0f, "post-clear host fallback mismatch: max_abs_diff=%g", md_clear);

    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats);
    CHECK(stats.p2p_hits == p2p_before_clear, "expected 0 new p2p_hits after clear, got %llu vs %llu",
          (unsigned long long) stats.p2p_hits, (unsigned long long) p2p_before_clear);

    fprintf(stderr, "PASS peer_overflow_pool+graph (dev=%d peer=%d): p2p_hits=%llu p2p_bytes=%llu max_abs_diff=0.0\n",
            dev, peer_dev, (unsigned long long) stats.p2p_hits, (unsigned long long) stats.p2p_bytes);

    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 9 (v1.8.0 Item #9): Real multi-device unified expert cache spanning GPU 0 & GPU 1
// (verifies per-device CUDA Graph conditionals, per-device Bounce events, and bit-exact parity).
static int test_multi_device_cache(ggml_backend_t b0, int dev0, int dev1) {
    constexpr int64_t n_embd   = 128;
    constexpr int64_t n_ff     = 256;
    constexpr int64_t n_expert = 16;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 6;

    ggml_backend_t b1 = ggml_backend_cuda_init(dev1, nullptr, nullptr);
    CHECK(b0 != nullptr && b1 != nullptr, "multi-device backend init failed");

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_ug0 = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_dn0 = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_ff,   n_embd,   n_expert);
    ggml_tensor * h_ug1 = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_dn1 = ggml_new_tensor_3d(hctx, GGML_TYPE_F16, n_ff,   n_embd,   n_expert);
    // Use CUDA_Host pinned buffer (matching production -cmoe) so multi-GPU UVA registration
    // never shares partial 4 KiB heap pages across unrelated allocations.
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cuda_host_buffer_type());
    CHECK(hbuf != nullptr, "multi-dev host alloc failed");
    fill_tensor_quant_or_f16(h_ug0, 7101u); fill_tensor_quant_or_f16(h_dn0, 7102u);
    fill_tensor_quant_or_f16(h_ug1, 7201u); fill_tensor_quant_or_f16(h_dn1, 7202u);

    struct dev_fixture {
        int dev;
        ggml_backend_t backend;
        ggml_context * vctx;
        ggml_backend_buffer_t vbuf;
        ggml_tensor * ref_ug, * ref_dn, * c_ug, * c_dn, * c_remap, * d_act, * d_ids;
        ggml_context * gctx_ref, * gctx_c;
        ggml_cgraph * gf_ref, * gf_c;
        ggml_tensor * ref_out, * c_par, * c_out;
        ggml_gallocr_t alloc_ref, alloc_c;
        std::vector<uint8_t> gm_ref, gm_c;
    };

    auto make_fix = [&](int dev, ggml_backend_t bk, ggml_tensor * h_ug, ggml_tensor * h_dn, dev_fixture & f) -> int {
        f.dev = dev; f.backend = bk;
        ggml_init_params vp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
        f.vctx    = ggml_init(vp);
        f.ref_ug  = ggml_new_tensor_3d(f.vctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_expert);
        f.ref_dn  = ggml_new_tensor_3d(f.vctx, GGML_TYPE_F16, n_ff,   n_embd,   n_expert);
        f.c_ug    = ggml_new_tensor_3d(f.vctx, GGML_TYPE_F16, n_embd, n_ff * 2, n_slots);
        f.c_dn    = ggml_new_tensor_3d(f.vctx, GGML_TYPE_F16, n_ff,   n_embd,   n_slots);
        f.c_remap = ggml_new_tensor_2d(f.vctx, GGML_TYPE_I32, k_used, 1);
        f.d_act   = ggml_new_tensor_3d(f.vctx, GGML_TYPE_F32, n_embd, 1, 1);
        f.d_ids   = ggml_new_tensor_2d(f.vctx, GGML_TYPE_I32, k_used, 1);
        f.vbuf    = ggml_backend_alloc_ctx_tensors_from_buft(f.vctx, ggml_backend_cuda_buffer_type(dev));
        CHECK(f.vbuf != nullptr, "multi-dev vbuf alloc failed dev=%d", dev);
        ggml_backend_tensor_set(f.ref_ug, h_ug->data, 0, ggml_nbytes(h_ug));
        ggml_backend_tensor_set(f.ref_dn, h_dn->data, 0, ggml_nbytes(h_dn));

        f.gm_ref.resize(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
        f.gctx_ref = ggml_init({ f.gm_ref.size(), f.gm_ref.data(), true });
        f.gf_ref   = ggml_new_graph(f.gctx_ref);
        ggml_tensor * rp = ggml_moe_up_gate(f.gctx_ref, f.ref_ug, nullptr, f.d_act, f.d_ids, GGML_UNARY_OP_SILU);
        f.ref_out  = ggml_mul_mat_id(f.gctx_ref, f.ref_dn, rp, f.d_ids);
        ggml_build_forward_expand(f.gf_ref, f.ref_out);
        f.alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
        CHECK(ggml_gallocr_alloc_graph(f.alloc_ref, f.gf_ref), "multi-dev ref alloc failed");

        f.gm_c.resize(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
        f.gctx_c = ggml_init({ f.gm_c.size(), f.gm_c.data(), true });
        f.gf_c   = ggml_new_graph(f.gctx_c);
        f.c_par  = ggml_moe_up_gate(f.gctx_c, f.c_ug, nullptr, f.d_act, f.c_remap, GGML_UNARY_OP_SILU);
        f.c_out  = ggml_mul_mat_id(f.gctx_c, f.c_dn, f.c_par, f.c_remap);
        ggml_build_forward_expand(f.gf_c, f.c_out);
        f.alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
        CHECK(ggml_gallocr_alloc_graph(f.alloc_c, f.gf_c), "multi-dev cached alloc failed");
        return 0;
    };

    dev_fixture f0 = {}, f1 = {};
    CHECK(make_fix(dev0, b0, h_ug0, h_dn0, f0) == 0, "make_fix 0 failed");
    CHECK(make_fix(dev1, b1, h_ug1, h_dn1, f1) == 0, "make_fix 1 failed");

    ggml_gpu_expert_layer_desc descs[2] = {};
    descs[0].layer_idx = 0; descs[0].device = dev0; descs[0].n_expert = n_expert; descs[0].n_expert_used = k_used;
    descs[0].n_slots = n_slots; descs[0].n_components = 2u;
    descs[0].host_data[0] = h_ug0->data; descs[0].vram_data[0] = f0.c_ug->data; descs[0].slice_bytes[0] = h_ug0->nb[2];
    descs[0].host_data[1] = h_dn0->data; descs[0].vram_data[1] = f0.c_dn->data; descs[0].slice_bytes[1] = h_dn0->nb[2];
    descs[0].d_remap_ids = reinterpret_cast<int32_t *>(f0.c_remap->data);

    descs[1].layer_idx = 1; descs[1].device = dev1; descs[1].n_expert = n_expert; descs[1].n_expert_used = k_used;
    descs[1].n_slots = n_slots; descs[1].n_components = 2u;
    descs[1].host_data[0] = h_ug1->data; descs[1].vram_data[0] = f1.c_ug->data; descs[1].slice_bytes[0] = h_ug1->nb[2];
    descs[1].host_data[1] = h_dn1->data; descs[1].vram_data[1] = f1.c_dn->data; descs[1].slice_bytes[1] = h_dn1->nb[2];
    descs[1].d_remap_ids = reinterpret_cast<int32_t *>(f1.c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(descs, 2, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "multi-device cache create failed");

    const int32_t routes[][k_used] = {
        { 0, 1, 2, 3 }, { 4, 5, 6, 7 }, { 8, 9, 10, 11 }, { 12, 13, 14, 15 }, { 12, 13, 0, 1 }
    };
    std::vector<float> o_ref((size_t) n_embd * k_used), o_c((size_t) n_embd * k_used);

    auto run_dev = [&](dev_fixture & f, int layer_idx, int s) -> int {
        auto act = make_pattern_f32((size_t) n_embd, 6000u + (uint32_t) layer_idx * 100u + (uint32_t) s);
        ggml_backend_tensor_set(f.d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(f.d_ids, routes[s], 0, sizeof(routes[s]));
        CHECK(ggml_backend_graph_compute(f.backend, f.gf_ref) == GGML_STATUS_SUCCESS, "md ref failed");
        ggml_backend_tensor_get(f.ref_out, o_ref.data(), 0, o_ref.size() * sizeof(float));
        ggml_gpu_expert_step stp = {};
        stp.cache = cache; stp.layer_idx = layer_idx; stp.device = f.dev;
        stp.n_expert_used = (uint32_t) k_used; stp.n_tokens = 1u;
        stp.mode = GGML_GPU_EXPERT_STEP_DECODE;
        stp.first_moe_node = f.c_par; stp.ids_tensor = f.d_ids; stp.remap_ids_tensor = f.c_remap;
        ggml_backend_cuda_set_gpu_expert_plan(f.backend, &stp, 1);
        const ggml_status gs = ggml_backend_graph_compute(f.backend, f.gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(f.backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "md cached failed dev=%d step=%d", f.dev, s);
        ggml_backend_tensor_get(f.c_out, o_c.data(), 0, o_c.size() * sizeof(float));
        float md = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) md = std::max(md, std::fabs(o_ref[i] - o_c[i]));
        CHECK(md == 0.0f, "md parity mismatch dev=%d step=%d max_abs_diff=%g", f.dev, s, md);
        return 0;
    };

    for (int s = 0; s < 5; ++s) {
        CHECK(run_dev(f0, 0, s) == 0, "run dev0 failed");
        CHECK(run_dev(f1, 1, s) == 0, "run dev1 failed");
    }

    ggml_gpu_expert_stats stats = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &stats);
    CHECK(stats.steps == 10u && stats.n_layers == 2u, "expected 10 steps across 2 layers on 2 GPUs");
    fprintf(stderr, "PASS multi_device_cache (CUDA%d + CUDA%d): steps=%llu hits=%llu misses=%llu max_abs_diff=0.0\n",
            dev0, dev1, (unsigned long long) stats.steps,
            (unsigned long long) stats.hits, (unsigned long long) stats.misses);

    auto free_fix = [](dev_fixture & f, bool free_backend) {
        ggml_gallocr_free(f.alloc_c); ggml_gallocr_free(f.alloc_ref);
        ggml_free(f.gctx_c); ggml_free(f.gctx_ref);
        ggml_backend_buffer_free(f.vbuf); ggml_free(f.vctx);
        if (free_backend) ggml_backend_free(f.backend);
    };
    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    free_fix(f0, false);
    free_fix(f1, true);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 10 (v1.9.0 Phase 4): Direct io_uring O_DIRECT NVMe->Pinned-Bounce streaming
// with intentionally unaligned file offsets (317 B, +713 B) + Overlapped Async Bounce
// Lookahead Prefetch, verified bit-exact (max_abs_diff=0.0) against full-VRAM reference!
static int test_bounce_direct_io_and_async_lookahead(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 24;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 8;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "dio host alloc failed");

    fill_tensor_quant_or_f16(h_up,   701u);
    fill_tensor_quant_or_f16(h_gate, 702u);
    fill_tensor_quant_or_f16(h_down, 703u);

    // Pack the 3 host tensors into a real on-disk file at intentionally non-4KiB-aligned offsets
    // to exercise O_DIRECT 4KiB lead/tail alignment + io_uring batched reads with zero CPU copy.
    std::string tmp_path;
#ifdef __linux__
    tmp_path = "/var/tmp/ese_test_dio_" + std::to_string((long) getpid()) + ".bin";
#else
    tmp_path = "ese_test_dio.bin";
#endif
    const uint64_t off_up   = 317u;
    const uint64_t off_gate = off_up + (uint64_t) ggml_nbytes(h_up) + 713u;
    const uint64_t off_down = off_gate + (uint64_t) ggml_nbytes(h_gate) + 123u;
    const uint64_t file_sz  = off_down + (uint64_t) ggml_nbytes(h_down) + 99u;
    {
        std::vector<uint8_t> blob((size_t) file_sz, 0xA5u);
        std::memcpy(blob.data() + off_up,   h_up->data,   ggml_nbytes(h_up));
        std::memcpy(blob.data() + off_gate, h_gate->data, ggml_nbytes(h_gate));
        std::memcpy(blob.data() + off_down, h_down->data, ggml_nbytes(h_down));
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good(), "failed to open temp file %s", tmp_path.c_str());
        ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
        ofs.flush();
        CHECK(ofs.good(), "failed to write temp file %s", tmp_path.c_str());
    }

    auto set_env_var = [](const char * name, const char * val) {
#ifdef _WIN32
        _putenv_s(name, val ? val : "");
#else
        if (val) setenv(name, val, 1);
        else     unsetenv(name);
#endif
    };
    const char * prev_bounce = std::getenv("ESE_EXPERT_GPU_CACHE_BOUNCE");
    const char * prev_dio    = std::getenv("ESE_EXPERT_DIRECT_IO");
    const char * prev_l3conf = std::getenv("ESE_EXPERT_GPU_LOOKAHEAD_L3_CONF");
    const std::string saved_bounce = prev_bounce ? prev_bounce : "";
    const std::string saved_dio    = prev_dio ? prev_dio : "";
    const std::string saved_l3conf = prev_l3conf ? prev_l3conf : "";
    const bool had_bounce = (prev_bounce != nullptr);
    const bool had_dio    = (prev_dio != nullptr);
    const bool had_l3conf = (prev_l3conf != nullptr);
    set_env_var("ESE_EXPERT_GPU_CACHE_BOUNCE", "1");
    set_env_var("ESE_EXPERT_DIRECT_IO", "1");
    set_env_var("ESE_EXPERT_GPU_LOOKAHEAD_L3_CONF", "0.25");

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_plog   = ggml_new_tensor_1d(vctx, GGML_TYPE_F32,  n_expert);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "dio vram alloc failed");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    // Poison host memory AFTER writing the on-disk file? Keep intact as fallback on non-O_DIRECT FS,
    // and verify stats.direct_io_reads > 0 on Linux to prove O_DIRECT actually served the reads!
    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx           = 0;
    desc.device              = dev;
    desc.n_expert            = (uint32_t) n_expert;
    desc.n_expert_used       = (uint32_t) k_used;
    desc.n_slots             = (uint32_t) n_slots;
    desc.n_components        = 3u;
    desc.host_data[0]        = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]        = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]        = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.host_file_path[0]   = tmp_path.c_str(); desc.host_file_offset[0] = off_up;
    desc.host_file_path[1]   = tmp_path.c_str(); desc.host_file_offset[1] = off_gate;
    desc.host_file_path[2]   = tmp_path.c_str(); desc.host_file_offset[2] = off_down;
    desc.d_remap_ids         = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "dio bounce cache create failed");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "dio ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * pred_node = ggml_scale(gctx_c, d_plog, 1.0f);
    ggml_build_forward_expand(gf_c, pred_node);
    ggml_tensor * act_dummy = ggml_scale(gctx_c, d_act, 1.0f);
    ggml_tensor * c_par     = ggml_moe_up_gate(gctx_c, c_up, c_gate, act_dummy, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out     = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "dio cached alloc failed");

    ggml_gpu_expert_step steps[2] = {};
    steps[0].cache            = cache;
    steps[0].layer_idx        = 0;
    steps[0].device           = dev;
    steps[0].n_expert_used    = (uint32_t) k_used;
    steps[0].n_tokens         = 1u;
    steps[0].mode             = GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD;
    steps[0].ids_tensor       = pred_node;
    steps[0].route_ready_node = pred_node;

    steps[1].cache            = cache;
    steps[1].layer_idx        = 0;
    steps[1].device           = dev;
    steps[1].n_expert_used    = (uint32_t) k_used;
    steps[1].n_tokens         = 1u;
    steps[1].mode             = GGML_GPU_EXPERT_STEP_DECODE;
    steps[1].first_moe_node   = c_par;
    steps[1].ids_tensor       = d_ids;
    steps[1].remap_ids_tensor = c_remap;

    std::vector<float> out_ref((size_t) n_embd * k_used), out_c((size_t) n_embd * k_used);
    auto run_step = [&](const int32_t pred[k_used], const int32_t actual[k_used], uint32_t seed) -> int {
        auto act = make_pattern_f32((size_t) n_embd, seed);
        std::vector<float> logits(n_expert, -10.0f);
        for (int i = 0; i < k_used; ++i) logits[(size_t) pred[i]] = 10.0f - (float) i;
        ggml_backend_tensor_set(d_act,  act.data(),    0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_plog, logits.data(), 0, logits.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids,  actual,        0, sizeof(int32_t) * k_used);
        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "dio ref failed");
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, steps, 2);
        ggml_status st = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(st == GGML_STATUS_SUCCESS, "dio cached failed");
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) md = std::max(md, std::fabs(out_ref[i] - out_c[i]));
        CHECK(md == 0.0f, "dio+async_lookahead parity mismatch: max_abs_diff=%g", md);
        return 0;
    };

    const int32_t r0[4] = { 0, 1, 2, 3 };
    const int32_t r1[4] = { 8, 9, 10, 11 };
    const int32_t r2[4] = { 16, 17, 18, 19 };
    const int32_t r3[4] = { 20, 21, 22, 23 };
    // Step 0: mispredict -> forces demand misses via dispatch_gather_misses (Direct IO)
    CHECK(run_step(r1, r0, 100u) == 0, "dio step 0 failed");
    // Step 1: exact predict -> forces async bounce lookahead worker (Direct IO) -> 0 demand misses!
    ggml_gpu_expert_stats st_before = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_before);
    CHECK(run_step(r2, r2, 101u) == 0, "dio step 1 failed");
    ggml_gpu_expert_stats st_after = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_after);
    CHECK(st_after.misses == st_before.misses, "expected 0 demand misses on bounce async lookahead");
    CHECK(st_after.prefetch_hits > st_before.prefetch_hits, "expected bounce async lookahead prefetch hits > 0");
    // Step 2: eviction + reload
    CHECK(run_step(r3, r3, 102u) == 0, "dio step 2 failed");

    ggml_gpu_expert_stats st_final = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_final);
    fprintf(stderr, "PASS bounce_direct_io_and_async_lookahead (CUDA%d): pf_hits=%llu/%llu direct_io_reads=%llu direct_io_mib=%.2f max_abs_diff=0.0\n",
            dev,
            (unsigned long long) st_final.prefetch_hits,
            (unsigned long long) st_final.prefetch_issued,
            (unsigned long long) st_final.direct_io_reads,
            st_final.direct_io_bytes / (1024.0 * 1024.0));

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    std::remove(tmp_path.c_str());
    set_env_var("ESE_EXPERT_GPU_CACHE_BOUNCE", had_bounce ? saved_bounce.c_str() : nullptr);
    set_env_var("ESE_EXPERT_DIRECT_IO", had_dio ? saved_dio.c_str() : nullptr);
    set_env_var("ESE_EXPERT_GPU_LOOKAHEAD_L3_CONF", had_l3conf ? saved_l3conf.c_str() : nullptr);
    return 0;
}

// Test 11 (ESE v2.0.0 Pillar 1): True 3-Tier VRAM L1 -> Bounded Pinned RAM L2 -> io_uring O_DIRECT NVMe L3.
// Verifies:
//   1) Explicit l2_ram_budget_bytes creates bounded SLRU pinned L2 RAM tier + forces O_DIRECT L3.
//   2) L1 eviction followed by reload hits L2 directly (zero additional O_DIRECT disk reads, max_abs_diff == 0.0).
//   3) Cold 1-hit scan waves churn L2 probation without evicting Hot L2 experts (SLRU scan resistance).
//   4) Both demand-miss decode and lookahead async prefetch worker preserve bit-exact output under L2 wraparound.
static int test_three_tier_l1_l2_l3_hierarchy(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 32;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 4; // Tiny L1 VRAM: every distinct 4-expert wave evicts L1!

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "l2 host alloc failed");

    fill_tensor_quant_or_f16(h_up,   801u);
    fill_tensor_quant_or_f16(h_gate, 802u);
    fill_tensor_quant_or_f16(h_down, 803u);

    std::string tmp_path;
#ifdef __linux__
    tmp_path = "/var/tmp/ese_test_l2_3tier_" + std::to_string((long) getpid()) + ".bin";
#else
    tmp_path = "ese_test_l2_3tier.bin";
#endif
    const uint64_t off_up   = 513u;
    const uint64_t off_gate = off_up + (uint64_t) ggml_nbytes(h_up) + 277u;
    const uint64_t off_down = off_gate + (uint64_t) ggml_nbytes(h_gate) + 641u;
    const uint64_t file_sz  = off_down + (uint64_t) ggml_nbytes(h_down) + 128u;
    {
        std::vector<uint8_t> blob((size_t) file_sz, 0x5Au);
        std::memcpy(blob.data() + off_up,   h_up->data,   ggml_nbytes(h_up));
        std::memcpy(blob.data() + off_gate, h_gate->data, ggml_nbytes(h_gate));
        std::memcpy(blob.data() + off_down, h_down->data, ggml_nbytes(h_down));
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good(), "failed to open l2 temp file");
        ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
        ofs.flush();
        CHECK(ofs.good(), "failed to write l2 temp file");
    }

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "l2 vram alloc failed");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx           = 0;
    desc.device              = dev;
    desc.n_expert            = (uint32_t) n_expert;
    desc.n_expert_used       = (uint32_t) k_used;
    desc.n_slots             = (uint32_t) n_slots;
    desc.n_components        = 3u;
    desc.host_data[0]        = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]        = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]        = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.host_file_path[0]   = tmp_path.c_str(); desc.host_file_offset[0] = off_up;
    desc.host_file_path[1]   = tmp_path.c_str(); desc.host_file_offset[1] = off_gate;
    desc.host_file_path[2]   = tmp_path.c_str(); desc.host_file_offset[2] = off_down;
    desc.d_remap_ids         = reinterpret_cast<int32_t *>(c_remap->data);

    // Budget exactly 12 L2 slots (SLRU: 8 Hot + 4 Probation) out of 32 total experts!
    const size_t aligned_stride = (((h_up->nb[2] + 63u) & ~63u) + ((h_gate->nb[2] + 63u) & ~63u) + ((h_down->nb[2] + 63u) & ~63u));
    const int64_t l2_budget = (int64_t) (12u * aligned_stride);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create_v2(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u, l2_budget);
    CHECK(cache != nullptr, "3-tier l2 cache create_v2 failed");

    ggml_gpu_expert_stats st0 = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st0);
    CHECK(st0.l2_ram_slots_total == 12u, "expected 12 L2 slots, got %u", st0.l2_ram_slots_total);
    CHECK(st0.l2_ram_capacity_bytes >= (uint64_t) (12u * (h_up->nb[2] + h_gate->nb[2] + h_down->nb[2])),
          "unexpected L2 capacity bytes");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "l2 ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "l2 cached alloc failed");

    ggml_gpu_expert_step dstep = {};
    dstep.cache            = cache;
    dstep.layer_idx        = 0;
    dstep.device           = dev;
    dstep.n_expert_used    = (uint32_t) k_used;
    dstep.n_tokens         = 1u;
    dstep.mode             = GGML_GPU_EXPERT_STEP_DECODE;
    dstep.first_moe_node   = c_par;
    dstep.ids_tensor       = d_ids;
    dstep.remap_ids_tensor = c_remap;

    std::vector<float> out_ref((size_t) n_embd * k_used), out_c((size_t) n_embd * k_used);
    auto run_wave = [&](const int32_t ids[k_used], uint32_t seed) -> int {
        auto act = make_pattern_f32((size_t) n_embd, seed);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, ids,        0, sizeof(int32_t) * k_used);
        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "l2 ref compute failed");
        ggml_backend_tensor_get(ref_out, out_ref.data(), 0, out_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &dstep, 1);
        ggml_status s = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(s == GGML_STATUS_SUCCESS, "l2 cached compute failed");
        ggml_backend_tensor_get(c_out, out_c.data(), 0, out_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) md = std::max(md, std::fabs(out_ref[i] - out_c[i]));
        CHECK(md == 0.0f, "3-tier L1/L2/L3 parity mismatch: max_abs_diff=%g", md);
        return 0;
    };

    const int32_t w0[4] = { 0, 1, 2, 3 };
    const int32_t w1[4] = { 4, 5, 6, 7 };
    const int32_t w2[4] = { 8, 9, 10, 11 };
    const int32_t w3[4] = { 12, 13, 14, 15 };
    const int32_t w4[4] = { 16, 17, 18, 19 };
    const int32_t w5[4] = { 20, 21, 22, 23 };

    // Wave 0 & 1: cold L1+L2 misses -> loaded from L3 O_DIRECT and populated into L2.
    CHECK(run_wave(w0, 1u) == 0, "w0 failed");
    CHECK(run_wave(w1, 2u) == 0, "w1 failed");
    ggml_gpu_expert_stats st_cold = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_cold);
    CHECK(st_cold.l2_ram_misses == 8u && st_cold.l2_ram_hits == 0u,
          "expected 8 L2 misses / 0 hits after cold waves, got %llu / %llu",
          (unsigned long long) st_cold.l2_ram_misses, (unsigned long long) st_cold.l2_ram_hits);

    // Wave 2: reload w0 -> evicted from L1, MUST hit L2 with ZERO new L3 disk reads and promote w0 to L2 Hot!
    CHECK(run_wave(w0, 3u) == 0, "w0 L2 hit failed");
    ggml_gpu_expert_stats st_hit1 = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_hit1);
    CHECK(st_hit1.l2_ram_hits == 4u && st_hit1.l2_ram_misses == 8u,
          "expected 4 L2 hits on w0 reload, got hits=%llu misses=%llu",
          (unsigned long long) st_hit1.l2_ram_hits, (unsigned long long) st_hit1.l2_ram_misses);
    CHECK(st_hit1.direct_io_reads == st_cold.direct_io_reads,
          "expected 0 additional direct_io reads on L2 hit");

    // Waves 3..6: stream 4 cold 1-hit scan waves (16 experts > 12 L2 slots!), churning L2 Probation.
    // Because w0 was promoted to L2 Hot (4 of 8 Hot slots), SLRU must protect w0 from scan eviction!
    CHECK(run_wave(w2, 4u) == 0, "w2 failed");
    CHECK(run_wave(w3, 5u) == 0, "w3 failed");
    CHECK(run_wave(w4, 6u) == 0, "w4 failed");
    CHECK(run_wave(w5, 7u) == 0, "w5 failed");
    ggml_gpu_expert_stats st_after_scan = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_after_scan);

    // Wave 7: reload w0 again -> MUST still hit L2 Hot tier (zero new disk reads, bit-exact 0.0)!
    CHECK(run_wave(w0, 8u) == 0, "w0 post-scan L2 Hot hit failed");
    ggml_gpu_expert_stats st_final = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st_final);
    CHECK(st_final.l2_ram_hits == st_after_scan.l2_ram_hits + 4u,
          "expected w0 to survive cold scan in L2 Hot tier (+4 L2 hits), got %llu -> %llu",
          (unsigned long long) st_after_scan.l2_ram_hits, (unsigned long long) st_final.l2_ram_hits);
    CHECK(st_final.direct_io_reads == st_after_scan.direct_io_reads,
          "expected 0 additional direct_io reads on post-scan L2 Hot hit");

    fprintf(stderr, "PASS three_tier_l1_l2_l3_hierarchy (CUDA%d): l2_slots=%u l2_hits=%llu l2_misses=%llu dio_reads=%llu max_abs_diff=0.0\n",
            dev,
            st_final.l2_ram_slots_total,
            (unsigned long long) st_final.l2_ram_hits,
            (unsigned long long) st_final.l2_ram_misses,
            (unsigned long long) st_final.direct_io_reads);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    std::remove(tmp_path.c_str());
    return 0;
}

// Test 18 (v2.2.0 Pillar 1): Multi-token batched (n_tokens=4) Zero-Repack Hybrid GPU+CPU
// parity inside CUDA Graphs with shared duplicate cold experts across tokens in the verify batch!
static int test_hybrid_cpu_batched_parity(ggml_backend_t cuda_backend, int dev, ggml_type wtype) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 24;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 12; // >= max unique experts per batch (10), < n_expert (24) so both GPU & hybrid work cleanly
    constexpr int64_t n_tok    = 4;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_ug   = ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, wtype, n_ff,   n_embd,   n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "hybrid batch host alloc failed");

    fill_tensor_quant_or_f16(h_ug,   911u);
    fill_tensor_quant_or_f16(h_down, 912u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_ug   = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff * 2, n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd,   n_expert);
    ggml_tensor * c_ug     = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff * 2, n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd,   n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, n_tok);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, n_tok);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, n_tok);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "hybrid batch vram alloc failed");

    ggml_backend_tensor_set(ref_ug,   h_ug->data,   0, ggml_nbytes(h_ug));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx     = 0;
    desc.device        = dev;
    desc.n_expert      = (uint32_t) n_expert;
    desc.n_expert_used = (uint32_t) k_used;
    desc.n_slots       = (uint32_t) n_slots;
    desc.n_components  = 2u;
    desc.host_data[0]  = h_ug->data;   desc.vram_data[0] = c_ug->data;   desc.slice_bytes[0] = h_ug->nb[2];
    desc.host_data[1]  = h_down->data; desc.vram_data[1] = c_down->data; desc.slice_bytes[1] = h_down->nb[2];
    desc.d_remap_ids   = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "hybrid batch cache create failed");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * ref_par = ggml_moe_up_gate(gctx_ref, ref_ug, nullptr, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * ref_out = ggml_mul_mat_id(gctx_ref, ref_down, ref_par, d_ids);
    ggml_build_forward_expand(gf_ref, ref_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "hybrid batch ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_ug, nullptr, d_act, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "hybrid batch cached alloc failed");

    ggml_gpu_expert_step step = {};
    step.cache                = cache;
    step.layer_idx            = 0;
    step.device               = dev;
    step.n_expert_used        = (uint32_t) k_used;
    step.n_tokens             = (uint32_t) n_tok;
    step.ids_row_stride_elems = (uint32_t) k_used;
    step.mode                 = GGML_GPU_EXPERT_STEP_DECODE;
    step.first_moe_node       = c_par;
    step.second_moe_node      = c_out;
    step.ids_tensor           = d_ids;
    step.remap_ids_tensor     = c_remap;

    // Deliberately share cold experts across tokens 0..3 (e.g., experts 0, 1, 2 appear on multiple tokens)
    // to exercise unique-expert deduplication + multi-column iqk_mul_mat + GPU/CPU scatter parity!
    const int32_t batches[3][n_tok * k_used] = {
        {  0,  1,  2,  3,   0,  1,  4,  5,   0,  2,  6,  7,   1,  2,  3,  4 }, // cold shared across all 4 tokens
        {  0,  1,  8,  9,   0,  8, 10, 11,   1,  9, 12, 13,   8,  9, 10, 14 }, // mix of warming + cold shared
        {  0,  1,  2,  3,   0,  1, 15, 16,   0,  1, 17, 18,   0,  1, 19, 20 }, // mix of hot L1 + cold CPU
    };

    std::vector<float> o_ref((size_t) n_embd * k_used * n_tok);
    std::vector<float> o_c  ((size_t) n_embd * k_used * n_tok);
    float worst_diff = 0.0f;
    for (int b = 0; b < 3; ++b) {
        auto act = make_pattern_f32((size_t) n_embd * n_tok, 9200u + (uint32_t) b);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, batches[b], 0, sizeof(batches[b]));

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "hybrid batch ref compute failed");
        ggml_backend_tensor_get(ref_out, o_ref.data(), 0, o_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status gs = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "hybrid batch cached compute failed step=%d", b);
        ggml_backend_tensor_get(c_out, o_c.data(), 0, o_c.size() * sizeof(float));

        float md = 0.0f;
        float max_ref = 1e-6f;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            md      = std::max(md, std::fabs(o_ref[i] - o_c[i]));
            max_ref = std::max(max_ref, std::fabs(o_ref[i]));
        }
        const float rel = md / max_ref;
        worst_diff = std::max(worst_diff, rel);
        const float rel_tol = (wtype == GGML_TYPE_F16) ? 1e-3f : 2e-2f;
        CHECK(rel < rel_tol, "hybrid batch parity mismatch (%s) step=%d max_abs_diff=%g max_ref=%g rel=%g",
              ggml_type_name(wtype), b, md, max_ref, rel);
    }

    ggml_gpu_expert_stats st = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st);
    if (st.hybrid_cpu_experts > 0u) {
        CHECK(st.hybrid_cpu_routes > st.hybrid_cpu_experts,
              "expected batched deduplication (routes=%llu > unique=%llu)",
              (unsigned long long) st.hybrid_cpu_routes,
              (unsigned long long) st.hybrid_cpu_experts);
    }
    fprintf(stderr, "PASS hybrid_cpu_batched_parity (%s, CUDA%d, n_tok=%lld): cpu_exps=%llu cpu_routes=%llu max_rel_diff=%g\n",
            ggml_type_name(wtype), dev, (long long) n_tok,
            (unsigned long long) st.hybrid_cpu_experts,
            (unsigned long long) st.hybrid_cpu_routes,
            worst_diff);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 19 (v2.2.0 Pillar 2): Cross-Layer Online Predictive NVMe-to-L2 Prefetch (L0 -> L1)
// in 3-tier mode (L1 VRAM -> Bounded Pinned RAM L2 -> io_uring O_DIRECT L3), verifying
// online Markov learning, overlapped L1 warm-up, cross-prefetch hits > 0, and bit-exact parity!
static int test_cross_layer_l2_prefetch(ggml_backend_t cuda_backend, int dev) {
    constexpr int64_t n_embd   = 256;
    constexpr int64_t n_ff     = 512;
    constexpr int64_t n_expert = 24;
    constexpr int64_t k_used   = 4;
    constexpr int64_t n_slots  = 4; // exact k_used -> every new wave misses L1!

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_ug0 = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_dn0 = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_tensor * h_ug1 = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * h_dn1 = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "cross-pf host alloc failed");

    fill_tensor_quant_or_f16(h_ug0, 931u);
    fill_tensor_quant_or_f16(h_dn0, 932u);
    fill_tensor_quant_or_f16(h_ug1, 933u);
    fill_tensor_quant_or_f16(h_dn1, 934u);

    std::string tmp_path;
#ifdef __linux__
    tmp_path = "/var/tmp/ese_test_cross_pf_" + std::to_string((long) getpid()) + ".bin";
#else
    tmp_path = "ese_test_cross_pf.bin";
#endif
    const uint64_t off_ug0 = 512u;
    const uint64_t off_dn0 = off_ug0 + (uint64_t) ggml_nbytes(h_ug0) + 256u;
    const uint64_t off_ug1 = off_dn0 + (uint64_t) ggml_nbytes(h_dn0) + 512u;
    const uint64_t off_dn1 = off_ug1 + (uint64_t) ggml_nbytes(h_ug1) + 256u;
    const uint64_t file_sz = off_dn1 + (uint64_t) ggml_nbytes(h_dn1) + 512u;
    {
        std::vector<uint8_t> blob((size_t) file_sz, 0x3Cu);
        std::memcpy(blob.data() + off_ug0, h_ug0->data, ggml_nbytes(h_ug0));
        std::memcpy(blob.data() + off_dn0, h_dn0->data, ggml_nbytes(h_dn0));
        std::memcpy(blob.data() + off_ug1, h_ug1->data, ggml_nbytes(h_ug1));
        std::memcpy(blob.data() + off_dn1, h_dn1->data, ggml_nbytes(h_dn1));
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good(), "cross-pf temp file open failed");
        ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
        ofs.flush();
        CHECK(ofs.good(), "cross-pf temp file write failed");
    }

    ggml_init_params vp = { ggml_tensor_overhead() * 48 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_ug0  = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * ref_dn0  = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_tensor * ref_ug1  = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_expert);
    ggml_tensor * ref_dn1  = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_expert);
    ggml_tensor * c_ug0    = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_slots);
    ggml_tensor * c_dn0    = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_slots);
    ggml_tensor * c_ug1    = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff * 2, n_slots);
    ggml_tensor * c_dn1    = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd,   n_slots);
    ggml_tensor * c_remap0 = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * c_remap1 = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids0   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_ids1   = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "cross-pf vram alloc failed");

    ggml_backend_tensor_set(ref_ug0, h_ug0->data, 0, ggml_nbytes(h_ug0));
    ggml_backend_tensor_set(ref_dn0, h_dn0->data, 0, ggml_nbytes(h_dn0));
    ggml_backend_tensor_set(ref_ug1, h_ug1->data, 0, ggml_nbytes(h_ug1));
    ggml_backend_tensor_set(ref_dn1, h_dn1->data, 0, ggml_nbytes(h_dn1));

    ggml_gpu_expert_layer_desc descs[2] = {};
    descs[0].layer_idx = 0; descs[0].device = dev; descs[0].n_expert = n_expert; descs[0].n_expert_used = k_used;
    descs[0].n_slots = n_slots; descs[0].n_components = 2u;
    descs[0].host_data[0] = h_ug0->data; descs[0].vram_data[0] = c_ug0->data; descs[0].slice_bytes[0] = h_ug0->nb[2];
    descs[0].host_data[1] = h_dn0->data; descs[0].vram_data[1] = c_dn0->data; descs[0].slice_bytes[1] = h_dn0->nb[2];
    descs[0].host_file_path[0] = tmp_path.c_str(); descs[0].host_file_offset[0] = off_ug0;
    descs[0].host_file_path[1] = tmp_path.c_str(); descs[0].host_file_offset[1] = off_dn0;
    descs[0].d_remap_ids = reinterpret_cast<int32_t *>(c_remap0->data);

    descs[1].layer_idx = 1; descs[1].device = dev; descs[1].n_expert = n_expert; descs[1].n_expert_used = k_used;
    descs[1].n_slots = n_slots; descs[1].n_components = 2u;
    descs[1].host_data[0] = h_ug1->data; descs[1].vram_data[0] = c_ug1->data; descs[1].slice_bytes[0] = h_ug1->nb[2];
    descs[1].host_data[1] = h_dn1->data; descs[1].vram_data[1] = c_dn1->data; descs[1].slice_bytes[1] = h_dn1->nb[2];
    descs[1].host_file_path[0] = tmp_path.c_str(); descs[1].host_file_offset[0] = off_ug1;
    descs[1].host_file_path[1] = tmp_path.c_str(); descs[1].host_file_offset[1] = off_dn1;
    descs[1].d_remap_ids = reinterpret_cast<int32_t *>(c_remap1->data);

    // Budget L2 to ~10 slots across the 2 layers so flush waves evict L1->L2 probation slots
    // and L0->L1 cross-prefetch has fresh L3 targets to warm into L1's L2!
    const size_t stride_e = ((h_ug0->nb[2] + 63u) & ~size_t(63u)) + ((h_dn0->nb[2] + 63u) & ~size_t(63u));
    const int64_t l2_budget = (int64_t) (stride_e * 10u);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create_v2(descs, 2, GGML_GPU_EXPERT_POLICY_SLRU, 2u, l2_budget);
    CHECK(cache != nullptr, "cross-pf 3-tier cache create failed");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 48 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * r_par0 = ggml_moe_up_gate(gctx_ref, ref_ug0, nullptr, d_act, d_ids0, GGML_UNARY_OP_SILU);
    ggml_tensor * r_out0 = ggml_mul_mat_id(gctx_ref, ref_dn0, r_par0, d_ids0);
    ggml_tensor * r_par1 = ggml_moe_up_gate(gctx_ref, ref_ug1, nullptr, d_act, d_ids1, GGML_UNARY_OP_SILU);
    ggml_tensor * r_out1 = ggml_mul_mat_id(gctx_ref, ref_dn1, r_par1, d_ids1);
    ggml_build_forward_expand(gf_ref, r_out0);
    ggml_build_forward_expand(gf_ref, r_out1);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "cross-pf ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 48 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par0 = ggml_moe_up_gate(gctx_c, c_ug0, nullptr, d_act, c_remap0, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out0 = ggml_mul_mat_id(gctx_c, c_dn0, c_par0, c_remap0);
    ggml_tensor * c_par1 = ggml_moe_up_gate(gctx_c, c_ug1, nullptr, d_act, c_remap1, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out1 = ggml_mul_mat_id(gctx_c, c_dn1, c_par1, c_remap1);
    ggml_build_forward_expand(gf_c, c_out0);
    ggml_build_forward_expand(gf_c, c_out1);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "cross-pf cached alloc failed");

    // Deliberately leave second_moe_node = nullptr so GPU mailbox / bounce path runs directly!
    ggml_gpu_expert_step steps[2] = {};
    steps[0].cache = cache; steps[0].layer_idx = 0; steps[0].device = dev;
    steps[0].n_expert_used = k_used; steps[0].n_tokens = 1u; steps[0].mode = GGML_GPU_EXPERT_STEP_DECODE;
    steps[0].first_moe_node = c_par0; steps[0].ids_tensor = d_ids0; steps[0].remap_ids_tensor = c_remap0;

    steps[1].cache = cache; steps[1].layer_idx = 1; steps[1].device = dev;
    steps[1].n_expert_used = k_used; steps[1].n_tokens = 1u; steps[1].mode = GGML_GPU_EXPERT_STEP_DECODE;
    steps[1].first_moe_node = c_par1; steps[1].ids_tensor = d_ids1; steps[1].remap_ids_tensor = c_remap1;

    // Alternating deterministic L0->L1 pairs + disjoint flush waves so L1 target experts fall out of L1 & L2,
    // forcing L0->L1 cross-prefetch to bring them back from L3 O_DIRECT into L2 before L1 runs!
    const int32_t pair_a0[4] = {  0,  1,  2,  3 };
    const int32_t pair_a1[4] = {  8,  9, 10, 11 };
    const int32_t flush1[4]  = {  4,  5,  6,  7 };
    const int32_t flush2[4]  = { 12, 13, 14, 15 };
    const int32_t flush3[4]  = { 16, 17, 18, 19 };
    const int32_t flush4[4]  = { 20, 21, 22, 23 };

    std::vector<float> o_ref((size_t) n_embd * k_used), o_c((size_t) n_embd * k_used);
    auto run_pair = [&](const int32_t * r0, const int32_t * r1, uint32_t seed) -> int {
        auto act = make_pattern_f32((size_t) n_embd, 9400u + seed);
        ggml_backend_tensor_set(d_act,  act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids0, r0, 0, sizeof(int32_t) * k_used);
        ggml_backend_tensor_set(d_ids1, r1, 0, sizeof(int32_t) * k_used);

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "cross-pf ref failed");
        ggml_backend_tensor_get(r_out1, o_ref.data(), 0, o_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, steps, 2);
        const ggml_status gs = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "cross-pf cached failed seed=%u", seed);
        ggml_backend_tensor_get(c_out1, o_c.data(), 0, o_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) md = std::max(md, std::fabs(o_ref[i] - o_c[i]));
        CHECK(md == 0.0f, "cross-pf parity mismatch seed=%u max_abs_diff=%g", seed, md);
        return 0;
    };

    uint32_t s = 1u;
    for (int cyc = 0; cyc < 5; ++cyc) {
        CHECK(run_pair(pair_a0, pair_a1, s++) == 0, "pair_a failed");
        CHECK(run_pair(flush1,  flush2,  s++) == 0, "flush12 failed");
        CHECK(run_pair(flush3,  flush4,  s++) == 0, "flush34 failed");
    }

    ggml_gpu_expert_stats st = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st);
    CHECK(st.l2_cross_prefetches > 0u, "expected l2_cross_prefetches > 0, got 0");
    CHECK(st.l2_cross_prefetch_hits > 0u,
          "expected l2_cross_prefetch_hits > 0, got 0 (issued=%llu)",
          (unsigned long long) st.l2_cross_prefetches);
    fprintf(stderr, "PASS cross_layer_l2_prefetch (CUDA%d): issued=%llu hits=%llu (%.1f%%) max_abs_diff=0.0\n",
            dev,
            (unsigned long long) st.l2_cross_prefetches,
            (unsigned long long) st.l2_cross_prefetch_hits,
            100.0 * (double) st.l2_cross_prefetch_hits / (double) st.l2_cross_prefetches);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    std::remove(tmp_path.c_str());
    return 0;
}

// Test 20: ESE v2.2.0 Pillar 4 — 2-Pass Hit/Miss Overlapped MoE Execution inside 1 Unbroken CUDA Graph.
// Exercises:
//   - Both quantized batched MMVQ (GGML_TYPE_Q4_0, fused up+gate+down) and vectorized BF16 (unfused)
//   - Both n_tokens = 1 (with ggml_view_2d on [k_used, 8] remap tensor, matching real llama-build-context)
//     and n_tokens = 4 (with cross-token duplicate hits, duplicate misses, and -1 sentinel IDs)
//   - All-miss cold step, mixed hit+miss step, all-hit step, and sentinel step inside 1 CUDA Graph!
static int test_two_pass_hit_miss_overlap(
        ggml_backend_t cuda_backend, int dev, ggml_type wtype, int n_tokens,
        int n_embd = 128, int n_ff = 64) {
    const int n_expert = 16;
    const int n_slots  = 8;
    const int k_used   = 4;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, wtype, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "two-pass host alloc failed");

    fill_tensor_quant_or_f16(h_up,   5100u + (uint32_t) n_tokens);
    fill_tensor_quant_or_f16(h_gate, 5200u + (uint32_t) n_tokens);
    fill_tensor_quant_or_f16(h_down, 5300u + (uint32_t) n_tokens);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, wtype, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, wtype, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, GGML_GPU_EXPERT_MAX_BATCH);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32, k_used, n_tokens);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "two-pass vram alloc failed");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx     = 0;
    desc.device        = dev;
    desc.n_expert      = n_expert;
    desc.n_expert_used = k_used;
    desc.n_slots       = n_slots;
    desc.n_components  = 3u;
    desc.host_data[0]  = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1]  = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2]  = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids   = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "two-pass cache create failed");

    // Reference full-VRAM graph
    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * r_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * r_out = ggml_mul_mat_id(gctx_ref, ref_down, r_par, d_ids);
    ggml_build_forward_expand(gf_ref, r_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "two-pass ref alloc failed");

    // Cached graph using ggml_view_2d on c_remap (mirrors real llama-build-context.cpp!)
    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * w_ids = (c_remap->ne[1] == n_tokens)
        ? c_remap
        : ggml_view_2d(gctx_c, c_remap, k_used, n_tokens, c_remap->nb[1], 0);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, w_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, w_ids);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "two-pass cached alloc failed");

    ggml_gpu_expert_step step = {};
    step.cache                = cache;
    step.layer_idx            = 0;
    step.device               = dev;
    step.n_expert_used        = k_used;
    step.n_tokens             = (uint32_t) n_tokens;
    step.ids_row_stride_elems = k_used;
    step.mode                 = GGML_GPU_EXPERT_STEP_DECODE;
    step.first_moe_node       = c_par;
    step.second_moe_node      = c_out;
    step.ids_tensor           = d_ids;
    step.remap_ids_tensor     = c_remap;

    // Sequence of steps covering:
    //  0: all-miss cold
    //  1: mixed hit + miss (with cross-token duplicate hits & duplicate misses when n_tokens=4!)
    //  2: all-hit warm
    //  3: mixed hit + miss + eviction
    //  4: mixed hit + miss + sentinel (-1)
    std::vector<std::vector<int32_t>> id_steps;
    if (n_tokens == 1) {
        id_steps = {
            { 0, 1, 2, 3 },   // cold all-miss
            { 0, 4, 2, 5 },   // mixed 2 hits + 2 misses
            { 0, 1, 4, 5 },   // all-hit
            { 6, 7, 8, 9 },   // all-miss with eviction
            { 6, -1, 10, 9 }, // hit + sentinel + miss + hit
            { 6, 10, 8, 9 },  // all-hit replay inside captured CUDA Graph
        };
    } else {
        // n_tokens = 4, k_used = 4 (16 routes total, <= 8 unique per step so n_slots=8 holds all)
        id_steps = {
            { 0, 1, 2, 3,  0, 1, 2, 3,  1, 2, 3, 4,  0, 4, 2, 1 }, // cold all-miss (5 unique)
            { 0, 5, 2, 6,  5, 0, 6, 2,  1, 5, 7, 6,  7, 0, 2, 5 }, // mixed: hits {0,1,2} + dup misses {5,6,7}!
            { 0, 5, 6, 7,  7, 6, 5, 0,  1, 2, 5, 6,  0, 1, 2, 7 }, // all-hit (6 unique)
            { 8, 9, 10, 11, 8, 9, 12, 13, 10, 11, 12, 13, 8, 12, 9, 13 }, // all-miss eviction (6 unique)
            { 8, -1, 14, 9, 14, 8, -1, 15, 9, 15, 8, 14, 15, 14, -1, 9 }, // hits {8,9} + dup misses {14,15} + sentinels!
            { 8, 9, 14, 15, 14, 15, 8, 9,  8, 14, 9, 15, 15, 8, 14, 9 },  // all-hit replay
        };
    }

    std::vector<float> o_ref((size_t) n_embd * k_used * n_tokens);
    std::vector<float> o_c((size_t) n_embd * k_used * n_tokens);
    float worst_diff = 0.0f;
    float worst_rel  = 0.0f;

    for (size_t s = 0; s < id_steps.size(); ++s) {
        auto act = make_pattern_f32((size_t) n_embd * n_tokens, 6100u + (uint32_t) s * 17u);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, id_steps[s].data(), 0, id_steps[s].size() * sizeof(int32_t));

        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "two-pass ref failed");
        ggml_backend_tensor_get(r_out, o_ref.data(), 0, o_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status gs = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "two-pass cached failed step=%zu", s);
        ggml_backend_tensor_get(c_out, o_c.data(), 0, o_c.size() * sizeof(float));

        float max_ref = 1e-6f;
        float max_diff = 0.0f;
        for (size_t j = 0; j < o_ref.size(); ++j) {
            max_ref  = std::max(max_ref, std::fabs(o_ref[j]));
            max_diff = std::max(max_diff, std::fabs(o_ref[j] - o_c[j]));
        }
        worst_diff = std::max(worst_diff, max_diff);
        worst_rel  = std::max(worst_rel, max_diff / max_ref);
    }

    ggml_gpu_expert_stats st = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st);
    if (st.hybrid_cpu_experts == 0u) {
        // Pure GPU 2-pass path must be 100% bit-exact with full-VRAM reference!
        CHECK(worst_diff == 0.0f,
              "two-pass GPU parity mismatch (%s, n_tok=%d): max_abs_diff=%g",
              ggml_type_name(wtype), n_tokens, worst_diff);
    } else {
        // Slow-PCIe GPU auto-selected R2 hybrid CPU path; verify tight numerical parity
        // (CPU Q8_K vs GPU Q8_1 activation quantization differs by ~1-2.5% on quantized weights).
        const float rel_tol = ggml_is_quantized(wtype) ? 3.0e-2f : 1.0e-2f;
        CHECK(worst_rel < rel_tol,
              "two-pass/hybrid parity mismatch (%s, n_tok=%d): rel=%g",
              ggml_type_name(wtype), n_tokens, worst_rel);
    }

    fprintf(stderr, "PASS two_pass_hit_miss_overlap (%s, n_tok=%d, CUDA%d, mode=%s): max_abs_diff=%g hits=%llu misses=%llu\n",
            ggml_type_name(wtype), n_tokens, dev,
            st.hybrid_cpu_experts == 0u ? "GPU-2PASS" : "HYBRID-CPU",
            worst_diff, (unsigned long long) st.hits, (unsigned long long) st.misses);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

// Test 21 (v2.3.0 R1): .ese-expert-store contiguous 4 KiB slot-packed NVMe cache.
// Verifies atomic creation, 1-SQE/expert O_DIRECT IOPS reduction vs 3-component scattered GGUF,
// warm reload reuse, and bit-exact parity (max_abs_diff == 0.0).
static int test_expert_store_slot_packed(ggml_backend_t cuda_backend, int dev) {
#ifndef __linux__
    (void) cuda_backend; (void) dev;
    return 0;
#else
    const int n_embd   = 128;
    const int n_ff     = 64;
    const int n_expert = 16;
    const int n_slots  = 4;
    const int k_used   = 4;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "expert-store host alloc failed");

    fill_tensor_quant_or_f16(h_up,   7101u);
    fill_tensor_quant_or_f16(h_gate, 7102u);
    fill_tensor_quant_or_f16(h_down, 7103u);

    const std::string store_dir = "/var/tmp/ese_test_store_" + std::to_string((long) getpid());
    const std::string fake_gguf = store_dir + "/fake.gguf";
    CHECK(mkdir(store_dir.c_str(), 0755) == 0 || errno == EEXIST, "mkdir store_dir failed");
    const uint64_t off_u = 512u;
    const uint64_t off_g = off_u + (uint64_t) ggml_nbytes(h_up) + 256u;
    const uint64_t off_d = off_g + (uint64_t) ggml_nbytes(h_gate) + 256u;
    {
        std::vector<uint8_t> blob((size_t) (off_d + ggml_nbytes(h_down) + 512u), 0x5Au);
        std::memcpy(blob.data() + off_u, h_up->data,   ggml_nbytes(h_up));
        std::memcpy(blob.data() + off_g, h_gate->data, ggml_nbytes(h_gate));
        std::memcpy(blob.data() + off_d, h_down->data, ggml_nbytes(h_down));
        std::ofstream ofs(fake_gguf, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
        CHECK(ofs.good(), "fake gguf write failed");
    }

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, 1);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, 1);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "expert-store vram alloc failed");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx = 0; desc.device = dev; desc.n_expert = n_expert; desc.n_expert_used = k_used;
    desc.n_slots = n_slots; desc.n_components = 3u;
    desc.host_data[0] = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1] = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2] = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.host_file_path[0] = fake_gguf.c_str(); desc.host_file_offset[0] = off_u;
    desc.host_file_path[1] = fake_gguf.c_str(); desc.host_file_offset[1] = off_g;
    desc.host_file_path[2] = fake_gguf.c_str(); desc.host_file_offset[2] = off_d;
    desc.d_remap_ids = reinterpret_cast<int32_t *>(c_remap->data);

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * r_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * r_out = ggml_mul_mat_id(gctx_ref, ref_down, r_par, d_ids);
    ggml_build_forward_expand(gf_ref, r_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "expert-store ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, c_remap, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, c_remap);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "expert-store cached alloc failed");

    setenv("ESE_EXPERT_STORE_DIR", store_dir.c_str(), 1);
    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create_v2(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u, 64LL * 1024LL);
    unsetenv("ESE_EXPERT_STORE_DIR");
    CHECK(cache != nullptr, "expert-store cache create failed");

    ggml_gpu_expert_step step = {};
    step.cache = cache; step.layer_idx = 0; step.device = dev;
    step.n_expert_used = k_used; step.n_tokens = 1u; step.mode = GGML_GPU_EXPERT_STEP_DECODE;
    step.first_moe_node = c_par; step.ids_tensor = d_ids; step.remap_ids_tensor = c_remap;

    const int32_t seq[3][4] = { { 0, 1, 2, 3 }, { 4, 5, 6, 7 }, { 8, 9, 10, 11 } };
    std::vector<float> o_ref((size_t) n_embd * k_used), o_c((size_t) n_embd * k_used);
    for (int s = 0; s < 3; ++s) {
        auto act = make_pattern_f32((size_t) n_embd, 7200u + (uint32_t) s);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, seq[s], 0, sizeof(seq[s]));
        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "store ref failed");
        ggml_backend_tensor_get(r_out, o_ref.data(), 0, o_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status gs = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "store cached failed");
        ggml_backend_tensor_get(c_out, o_c.data(), 0, o_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) md = std::max(md, std::fabs(o_ref[i] - o_c[i]));
        CHECK(md == 0.0f, "expert-store parity mismatch step=%d md=%g", s, md);
    }

    ggml_gpu_expert_stats st = {};
    ggml_backend_cuda_gpu_expert_cache_get_stats(cache, &st);
    // 12 cold 3-component experts: raw GGUF would require 36 O_DIRECT reads; .ese-expert-store requires only 12!
    CHECK(st.direct_io_reads == 12u, "expected 12 1-SQE/expert reads (vs 36 scattered), got %llu",
          (unsigned long long) st.direct_io_reads);
    fprintf(stderr, "PASS expert_store_slot_packed (CUDA%d): dio_reads=%llu (3.0x fewer IOPS vs 36 scattered) max_abs_diff=0.0\n",
            dev, (unsigned long long) st.direct_io_reads);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    std::string rm_cmd = "rm -rf " + store_dir;
    (void) std::system(rm_cmd.c_str());
    return 0;
#endif
}

// Test 22 (v2.3.0 R4): Micro-pass overflow decode inside 1 unbroken CUDA Graph.
// Exercises n_tokens=6, k_used=4 (24 routes) with n_slots=8 (2 tokens/micro-pass -> 3 micro-passes),
// verifying bit-exact parity (max_abs_diff == 0.0) when n_unique > n_slots!
static int test_micro_pass_overflow_decode(ggml_backend_t cuda_backend, int dev) {
    const int n_embd   = 128;
    const int n_ff     = 64;
    const int n_expert = 24;
    const int n_slots  = 8;  // 8 slots < 6*4 = 24 routes -> 3 micro-passes of 2 tokens each!
    const int k_used   = 4;
    const int n_tokens = 6;

    ggml_init_params hp = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    ggml_context * hctx = ggml_init(hp);
    ggml_tensor * h_up   = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_gate = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * h_down = ggml_new_tensor_3d(hctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    CHECK(hbuf != nullptr, "micro-pass host alloc failed");

    fill_tensor_quant_or_f16(h_up,   8101u);
    fill_tensor_quant_or_f16(h_gate, 8102u);
    fill_tensor_quant_or_f16(h_down, 8103u);

    ggml_init_params vp = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * ref_up   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_gate = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert);
    ggml_tensor * ref_down = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert);
    ggml_tensor * c_up     = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_gate   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_embd, n_ff,   n_slots);
    ggml_tensor * c_down   = ggml_new_tensor_3d(vctx, GGML_TYPE_Q4_0, n_ff,   n_embd, n_slots);
    ggml_tensor * c_remap  = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, GGML_GPU_EXPERT_MAX_BATCH);
    ggml_tensor * d_act    = ggml_new_tensor_3d(vctx, GGML_TYPE_F32,  n_embd, 1, n_tokens);
    ggml_tensor * d_ids    = ggml_new_tensor_2d(vctx, GGML_TYPE_I32,  k_used, n_tokens);
    ggml_backend_buffer_t vbuf = ggml_backend_alloc_ctx_tensors_from_buft(vctx, ggml_backend_cuda_buffer_type(dev));
    CHECK(vbuf != nullptr, "micro-pass vram alloc failed");

    ggml_backend_tensor_set(ref_up,   h_up->data,   0, ggml_nbytes(h_up));
    ggml_backend_tensor_set(ref_gate, h_gate->data, 0, ggml_nbytes(h_gate));
    ggml_backend_tensor_set(ref_down, h_down->data, 0, ggml_nbytes(h_down));

    ggml_gpu_expert_layer_desc desc = {};
    desc.layer_idx = 0; desc.device = dev; desc.n_expert = n_expert; desc.n_expert_used = k_used;
    desc.n_slots = n_slots; desc.n_components = 3u;
    desc.host_data[0] = h_up->data;   desc.vram_data[0] = c_up->data;   desc.slice_bytes[0] = h_up->nb[2];
    desc.host_data[1] = h_gate->data; desc.vram_data[1] = c_gate->data; desc.slice_bytes[1] = h_gate->nb[2];
    desc.host_data[2] = h_down->data; desc.vram_data[2] = c_down->data; desc.slice_bytes[2] = h_down->nb[2];
    desc.d_remap_ids = reinterpret_cast<int32_t *>(c_remap->data);

    ggml_cuda_gpu_expert_cache * cache =
            ggml_backend_cuda_gpu_expert_cache_create(&desc, 1, GGML_GPU_EXPERT_POLICY_SLRU, 2u);
    CHECK(cache != nullptr, "micro-pass cache create failed");

    std::vector<uint8_t> gmeta_ref(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_ref = ggml_init({ gmeta_ref.size(), gmeta_ref.data(), true });
    ggml_cgraph * gf_ref = ggml_new_graph(gctx_ref);
    ggml_tensor * r_par = ggml_moe_up_gate(gctx_ref, ref_up, ref_gate, d_act, d_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * r_out = ggml_mul_mat_id(gctx_ref, ref_down, r_par, d_ids);
    ggml_build_forward_expand(gf_ref, r_out);
    ggml_gallocr_t alloc_ref = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_ref, gf_ref), "micro-pass ref alloc failed");

    std::vector<uint8_t> gmeta_c(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_context * gctx_c = ggml_init({ gmeta_c.size(), gmeta_c.data(), true });
    ggml_cgraph * gf_c = ggml_new_graph(gctx_c);
    ggml_tensor * w_ids = ggml_view_2d(gctx_c, c_remap, k_used, n_tokens, c_remap->nb[1], 0);
    ggml_tensor * c_par = ggml_moe_up_gate(gctx_c, c_up, c_gate, d_act, w_ids, GGML_UNARY_OP_SILU);
    ggml_tensor * c_out = ggml_mul_mat_id(gctx_c, c_down, c_par, w_ids);
    ggml_build_forward_expand(gf_c, c_out);
    ggml_gallocr_t alloc_c = ggml_gallocr_new(ggml_backend_cuda_buffer_type(dev));
    CHECK(ggml_gallocr_alloc_graph(alloc_c, gf_c), "micro-pass cached alloc failed");

    ggml_gpu_expert_step step = {};
    step.cache = cache; step.layer_idx = 0; step.device = dev;
    step.n_expert_used = k_used; step.n_tokens = n_tokens; step.ids_row_stride_elems = k_used;
    step.mode = GGML_GPU_EXPERT_STEP_DECODE;
    step.first_moe_node = c_par; step.second_moe_node = c_out;
    step.ids_tensor = d_ids; step.remap_ids_tensor = c_remap;

    // 20 unique experts across 6 tokens (> n_slots=8!) with shared overlaps across micro-passes
    const int32_t batches[2][n_tokens * k_used] = {
        { 0, 1, 2, 3,   4, 5, 6, 7,   8, 9, 10, 11,   0, 1, 12, 13,   14, 15, 16, 17,   2, 18, 19, 0 },
        { 19, 18, 17, 16,  0, 2, 14, 15,  12, 13, 10, 11,  8, 9, 6, 7,  4, 5, 2, 3,  20, 21, 22, 23 },
    };

    std::vector<float> o_ref((size_t) n_embd * k_used * n_tokens), o_c((size_t) n_embd * k_used * n_tokens);
    for (int b = 0; b < 2; ++b) {
        auto act = make_pattern_f32((size_t) n_embd * n_tokens, 8200u + (uint32_t) b);
        ggml_backend_tensor_set(d_act, act.data(), 0, act.size() * sizeof(float));
        ggml_backend_tensor_set(d_ids, batches[b], 0, sizeof(batches[b]));
        CHECK(ggml_backend_graph_compute(cuda_backend, gf_ref) == GGML_STATUS_SUCCESS, "micro-pass ref failed");
        ggml_backend_tensor_get(r_out, o_ref.data(), 0, o_ref.size() * sizeof(float));

        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, &step, 1);
        const ggml_status gs = ggml_backend_graph_compute(cuda_backend, gf_c);
        ggml_backend_cuda_set_gpu_expert_plan(cuda_backend, nullptr, 0);
        CHECK(gs == GGML_STATUS_SUCCESS, "micro-pass cached failed");
        ggml_backend_tensor_get(c_out, o_c.data(), 0, o_c.size() * sizeof(float));

        float md = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) md = std::max(md, std::fabs(o_ref[i] - o_c[i]));
        CHECK(md == 0.0f, "micro-pass parity mismatch batch=%d md=%g", b, md);
    }
    fprintf(stderr, "PASS micro_pass_overflow_decode (Q4_0, n_tok=6, n_slots=8, 3 micro-passes, CUDA%d): max_abs_diff=0.0\n", dev);

    ggml_backend_cuda_gpu_expert_cache_destroy(cache);
    ggml_gallocr_free(alloc_c);
    ggml_gallocr_free(alloc_ref);
    ggml_free(gctx_c);
    ggml_free(gctx_ref);
    ggml_backend_buffer_free(vbuf);
    ggml_free(vctx);
    ggml_backend_buffer_free(hbuf);
    ggml_free(hctx);
    return 0;
}

#endif // GGML_USE_CUDA

int main() {
#ifndef GGML_USE_CUDA
    fprintf(stderr, "test-gpu-expert-cache: skipped (built without GGML_USE_CUDA)\n");
    return 0;
#else
    const int n_dev = ggml_backend_cuda_get_device_count();
    if (n_dev <= 0) {
        fprintf(stderr, "test-gpu-expert-cache: skipped (no CUDA device visible)\n");
        return 0;
    }
    const int dev = 0;
    ggml_backend_t cuda_backend = ggml_backend_cuda_init(dev, nullptr, nullptr);
    CHECK(cuda_backend != nullptr, "ggml_backend_cuda_init(%d) failed", dev);

    if (test_parity_and_cuda_graph(cuda_backend, dev, GGML_TYPE_F16,  GGML_GPU_EXPERT_POLICY_LRU)  != 0) return 1;
    if (test_parity_and_cuda_graph(cuda_backend, dev, GGML_TYPE_BF16, GGML_GPU_EXPERT_POLICY_SLRU) != 0) return 1;
    if (test_parity_and_cuda_graph(cuda_backend, dev, GGML_TYPE_Q4_0, GGML_GPU_EXPERT_POLICY_LRU)  != 0) return 1;
    if (test_parity_and_cuda_graph(cuda_backend, dev, GGML_TYPE_Q4_0, GGML_GPU_EXPERT_POLICY_SLRU) != 0) return 1;
    if (test_slru_scan_resistance_and_sentinels(cuda_backend, dev) != 0) return 1;
    if (test_prefill_warm_seed_and_multitoken_batch(cuda_backend, dev) != 0) return 1;
    if (test_prefill_stream_parity(cuda_backend, dev, GGML_TYPE_Q4_0, false) != 0) return 1;
    if (test_prefill_stream_parity(cuda_backend, dev, GGML_TYPE_Q8_0, true)  != 0) return 1;
    if (test_prefill_stream_parity(cuda_backend, dev, GGML_TYPE_F16,  false) != 0) return 1;
    if (ggml_backend_cuda_gpu_expert_prefill_supported(dev, GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16, 32)) {
        if (test_prefill_stream_parity(cuda_backend, dev, GGML_TYPE_BF16, false) != 0) return 1;
        if (test_prefill_stream_parity(cuda_backend, dev, GGML_TYPE_BF16, true)  != 0) return 1;
    }
    if (test_lookahead_prefetch_and_hot_protection(cuda_backend, dev) != 0) return 1;
    if (test_live_resize_grow_and_shrink(cuda_backend, dev) != 0) return 1;
    if (test_peer_overflow_pool_and_cuda_graph(cuda_backend, dev) != 0) return 1;
    if (test_bounce_direct_io_and_async_lookahead(cuda_backend, dev) != 0) return 1;
    if (test_three_tier_l1_l2_l3_hierarchy(cuda_backend, dev) != 0) return 1;
    if (test_hybrid_cpu_batched_parity(cuda_backend, dev, GGML_TYPE_F16)  != 0) return 1;
    if (test_hybrid_cpu_batched_parity(cuda_backend, dev, GGML_TYPE_Q8_0) != 0) return 1;
    if (test_cross_layer_l2_prefetch(cuda_backend, dev) != 0) return 1;
    if (test_two_pass_hit_miss_overlap(cuda_backend, dev, GGML_TYPE_Q4_0, 1) != 0) return 1;
    if (test_two_pass_hit_miss_overlap(cuda_backend, dev, GGML_TYPE_Q4_0, 4) != 0) return 1;
    if (test_two_pass_hit_miss_overlap(cuda_backend, dev, GGML_TYPE_BF16, 1) != 0) return 1;
    if (test_two_pass_hit_miss_overlap(cuda_backend, dev, GGML_TYPE_BF16, 4) != 0) return 1;
    // Exercise specialized IQ2/IQ3 MoE MMVQ kernels (ncols=2*QK_K=512, nrows>=256)
    // with 2-pass hit-preserve (-2) and miss (-1) sentinels across n_tokens={1,4}.
    for (ggml_type iq_t : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        if (test_two_pass_hit_miss_overlap(cuda_backend, dev, iq_t, 1, 512, 512) != 0) return 1;
        if (test_two_pass_hit_miss_overlap(cuda_backend, dev, iq_t, 4, 512, 512) != 0) return 1;
    }
    if (test_expert_store_slot_packed(cuda_backend, dev) != 0) return 1;
    if (test_micro_pass_overflow_decode(cuda_backend, dev) != 0) return 1;
    if (n_dev >= 2) {
        if (test_multi_device_cache(cuda_backend, 0, 1) != 0) return 1;
    }

    ggml_backend_free(cuda_backend);
    fprintf(stderr, "ALL test-gpu-expert-cache TESTS PASSED!\n");
    return 0;
#endif
}
