#include "llama-qwen4exp-ple-cartridge.h"
#include "llama-qwen4exp-ple.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

static bool check_true(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

static qwen4exp_ple_cartridge make_synthetic_cartridge(
        const std::string & name,
        const std::string & domain,
        uint64_t row_start,
        uint64_t n_rows,
        float value_const,
        float idf_val,
        float tau_lo,
        float tau_hi) {
    qwen4exp_ple_cartridge c;
    c.name             = name;
    c.domain           = domain;
    c.head_dim         = 128;
    c.num_heads        = 16;
    c.scale            = 1.0f;
    c.router_tau_lo    = tau_lo;
    c.router_tau_hi    = tau_hi;
    c.router_ema_decay = 0.90f;
    c.num_rows         = n_rows;
    c.weights_is_f16   = false;
    c.weights_f32.assign(size_t(n_rows) * 128, value_const);
    c.row_idf.assign(size_t(n_rows), idf_val);

    uint64_t cap = 16;
    while (cap < n_rows * 2) cap <<= 1;
    c.hash_mask = cap - 1;
    c.hash_keys.assign(size_t(cap), qwen4exp_ple_cartridge::EMPTY_KEY);
    c.hash_slots.assign(size_t(cap), UINT32_MAX);
    for (uint64_t i = 0; i < n_rows; ++i) {
        const uint64_t key = row_start + i;
        uint64_t h = key;
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        uint64_t pos = h & c.hash_mask;
        while (c.hash_keys[pos] != qwen4exp_ple_cartridge::EMPTY_KEY) {
            pos = (pos + 1) & c.hash_mask;
        }
        c.hash_keys[pos]  = key;
        c.hash_slots[pos] = uint32_t(i);
    }
    return c;
}

static bool run_self_tests() {
    qwen4exp_ple_cartridge_bank bank;
    bank.add_cartridge(make_synthetic_cartridge("cuda", "cuda_triton", 1000, 1000, +1.0f, 1.0f, 0.10f, 0.40f));
    bank.add_cartridge(make_synthetic_cartridge("math", "frontier_math", 5000, 1000, -2.0f, 1.0f, 0.10f, 0.40f));
    bank.set_router(qwen4exp_ple_router_mode::AUTO, /*top_k=*/1, /*temperature=*/0.15f);

    std::vector<float> ple(16 * 128, 0.0f);
    std::vector<float> gates;

    // 1. Off-domain sequence (no hits): MUST produce exact 0.0 perturbation
    std::vector<uint64_t> off_rows(16, 999999ULL);
    for (int t = 0; t < 8; ++t) {
        std::fill(ple.begin(), ple.end(), 0.0f);
        bank.apply_token(0, off_rows.data(), 16, ple.data(), 128, &gates);
        if (!check_true(gates[0] == 0.0f && gates[1] == 0.0f, "off-domain gates must be exact 0.0")) return false;
        for (float v : ple) {
            if (!check_true(v == 0.0f, "off-domain PLE delta must be bit-exact 0.0")) return false;
        }
    }

    // 2. CUDA domain sequence (8/16 heads hit cuda cartridge -> inst_score=0.5 > tau_hi=0.4 -> gate=1.0)
    std::vector<uint64_t> cuda_rows(16, 999999ULL);
    for (int h = 0; h < 8; ++h) cuda_rows[h] = 1000ULL + uint64_t(h);
    std::fill(ple.begin(), ple.end(), 0.0f);
    bank.apply_token(1, cuda_rows.data(), 16, ple.data(), 128, &gates);
    if (!check_true(std::fabs(gates[0] - 1.0f) < 1e-5f && gates[1] == 0.0f, "CUDA sequence should lock cartridge 0 at gate=1.0")) return false;
    if (!check_true(std::fabs(ple[0] - 1.0f) < 1e-5f && ple[8 * 128] == 0.0f, "CUDA delta should apply only to hit heads")) return false;

    // 3. Math domain sequence (seq 2): locks cartridge 1 cleanly independent of seq 1
    std::vector<uint64_t> math_rows(16, 999999ULL);
    for (int h = 0; h < 8; ++h) math_rows[h] = 5000ULL + uint64_t(h);
    std::fill(ple.begin(), ple.end(), 0.0f);
    bank.apply_token(2, math_rows.data(), 16, ple.data(), 128, &gates);
    if (!check_true(gates[0] == 0.0f && std::fabs(gates[1] - 1.0f) < 1e-5f, "Math sequence should lock cartridge 1")) return false;
    if (!check_true(std::fabs(ple[0] - (-2.0f)) < 1e-5f, "Math delta should apply -2.0")) return false;

    // 4. Hybrid top_k=2 blending (4 cuda heads + 4 math heads -> equal affinity -> 0.5 / 0.5 blend!)
    bank.set_router(qwen4exp_ple_router_mode::AUTO, /*top_k=*/2, /*temperature=*/0.15f);
    std::vector<uint64_t> hybrid_rows(16, 999999ULL);
    for (int h = 0; h < 4; ++h) hybrid_rows[h] = 1000ULL + uint64_t(h);
    for (int h = 4; h < 8; ++h) hybrid_rows[h] = 5000ULL + uint64_t(h);
    std::fill(ple.begin(), ple.end(), 0.0f);
    bank.apply_token(3, hybrid_rows.data(), 16, ple.data(), 128, &gates);
    // inst_score = 4/16 = 0.25 -> affinity = (0.25 - 0.10) / 0.30 = 0.5 -> strength=0.5 -> 0.25 each!
    if (!check_true(std::fabs(gates[0] - 0.25f) < 1e-5f && std::fabs(gates[1] - 0.25f) < 1e-5f, "Hybrid top_k=2 equal blend")) return false;

    // 5. Transactional stage_begin / stage_abort must leave seq 0 untouched
    bank.stage_begin();
    bank.apply_token(0, cuda_rows.data(), 16, ple.data(), 128, &gates);
    bank.stage_abort();
    std::fill(ple.begin(), ple.end(), 0.0f);
    bank.apply_token(0, off_rows.data(), 16, ple.data(), 128, &gates);
    if (!check_true(gates[0] == 0.0f && gates[1] == 0.0f, "stage_abort must rollback EMA state")) return false;

    // 6. Sequence reset (seq_remove full wipe) clears seq 1's CUDA affinity
    bank.seq_remove(1, 0, -1);
    std::fill(ple.begin(), ple.end(), 0.0f);
    bank.apply_token(1, off_rows.data(), 16, ple.data(), 128, &gates);
    if (!check_true(gates[0] == 0.0f, "seq_remove(0, -1) must wipe routing state")) return false;

    // 7. Speed benchmark: 100K-row cartridge, 4,096 tokens
    qwen4exp_ple_cartridge_bank bench_bank;
    bench_bank.add_cartridge(make_synthetic_cartridge("bench100k", "cuda_triton", 100000, 100000, 0.25f, 1.0f, 0.05f, 0.25f));
    bench_bank.set_router(qwen4exp_ple_router_mode::AUTO, 1, 0.15f);
    std::vector<uint64_t> bench_rows(16);
    for (int h = 0; h < 16; ++h) bench_rows[h] = (h % 2 == 0) ? (100000ULL + uint64_t(h * 17)) : 9999999ULL;
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 4096; ++t) {
        bench_bank.apply_token(0, bench_rows.data(), 16, ple.data(), 128, nullptr);
    }
    const double us_total = double(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count()) / 1000.0;
    std::printf(
        "[test-ple-cartridge] SELF-TESTS PASSED (6/6) | 100K-row auto-route+apply: %.2f us/tok (%.2f ms for 4096 toks, %.1f MiB RAM)\n",
        us_total / 4096.0, us_total / 1000.0, double(bench_bank.stats().memory_bytes) / (1024.0 * 1024.0));
    return true;
}

static bool run_verify_gguf(int argc, char ** argv) {
    // Usage: --verify-gguf <mode> <top_k> <temp> <n_carts> <cart0.gguf> ... <seq_rows_file>
    if (argc < 7) {
        std::fprintf(stderr, "Usage: --verify-gguf <auto|always> <top_k> <temp> <n_carts> <cart.gguf...> <trace.txt>\n");
        return false;
    }
    const std::string mode_s = argv[2];
    const int32_t top_k      = std::atoi(argv[3]);
    const float temp         = float(std::atof(argv[4]));
    const int n_carts        = std::atoi(argv[5]);
    if (argc != 6 + n_carts + 1) {
        std::fprintf(stderr, "Argument count mismatch for n_carts=%d\n", n_carts);
        return false;
    }
    qwen4exp_ple_cartridge_bank bank;
    for (int i = 0; i < n_carts; ++i) {
        bank.add_from_gguf(argv[6 + i]);
    }
    const auto mode = (mode_s == "always") ? qwen4exp_ple_router_mode::ALWAYS : qwen4exp_ple_router_mode::AUTO;
    bank.set_router(mode, top_k, temp);

    FILE * fp = std::fopen(argv[6 + n_carts], "r");
    if (!fp) {
        std::fprintf(stderr, "Failed to open trace file %s\n", argv[6 + n_carts]);
        return false;
    }

    int seq_id = 0;
    uint64_t rows[16];
    std::vector<float> ple(16 * 128, 0.0f);
    std::vector<float> gates;
    int tok_idx = 0;
    while (std::fscanf(fp, "%d", &seq_id) == 1) {
        for (int h = 0; h < 16; ++h) {
            unsigned long long v = 0;
            if (std::fscanf(fp, "%llu", &v) != 1) {
                std::fclose(fp);
                std::fprintf(stderr, "Truncated trace row\n");
                return false;
            }
            rows[h] = uint64_t(v);
        }
        std::fill(ple.begin(), ple.end(), 0.0f);
        bank.apply_token(seq_id, rows, 16, ple.data(), 128, &gates);
        double sum_abs = 0.0;
        double checksum = 0.0;
        for (size_t j = 0; j < ple.size(); ++j) {
            sum_abs += std::fabs(double(ple[j]));
            checksum += double(ple[j]) * double((j % 17) + 1);
        }
        std::printf("TOK %d seq=%d gates=", tok_idx, seq_id);
        for (size_t c = 0; c < gates.size(); ++c) {
            std::printf("%s%.6f", c ? "," : "", gates[c]);
        }
        std::printf(" sum_abs=%.6f checksum=%.6f\n", sum_abs, checksum);
        ++tok_idx;
    }
    std::fclose(fp);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--verify-gguf") == 0) {
        return run_verify_gguf(argc, argv) ? 0 : 1;
    }
    return run_self_tests() ? 0 : 1;
}
