#include "llama-model-loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float ref_e4m3fn_to_fp32(uint8_t v) {
    const int s = (v >> 7) & 1;
    const int e = (v >> 3) & 0xF;
    const int m = v & 0x7;
    if (e == 15 && m == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float val = (e == 0)
        ? std::ldexp(float(m), -9)
        : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return s ? -val : val;
}

float ref_e8m0_to_fp32(uint8_t e) {
    if (e == 0xFF) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0f, int(e) - 127);
}

void ref_dequantize_mxfp8(const block_mxfp8 * blocks, float * out, int64_t k) {
    const int64_t nb = k / QK_MXFP8;
    for (int64_t b = 0; b < nb; ++b) {
        const float sc = ref_e8m0_to_fp32(blocks[b].e);
        for (int j = 0; j < QK_MXFP8; ++j) {
            out[b * QK_MXFP8 + j] = ref_e4m3fn_to_fp32(blocks[b].qs[j]) * sc;
        }
    }
}

struct temp_dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("ese-test-mxfp8-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    temp_dir() { std::filesystem::create_directories(path); }
    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Build deterministic valid MXFP8 rows with diverse E8M0 exponents, normals, and subnormals.
std::vector<block_mxfp8> make_test_mxfp8_table(int64_t ne0, int64_t ne1) {
    const int64_t bpr = ne0 / QK_MXFP8;
    std::vector<block_mxfp8> table((size_t) (ne1 * bpr));
    const uint8_t sample_exps[8] = { 115, 120, 125, 127, 129, 132, 118, 126 };
    for (int64_t r = 0; r < ne1; ++r) {
        for (int64_t b = 0; b < bpr; ++b) {
            block_mxfp8 & blk = table[(size_t) (r * bpr + b)];
            blk.e = sample_exps[(r + b) % 8];
            for (int j = 0; j < QK_MXFP8; ++j) {
                uint8_t code = (uint8_t) ((r * 37 + b * 19 + j * 7) & 0xFF);
                // Avoid E4M3fn NaN codes (0x7F and 0xFF) for finite table tests.
                if ((code & 0x7F) == 0x7F) {
                    code ^= 0x01;
                }
                blk.qs[j] = code;
            }
        }
    }
    return table;
}

// Run CPU ggml_get_rows on an MXFP8 2D table [ne0, ne1] and compare bit-exactly to ref_dequantize_mxfp8.
void verify_cpu_get_rows_mxfp8(const void * table_bytes, int64_t ne0, int64_t ne1, const std::vector<int32_t> & row_ids) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");

    const size_t n_ids = row_ids.size();
    struct ggml_init_params gparams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(gparams);
    require(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_table = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8, ne0, ne1);
    ggml_tensor * t_ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_ids);
    ggml_tensor * t_out   = ggml_get_rows(ctx, t_table, t_ids);

    require(ggml_nbytes(t_table) == (size_t) ne1 * (size_t) (ne0 / QK_MXFP8) * sizeof(block_mxfp8),
            "ggml_nbytes mismatch on MXFP8 table");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    require(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

    ggml_backend_tensor_set(t_table, table_bytes, 0, ggml_nbytes(t_table));
    ggml_backend_tensor_set(t_ids, row_ids.data(), 0, n_ids * sizeof(int32_t));

    const ggml_status status = ggml_backend_graph_compute(cpu, gf);
    require(status == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute(GET_ROWS MXFP8) failed");

    std::vector<float> got((size_t) ne0 * n_ids);
    ggml_backend_tensor_get(t_out, got.data(), 0, got.size() * sizeof(float));

    const size_t row_bytes = (size_t) (ne0 / QK_MXFP8) * sizeof(block_mxfp8);
    std::vector<float> expected((size_t) ne0);
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t r = row_ids[i];
        const auto * row_blocks = reinterpret_cast<const block_mxfp8 *>(
            reinterpret_cast<const uint8_t *>(table_bytes) + (size_t) r * row_bytes);
        ref_dequantize_mxfp8(row_blocks, expected.data(), ne0);
        for (int64_t c = 0; c < ne0; ++c) {
            const float g = got[i * (size_t) ne0 + (size_t) c];
            const float e = expected[(size_t) c];
            require(f32_bits(g) == f32_bits(e),
                    "GET_ROWS MXFP8 ULP mismatch at id=" + std::to_string(i) +
                    " row=" + std::to_string(r) + " col=" + std::to_string(c));
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// Patch a tensor's GGUF header type field from `from_type` to `to_type` right after its name + dims + shape.
void patch_gguf_tensor_type(const std::filesystem::path & file_path, const std::string & tensor_name,
                            uint32_t expected_dims, uint64_t ne0, uint64_t ne1,
                            uint32_t from_type, uint32_t to_type) {
    std::ifstream in(file_path, std::ios::binary);
    require(bool(in), "failed to open GGUF for patching");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();

    // GGUF tensor info layout:
    //   uint64_t name_len | char[name_len] name | uint32_t n_dims | uint64_t ne[0] | uint64_t ne[1] | uint32_t type | uint64_t offset
    std::vector<uint8_t> needle;
    auto append_pod = [&](const auto & v) {
        const auto * p = reinterpret_cast<const uint8_t *>(&v);
        needle.insert(needle.end(), p, p + sizeof(v));
    };
    const uint64_t name_len = tensor_name.size();
    append_pod(name_len);
    needle.insert(needle.end(), tensor_name.begin(), tensor_name.end());
    append_pod(expected_dims);
    append_pod(ne0);
    append_pod(ne1);
    const size_t type_rel_off = needle.size();
    append_pod(from_type);

    size_t found = std::string::npos;
    for (size_t i = 0; i + needle.size() <= bytes.size(); ++i) {
        if (std::memcmp(bytes.data() + i, needle.data(), needle.size()) == 0) {
            found = i;
            break;
        }
    }
    require(found != std::string::npos, "could not locate tensor info record in synthetic GGUF");
    std::memcpy(bytes.data() + found + type_rel_off, &to_type, sizeof(to_type));

    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    require(bool(out), "failed to reopen GGUF for writing");
    out.write(reinterpret_cast<const char *>(bytes.data()), (std::streamsize) bytes.size());
    require(bool(out), "failed writing patched GGUF");
}

void test_block_and_traits() {
    static_assert(QK_MXFP8 == 32, "QK_MXFP8 must be 32");
    static_assert(sizeof(block_mxfp8) == 33, "block_mxfp8 must be 33 bytes");
    require((int) GGML_TYPE_MXFP8 == 63, "GGML_TYPE_MXFP8 enum value must be 63");
    require(std::strcmp(ggml_type_name(GGML_TYPE_MXFP8), "mxfp8") == 0, "type name must be mxfp8");
    require(ggml_blck_size(GGML_TYPE_MXFP8) == 32, "blck_size must be 32");
    require(ggml_type_size(GGML_TYPE_MXFP8) == 33, "type_size must be 33");
    require(ggml_is_quantized(GGML_TYPE_MXFP8), "mxfp8 must be quantized");
    require(ggml_row_size(GGML_TYPE_MXFP8, 256) == 264, "256-elem MXFP8 row must be 264 bytes");

    const ggml_type_traits_t traits = ggml_internal_get_type_traits(GGML_TYPE_MXFP8);
    require(traits.to_float != nullptr, "to_float must be populated");
    require(traits.from_float != nullptr, "from_float must be populated");
    require(traits.from_float_ref != nullptr, "from_float_ref must be populated");
    std::printf("[PASS] test_block_and_traits\n");
}

void test_exhaustive_decode_and_roundtrip() {
    // 1) Exhaustive all-256 E4M3fn values across edge E8M0 exponents (0, 1, 120, 127, 134, 254, 255).
    const uint8_t exps[] = { 0, 1, 64, 120, 127, 134, 200, 254, 255 };
    for (uint8_t e : exps) {
        block_mxfp8 blocks[8];
        for (int b = 0; b < 8; ++b) {
            blocks[b].e = e;
            for (int j = 0; j < 32; ++j) {
                blocks[b].qs[j] = (uint8_t) (b * 32 + j);
            }
        }
        float got[256] = {};
        float ref[256] = {};
        dequantize_row_mxfp8(blocks, got, 256);
        ref_dequantize_mxfp8(blocks, ref, 256);
        for (int i = 0; i < 256; ++i) {
            if (std::isnan(ref[i])) {
                require(std::isnan(got[i]), "expected NaN at e=" + std::to_string(e) + " code=" + std::to_string(i));
            } else {
                require(f32_bits(got[i]) == f32_bits(ref[i]),
                        "exact decode mismatch at e=" + std::to_string(e) + " code=" + std::to_string(i));
            }
        }
    }

    // 2) Quantize -> dequantize exact roundtrip on representable blocks (including subnormals & mixed scales).
    std::vector<block_mxfp8> orig = make_test_mxfp8_table(256, 4);
    std::vector<float> orig_f32(256 * 4);
    dequantize_row_mxfp8(orig.data(), orig_f32.data(), 256 * 4);

    std::vector<block_mxfp8> requant(orig.size());
    quantize_row_mxfp8_ref(orig_f32.data(), requant.data(), 256 * 4);
    std::vector<float> roundtrip_f32(256 * 4);
    dequantize_row_mxfp8(requant.data(), roundtrip_f32.data(), 256 * 4);
    for (size_t i = 0; i < orig_f32.size(); ++i) {
        require(f32_bits(orig_f32[i]) == f32_bits(roundtrip_f32[i]),
                "exact roundtrip mismatch at idx=" + std::to_string(i));
    }

    // 3) Arbitrary FP32 inputs across wide dynamic ranges + NaN lane isolation.
    std::vector<float> src(256);
    for (int b = 0; b < 8; ++b) {
        const float mag = std::ldexp(1.0f, (b - 4) * 5); // 2^-20 .. 2^+15
        for (int j = 0; j < 32; ++j) {
            src[b * 32 + j] = mag * std::sin(float(b * 32 + j) * 0.37f + 0.1f);
        }
    }
    src[17] = std::numeric_limits<float>::quiet_NaN();
    src[64] = 0.0f;
    src[65] = -0.0f;

    std::vector<block_mxfp8> q1(8), q2(8);
    std::vector<float> d1(256), d2(256);
    quantize_row_mxfp8_ref(src.data(), q1.data(), 256);
    dequantize_row_mxfp8(q1.data(), d1.data(), 256);
    require(std::isnan(d1[17]), "NaN lane must remain NaN");
    require(std::isfinite(d1[16]) && std::isfinite(d1[18]), "adjacent finite lanes must stay finite");
    for (int i = 0; i < 256; ++i) {
        if (i == 17) continue;
        const float err = std::fabs(d1[i] - src[i]);
        const float tol = std::max(std::fabs(src[i]) * 0.07f, std::ldexp(1.0f, -28));
        require(err <= tol, "quantization error too large at i=" + std::to_string(i));
    }
    // Second quantize/dequantize must be 0-ULP idempotent on all finite values.
    quantize_row_mxfp8_ref(d1.data(), q2.data(), 256);
    dequantize_row_mxfp8(q2.data(), d2.data(), 256);
    for (int i = 0; i < 256; ++i) {
        if (i == 17) {
            require(std::isnan(d2[i]), "NaN lane must stay NaN on re-quant");
        } else {
            require(f32_bits(d1[i]) == f32_bits(d2[i]), "idempotence mismatch at i=" + std::to_string(i));
        }
    }

    // 4) ggml_validate_row_data checks.
    block_mxfp8 valid_blk = orig[0];
    require(ggml_validate_row_data(GGML_TYPE_MXFP8, &valid_blk, sizeof(block_mxfp8)),
            "valid mxfp8 block rejected by ggml_validate_row_data");
    block_mxfp8 bad_scale = valid_blk;
    bad_scale.e = 0xFF;
    require(!ggml_validate_row_data(GGML_TYPE_MXFP8, &bad_scale, sizeof(block_mxfp8)),
            "NaN E8M0 scale not rejected by ggml_validate_row_data");
    block_mxfp8 bad_elem = valid_blk;
    bad_elem.qs[5] = 0x7F;
    require(!ggml_validate_row_data(GGML_TYPE_MXFP8, &bad_elem, sizeof(block_mxfp8)),
            "NaN E4M3 element not rejected by ggml_validate_row_data");

    // 5) ggml_quantize_chunk check.
    std::vector<block_mxfp8> q_chunk(orig.size());
    const size_t chunk_bytes = ggml_quantize_chunk(GGML_TYPE_MXFP8, orig_f32.data(), q_chunk.data(), 0, 4, 256, nullptr, nullptr);
    require(chunk_bytes == orig.size() * sizeof(block_mxfp8), "ggml_quantize_chunk byte count mismatch");
    std::vector<float> chunk_dec(256 * 4);
    dequantize_row_mxfp8(q_chunk.data(), chunk_dec.data(), 256 * 4);
    for (size_t i = 0; i < orig_f32.size(); ++i) {
        require(f32_bits(orig_f32[i]) == f32_bits(chunk_dec[i]), "ggml_quantize_chunk roundtrip mismatch");
    }

    std::printf("[PASS] test_exhaustive_decode_and_roundtrip\n");
}

void test_cpu_get_rows() {
    constexpr int64_t ne0 = 256;
    constexpr int64_t ne1 = 64;
    const auto table = make_test_mxfp8_table(ne0, ne1);
    const std::vector<int32_t> row_ids = { 0, 63, 7, 42, 0, 15, 31, 32, 1, 62, 19, 55, 8, 24, 48, 3, 63 };
    verify_cpu_get_rows_mxfp8(table.data(), ne0, ne1, row_ids);
    std::printf("[PASS] test_cpu_get_rows\n");
}

void write_synthetic_gguf(const std::filesystem::path & path, ggml_type ple_type,
                          const void * ple_data, int64_t ne0, int64_t ne1,
                          bool with_trailing_tensor) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    require(ctx != nullptr, "ggml_init failed");
    gguf_context * meta = gguf_init_empty();
    require(meta != nullptr, "gguf_init_empty failed");

    gguf_set_val_str(meta, "general.architecture", "deepseek41");
    gguf_set_val_u32(meta, "general.alignment", 32);

    ggml_tensor * t_ple = ggml_new_tensor_2d(ctx, ple_type, ne0, ne1);
    ggml_set_name(t_ple, "per_layer_token_embd.weight");
    t_ple->data = const_cast<void *>(ple_data);
    gguf_add_tensor(meta, t_ple);

    std::vector<float> trailing_data(32 * 4, 1.25f);
    if (with_trailing_tensor) {
        ggml_tensor * t_tok = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 4);
        ggml_set_name(t_tok, "token_embd.weight");
        t_tok->data = trailing_data.data();
        gguf_add_tensor(meta, t_tok);
    }

    gguf_write_to_file(meta, path.string().c_str(), false);
    gguf_free(meta);
    ggml_free(ctx);
}

void test_gguf_loader_legacy_43_and_native_63() {
    temp_dir dir;
    constexpr int64_t ne0 = 256;
    constexpr int64_t ne1 = 64;
    const size_t expected_mxfp8_bytes = (size_t) ne1 * 264u;
    const size_t expected_f8_bytes    = (size_t) ne1 * 256u;
    const auto table = make_test_mxfp8_table(ne0, ne1);
    const std::vector<int32_t> row_ids = { 0, 5, 17, 33, 63, 12, 49 };

    // Case 1: Native type 63 (GGML_TYPE_MXFP8) with trailing tensor
    {
        const auto p = dir.path / "native63.gguf";
        write_synthetic_gguf(p, GGML_TYPE_MXFP8, table.data(), ne0, ne1, true);
        llama_model_loader loader(p.string(), 0, true, false, false, false, false, false, false, nullptr, nullptr);
        const auto * w = loader.get_weight("per_layer_token_embd.weight");
        require(w != nullptr, "native63: missing per_layer_token_embd.weight");
        require(w->tensor->type == GGML_TYPE_MXFP8, "native63: wrong tensor type");
        require(ggml_nbytes(w->tensor) == expected_mxfp8_bytes, "native63: wrong nbytes");

        loader.build_ple_tensor_index();
        require(loader.ple_tensor_index.deferred_bytes == expected_mxfp8_bytes, "native63: wrong ple_tensor_index size");
        require(loader.ple_tensor_index.file_ranges.size() == 1 &&
                loader.ple_tensor_index.file_ranges[0].size() == 1 &&
                loader.ple_tensor_index.file_ranges[0][0].first == w->offs &&
                loader.ple_tensor_index.file_ranges[0][0].last == w->offs + expected_mxfp8_bytes,
                "native63: wrong ple_tensor_index range");

        loader.init_mappings(false);
        const uint8_t * mapped = reinterpret_cast<const uint8_t *>(loader.mappings[w->idx]->addr()) + w->offs;
        verify_cpu_get_rows_mxfp8(mapped, ne0, ne1, row_ids);
        std::printf("[PASS] test_gguf_loader_native_63\n");
    }

    // Case 2: Legacy type 43 (GGML_TYPE_F8_E4M3) carrying MXFP8 (nrows * 264) + trailing tensor
    {
        const auto p = dir.path / "legacy43_mxfp8.gguf";
        write_synthetic_gguf(p, GGML_TYPE_MXFP8, table.data(), ne0, ne1, true);
        patch_gguf_tensor_type(p, "per_layer_token_embd.weight", 2, (uint64_t) ne0, (uint64_t) ne1,
                               (uint32_t) GGML_TYPE_MXFP8, (uint32_t) GGML_TYPE_F8_E4M3);

        llama_model_loader loader(p.string(), 0, true, false, false, false, false, false, false, nullptr, nullptr);
        const auto * w = loader.get_weight("per_layer_token_embd.weight");
        require(w != nullptr, "legacy43: missing per_layer_token_embd.weight");
        require(w->tensor->type == GGML_TYPE_MXFP8, "legacy43: did not auto-upgrade to GGML_TYPE_MXFP8");
        require(w->tensor->nb[0] == sizeof(block_mxfp8), "legacy43: wrong nb[0]");
        require(w->tensor->nb[1] == 264, "legacy43: wrong nb[1]");
        require(ggml_nbytes(w->tensor) == expected_mxfp8_bytes, "legacy43: wrong nbytes");

        loader.build_ple_tensor_index();
        require(loader.ple_tensor_index.deferred_bytes == expected_mxfp8_bytes, "legacy43: wrong ple_tensor_index size");
        require(loader.ple_tensor_index.file_ranges[0][0].first == w->offs &&
                loader.ple_tensor_index.file_ranges[0][0].last == w->offs + expected_mxfp8_bytes,
                "legacy43: wrong ple_tensor_index range");

        loader.init_mappings(false);
        const uint8_t * mapped = reinterpret_cast<const uint8_t *>(loader.mappings[w->idx]->addr()) + w->offs;
        verify_cpu_get_rows_mxfp8(mapped, ne0, ne1, row_ids);
        std::printf("[PASS] test_gguf_loader_legacy_43_mxfp8\n");
    }

    // Case 3: Legacy type 43 MXFP8 as the LAST (only) tensor in file (no trailing tensor)
    {
        const auto p = dir.path / "legacy43_mxfp8_last.gguf";
        write_synthetic_gguf(p, GGML_TYPE_MXFP8, table.data(), ne0, ne1, false);
        patch_gguf_tensor_type(p, "per_layer_token_embd.weight", 2, (uint64_t) ne0, (uint64_t) ne1,
                               (uint32_t) GGML_TYPE_MXFP8, (uint32_t) GGML_TYPE_F8_E4M3);

        llama_model_loader loader(p.string(), 0, true, false, false, false, false, false, false, nullptr, nullptr);
        const auto * w = loader.get_weight("per_layer_token_embd.weight");
        require(w != nullptr && w->tensor->type == GGML_TYPE_MXFP8 && ggml_nbytes(w->tensor) == expected_mxfp8_bytes,
                "legacy43_last: did not auto-upgrade last-tensor MXFP8");
        loader.init_mappings(false);
        const uint8_t * mapped = reinterpret_cast<const uint8_t *>(loader.mappings[w->idx]->addr()) + w->offs;
        verify_cpu_get_rows_mxfp8(mapped, ne0, ne1, row_ids);
        std::printf("[PASS] test_gguf_loader_legacy_43_mxfp8_last_tensor\n");
    }

    // Case 4: Genuine 1-byte GGML_TYPE_F8_E4M3 (nrows * 256) MUST stay GGML_TYPE_F8_E4M3
    {
        const auto p = dir.path / "genuine_f8.gguf";
        std::vector<uint8_t> raw_f8(expected_f8_bytes, 0x38); // 1.0 in E4M3fn
        write_synthetic_gguf(p, GGML_TYPE_F8_E4M3, raw_f8.data(), ne0, ne1, true);

        llama_model_loader loader(p.string(), 0, true, false, false, false, false, false, false, nullptr, nullptr);
        const auto * w = loader.get_weight("per_layer_token_embd.weight");
        require(w != nullptr, "genuine_f8: missing tensor");
        require(w->tensor->type == GGML_TYPE_F8_E4M3, "genuine_f8: must stay GGML_TYPE_F8_E4M3");
        require(ggml_nbytes(w->tensor) == expected_f8_bytes, "genuine_f8: wrong nbytes");
        std::printf("[PASS] test_gguf_loader_genuine_f8_preserved\n");
    }

    // Case 5: Corrupted / mismatched type-43 extent MUST throw cleanly
    {
        const auto p = dir.path / "corrupted_type43.gguf";
        write_synthetic_gguf(p, GGML_TYPE_MXFP8, table.data(), ne0, ne1, false);
        patch_gguf_tensor_type(p, "per_layer_token_embd.weight", 2, (uint64_t) ne0, (uint64_t) ne1,
                               (uint32_t) GGML_TYPE_MXFP8, (uint32_t) GGML_TYPE_F8_E4M3);
        // Append 512 garbage bytes so stored extent is neither F8 (16384) nor MXFP8 (16896..16928).
        {
            std::ofstream app(p, std::ios::binary | std::ios::app);
            std::vector<char> pad(512, 0x5A);
            app.write(pad.data(), (std::streamsize) pad.size());
        }
        bool threw = false;
        try {
            llama_model_loader loader(p.string(), 0, false, false, false, false, false, false, false, nullptr, nullptr);
        } catch (const std::runtime_error & e) {
            threw = true;
            std::printf("[PASS] test_gguf_loader_corrupted_type43 rejected: %s\n", e.what());
        }
        require(threw, "corrupted type-43 extent was NOT rejected");
    }
}

} // namespace

int main() {
    try {
        test_block_and_traits();
        test_exhaustive_decode_and_roundtrip();
        test_cpu_get_rows();
        test_gguf_loader_legacy_43_and_native_63();
        std::printf("ALL MXFP8 ENGRAM TESTS PASSED!\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
