// SPDX-License-Identifier: MIT

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-turbo-kv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::vector<float> make_updates() {
    std::vector<float> values(GGML_TURBO_KV_BLOCK_ELEMENTS * 4);
    uint64_t state = UINT64_C(0x243f6a8885a308d3);
    for (size_t i = 0; i < values.size(); ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const uint64_t mixed = state * UINT64_C(2685821657736338717);
        const float random = static_cast<float>((mixed >> 40) / double(UINT64_C(1) << 24) * 2.0 - 1.0);
        values[i] = random + 0.35f * std::sin(float(i) * 0.071f);
    }
    values[0] = 7.0f;
    values[127] = -5.0f;
    values[256] = 0.0f;
    return values;
}

std::vector<float> make_attention_values(int64_t width, int rows, float phase) {
    std::vector<float> values(width * rows);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.7f * std::sin(float(i) * 0.037f + phase) +
            0.3f * std::cos(float(i) * 0.091f - phase);
    }
    return values;
}

void check_flash_attention(
        int device,
        ggml_type type_k,
        ggml_turbo_kv_format format_k,
        ggml_type type_v,
        ggml_turbo_kv_format format_v,
        const char * name,
        int64_t logical_width,
        int64_t key_rows = 256,
        int64_t query_heads = 2,
        int64_t query_rows = 2) {
    const int64_t storage_width = GGML_PAD(logical_width, GGML_TURBO_KV_BLOCK_ELEMENTS);
    const int64_t mask_rows = GGML_PAD(query_rows, GGML_KQ_MASK_PAD);
    require(logical_width > 0 && storage_width <= 4 * GGML_TURBO_KV_BLOCK_ELEMENTS, std::string(name) + ": logical head width");
    const float scale = 1.0f / std::sqrt(float(logical_width));
    const float softcap = 4.0f;

    const std::vector<float> logical_keys = make_attention_values(logical_width, key_rows, 0.2f);
    const std::vector<float> logical_values = make_attention_values(logical_width, key_rows, 1.1f);
    std::vector<float> keys(storage_width * key_rows, 0.0f);
    std::vector<float> values(storage_width * key_rows, 0.0f);
    for (int64_t row = 0; row < key_rows; ++row) {
        std::copy_n(logical_keys.begin() + row * logical_width, logical_width,
                keys.begin() + row * storage_width);
        std::copy_n(logical_values.begin() + row * logical_width, logical_width,
                values.begin() + row * storage_width);
    }
    std::vector<float> queries(logical_width * query_rows * query_heads);
    for (int64_t head = 0; head < query_heads; ++head) {
        const std::vector<float> head_queries = make_attention_values(
                logical_width, query_rows, -0.4f + 0.7f * head);
        std::copy(head_queries.begin(), head_queries.end(),
                queries.begin() + head * logical_width * query_rows);
    }
    std::vector<float> mask_f32(key_rows * mask_rows, 0.0f);
    for (int64_t query = 0; query < query_rows; ++query) {
        const int64_t valid_end = key_rows >= 512 ? (key_rows - 200 + query) : key_rows;
        for (int64_t key = 0; key < key_rows; ++key) {
            mask_f32[query * key_rows + key] = key < valid_end
                ? -0.015f * float((key + 3 * query) % 17)
                : -INFINITY;
        }
    }
    std::vector<ggml_fp16_t> mask_f16(mask_f32.size());
    ggml_fp32_to_fp16_row(mask_f32.data(), mask_f16.data(), mask_f32.size());
    std::vector<uint8_t> encoded_keys(ggml_turbo_kv_encoded_size(format_k, keys.size()));
    std::vector<uint8_t> encoded_values(ggml_turbo_kv_encoded_size(format_v, values.size()));
    require(ggml_turbo_kv_quantize_reference(
                format_k, keys.data(), keys.size(), encoded_keys.data(), encoded_keys.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": CPU key encode");
    require(ggml_turbo_kv_quantize_reference(
                format_v, values.data(), values.size(), encoded_values.data(), encoded_values.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": CPU value encode");

    std::vector<float> decoded_keys(keys.size());
    std::vector<float> decoded_values(values.size());
    require(ggml_turbo_kv_dequantize_reference(
                format_k, encoded_keys.data(), encoded_keys.size(), decoded_keys.data(), decoded_keys.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": CPU key decode");
    require(ggml_turbo_kv_dequantize_reference(
                format_v, encoded_values.data(), encoded_values.size(), decoded_values.data(), decoded_values.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": CPU value decode");

    std::vector<float> expected(logical_width * query_rows * query_heads);
    std::vector<float> logits(key_rows);
    for (int64_t head = 0; head < query_heads; ++head) {
        for (int64_t query = 0; query < query_rows; ++query) {
            float max_logit = -INFINITY;
            for (int64_t key = 0; key < key_rows; ++key) {
                const float m_val = ggml_fp16_to_fp32(mask_f16[query * key_rows + key]);
                if (std::isinf(m_val) && m_val < 0.0f) {
                    logits[key] = -INFINITY;
                    continue;
                }
                float dot = 0.0f;
                for (int64_t column = 0; column < logical_width; ++column) {
                    dot += queries[head * logical_width * query_rows + query * logical_width + column] *
                        decoded_keys[key * storage_width + column];
                }
                const float capped = softcap * std::tanh(dot * scale / softcap);
                logits[key] = capped + m_val;
                max_logit = std::max(max_logit, logits[key]);
            }
            float denominator = 0.0f;
            for (float & logit : logits) {
                logit = std::isfinite(logit) ? std::exp(logit - max_logit) : 0.0f;
                denominator += logit;
            }
            for (int64_t column = 0; column < logical_width; ++column) {
                float output = 0.0f;
                for (int64_t key = 0; key < key_rows; ++key) {
                    output += logits[key] / denominator * decoded_values[key * storage_width + column];
                }
                expected[query * logical_width * query_heads + head * logical_width + column] = output;
            }
        }
    }

    ggml_init_params params = {
        /* .mem_size = */ 4 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context * context = ggml_init(params);
    require(context != nullptr, std::string(name) + ": attention context");
    ggml_tensor * q = ggml_new_tensor_4d(context, GGML_TYPE_F32, logical_width, query_rows, query_heads, 1);
    ggml_tensor * k = ggml_new_tensor_4d(context, type_k, storage_width, key_rows, 1, 1);
    ggml_tensor * v = ggml_new_tensor_4d(context, type_v, storage_width, key_rows, 1, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(context, GGML_TYPE_F16, key_rows, mask_rows, 1, 1);
    ggml_tensor * q_padded = logical_width < storage_width
        ? ggml_pad(context, q, storage_width - logical_width, 0, 0, 0)
        : q;
    ggml_tensor * attention_padded = ggml_flash_attn_ext(
            context, q_padded, k, v, mask, scale, 0.0f, softcap);
    ggml_tensor * attention = attention_padded;
    if (logical_width < storage_width) {
        attention = ggml_view_4d(context, attention_padded,
                logical_width, attention_padded->ne[1], attention_padded->ne[2], attention_padded->ne[3],
                attention_padded->nb[1], attention_padded->nb[2], attention_padded->nb[3], 0);
        attention = ggml_cont(context, attention);
    }

    ggml_backend_t backend = ggml_backend_cuda_init(device, nullptr, nullptr);
    require(backend != nullptr, std::string(name) + ": attention CUDA backend");
    require(ggml_backend_supports_op(backend, attention_padded), std::string(name) + ": CUDA Flash Attention support");
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, std::string(name) + ": attention device allocation");
    ggml_backend_tensor_set(q, queries.data(), 0, queries.size() * sizeof(float));
    ggml_backend_tensor_set(k, encoded_keys.data(), 0, encoded_keys.size());
    ggml_backend_tensor_set(v, encoded_values.data(), 0, encoded_values.size());
    ggml_backend_tensor_set(mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, attention);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            std::string(name) + ": CUDA Flash Attention graph compute");
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(attention, actual.data(), 0, actual.size() * sizeof(float));
    float max_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]), std::string(name) + ": finite attention output");
        max_error = std::max(max_error, std::fabs(actual[i] - expected[i]));
    }
    const float max_tol = query_rows > 16 ? 2.5e-3f : 1.0e-3f;
    require(max_error <= max_tol, std::string(name) + ": attention matches decoded CPU reference");
    std::cout << name << " attention device=" << device
              << " head_width=" << logical_width << " q=" << query_rows
              << " kv=" << key_rows << " max_error=" << max_error << "\n";

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(context);
}

void check_sparse_kv_idx_attention(
        int device,
        ggml_type type_kv,
        ggml_turbo_kv_format format_kv,
        const char * name,
        int64_t width,
        int64_t key_rows,
        int64_t n_idx,
        int64_t query_heads,
        int64_t query_rows) {
    const float scale = 1.0f / std::sqrt(float(width));
    const std::vector<float> keys = make_attention_values(width, key_rows, 0.3f);
    const std::vector<float> values = make_attention_values(width, key_rows, 1.3f);
    std::vector<float> queries(width * query_rows * query_heads);
    for (int64_t h = 0; h < query_heads; ++h) {
        const auto hq = make_attention_values(width, query_rows, -0.5f + 0.4f * h);
        std::copy(hq.begin(), hq.end(), queries.begin() + h * width * query_rows);
    }

    // Build sparse kv_idx [n_idx, query_rows, 1, 1] with unique indices + -1 padding
    std::vector<int32_t> kv_idx_host(n_idx * query_rows, -1);
    for (int64_t q = 0; q < query_rows; ++q) {
        const int64_t valid_cnt = n_idx - 19; // leave 19 -1 padding entries
        for (int64_t j = 0; j < valid_cnt; ++j) {
            kv_idx_host[q * n_idx + j] = int32_t((j * 7 + q * 13) % key_rows);
        }
        // ensure uniqueness per row
        std::sort(kv_idx_host.begin() + q * n_idx, kv_idx_host.begin() + q * n_idx + valid_cnt);
        auto it = std::unique(kv_idx_host.begin() + q * n_idx, kv_idx_host.begin() + q * n_idx + valid_cnt);
        std::fill(it, kv_idx_host.begin() + (q + 1) * n_idx, -1);
    }

    std::vector<uint8_t> encoded_keys(ggml_turbo_kv_encoded_size(format_kv, keys.size()));
    std::vector<uint8_t> encoded_values(ggml_turbo_kv_encoded_size(format_kv, values.size()));
    require(ggml_turbo_kv_quantize_reference(format_kv, keys.data(), keys.size(), encoded_keys.data(), encoded_keys.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": encode keys");
    require(ggml_turbo_kv_quantize_reference(format_kv, values.data(), values.size(), encoded_values.data(), encoded_values.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": encode values");

    std::vector<float> decoded_keys(keys.size());
    std::vector<float> decoded_values(values.size());
    require(ggml_turbo_kv_dequantize_reference(format_kv, encoded_keys.data(), encoded_keys.size(), decoded_keys.data(), decoded_keys.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": decode keys");
    require(ggml_turbo_kv_dequantize_reference(format_kv, encoded_values.data(), encoded_values.size(), decoded_values.data(), decoded_values.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": decode values");

    // Exact CPU reference over ONLY the kv_idx selected keys
    std::vector<float> expected(width * query_rows * query_heads, 0.0f);
    std::vector<float> logits(n_idx);
    for (int64_t h = 0; h < query_heads; ++h) {
        for (int64_t q = 0; q < query_rows; ++q) {
            const float * q_row = queries.data() + (h * query_rows + q) * width;
            float max_l = -INFINITY;
            for (int64_t j = 0; j < n_idx; ++j) {
                const int32_t k = kv_idx_host[q * n_idx + j];
                if (k < 0) {
                    logits[j] = -INFINITY;
                    continue;
                }
                float dot = 0.0f;
                for (int64_t d = 0; d < width; ++d) {
                    dot += q_row[d] * decoded_keys[k * width + d];
                }
                logits[j] = dot * scale;
                max_l = std::max(max_l, logits[j]);
            }
            float denom = 0.0f;
            std::vector<float> acc(width, 0.0f);
            for (int64_t j = 0; j < n_idx; ++j) {
                const int32_t k = kv_idx_host[q * n_idx + j];
                if (k < 0) continue;
                const float w = std::exp(logits[j] - max_l);
                denom += w;
                for (int64_t d = 0; d < width; ++d) {
                    acc[d] += w * decoded_values[k * width + d];
                }
            }
            for (int64_t d = 0; d < width; ++d) {
                expected[(q * query_heads + h) * width + d] = denom > 0.0f ? acc[d] / denom : 0.0f;
            }
        }
    }

    ggml_init_params params = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * context = ggml_init(params);
    require(context != nullptr, std::string(name) + ": sparse ctx");
    ggml_tensor * q = ggml_new_tensor_4d(context, GGML_TYPE_F32, width, query_rows, query_heads, 1);
    ggml_tensor * k = ggml_new_tensor_4d(context, type_kv, width, key_rows, 1, 1);
    ggml_tensor * v = ggml_new_tensor_4d(context, type_kv, width, key_rows, 1, 1);
    ggml_tensor * kv_idx = ggml_new_tensor_4d(context, GGML_TYPE_I32, n_idx, query_rows, 1, 1);
    ggml_tensor * attn = ggml_flash_attn_ext(context, q, k, v, nullptr, scale, 0.0f, 0.0f);
    attn->src[5] = kv_idx;

    ggml_backend_t backend = ggml_backend_cuda_init(device, nullptr, nullptr);
    require(backend != nullptr, std::string(name) + ": backend");
    require(ggml_backend_supports_op(backend, attn), std::string(name) + ": CUDA sparse TurboKV support");
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, std::string(name) + ": alloc");
    ggml_backend_tensor_set(q, queries.data(), 0, queries.size() * sizeof(float));
    ggml_backend_tensor_set(k, encoded_keys.data(), 0, encoded_keys.size());
    ggml_backend_tensor_set(v, encoded_values.data(), 0, encoded_values.size());
    ggml_backend_tensor_set(kv_idx, kv_idx_host.data(), 0, kv_idx_host.size() * sizeof(int32_t));

    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, attn);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, std::string(name) + ": compute");
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(attn, actual.data(), 0, actual.size() * sizeof(float));
    float max_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]), std::string(name) + ": finite");
        max_error = std::max(max_error, std::fabs(actual[i] - expected[i]));
    }
    require(max_error <= 1.0e-3f, std::string(name) + ": sparse kv_idx attention matches exact CPU reference");
    std::cout << name << " sparse_kv_idx device=" << device
              << " head_width=" << width << " q=" << query_rows
              << " kv=" << key_rows << " n_idx=" << n_idx << " max_error=" << max_error << "\n";

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(context);
}

void check_format(
        int device,
        ggml_type type,
        ggml_turbo_kv_format format,
        ggml_type index_type,
        const char * name) {
    constexpr int64_t width = GGML_TURBO_KV_BLOCK_ELEMENTS * 2;
    constexpr int64_t base_rows = 3;
    constexpr int64_t update_rows = 2;

    const std::vector<float> updates = make_updates();
    const size_t encoded_row_bytes = ggml_turbo_kv_encoded_size(format, width);
    std::vector<uint8_t> expected(encoded_row_bytes * update_rows);
    require(ggml_turbo_kv_quantize_reference(
                format, updates.data(), updates.size(), expected.data(), expected.size()) == GGML_TURBO_KV_STATUS_OK,
            std::string(name) + ": CPU reference encode");

    ggml_init_params params = {
        /* .mem_size = */ 4 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context * context = ggml_init(params);
    require(context != nullptr, std::string(name) + ": context");

    ggml_tensor * base = ggml_new_tensor_2d(context, type, width, base_rows);
    ggml_tensor * copy_base = ggml_new_tensor_2d(context, type, width, update_rows);
    ggml_tensor * source = ggml_new_tensor_2d(context, GGML_TYPE_F32, width, update_rows);
    ggml_tensor * indices = ggml_new_tensor_1d(context, index_type, update_rows);
    ggml_tensor * stored = ggml_set_rows(context, base, source, indices);
    ggml_tensor * copied = ggml_cpy(context, source, copy_base);
    ggml_tensor * decoded = index_type == GGML_TYPE_I32 ? ggml_get_rows(context, stored, indices) : nullptr;

    ggml_backend_t backend = ggml_backend_cuda_init(device, nullptr, nullptr);
    require(backend != nullptr, std::string(name) + ": CUDA backend");
    require(ggml_backend_supports_op(backend, stored), std::string(name) + ": CUDA SET_ROWS support");
    require(ggml_backend_supports_op(backend, copied), std::string(name) + ": CUDA CPY quantize support");
    if (decoded != nullptr) {
        require(ggml_backend_supports_op(backend, decoded), std::string(name) + ": CUDA GET_ROWS support");
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, std::string(name) + ": device allocation");

    std::vector<uint8_t> empty_base(ggml_nbytes(base), 0);
    const int32_t selected_rows_i32[update_rows] = {0, 2};
    const int64_t selected_rows_i64[update_rows] = {0, 2};
    ggml_backend_tensor_set(base, empty_base.data(), 0, empty_base.size());
    ggml_backend_tensor_set(source, updates.data(), 0, updates.size() * sizeof(float));
    if (index_type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(indices, selected_rows_i32, 0, sizeof(selected_rows_i32));
    } else {
        ggml_backend_tensor_set(indices, selected_rows_i64, 0, sizeof(selected_rows_i64));
    }

    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, decoded != nullptr ? decoded : stored);
    ggml_build_forward_expand(graph, copied);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            std::string(name) + ": CUDA graph compute");
    ggml_backend_synchronize(backend);

    std::vector<uint8_t> encoded(ggml_nbytes(base));
    ggml_backend_tensor_get(base, encoded.data(), 0, encoded.size());
    require(std::memcmp(encoded.data(), expected.data(), encoded_row_bytes) == 0,
            std::string(name) + ": row 0 GPU bytes match CPU reference");
    require(std::all_of(
                encoded.begin() + encoded_row_bytes,
                encoded.begin() + 2 * encoded_row_bytes,
                [](uint8_t value) { return value == 0; }),
            std::string(name) + ": untouched row remains unchanged");
    require(std::memcmp(encoded.data() + 2 * encoded_row_bytes,
                        expected.data() + encoded_row_bytes,
                        encoded_row_bytes) == 0,
            std::string(name) + ": row 2 GPU bytes match CPU reference");

    std::vector<uint8_t> copied_bytes(expected.size());
    ggml_backend_tensor_get(copy_base, copied_bytes.data(), 0, copied_bytes.size());
    require(copied_bytes == expected, std::string(name) + ": CPY GPU bytes match CPU reference");

    float max_error = 0.0f;
    if (decoded != nullptr) {
        std::vector<float> gpu_decoded(updates.size());
        std::vector<float> cpu_decoded(updates.size());
        ggml_backend_tensor_get(decoded, gpu_decoded.data(), 0, gpu_decoded.size() * sizeof(float));
        require(ggml_turbo_kv_dequantize_reference(
                    format, expected.data(), expected.size(), cpu_decoded.data(), cpu_decoded.size()) == GGML_TURBO_KV_STATUS_OK,
                std::string(name) + ": CPU reference decode");
        for (size_t i = 0; i < gpu_decoded.size(); ++i) {
            require(std::isfinite(gpu_decoded[i]), std::string(name) + ": finite GPU decode");
            max_error = std::max(max_error, std::fabs(gpu_decoded[i] - cpu_decoded[i]));
        }
        require(max_error <= 2.0e-6f, std::string(name) + ": GPU reconstruction matches CPU reference");
    }

    std::cout << name << " device=" << device
              << " indices=" << (index_type == GGML_TYPE_I32 ? "i32" : "i64")
              << " encoded_bytes=" << expected.size();
    if (decoded != nullptr) {
        std::cout << " max_decode_error=" << max_error;
    }
    std::cout << "\n";

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(context);
}

} // namespace

int main() {
    require(setenv("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN", "1", 1) == 0,
            "require native Turbo Flash Attention path");
    const int device_count = ggml_backend_cuda_get_device_count();
    require(device_count > 0, "CUDA device required");
    int first_device = 0;
    int last_device = device_count;
    if (const char * selected = std::getenv("ESE_TURBO_CUDA_DEVICE")) {
        first_device = std::atoi(selected);
        require(first_device >= 0 && first_device < device_count, "selected CUDA device is available");
        last_device = first_device + 1;
    }
    struct format_spec {
        ggml_type type;
        ggml_turbo_kv_format format;
        const char * name;
    };
    const format_spec formats[] = {
        {GGML_TYPE_TURBO2_0, GGML_TURBO_KV_FORMAT_TURBO2, "turbo2_0"},
        {GGML_TYPE_TURBO3_0, GGML_TURBO_KV_FORMAT_TURBO3, "turbo3_0"},
        {GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4, "turbo4_0"},
        {GGML_TYPE_TURBO8_0, GGML_TURBO_KV_FORMAT_TURBO8, "turbo8_0"},
    };
    const format_spec tcq_formats[] = {
        {GGML_TYPE_TURBO1_TCQ, GGML_TURBO_KV_FORMAT_TURBO1_TCQ, "turbo1_tcq"},
        {GGML_TYPE_TURBO2_TCQ, GGML_TURBO_KV_FORMAT_TURBO2_TCQ, "turbo2_tcq"},
        {GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ, "turbo3_tcq"},
    };
    for (int device = first_device; device < last_device; ++device) {
        for (const format_spec & spec : formats) {
            check_format(device, spec.type, spec.format, GGML_TYPE_I32, spec.name);
            check_format(device, spec.type, spec.format, GGML_TYPE_I64, spec.name);
        }
        for (const format_spec & spec : tcq_formats) {
            check_format(device, spec.type, spec.format, GGML_TYPE_I32, spec.name);
            check_format(device, spec.type, spec.format, GGML_TYPE_I64, spec.name);
            check_flash_attention(device,
                    spec.type, spec.format, spec.type, spec.format, spec.name, 128);
            check_flash_attention(device,
                    spec.type, spec.format, spec.type, spec.format, spec.name, 96);
        }
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo3_tcq-K/turbo4_0-V", 128);
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo4_0-K/turbo3_tcq-V", 128);
        for (const format_spec & key : formats) {
            for (const format_spec & value : formats) {
                const std::string name = std::string(key.name) + "-K/" + value.name + "-V";
                check_flash_attention(device,
                        key.type, key.format, value.type, value.format, name.c_str(), 128);
            }
        }
        for (const format_spec & spec : formats) {
            check_flash_attention(device,
                    spec.type, spec.format, spec.type, spec.format, spec.name, 96);
        }
        // Multi-block head dimensions (D=256 Qwen3.5/3.8/Qwen4, D=512 Gemma-4) + FlashDecoding Split-K + -inf mask skip + GQA=6
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-splitk-gqa6", 128, 1024, 6);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-splitk-gqa6", 128, 1024, 6);
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d256-splitk", 256, 1024, 6);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d256-splitk", 256, 1024, 6);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo3_tcq-K/turbo4_0-V-d256-splitk", 256, 1024, 3);
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d512-splitk", 512, 1024, 4);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d512-splitk", 512, 1024, 4);
        // Direct sparse kv_idx (QSA / dst->src[5]) decode & prefill cases (zero dense mask!)
        check_sparse_kv_idx_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d256-sparse-idx-decode", 256, 2048, 256, 8, 1);
        check_sparse_kv_idx_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d256-sparse-idx-decode", 256, 2048, 256, 8, 1);
        check_sparse_kv_idx_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d256-sparse-idx-prefill", 256, 2048, 256, 8, 32);
        // Native zero-scratch Tensor-Core WMMA prefill cases (q > 16, causal mask + softcap, D=128 & D=256)
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d128-mma-prefill", 128, 512, 4, 80);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d128-mma-prefill", 128, 512, 4, 80);
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d256-mma-prefill", 256, 512, 4, 64);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d256-mma-prefill", 256, 512, 4, 48);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo3_tcq-K/turbo4_0-V-d256-mma-prefill", 256, 512, 2, 48);
        // Rotated-domain zero-WHT unpack + Tensor-Core fattn-mma-f16 fast prefill cases
#ifdef _WIN32
        _putenv_s("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN", "");
#else
        unsetenv("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN");
#endif
        check_flash_attention(device,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo4_0-d128-rot-fast-prefill", 128, 512, 4, 80);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                "turbo3_tcq-d256-rot-fast-prefill", 256, 512, 4, 64);
        check_flash_attention(device,
                GGML_TYPE_TURBO3_TCQ, GGML_TURBO_KV_FORMAT_TURBO3_TCQ,
                GGML_TYPE_TURBO4_0, GGML_TURBO_KV_FORMAT_TURBO4,
                "turbo3_tcq-K/turbo4_0-V-d256-rot-fast-prefill", 256, 512, 2, 48);
#ifdef _WIN32
        _putenv_s("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN", "1");
#else
        require(setenv("GGML_TURBO_KV_REQUIRE_NATIVE_FATTN", "1", 1) == 0,
                "re-enable native Turbo Flash Attention path");
#endif
    }
    std::cout << "PASS: native CUDA fixed/TCQ Turbo row codecs and direct Flash Attention reads\n";
    return 0;
}
