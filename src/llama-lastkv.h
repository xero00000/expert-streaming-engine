#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Per-consumer-layer DualSubspaceKVAdapter weights for LastKV (10L -> 1L Donor KV + local ring).
//   mk: [D_in, D_out, H_kv] F16  (Q_past = Q @ m_k^T via ggml_mul_mat(mk, Q_4d))
//   mv: [D_in, D_out, H_kv] F16  (pre-transposed m_v^T so O_don = O_don_raw @ m_v via ggml_mul_mat(mv, O_4d))
struct llama_lastkv_layer_adapter {
    ggml_tensor * mk = nullptr;
    ggml_tensor * mv = nullptr;
};

struct llama_lastkv_adapter {
    std::string path;
    uint32_t    version     = 1;
    int32_t     donor_layer = -1;
    int32_t     window      = 128;

    std::vector<int32_t> consumer_layers;
    std::vector<uint8_t> is_consumer_mask;
    std::unordered_map<int32_t, llama_lastkv_layer_adapter> layers;

    std::vector<ggml_context *>        ggml_ctxs;
    std::vector<ggml_backend_buffer_t> buffers;
    size_t                             memory_bytes = 0;

    llama_lastkv_adapter() = default;
    ~llama_lastkv_adapter();
    llama_lastkv_adapter(const llama_lastkv_adapter &) = delete;
    llama_lastkv_adapter & operator=(const llama_lastkv_adapter &) = delete;

    bool is_valid() const noexcept {
        return donor_layer >= 0 && window > 0 && !layers.empty();
    }

    bool is_consumer(int32_t il) const noexcept {
        return il >= 0 && (size_t) il < is_consumer_mask.size() && is_consumer_mask[(size_t) il] != 0u;
    }

    const llama_lastkv_layer_adapter * layer(int32_t il) const noexcept {
        auto it = layers.find(il);
        return it != layers.end() ? &it->second : nullptr;
    }

    static std::unique_ptr<llama_lastkv_adapter> load_from_gguf(
            const std::string & path,
            int32_t n_layer,
            const std::function<ggml_backend_buffer_type_t(int32_t)> & buft_for_layer);
};
