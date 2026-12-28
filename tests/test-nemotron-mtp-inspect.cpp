#include "../src/llama-context.h"
#include "../src/llama-model.h"

bool nemotron_test_layer_is_recurrent(const llama_model * model, uint32_t il) {
    return model != nullptr && model->hparams.is_recurrent(il);
}

bool nemotron_test_layer_has_eh_proj(const llama_model * model, uint32_t il) {
    return model != nullptr && il < model->layers.size() && model->layers[il].nextn.eh_proj != nullptr;
}

bool nemotron_test_layer_has_attn_norm(const llama_model * model, uint32_t il) {
    return model != nullptr && il < model->layers.size() && model->layers[il].attn_norm != nullptr;
}

bool nemotron_test_ctx_mtp_enabled(const llama_context * ctx) {
    return ctx != nullptr && ctx->cparams.mtp != 0;
}

size_t nemotron_test_kv_k_size(const llama_context * ctx) {
    return ctx != nullptr ? ctx->kv_self.k_l.size() : 0;
}

size_t nemotron_test_kv_v_size(const llama_context * ctx) {
    return ctx != nullptr ? ctx->kv_self.v_l.size() : 0;
}

bool nemotron_test_kv_has_k(const llama_context * ctx, uint32_t il) {
    return ctx != nullptr && il < ctx->kv_self.k_l.size() && ctx->kv_self.k_l[il] != nullptr;
}

bool nemotron_test_kv_has_v(const llama_context * ctx, uint32_t il) {
    return ctx != nullptr && il < ctx->kv_self.v_l.size() && ctx->kv_self.v_l[il] != nullptr;
}

bool nemotron_test_kv_has_s(const llama_context * ctx, uint32_t il) {
    return ctx != nullptr && il < ctx->kv_self.s_l.size() && ctx->kv_self.s_l[il] != nullptr;
}
