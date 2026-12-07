#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

// Dual-layer rollback on a real Falcon-H1 model. Falcon-H1 runs attention (KV)
// and Mamba-2 (recurrent state) in parallel on every layer. A full-state
// speculative checkpoint must roll back both: after advancing past the saved
// point and restoring, replaying the same token must reproduce the logits of a
// fresh decode of the same sequence. Until dual-layer cache support exists the
// model does not load, so this test fails at the first step.
//
// Usage: test-speculative-dual-layer-rollback <falcon-h1.gguf>
//        (or set LLAMACPP_TEST_MODELFILE; skips with 77 if neither is set)

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

static llama_context * make_context(llama_model * model) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    check(ctx != nullptr, "context creation");
    return ctx;
}

// Decode `tokens` starting at position `pos_0` and return the last logits.
static std::vector<float> decode_logits(llama_context * ctx, std::vector<llama_token> tokens, llama_pos pos_0) {
    check(llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size(), pos_0, 0)) == 0, "decode");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, -1);
    check(logits != nullptr, "missing logits");
    return std::vector<float>(logits, logits + n_vocab);
}

int main(int argc, char ** argv) {
    try {
        const char * model_path = argc > 1 ? argv[1] : std::getenv("LLAMACPP_TEST_MODELFILE");
        if (!model_path) {
            std::fprintf(stderr, "SKIP: no Falcon-H1 model (pass a path or set LLAMACPP_TEST_MODELFILE)\n");
            return 77;
        }
        llama_backend_init();

        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(model_path, mparams);
        check(model != nullptr, "falcon-h1 model failed to load (architecture not supported)");

        const llama_vocab * vocab = llama_model_get_vocab(model);
        const llama_token bos = llama_vocab_bos(vocab) >= 0 ? llama_vocab_bos(vocab) : 1;
        const std::vector<llama_token> prompt = {bos, 100, 101, 102, 103, 104, 105, 106};
        const llama_token next = 200;
        const llama_pos saved_pos = (llama_pos) prompt.size();

        // Reference: a fresh context decoding prompt + next in one pass.
        std::vector<llama_token> full = prompt;
        full.push_back(next);
        llama_context * reference = make_context(model);
        const std::vector<float> expected = decode_logits(reference, full, 0);
        llama_free(reference);

        // Checkpointed run: save after the prompt, advance past it, restore, replay.
        llama_context * ctx = make_context(model);
        decode_logits(ctx, prompt, 0);
        check(llama_spec_ckpt_init(ctx, LLAMA_SPEC_CKPT_CPU, 4) == LLAMA_SPEC_CKPT_CPU, "checkpoint mode selection");
        check(llama_spec_ckpt_save(ctx, 0), "dual-layer checkpoint save");

        decode_logits(ctx, {300}, saved_pos);
        check(llama_spec_ckpt_restore_ex(ctx, 0, saved_pos, -1) != LLAMA_SPEC_CKPT_RESTORE_FAILED,
                "dual-layer full restore was rejected");

        const std::vector<float> replayed = decode_logits(ctx, {next}, saved_pos);
        check(replayed.size() == expected.size(), "vocab size mismatch");
        float max_diff = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) max_diff = std::fmax(max_diff, std::fabs(replayed[i] - expected[i]));
        check(max_diff < 1e-3f, "replay after dual-layer restore diverged from the reference state");

        llama_spec_ckpt_discard(ctx);
        llama_free(ctx);
        llama_free_model(model);
        llama_backend_free();
        std::puts("PASS: dual-layer KV and recurrent state roll back together under full checkpoints");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
