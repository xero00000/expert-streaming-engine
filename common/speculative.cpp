#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "llama-spec-features.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "suffix-tree.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <unordered_map>
#include <utility>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

void llama_set_mtp_target_context(struct llama_context * ctx, struct llama_context * target_ctx);
void llama_set_mtp_step_idx(struct llama_context * ctx, int32_t mtp_step_idx);
void llama_set_mtp_n_heads(struct llama_context * ctx, int32_t mtp_n_heads);

const std::vector<enum common_speculative_type> common_speculative_types = {
    COMMON_SPECULATIVE_TYPE_NONE,
    COMMON_SPECULATIVE_TYPE_DRAFT,
    COMMON_SPECULATIVE_TYPE_DFLASH,
    COMMON_SPECULATIVE_TYPE_DSPARK,
    COMMON_SPECULATIVE_TYPE_FUSESPEC,
    COMMON_SPECULATIVE_TYPE_VRAM_DRAFT,
    COMMON_SPECULATIVE_TYPE_MTP,
    COMMON_SPECULATIVE_TYPE_EAGLE3,
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
    COMMON_SPECULATIVE_TYPE_SUFFIX
};

const std::map<std::string, enum common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft",         COMMON_SPECULATIVE_TYPE_DRAFT},
    {"dflash",        COMMON_SPECULATIVE_TYPE_DFLASH},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DFLASH},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DFLASH},
    {"dspark",        COMMON_SPECULATIVE_TYPE_DSPARK},
    {"fusespec",      COMMON_SPECULATIVE_TYPE_FUSESPEC},
    {"vram_draft",    COMMON_SPECULATIVE_TYPE_VRAM_DRAFT},
    {"cachespec",     COMMON_SPECULATIVE_TYPE_VRAM_DRAFT},
    {"mtp",           COMMON_SPECULATIVE_TYPE_MTP},
    {"eagle3",        COMMON_SPECULATIVE_TYPE_EAGLE3},
    {"ngram_simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"suffix",        COMMON_SPECULATIVE_TYPE_SUFFIX},
    {"sam",           COMMON_SPECULATIVE_TYPE_SUFFIX}
};

bool common_speculative_needs_checkpoint(const llama_model * model) {
    return model != nullptr &&
        llama_model_has_recurrent(model);
}

void common_speculative_checkpoint::clear() {
    valid = false;
    mode = LLAMA_SPEC_CKPT_NONE;
    seq_id = -1;
    n_past = 0;
    sampled = LLAMA_TOKEN_NULL;

    if (sampler != nullptr) {
        common_sampler_free(sampler);
        sampler = nullptr;
    }
}

struct common_speculative_config {
    common_speculative_stage_params stage;
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(
            const common_speculative_stage_params & s,
            const common_params_speculative & p = common_params_speculative{})
        : stage(s), type(s.type), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but ", __func__);
        LOG_WRN("vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (!llama_model_is_gemma4_mtp_assistant(model_dft) &&
       (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft) ||
        llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model special tokens must match target model to use speculation\n", __func__);
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_WRN("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_WRN("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_WRN("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_WRN("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

static bool common_speculative_target_has_appended_mtp_contract(const llama_model * model) {
    return llama_model_is_step35(model) || llama_model_is_deepseek4(model) ||
           llama_model_is_qwen35_family(model) || llama_model_is_nemotron_h_family(model) ||
           llama_model_is_qwen4exp(model);
}

static bool common_speculative_has_recognized_mtp_companion(
        const llama_model * target,
        const llama_model * companion) {
    if (target == nullptr || companion == nullptr) {
        return false;
    }
    if (llama_model_is_gemma4_mtp_assistant(companion)) {
        return llama_model_arch_string(target) != nullptr &&
               std::strcmp(llama_model_arch_string(target), "gemma4") == 0;
    }
    if (llama_model_mtp_package(companion) != LLAMA_MTP_PACKAGE_COMPANION) {
        return false;
    }
    if (llama_model_is_qwen4exp(target) || llama_model_is_qwen4exp(companion)) {
        return llama_model_is_qwen4exp(target) && llama_model_is_qwen4exp(companion);
    }
    return common_speculative_target_has_appended_mtp_contract(target);
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_state
struct common_speculative_state {
    const enum common_speculative_type type;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // Position zero represents speculative position 1.
    std::vector<uint64_t> drafted_by_position;
    std::vector<uint64_t> accepted_by_position;

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_state(enum common_speculative_type type) : type(type) {}

    virtual ~common_speculative_state() = default;

    virtual void begin(const llama_tokens & prompt) = 0;

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) = 0;

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos draft_base_pos,
            llama_seq_id draft_seq_id,
            llama_tokens & result) {
        GGML_UNUSED(draft_base_pos);
        GGML_UNUSED(draft_seq_id);
        draft(params, prompt_tgt, id_last, result);
    }

    virtual void accept(uint16_t n_accepted) = 0;

    // Clear pending-draft bookkeeping when a two-stage cascade discards a short
    // self-spec draft (< n_min) and falls through to the secondary drafter.
    virtual void reset_pending() {}
};

struct common_speculative_state_mtp;
struct common_speculative_state_dflash;

static common_speculative_state_mtp * common_speculative_get_mtp_state(common_speculative * spec);
static const common_speculative_state_mtp * common_speculative_get_mtp_state(const common_speculative * spec);
static common_speculative_state_dflash * common_speculative_get_dflash_state(common_speculative * spec);
static const common_speculative_state_dflash * common_speculative_get_dflash_state(const common_speculative * spec);
static int32_t common_speculative_feature_width(const common_speculative * spec);
static void mtp_invalidate_cached_drafts(common_speculative_state_mtp & state);
static bool common_speculative_checkpoint_save(
    common_speculative_checkpoint & ckpt,
    llama_context * ctx,
    llama_seq_id seq_id,
    llama_pos n_past,
    llama_token sampled,
    int max_tokens,
    int ckpt_mode);

static std::vector<llama_token> mtp_speculative_gen_draft(
    common_speculative_state_mtp & state,
    struct common_sampler * smpl,
    struct llama_context * ctx,
    int n_draft,
    float p_min,
    int32_t mtp_heads,
    llama_token id_last,
    llama_pos n_past,
    llama_seq_id seq_id,
    bool constant_draft_positions = false);

static int32_t mtp_update_kv_cache(struct llama_context * ctx, const llama_batch & batch, bool is_prompt_warmup, int32_t mtp_heads);

struct mtp_last_embd {
    std::vector<float> embd;
    float prob = 0.0f;
    int   last_id = -1;
};

struct common_speculative_state_mtp : public common_speculative_state {
    llama_context * ctx_tgt;
    llama_context * ctx_mtp = nullptr;
    llama_model * model_mtp = nullptr;
    llama_context_params cparams_mtp = {};
    int32_t mtp_heads_active = 0;
    // number of NextN heads the model carries, and the minimum head count the committed
    // context has been warmed with since position 0 (deeper heads' caches only hold valid
    // rows for spans warmed with them; a request drafting with MORE heads than the cached
    // prefix was warmed with must reprocess from scratch). Single-sequence by design, like
    // the rest of the openPangu MTP state.
    int32_t n_heads_model = 1;
    int32_t mtp_warmed_heads = 0;
    common_sampler * smpl = nullptr;

    int32_t resolved_heads() const {
        return mtp_heads_active > 0 ? std::min(mtp_heads_active, n_heads_model) : n_heads_model;
    }
    // For Gemma 4 external MTP assistant: draft positions are held constant
    bool constant_draft_positions = false;
    bool need_draft_prob = true;
    bool owns_ctx_mtp = true;
    int n_embd = 0;
    std::unordered_map<llama_seq_id, std::vector<float>> target_hidden_by_seq;
    std::unordered_map<llama_seq_id, llama_pos> target_hidden_pos_by_seq;
    std::unordered_map<llama_seq_id, std::unordered_map<llama_pos, std::vector<float>>> prompt_hidden_ckpts_by_seq;
    std::unordered_map<llama_seq_id, mtp_last_embd> draft_cache_by_seq;
    common_speculative_mtp_transaction_t active_transaction = nullptr;

    common_speculative_state_mtp(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_mtp,
            llama_context_params cparams_mtp,
            bool constant_draft_positions = false,
            bool need_draft_prob = true,
            bool owns_ctx_mtp = true)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_mtp(ctx_mtp)
        , model_mtp(const_cast<llama_model *>(llama_get_model(ctx_mtp)))
        , cparams_mtp(cparams_mtp)
        , constant_draft_positions(constant_draft_positions)
        , need_draft_prob(need_draft_prob)
        , owns_ctx_mtp(owns_ctx_mtp)
    {
        struct common_params_sampling sparams;
        sparams.samplers_sequence = {
            llama_sampler_type::DIST,
        };
        smpl = common_sampler_init(llama_get_model(ctx_mtp), sparams);
        llama_set_mtp_target_context(ctx_mtp, ctx_tgt);
        n_embd = llama_mtp_state_n_embd(ctx_mtp);
        n_heads_model = std::max(1, llama_model_n_nextn_layer(llama_get_model(ctx_mtp)));

        if (owns_ctx_mtp) {
            LOG_INF("%s: MTP context ready (n_ctx=%d, constant_draft_positions=%s)\n", __func__,
                    llama_n_ctx(ctx_mtp), constant_draft_positions ? "true" : "false");
            if (n_heads_model > 1) {
                LOG_INF("%s: model carries %d NextN/MTP heads; heads=1 is the default, while "
                        "heads>1 and heads=0 (all model heads) are experimental\n",
                        __func__, n_heads_model);
            }
        }
    }

    ~common_speculative_state_mtp() override {
        if (smpl) {
            common_sampler_free(smpl);
        }
        if (owns_ctx_mtp && ctx_mtp) {
            llama_free(ctx_mtp);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        target_hidden_by_seq.clear();
        target_hidden_pos_by_seq.clear();
        draft_cache_by_seq.clear();
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        draft(params, prompt_tgt, id_last, -1, 0, result);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos draft_base_pos,
            llama_seq_id seq_id,
            llama_tokens & result) override {

        if (ctx_mtp == nullptr || smpl == nullptr) {
            result.clear();
            return;
        }

        const llama_pos mtp_pos_max = llama_kv_cache_seq_pos_max(ctx_mtp, seq_id);
        const bool has_draft_base_pos = draft_base_pos >= 0;
        // Prefer the target slot position when the caller has it. Gemma4 external MTP reads
        // the target KV cache directly, so ctx_mtp's own KV position is not authoritative.
        const llama_pos n_past = has_draft_base_pos
            ? draft_base_pos
            : (mtp_pos_max >= 0 ? mtp_pos_max + 1 : (llama_pos) prompt_tgt.size());

        if (!has_draft_base_pos && !prompt_tgt.empty() && mtp_pos_max < (llama_pos)prompt_tgt.size() - 1) {
            LOG_WRN("%s: MTP context not fully warmed up: pos_max = %d, expected = %d\n",
                    __func__, (int)mtp_pos_max, (int)prompt_tgt.size() - 1);
        }
        if (has_draft_base_pos && !constant_draft_positions && mtp_pos_max < n_past - 1) {
            LOG_WRN("%s: MTP context not fully warmed up: pos_max = %d, expected >= %d\n",
                    __func__, (int)mtp_pos_max, (int)n_past - 1);
        }

        llama_context * ctx = ctx_mtp;
        mtp_heads_active = std::max<int32_t>(0, params.mtp_heads);
        need_draft_prob = params.p_min > 0.0f;

        const auto hidden_it = target_hidden_by_seq.find(seq_id);
        if (hidden_it == target_hidden_by_seq.end() || (int) hidden_it->second.size() != n_embd) {
            LOG_WRN("%s: missing target hidden state for seq_id %d\n", __func__, (int) seq_id);
            result.clear();
            return;
        }

        if (!llama_set_draft_input_hidden_state_copy(ctx, hidden_it->second.data(), hidden_it->second.size())) {
            result.clear();
            return;
        }

        result = mtp_speculative_gen_draft(
            *this,
            smpl,
            ctx,
            params.n_max,
            params.p_min,
            params.mtp_heads,
            id_last,
            n_past,
            seq_id,
            constant_draft_positions
        );
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

#include "speculative-dflash-impl.h"

struct common_speculative_state_draft : public common_speculative_state {
    llama_context * ctx_tgt; // only used for retokenizing from ctx_dft
    llama_context * ctx_dft;

    common_sampler * smpl;

    llama_batch  batch;
    llama_tokens prompt_dft;

    bool vocab_cmpt = true; // whether retokenization is needed
    std::unordered_map<std::string, std::string> vocab_map;

    common_speculative_state_draft(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            const std::vector<std::pair<std::string, std::string>> & replacements)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_dft(ctx_dft)
    {
        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);
        smpl = nullptr;
        {
            struct common_params_sampling params;
            params.top_k = 10;
            params.samplers_sequence = {
                llama_sampler_type::TOP_K,
                llama_sampler_type::DIST, // needed to get probabilities
            };
            smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        }

        vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_WRN("the target and draft vocabs are not compatible - tokens will be translated between the two\n");

            for (const auto & pair : replacements) {
                vocab_map[pair.first] = pair.second;
            }
        }
    }

    ~common_speculative_state_draft() override {
        llama_free(ctx_dft);

        common_sampler_free(smpl);

        llama_batch_free(batch);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        auto * spec = this;

        auto & batch      = spec->batch;
        auto & ctx_tgt    = spec->ctx_tgt;
        auto & ctx_dft    = spec->ctx_dft;
        auto & smpl       = spec->smpl;
        auto & prompt_dft = spec->prompt_dft;

        int reuse_i = 0;
        int reuse_n = 0;

        const int n_ctx = llama_n_ctx(ctx_dft) - params.n_max;

        llama_tokens prompt_cnv;
        if (!spec->vocab_cmpt) {
            // convert id_last to draft vocab. llama_detokenize is called directly to avoid an allocation
            const auto * model_tgt = llama_get_model(ctx_tgt);
            const auto * vocab_tgt = llama_model_get_vocab(model_tgt);

            std::string text;

            text = common_detokenize(ctx_tgt, prompt_tgt, true);
            text = replace_to_dft(text);

            LOG_DBG("%s: main->draft detokenized string: '%s'\n", __func__, text.c_str());

            prompt_cnv = common_tokenize(ctx_dft, text, false, true);



            int32_t n_chars = llama_detokenize(vocab_tgt, &id_last, 1, nullptr, 0, false, false);
            if (n_chars == 0) {
                result.clear();
                return;
            }
            GGML_ASSERT(n_chars < 0 && "failed to detokenize id_last");

            text.resize(-n_chars);
            llama_detokenize(vocab_tgt, &id_last, 1, text.data(), text.size(), false, false);
            text = replace_to_dft(text);

            LOG_DBG("main->draft detokenized id_last(%d): '%s'\n", id_last, text.c_str());
            const llama_tokens id_last_dft = common_tokenize(ctx_dft, text, false, true);
            if (id_last_dft.empty()) {
                result.clear();
                return;
            }
            id_last = id_last_dft[0];
        }

        const llama_tokens & prompt_cur = spec->vocab_cmpt ? prompt_tgt : prompt_cnv;

        const int i_start = std::max<int>(0, (int) prompt_cur.size() - n_ctx);

        // reuse as much as possible from the old draft context
        // ideally, the draft context should be as big as the target context and we will always reuse the entire prompt
        for (int i = 0; i < (int) prompt_dft.size(); ++i) {
            int cur = 0;
            while (i_start + cur < (int) prompt_cur.size() &&
                    i       + cur < (int) prompt_dft.size() &&
                    prompt_cur[i_start + cur] == prompt_dft[i + cur]) {
                cur++;
            }

            if ((cur >= 256 || n_ctx >= (int) prompt_cur.size()) && cur > reuse_n) {
                reuse_i = i;
                reuse_n = cur;
            }
        }

        LOG_DBG("%s: reuse_i = %d, reuse_n = %d, prompt = %d\n", __func__, reuse_i, reuse_n, (int) prompt_dft.size());

        result.clear();
        result.reserve(params.n_max);

        if (reuse_n == 0) {
            llama_kv_cache_clear(ctx_dft);
            prompt_dft.clear();
        } else {
            // this happens when a previous draft has been discarded (for example, due to being too small), but the
            // target model agreed with it. in this case, we simply pass back the previous results to save compute
            if (reuse_i + reuse_n < (int) prompt_dft.size() && prompt_dft[reuse_i + reuse_n] == id_last) {
                for (int i = reuse_i + reuse_n + 1; i < (int) prompt_dft.size(); ++i) {
                    result.push_back(prompt_dft[i]);

                    if (params.n_max <= (int) result.size()) {
                        break;
                    }
                }

                return;
            }

            if (reuse_i > 0) {
                llama_kv_cache_seq_rm (ctx_dft, 0, 0, reuse_i);
                llama_kv_cache_seq_add(ctx_dft, 0, reuse_i, -1, -reuse_i);

                prompt_dft.erase(prompt_dft.begin(), prompt_dft.begin() + reuse_i);
            }

            if (reuse_n < (int) prompt_dft.size()) {
                llama_kv_cache_seq_rm (ctx_dft, 0, reuse_n, -1);
                prompt_dft.erase(prompt_dft.begin() + reuse_n, prompt_dft.end());
            }
        }

        // prepare a batch to evaluate any new tokens in the prompt
        common_batch_clear(batch);

        for (size_t i = i_start + reuse_n; i < prompt_cur.size(); ++i) {
            //LOG_DBG("i = %d, i_start = %d, reuse_n = %d, i - i_start = %d, id = %6d\n", i, i_start, reuse_n, i - i_start, prompt_cur[i]);
            common_batch_add(batch, prompt_cur[i], i - i_start, { 0 }, false);

            prompt_dft.push_back(prompt_cur[i]);
        }

        // we should rarely end-up here during normal decoding
        if (batch.n_tokens > 0) {
            //LOG_DBG("%s: draft prompt batch: %s\n", __func__, string_from(ctx, batch).c_str());

            if (llama_decode(ctx_dft, batch) != 0) {
                return;
            }
        }

        const llama_pos n_past = prompt_dft.size();

        LOG_DBG("%s: n_past = %d\n", __func__, n_past);

        common_batch_clear(batch);
        common_batch_add  (batch, id_last, n_past, { 0 }, true);

        prompt_dft.push_back(id_last);

        //LOG_DBG("%s: draft prompt: %s\n", __func__, string_from(ctx_dft, prompt_dft).c_str());

        if (llama_decode(ctx_dft, batch) != 0) {
            return;
        }

        common_sampler_reset(smpl);

        // sample n_draft tokens from the draft model
        for (int i = 0; i < params.n_max; ++i) {
            common_batch_clear(batch);

            common_sampler_sample(smpl, ctx_dft, 0, true);

            const auto * cur_p = common_sampler_get_candidates(smpl, true);

            for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                LOG_DBG(" - draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                        k, i, cur_p->data[k].id, cur_p->data[k].p, common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
            }

            // add drafted token for each sequence
            const llama_token id = cur_p->data[0].id;

            common_sampler_accept(smpl, nullptr, id, true);

            // only collect very high-confidence draft tokens
            if (cur_p->data[0].p < params.p_min) {
                if (i == 0) {
                    result.push_back(id);
                }
                break;
            }

            result.push_back(id);

            if (params.n_max <= (int) result.size()) {
                break;
            }


            common_batch_add(batch, id, n_past + i + 1, { 0 }, true);

            // evaluate the drafted tokens on the draft model
            if (llama_decode(ctx_dft, batch) != 0) {
                break;
            }

            prompt_dft.push_back(id);
        }

        if (!spec->vocab_cmpt) {
            std::string detokenized = common_detokenize(ctx_dft, result, true);
            detokenized = replace_to_tgt(detokenized);
            LOG_DBG("draft->main detokenized string: '%s'\n", detokenized.c_str());
            result = common_tokenize(ctx_tgt, detokenized, false, true);
            if (result.size() > (size_t)params.n_max) {
                result.resize(params.n_max);
            }
        }
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }

    std::string replace_to_dft(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.first);
            while (pos != std::string::npos) {
                result.replace(pos, pair.first.length(), pair.second);
                pos = result.find(pair.first, pos + pair.second.length());
            }
        }

        return result;
    }

    std::string replace_to_tgt(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.second);
            while (pos != std::string::npos) {
                result.replace(pos, pair.second.length(), pair.first);
                pos = result.find(pair.second, pos + pair.first.length());
            }
        }

        return result;
    }
};

struct common_speculative_state_eagle3 : public common_speculative_state {
    common_speculative_state_eagle3(enum common_speculative_type type) : common_speculative_state(type) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & draft_tokens) override {
        // TODO: implement
        GGML_UNUSED(params);
        GGML_UNUSED(prompt_tgt);
        GGML_UNUSED(id_last);
        GGML_UNUSED(draft_tokens);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_state_ngram_simple : public common_speculative_state {
    common_ngram_simple_config config;

    common_speculative_state_ngram_simple(
            enum common_speculative_type type,
            common_ngram_simple_config config)
        : common_speculative_state(type), config(config) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {

        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_ngram_map_k : public common_speculative_state {
    // draft ngram map for speculative decoding without draft model
    common_ngram_map map;

    common_speculative_state_ngram_map_k(
            enum common_speculative_type type,
            common_ngram_map map)
        : common_speculative_state(type), map(std::move(map)) {}

    void begin(const llama_tokens & prompt) override {
        common_ngram_map_begin(map, prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        common_ngram_map_draft(map, prompt_tgt, id_last, result);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        common_ngram_map_accept(map, n_accepted);
    }
};

struct common_speculative_state_ngram_mod : public common_speculative_state {
    common_ngram_mod & mod;

    // the last position in the prompt that was added to the ngram container
    size_t i_last = 0;

    // length of the last drafted n‑gram (number of tokens returned by draft)
    size_t n_draft_last = 0;

    // consecutive accept rounds with low acceptance fraction (< 0.5)
    int n_low = 0;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    common_speculative_state_ngram_mod(enum common_speculative_type type, common_ngram_mod & mod)
        : common_speculative_state(type), mod(mod), verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));
    }

    void begin(const llama_tokens & prompt) override {
        i_last = 0;

        n_draft_last = 0;
        n_low = 0;

        const size_t n = mod.get_n();

        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.50;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        GGML_UNUSED(params);

        n_draft_last = 0;

        const size_t cur_len = prompt_tgt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in short increments so self-repetitions are captured promptly
        if (i_last + 8 < cur_len) {
            for (size_t i = i_last; i < cur_len - n; ++i) {
                mod.add(prompt_tgt.data() + i);
            }

            i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt_tgt[cur_len - n + 1 + i];
        }
        result[n - 1] = id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n‑gram for later acceptance analysis
        n_draft_last = result.size();
    }

    void reset_pending() override {
        n_draft_last = 0;
    }

    void accept(uint16_t n_accepted) override {
        if (verbose) {
            LOG_INF("%s: accepted %d tokens from %zu drafted tokens\n", __func__, n_accepted, n_draft_last);
        }

        // compute acceptance fraction if we have a recorded draft length
        if (n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)n_draft_last;
            if (f_acc < 0.5) {
                n_low++;
                if (n_low >= 3) {
                    LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, n_low);

                    mod.reset();
                    n_low = 0;
                    i_last = 0;
                }
            } else {
                n_low = 0;
            }
        }
    }
};

struct common_speculative_state_ngram_cache : public common_speculative_state {
    bool save_dynamic;
    bool save_static;

    common_ngram_cache ngram_cache_context;
    common_ngram_cache ngram_cache_dynamic;
    common_ngram_cache ngram_cache_static;

    llama_tokens context_tokens;

    common_speculative_state_ngram_cache(
            const enum common_speculative_type type,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool                save_dynamic,
            bool                save_static)
        : common_speculative_state(type)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        if (!path_static.empty()) {
            try {
                ngram_cache_static = common_ngram_cache_load(path_static);
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        ngram_cache_context.clear();
        context_tokens.clear();
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        llama_tokens inp;
        inp.reserve(prompt_tgt.size() + 1);
        for (size_t j = 0; j < prompt_tgt.size(); ++j) {
            inp.push_back(prompt_tgt[j]);
        }
        inp.push_back(id_last);

        // Keep the full sequence for cross-boundary n-grams, rebuild after shrink/shift/rewrite.
        const bool extends_context = inp.size() >= context_tokens.size() &&
            std::equal(context_tokens.begin(), context_tokens.end(), inp.begin());
        if (!extends_context) {
            ngram_cache_context.clear();
            context_tokens.clear();
        }

        const size_t nnew = inp.size() - context_tokens.size();
        if (nnew > 0) {
            common_ngram_cache_update(ngram_cache_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, static_cast<int>(nnew), false);
            context_tokens = inp;
        }

        result.push_back(id_last);

        common_ngram_cache_draft(inp, result, params.n_max, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                ngram_cache_context,
                ngram_cache_dynamic,
                ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    void accept(uint16_t n_accepted) override {
        // TODO: noop
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_suffix : public common_speculative_state {
    common_suffix_tree tree;
    std::shared_ptr<const common_suffix_tree> corpus_tree;
    bool has_corpus = false;
    size_t cache_size   = 0;

    // Acceptance feedback
    size_t n_draft_last  = 0;
    bool   had_accept    = false;
    int    n_low         = 0;
    float  base_p_min    = 0.1f;
    float  eff_p_min     = 0.1f;
    bool   eff_p_min_init = false;

    static std::shared_ptr<const common_suffix_tree> load_shared_corpus(
            int max_depth,
            const std::string & corpus_path,
            const llama_model * model) {
        // Share immutable pre-warmed corpus / workspace SAMs across parallel server slots (-np 2..8).
        struct cache_entry {
            const llama_model * model;
            int max_depth;
            std::string path;
            std::weak_ptr<const common_suffix_tree> tree;
        };
        static std::mutex cache_mu;
        static std::vector<cache_entry> cache;

        {
            std::lock_guard<std::mutex> lock(cache_mu);
            for (auto it = cache.begin(); it != cache.end(); ) {
                auto sp = it->tree.lock();
                if (!sp) {
                    it = cache.erase(it);
                    continue;
                }
                if (it->model == model && it->max_depth == max_depth && it->path == corpus_path) {
                    return sp;
                }
                ++it;
            }
        }

        auto built = std::make_shared<common_suffix_tree>(max_depth);
        std::function<std::vector<llama_token>(const std::string &)> tokenize_fn;
        if (model) {
            tokenize_fn = [model](const std::string & text) -> std::vector<llama_token> {
                return common_tokenize(model, text, false, true);
            };
        }
        if (!built->load_corpus(corpus_path, tokenize_fn)) {
            return nullptr;
        }
        std::shared_ptr<const common_suffix_tree> shared = std::move(built);
        {
            std::lock_guard<std::mutex> lock(cache_mu);
            cache.push_back({ model, max_depth, corpus_path, shared });
        }
        return shared;
    }

    struct live_swarm_suffix {
        std::mutex mu;
        common_suffix_tree tree;
        int max_tokens = 262144;
        int active_slots = 0;

        explicit live_swarm_suffix(int max_depth) : tree(max_depth) {}
    };

    static std::shared_ptr<live_swarm_suffix> get_swarm_pool(const llama_model * model, int max_depth) {
        if (model == nullptr) {
            return nullptr;
        }
        struct pool_entry {
            const llama_model * model;
            int max_depth;
            std::weak_ptr<live_swarm_suffix> pool;
        };
        static std::mutex pool_mu;
        static std::vector<pool_entry> pools;

        std::lock_guard<std::mutex> lock(pool_mu);
        for (auto it = pools.begin(); it != pools.end(); ) {
            auto sp = it->pool.lock();
            if (!sp) {
                it = pools.erase(it);
                continue;
            }
            if (it->model == model && it->max_depth == max_depth) {
                return sp;
            }
            ++it;
        }
        auto created = std::make_shared<live_swarm_suffix>(max_depth);
        pools.push_back({ model, max_depth, created });
        return created;
    }

    static bool swarm_sam_enabled() {
        const char * ev = std::getenv("ESE_SWARM_SAM");
        if (ev == nullptr || ev[0] == '\0') {
            return true;
        }
        return !(std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0);
    }

    std::shared_ptr<live_swarm_suffix> swarm_pool;
    llama_tokens swarm_tail_buf;
    llama_tokens swarm_overlap;
    static constexpr size_t k_swarm_flush_tokens = 32;
    static constexpr size_t k_swarm_overlap_tokens = 16;

    void flush_to_swarm(bool force) {
        if (!swarm_pool || !swarm_sam_enabled()) {
            swarm_tail_buf.clear();
            return;
        }
        const size_t min_len = force ? 6u : k_swarm_flush_tokens;
        if (swarm_tail_buf.size() < min_len) {
            if (force) {
                swarm_tail_buf.clear();
            }
            return;
        }
        llama_tokens chunk;
        chunk.reserve(swarm_overlap.size() + swarm_tail_buf.size() + 1u);
        chunk.insert(chunk.end(), swarm_overlap.begin(), swarm_overlap.end());
        chunk.insert(chunk.end(), swarm_tail_buf.begin(), swarm_tail_buf.end());

        // Keep trailing overlap for seamless next flush before adding boundary sentinel
        const size_t keep = std::min(k_swarm_overlap_tokens, chunk.size());
        swarm_overlap.assign(chunk.end() - (ptrdiff_t)keep, chunk.end());
        swarm_tail_buf.clear();

        chunk.push_back(LLAMA_TOKEN_NULL);
        std::lock_guard<std::mutex> lock(swarm_pool->mu);
        if (swarm_pool->active_slots <= 1) {
            return;
        }
        if (swarm_pool->tree.token_count() + (int)chunk.size() > swarm_pool->max_tokens) {
            swarm_pool->tree.clear();
        }
        swarm_pool->tree.extend(chunk.data(), (int)chunk.size());
    }

    common_speculative_state_suffix(
            enum common_speculative_type type,
            int max_depth,
            const std::string & corpus_path,
            const llama_model * model)
        : common_speculative_state(type)
        , tree(max_depth)
    {
        if (!corpus_path.empty()) {
            corpus_tree = load_shared_corpus(max_depth, corpus_path, model);
            has_corpus = corpus_tree != nullptr;
        }
        if (model != nullptr) {
            swarm_pool = get_swarm_pool(model, max_depth);
            if (swarm_pool) {
                std::lock_guard<std::mutex> lock(swarm_pool->mu);
                swarm_pool->active_slots++;
            }
        }
    }

    ~common_speculative_state_suffix() override {
        flush_to_swarm(true);
        if (swarm_pool) {
            std::lock_guard<std::mutex> lock(swarm_pool->mu);
            if (swarm_pool->active_slots > 0) {
                swarm_pool->active_slots--;
            }
        }
    }

    void begin(const llama_tokens & prompt) override {
        flush_to_swarm(true);
        swarm_overlap.clear();
        tree.clear();
        cache_size     = 0;
        n_draft_last   = 0;
        had_accept     = false;
        n_low          = 0;
        eff_p_min_init = false;
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {

        if (!eff_p_min_init || params.p_min != base_p_min) {
            base_p_min     = params.p_min;
            eff_p_min      = params.p_min;
            eff_p_min_init = true;
        }
        if (n_draft_last > 0 && !had_accept) {
            if (++n_low >= 3) {
                eff_p_min = std::min(eff_p_min + 0.1f, std::max(0.5f, base_p_min));
                n_low     = 0;
            }
        }
        had_accept = false;

        if (cache_size < prompt_tgt.size() + 1) {
            const bool is_generated = (cache_size > 0);
            llama_tokens tokens_new;
            tokens_new.reserve(prompt_tgt.size() + 1 - cache_size);
            for (size_t j = cache_size; j < prompt_tgt.size(); ++j) {
                tokens_new.push_back(prompt_tgt[j]);
            }
            tokens_new.push_back(id_last);

            tree.extend(tokens_new.data(), (int)tokens_new.size());
            if (is_generated && swarm_pool && swarm_sam_enabled()) {
                swarm_tail_buf.insert(swarm_tail_buf.end(), tokens_new.begin(), tokens_new.end());
                if (swarm_tail_buf.size() >= k_swarm_flush_tokens) {
                    flush_to_swarm(false);
                }
            }
            cache_size = prompt_tgt.size() + 1;
        }

        const int sam_ctx_cap = std::max(tree.max_depth(), 256);
        const int ctx_len = std::min((int)(prompt_tgt.size() + 1), sam_ctx_cap);
        llama_tokens context;
        context.reserve(ctx_len);
        const int ctx_start = (int)prompt_tgt.size() + 1 - ctx_len;
        for (int j = ctx_start; j < (int)prompt_tgt.size(); ++j) {
            context.push_back(prompt_tgt[j]);
        }
        context.push_back(id_last);
        const int min_match_len = std::max(1, params.suffix_min_match_len);

        result = tree.speculate(
            context.data(), (int)context.size(),
            params.n_max,
            eff_p_min,
            1,
            min_match_len);

        if (swarm_pool && swarm_sam_enabled()) {
            static const int swarm_min_match_cfg = []() {
                const char * e = std::getenv("ESE_SWARM_SAM_MIN_MATCH");
                if (e && e[0]) {
                    const int v = std::atoi(e);
                    if (v >= 1) return v;
                }
                return 4;
            }();
            static const float swarm_p_min_cfg = []() {
                const char * e = std::getenv("ESE_SWARM_SAM_PMIN");
                if (e && e[0]) {
                    const float v = std::strtof(e, nullptr);
                    if (v > 0.0f && v <= 1.0f) return v;
                }
                return 0.25f;
            }();
            const int swarm_min_match = std::max(min_match_len, swarm_min_match_cfg);
            const float swarm_p_min = std::max(eff_p_min, swarm_p_min_cfg);
            llama_tokens swarm_result;
            {
                std::lock_guard<std::mutex> lock(swarm_pool->mu);
                if (swarm_pool->active_slots > 1 && swarm_pool->tree.token_count() > swarm_min_match) {
                    swarm_result = swarm_pool->tree.speculate(
                        context.data(), (int)context.size(),
                        params.n_max,
                        swarm_p_min,
                        1,
                        swarm_min_match);
                }
            }
            for (size_t i = 0; i < swarm_result.size(); ++i) {
                if (swarm_result[i] < 0) {
                    swarm_result.resize(i);
                    break;
                }
            }
            if (swarm_result.size() > result.size()) {
                result = std::move(swarm_result);
            }
        }

        if (has_corpus && corpus_tree) {
            auto corpus_result = corpus_tree->speculate(
                context.data(), (int)context.size(),
                params.n_max,
                eff_p_min,
                1,
                min_match_len);
            if (corpus_result.size() > result.size()) {
                result = std::move(corpus_result);
            }
        }

        n_draft_last = result.size();
    }

    void reset_pending() override {
        n_draft_last = 0;
    }

    void accept(uint16_t n_accepted) override {
        if (n_draft_last == 0) {
            return;
        }
        had_accept = true;
        const double f_acc = (double)n_accepted / (double)n_draft_last;
        if (f_acc < 0.5) {
            if (++n_low >= 3) {
                eff_p_min = std::min(eff_p_min + 0.1f, 0.5f);
                n_low     = 0;
            }
        } else {
            n_low = 0;
            if (eff_p_min > base_p_min) {
                eff_p_min = std::max(eff_p_min - 0.05f, base_p_min);
            }
        }
    }
};

struct common_speculative {
    std::vector<common_speculative_config> configs; // resolved stage config for each implementation
    std::vector<std::unique_ptr<common_speculative_state>> impls; // list of implementations to use and their states
    llama_context * ctx_tgt = nullptr;
    common_speculative_checkpoint checkpoint;
    common_speculative_state * curr_impl = nullptr; // current implementation in use (for stats)
    std::unique_ptr<spec_tuner> tuner;
    int last_n_drafted = 0;
    int64_t t_step_start_us = 0;
    bool last_step_target_only = false;
    float draft_temperature = 0.0f;
    uint32_t draft_seed = LLAMA_DEFAULT_SEED;
    // ESE v3.0 R4: Expert-Union-Aware adaptive draft depth EMA (prevents low-survival tail
    // drafts from inflating MoE expert union and thrashing PCIe/L1 expert cache).
    double ema_accept_len = -1.0;
    uint64_t ema_accept_steps = 0;
};

#include "speculative-fusespec-impl.h"
#include "speculative-vram-draft-impl.h"

static common_speculative_state_fusespec * common_speculative_get_fusespec_state(common_speculative * spec) {
    if (spec == nullptr) return nullptr;
    for (auto & impl : spec->impls) {
        if (impl && impl->type == COMMON_SPECULATIVE_TYPE_FUSESPEC) {
            return static_cast<common_speculative_state_fusespec *>(impl.get());
        }
    }
    return nullptr;
}

static bool common_speculative_stage_chain_matches(
        const std::vector<common_speculative_stage_params> & stages,
        const std::vector<common_speculative_config> & configs) {
    if (stages.size() != configs.size()) {
        return false;
    }

    for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].type != configs[i].type) {
            return false;
        }
    }

    return true;
}

static common_params_speculative common_speculative_get_runtime_params(
        const common_speculative_config & config,
        const common_params_speculative & params,
        const common_speculative_stage_params & stage) {
    common_params_speculative result = config.params;

    result.type = config.type;
    result.n_max = stage.has_n_max_override() ? stage.n_max : params.n_max;
    result.n_max_user_set = config.params.n_max_user_set || stage.has_n_max_override() || params.n_max_user_set;
    result.n_min = stage.has_n_min_override() ? stage.n_min : params.n_min;
    result.p_min = stage.has_p_min_override() ? stage.p_min : params.p_min;
    result.mtp_heads = stage.has_mtp_heads_override() ? stage.mtp_heads : params.mtp_heads;
    result.draft_temperature = params.draft_temperature;
    result.draft_seed = params.draft_seed;

    if (config.type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
        result.suffix_min_match_len = stage.has_suffix_min_match_len_override()
            ? stage.suffix_min_match_len
            : params.suffix_min_match_len;
    }

    result.n_max = std::max(result.n_max, 0);
    result.n_min = std::max(0, std::min(result.n_min, result.n_max));
    result.mtp_heads = std::max(result.mtp_heads, 0);
    result.stages.clear();

    return result;
}

bool common_speculative_mtp_requires_fresh_warmup(const common_speculative * spec) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr || mtp_state->n_heads_model <= 1) {
        return false;
    }

    // drafting with more heads than the cached prefix was warmed with would read
    // never-written deeper-head cache rows; the caller must reprocess from position 0
    return mtp_state->resolved_heads() > mtp_state->mtp_warmed_heads && mtp_state->mtp_warmed_heads > 0;
}

void common_speculative_prepare_request(common_speculative * spec, common_params_speculative & params) {
    if (spec == nullptr) {
        return;
    }

    const auto runtime_stages = params.get_resolved_stages();
    const bool use_runtime_stage_overrides = common_speculative_stage_chain_matches(runtime_stages, spec->configs);

    for (size_t i = 0; i < spec->impls.size(); ++i) {
        auto * mtp_state = dynamic_cast<common_speculative_state_mtp *>(spec->impls[i].get());
        if (mtp_state == nullptr) {
            continue;
        }

        const auto & runtime_stage = use_runtime_stage_overrides ? runtime_stages[i] : spec->configs[i].stage;
        common_params_speculative impl_params = common_speculative_get_runtime_params(spec->configs[i], params, runtime_stage);
        impl_params.draft_temperature = spec->draft_temperature;
        impl_params.draft_seed = spec->draft_seed;
        mtp_state->mtp_heads_active = std::max<int32_t>(0, impl_params.mtp_heads);
    }
}

static common_ngram_map get_common_ngram_map(const common_speculative_config & config) {
    uint16_t size_key   = config.params.ngram_size_n;
    uint16_t size_value = config.params.ngram_size_m;
    bool     key_only   = (config.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
    uint16_t min_hits   = config.params.ngram_min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_state_ngram_cache create_state_ngram_cache(
        const std::string & path_static, const std::string & path_dynamic,
        const common_speculative_config & config) {
    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_state_ngram_cache state(config.type, path_static, path_dynamic, save_dynamic, save_static);

    return state;
}

std::string common_speculative_type_name_str() {
    std::string result;
    for (size_t i = 0; i < common_speculative_types.size(); i++) {
        if (i > 0) {
            result += ", ";
        }
        result += common_speculative_type_to_str(common_speculative_types[i]);
    }
    return result;
}

std::string common_speculative_type_to_str(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT:         return "draft";
        case COMMON_SPECULATIVE_TYPE_DFLASH:        return "dflash";
        case COMMON_SPECULATIVE_TYPE_DSPARK:        return "dspark";
        case COMMON_SPECULATIVE_TYPE_FUSESPEC:      return "fusespec";
        case COMMON_SPECULATIVE_TYPE_VRAM_DRAFT:    return "vram-draft";
        case COMMON_SPECULATIVE_TYPE_MTP:           return "mtp";
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "eagle3";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        case COMMON_SPECULATIVE_TYPE_SUFFIX:        return "suffix";
        default:                                    return "unknown";
    }
}

enum common_speculative_type common_speculative_type_from_name(const std::string & name) {
    std::string normalized = name;
    std::replace(normalized.begin(), normalized.end(), '-', '_');

    const auto it = common_speculative_type_from_name_map.find(normalized);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

bool common_speculative_is_compat(llama_context * ctx_tgt) {
    bool res = true;

    const llama_model * model = llama_get_model(ctx_tgt);
    if (model != nullptr) {
        const std::string arch = llama_model_arch_string(model);
        // LFM2 has a short-conv state (no SSM term): the CPU checkpoint rolls it back
        if (arch == "lfm2") {
            LOG_WRN("%s: LFM2 spec uses the CPU checkpoint for its short-conv state (--spec-ckpt-mode cpu)\n", __func__);
        } else if (arch == "lfm2moe") {
            LOG_WRN("%s: LFM2-MoE spec is lossless but the n-gram drafter accepts little here; usually not a win\n", __func__);
        }
    }

    llama_kv_cache_clear(ctx_tgt);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret = llama_decode(ctx_tgt, llama_batch_get_one(tmp.data(), tmp.size(), 0, 0));
    if (ret != 0) {
        LOG_ERR("%s: llama_decode() failed: %d\n", __func__, ret);
        res = false;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_kv_cache_seq_rm(ctx_tgt, 0, 1, -1)) {
        LOG_WRN("%s: the target context does not support partial sequence removal\n", __func__);
        res = false;
        goto done;
    }

done:
    llama_kv_cache_clear(ctx_tgt);
    llama_synchronize(ctx_tgt);

    return res;
}

bool common_speculative_needs_all_target_hidden(const common_speculative * spec) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    // gemma4-assistant: stateless, only the last target hidden row is needed
    if (mtp_state != nullptr && mtp_state->constant_draft_positions) {
        return false;
    }
    return true;
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt) {
    std::string chain_error;
    if (!common_speculative_validate_chain(params, &chain_error)) {
        LOG_ERR("%s: invalid speculative stage chain: %s\n", __func__, chain_error.c_str());
        return nullptr;
    }

    const auto stages = params.get_resolved_stages();
    const llama_model * target_model = llama_get_model(ctx_tgt);
    const bool is_dsv4_target = llama_model_is_deepseek4(target_model);
    int32_t dsv4_dspark_query_capacity = 0;
    for (const auto & stage : stages) {
        if (stage.type != COMMON_SPECULATIVE_TYPE_DSPARK || !is_dsv4_target) {
            continue;
        }

        const int32_t stage_n_max = params.with_stage_overrides(stage).n_max;
        dsv4_dspark_query_capacity = std::max(dsv4_dspark_query_capacity, std::max(1, stage_n_max));
    }
    if (params.model_dft && llama_model_is_gemma4_mtp_assistant(params.model_dft)) {
        const bool has_draft_stage = std::any_of(stages.begin(), stages.end(), [](const common_speculative_stage_params & stage) {
            return stage.type == COMMON_SPECULATIVE_TYPE_DRAFT;
        });

        if (has_draft_stage) {
            LOG_ERR("%s: Gemma4 assistant models only support MTP stages; omit -md for self-spec-only runs or use -mtp/--spec-stage mtp for assistant-backed MTP\n", __func__);
            return nullptr;
        }
    }

    const bool has_dflash_stage = std::any_of(stages.begin(), stages.end(), [](const common_speculative_stage_params & stage) {
        return common_speculative_type_is_dflash_family(stage.type);
    });

    const bool needs_draft_ctx = std::any_of(stages.begin(), stages.end(), [&params](const common_speculative_stage_params & stage) {
        return stage.type == COMMON_SPECULATIVE_TYPE_DRAFT ||
               common_speculative_type_is_dflash_family(stage.type) ||
               (stage.type == COMMON_SPECULATIVE_TYPE_MTP && params.model_dft != nullptr);
    });

    llama_context * ctx_dft = nullptr;
    int32_t dflash_cross_ctx = 0;

    if (needs_draft_ctx) {
        if (!params.model_dft) {
            LOG_ERR("%s: draft speculative stage requires a loaded draft model\n", __func__);
            return nullptr;
        }

        llama_context_params cparams_dft = params.cparams_dft;

        if (has_dflash_stage) {
            if (!llama_model_share_dflash_io_tensors(params.model_dft, llama_get_model(ctx_tgt))) {
                LOG_ERR("%s: failed to share target IO tensors with DFlash draft model\n", __func__);
                return nullptr;
            }

            const int32_t block_size = llama_model_dflash_block_size(params.model_dft);
            if (block_size <= 0) {
                LOG_ERR("%s: invalid DFlash draft block size\n", __func__);
                return nullptr;
            }

            const int32_t query_capacity = std::max(block_size, dsv4_dspark_query_capacity);
            const int32_t target_ctx = std::max<int32_t>(1, llama_n_ctx(ctx_tgt));
            const int32_t requested_draft_ctx = cparams_dft.n_ctx > 0
                    ? (int32_t) cparams_dft.n_ctx : target_ctx;
            const int32_t effective_draft_ctx = std::min(target_ctx, requested_draft_ctx);
            if (requested_draft_ctx > target_ctx) {
                LOG_INF("%s: DFlash draft context %d exceeds target context %d, clamping to target capacity\n",
                        __func__, requested_draft_ctx, target_ctx);
            }
            const int32_t logical_cross_ctx = effective_draft_ctx - query_capacity;
            if (logical_cross_ctx <= 0) {
                LOG_ERR("%s: invalid DFlash draft context size draft=%d target=%d query_capacity=%d, draft context must exceed the query block\n",
                        __func__, requested_draft_ctx, target_ctx, query_capacity);
                return nullptr;
            }

            cparams_dft.n_ctx = (uint32_t) effective_draft_ctx;

            // A DFlash decode contains one seed token plus at most block_size - 1
            // masked draft tokens. Keeping the generic draft batch equal to the
            // full cross-context reserves a logits arena for hundreds of tokens
            // (about 208 MiB for Laguna's 100k vocabulary), even though that arena
            // can never be used. The target-feature KV update is built as its own
            // graph and still accepts the complete cross-context window.
            cparams_dft.n_batch  = (uint32_t) block_size;
            cparams_dft.n_ubatch = (uint32_t) block_size;
        }

        if (!has_dflash_stage && !llama_model_share_qwen4exp_mtp_tensors(
                    params.model_dft, llama_get_model(ctx_tgt))) {
            LOG_ERR("%s: failed to share target IO tensors with the qwen4exp shared MTP companion\n", __func__);
            return nullptr;
        }

        ctx_dft = llama_init_from_model(params.model_dft, cparams_dft);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s", "failed to create draft context\n");
            return nullptr;
        }
        if (has_dflash_stage) {
            dflash_cross_ctx = llama_get_dflash_visible_cross_ctx(ctx_dft);
            if (dflash_cross_ctx <= 0) {
                LOG_ERR("%s: DFlash context did not expose a valid resolved physical cross-context\n", __func__);
                llama_free(ctx_dft);
                return nullptr;
            }
        }
    }

    // Compute the implementations to use based on the resolved stage chain.
    std::vector<common_speculative_config> configs = {};
    configs.reserve(stages.size());

    for (const auto & stage : stages) {
        common_params_speculative stage_params = params.with_stage_overrides(stage);

        if (stage.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD && !stage_params.ngram_mod) {
            const uint32_t ctx_len = ctx_tgt ? llama_n_ctx(ctx_tgt) : 0u;
            const size_t ngram_cap = (ctx_len > 524288u) ? (16u * 1024u * 1024u)
                                   : (ctx_len > 131072u) ? (8u * 1024u * 1024u)
                                                         : (4u * 1024u * 1024u);
            stage_params.ngram_mod = std::make_shared<common_ngram_mod>(stage_params.ngram_size_n, ngram_cap);

            LOG_INF("%s: initialized ngram_mod with n=%d, size=%zu (%.3f MB)\n", __func__,
                    stage_params.ngram_size_n, stage_params.ngram_mod->size(),
                    (float)(stage_params.ngram_mod->size_bytes())/1024/1024);

            if (stage_params.ngram_size_n < 16) {
                LOG_WRN("%s: ngram_mod n=%d is too small - poor quality is possible, see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, stage_params.ngram_size_n);
            }
        }

        configs.push_back(common_speculative_config(stage, stage_params));
    }

    if (!configs.empty() && common_speculative_needs_checkpoint(target_model)) {
        const int ckpt_tokens = std::max(1, params.get_max_stage_n_max() + 1);
        const int actual_mode = llama_spec_ckpt_init(ctx_tgt, params.spec_ckpt_mode, ckpt_tokens);
        if (actual_mode == LLAMA_SPEC_CKPT_NONE) {
            LOG_ERR("%s: failed to prepare speculative checkpoint mode '%s' during speculative init (max_tokens=%d)\n",
                    __func__,
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_PER_STEP ? "per-step" :
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_GPU_FALLBACK ? "gpu-fallback" :
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_CPU ? "cpu" : "auto",
                    ckpt_tokens);
            if (ctx_dft != nullptr) {
                llama_free(ctx_dft);
            }
            return nullptr;
        }
        llama_spec_ckpt_discard(ctx_tgt);
        params.spec_ckpt_mode = actual_mode;
    }

    std::vector<std::unique_ptr<common_speculative_state>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_DBG("%s: adding implementation %s\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                impls.push_back(std::make_unique<common_speculative_state_draft>(config.type,
                    /* .ctx_tgt      = */ ctx_tgt,
                    /* .ctx_dft      = */ ctx_dft,
                    /* .replacements = */ config.params.replacements
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DSPARK: {
                const int32_t query_capacity = config.type == COMMON_SPECULATIVE_TYPE_DSPARK && is_dsv4_target
                    ? std::max(1, dsv4_dspark_query_capacity)
                    : 0;
                auto state = std::make_unique<common_speculative_state_dflash>(
                    config.type,
                    ctx_tgt,
                    ctx_dft,
                    dflash_cross_ctx,
                    query_capacity,
                    config.params.n_max);
                if (!state->ready) {
                    LOG_ERR("%s: failed to initialize %s speculative state\n", __func__,
                            common_speculative_type_to_str(config.type).c_str());
                    return nullptr;
                }
                impls.push_back(std::move(state));
                ctx_dft = nullptr;
                break;
            }
            case COMMON_SPECULATIVE_TYPE_FUSESPEC: {
                auto state = std::make_unique<common_speculative_state_fusespec>(
                    ctx_tgt,
                    config.params.fusespec_adapter,
                    config.params.fusespec_max_branches);
                if (!state->ready) {
                    LOG_ERR("%s: failed to initialize fusespec speculative state\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_VRAM_DRAFT: {
                auto state = std::make_unique<common_speculative_state_vram_draft>(ctx_tgt);
                if (!state->ready) {
                    LOG_ERR("%s: failed to initialize vram-draft speculative state\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MTP: {
                bool owns_ctx_mtp = true;
                llama_context * ctx_mtp = ctx_dft;
                if (!ctx_mtp && config.params.shared_ctx_mtp != nullptr) {
                    ctx_mtp = config.params.shared_ctx_mtp;
                    owns_ctx_mtp = false;
                }
                if (!ctx_mtp) {
                    const llama_model * model = llama_get_model(ctx_tgt);
                    ctx_mtp = llama_init_from_model(const_cast<llama_model *>(model), config.params.cparams_dft);
                    if (!ctx_mtp) {
                        LOG_ERR("%s: failed to create MTP context\n", __func__);
                        return nullptr;
                    }
                }
                ctx_dft = nullptr;

                const bool use_constant_draft_positions = llama_model_is_gemma4_mtp_assistant(llama_get_model(ctx_mtp));
                impls.push_back(std::make_unique<common_speculative_state_mtp>(
                    config.type, ctx_tgt, ctx_mtp, config.params.cparams_dft,
                    use_constant_draft_positions, config.params.p_min > 0.0f, owns_ctx_mtp));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_state_eagle3>(config.type));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram      = */ ngram_size_key,
                    /* .size_mgram      = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_state_ngram_simple>(
                    /* .type            = */ config.type,
                    /* .state           = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(std::make_unique<common_speculative_state_ngram_map_k>(
                    (config.type),
                    get_common_ngram_map(config)
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                GGML_ASSERT(config.params.ngram_mod);
                impls.push_back(std::make_unique<common_speculative_state_ngram_mod>(config.type, *config.params.ngram_mod));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config.params.lookup_cache_static, config.params.lookup_cache_dynamic, config);
                impls.push_back(std::make_unique<common_speculative_state_ngram_cache>(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SUFFIX: {
                int depth = config.params.suffix_max_depth > 0 ? config.params.suffix_max_depth : 64;
                const llama_model * model = llama_get_model(ctx_tgt);
                impls.push_back(std::make_unique<common_speculative_state_suffix>(
                    config.type, depth, config.params.suffix_corpus, model));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .configs = */ std::move(configs),
        /* .impls = */ std::move(impls),
        /* .ctx_tgt = */ ctx_tgt
    };
    common_speculative_prepare_request(result, params);

    // initialize autotune if requested
    if (params.autotune && params.has_composite_stage_chain()) {
        LOG_WRN("Autotune disabled — explicit speculative stage chains are not supported yet\n");
    } else if (params.autotune && !result->impls.empty()) {
        auto actual_type = result->impls[0]->type;
        if (actual_type != COMMON_SPECULATIVE_TYPE_NONE &&
            actual_type != COMMON_SPECULATIVE_TYPE_EAGLE3 &&
            actual_type != COMMON_SPECULATIVE_TYPE_DSPARK &&
            actual_type != COMMON_SPECULATIVE_TYPE_FUSESPEC &&
            actual_type != COMMON_SPECULATIVE_TYPE_VRAM_DRAFT) {
            result->tuner = std::make_unique<spec_tuner>();
            result->tuner->init(actual_type, result->configs[0].params, llama_get_model(ctx_tgt));
            LOG_DBG("Autotune initialized for %s, tuning %zu parameters\n",
                    common_speculative_type_to_str(actual_type).c_str(),
                    result->tuner->coords.size());
        } else {
            LOG_WRN("Autotune disabled — speculative type %s is not supported for autotuning\n",
                    common_speculative_type_to_str(actual_type).c_str());
        }
    }

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    if (auto * state = common_speculative_get_mtp_state(spec);
            state != nullptr && state->active_transaction != nullptr) {
        LOG_WRN("%s: freeing an unresolved MTP residency transaction\n", __func__);
        common_speculative_mtp_transaction_free(state->active_transaction);
    }
    spec->checkpoint.clear();
    delete spec;
}

void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(prompt);
        impl->n_call_begin++;
    }
}

llama_tokens common_speculative_draft(
        common_speculative * spec,
        common_params_speculative & params,
        const llama_tokens & prompt_tgt, // specified in target model vocab
        llama_token id_last,
        llama_pos draft_base_pos,
        llama_seq_id draft_seq_id) {
    llama_tokens result;

    spec->t_step_start_us = ggml_time_us();
    spec->last_step_target_only = false;

    // apply autotune proposal if enabled
    if (spec->tuner && spec->tuner->enabled) {
        spec->tuner->propose(params);
    }

    const auto runtime_stages = params.get_resolved_stages();
    const bool use_runtime_stage_overrides = common_speculative_stage_chain_matches(runtime_stages, spec->configs);

    spec->curr_impl = nullptr; // reset current implementation

    for (size_t i = 0; i < spec->impls.size(); ++i) {
        auto & impl = spec->impls[i];
        const auto & runtime_stage = use_runtime_stage_overrides ? runtime_stages[i] : spec->configs[i].stage;
        common_params_speculative impl_params = common_speculative_get_runtime_params(spec->configs[i], params, runtime_stage);
        impl_params.draft_temperature = spec->draft_temperature;
        impl_params.draft_seed = spec->draft_seed;
        if (spec->tuner && spec->tuner->enabled &&
                spec->tuner->has_target_only_arm() &&
                impl->type == COMMON_SPECULATIVE_TYPE_DFLASH) {
            impl_params.n_max = params.n_max;
        }
        const int32_t sparse_room = spec->ctx_tgt ? llama_flash_kv_sparse_page_room(spec->ctx_tgt) : 0;
        if (sparse_room > 0) {
            const int max_draft_in_page = std::max(0, (int) sparse_room - 1);
            if (max_draft_in_page == 0) {
                result.clear();
                break;
            }
            if (impl_params.n_max > max_draft_in_page) {
                impl_params.n_max = max_draft_in_page;
            }
            if (impl_params.n_min > impl_params.n_max) {
                impl_params.n_min = impl_params.n_max;
            }
        }
        // ESE v3.0 R4: Expert-Union-Aware adaptive draft depth cap.
        // After 8 warmup steps, cap n_max to ceil(ema_accept * 1.5 + 1.5) on MoE models so
        // speculative verify batches do not fetch cold MoE experts for low-survival tail tokens.
        // Dense models have zero expert-union penalty and benefit from constant batch-size GPU GEMMs.
        static const int expert_aware_env = []() {
            const char * e = std::getenv("ESE_SPEC_EXPERT_AWARE");
            if (e == nullptr) return -1;
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
            return 1;
        }();
        const bool target_is_moe = spec->ctx_tgt != nullptr &&
                llama_model_largest_expert_component(llama_get_model(spec->ctx_tgt)) > 0;
        const bool expert_aware_depth = expert_aware_env == 1 || (expert_aware_env < 0 && target_is_moe);
        if (expert_aware_depth && spec->ema_accept_steps >= 8u && spec->ema_accept_len >= 0.0 &&
                impl_params.n_max > 2 && !(spec->tuner && spec->tuner->enabled)) {
            const int adaptive_cap = std::max(
                    std::max(1, impl_params.n_min),
                    (int) std::ceil(spec->ema_accept_len * 1.5 + 1.5));
            if (adaptive_cap < impl_params.n_max) {
                impl_params.n_max = adaptive_cap;
            }
        }
        result.clear();

        if (spec->tuner && spec->tuner->has_target_only_arm() &&
                (impl->type == COMMON_SPECULATIVE_TYPE_DFLASH || impl->type == COMMON_SPECULATIVE_TYPE_MTP) &&
                impl_params.n_max == 0) {
            spec->curr_impl = impl.get();
            spec->last_step_target_only = true;
            LOG_DBG("%s: selected %s target-only arm\n", __func__,
                    common_speculative_type_to_str(impl->type).c_str());
            break;
        }

        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(impl_params, prompt_tgt, id_last, draft_base_pos, draft_seq_id, result);
            impl->n_call_draft++;
        }

        if (result.empty()) {
            continue;
        }

        if (common_speculative_type_is_self_spec(impl->type) && impl_params.n_min > 0 && (int)result.size() < impl_params.n_min) {
            LOG_DBG("%s: impl %s drafted %zu tokens, below fallback threshold %d - trying next implementation\n",
                    __func__, common_speculative_type_to_str(impl->type).c_str(), result.size(), impl_params.n_min);
            impl->reset_pending();
            result.clear();
            continue;
        }
        LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                common_speculative_type_to_str(impl.get()->type).c_str(), prompt_tgt.size(),
                impl.get()->n_call_draft, result.size());

        spec->curr_impl = impl.get();
        impl->n_gen_drafts++;
        impl->n_gen_tokens += result.size();
        impl->drafted_by_position.resize(std::max(impl->drafted_by_position.size(), result.size()));
        impl->accepted_by_position.resize(impl->drafted_by_position.size());
        for (size_t i = 0; i < result.size(); ++i) {
            impl->drafted_by_position[i]++;
        }

        break; // We have a draft, so break out of the loop and return it.
    }

    // store draft count for tuner feedback
    if (spec->tuner && spec->tuner->enabled) {
        spec->last_n_drafted = (int)result.size();
    }

    return result;
}

std::vector<int32_t> common_speculative_prune_tree_expert_aware(
        const std::vector<common_speculative_tree_node> & tree,
        int32_t max_nodes,
        float   miss_penalty) {
    std::vector<int32_t> selected;
    if (tree.empty() || max_nodes <= 0) {
        return selected;
    }
    const size_t n = tree.size();
    const float alpha = std::max(0.0f, miss_penalty);
    std::vector<uint8_t> chosen(n, 0u);
    selected.reserve((size_t) std::min<int32_t>(max_nodes, (int32_t) n));

    for (int32_t step = 0; step < max_nodes; ++step) {
        int32_t best = -1;
        float   best_score = -1.0f;
        for (size_t i = 0; i < n; ++i) {
            if (chosen[i]) continue;
            const int32_t par = tree[i].parent;
            if (par >= 0 && ((size_t) par >= n || !chosen[(size_t) par])) {
                continue; // parent-closed constraint
            }
            const float overlap = std::max(0.0f, std::min(1.0f, tree[i].expert_overlap_est));
            const float denom   = 1.0f + alpha * (1.0f - overlap);
            const float score   = std::max(0.0f, tree[i].survival_prob) / denom;
            if (score > best_score) {
                best_score = score;
                best = (int32_t) i;
            }
        }
        if (best < 0) break;
        chosen[(size_t) best] = 1u;
        selected.push_back(best);
    }
    return selected;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted) {
    if (spec == nullptr) {
        return;
    }
    if (spec->ema_accept_len < 0.0) {
        spec->ema_accept_len = (double) n_accepted;
    } else {
        spec->ema_accept_len = 0.85 * spec->ema_accept_len + 0.15 * (double) n_accepted;
    }
    spec->ema_accept_steps++;
    if (spec->tuner && spec->tuner->enabled && spec->t_step_start_us > 0) {
        int64_t step_time_us = ggml_time_us() - spec->t_step_start_us;
        double step_tps = (step_time_us > 100)
            ? (n_accepted + 1.0) * 1e6 / (double)step_time_us
            : 0.0;
        spec->tuner->accept_feedback(n_accepted, spec->last_n_drafted, step_tps);
        spec->t_step_start_us = 0;
    }

    common_speculative_state * impl = spec->curr_impl;

    if (!impl) {
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;

            const size_t n_accepted_positions = std::min<size_t>(n_accepted, impl->drafted_by_position.size());
            impl->accepted_by_position.resize(std::max(impl->accepted_by_position.size(), n_accepted_positions));
            for (size_t i = 0; i < n_accepted_positions; ++i) {
                impl->accepted_by_position[i]++;
            }
        }

        impl->accept(n_accepted);
        impl->n_call_accept++;
    }

    if (impl->type != COMMON_SPECULATIVE_TYPE_MTP) {
        if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
            mtp_invalidate_cached_drafts(*mtp_state);
        }
    }
}

static bool common_speculative_has_type(const common_speculative * spec, common_speculative_type type) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [type](const common_speculative_config & config) {
        return config.type == type;
    });
}

static bool common_speculative_has_dflash_family(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [](const common_speculative_config & config) {
        return common_speculative_type_is_dflash_family(config.type);
    });
}

static int common_speculative_ctx_mtp_n_embd(llama_context * ctx) {
    return ctx ? (int) llama_mtp_state_n_embd(ctx) : 0;
}

static bool common_speculative_batch_token_has_seq_id(
        const llama_batch & batch,
        int token_index,
        llama_seq_id seq_id) {
    if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[token_index] <= 0 || batch.seq_id[token_index] == nullptr) {
        return false;
    }

    for (int i = 0; i < batch.n_seq_id[token_index]; ++i) {
        if (batch.seq_id[token_index][i] == seq_id) {
            return true;
        }
    }

    return false;
}

static bool common_speculative_batch_is_exact_single_seq(
        const llama_batch & batch,
        llama_seq_id seq_id) {
    if (batch.n_tokens <= 0 || batch.n_seq_id == nullptr || batch.seq_id == nullptr) {
        return false;
    }

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
            return false;
        }
    }

    return true;
}

static int common_speculative_copy_seq_batch(
        const llama_batch & batch,
        llama_seq_id seq_id,
        llama_batch & seq_batch) {
    if (batch.token == nullptr || batch.pos == nullptr) {
        return -1;
    }

    if (batch.n_tokens < 1) {
        return 0;
    }

    std::vector<int> token_indices;
    token_indices.reserve(batch.n_tokens);
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (common_speculative_batch_token_has_seq_id(batch, i, seq_id)) {
            token_indices.push_back(i);
        }
    }

    if (token_indices.empty()) {
        return 0;
    }

    seq_batch = llama_batch_init((int) token_indices.size(), 0, 1);
    for (const int i : token_indices) {
        common_batch_add(seq_batch, batch.token[i], batch.pos[i], { seq_id }, batch.logits != nullptr && batch.logits[i]);
    }

    return (int) token_indices.size();
}

static bool common_speculative_feature_view_copy_batch_rows(
        const common_speculative_feature_view & view,
        const llama_batch & batch,
        llama_seq_id seq_id,
        std::vector<float> * hidden_rows) {
    if (hidden_rows == nullptr || view.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || view.width <= 0 || batch.n_tokens <= 0 || batch.pos == nullptr) {
        return false;
    }

    std::unordered_map<llama_pos, const float *> rows_by_pos;
    rows_by_pos.reserve(view.rows.size());
    for (const auto & row : view.rows) {
        if (row.seq_id == seq_id && row.data != nullptr) {
            rows_by_pos[row.pos] = row.data;
        }
    }

    hidden_rows->clear();
    hidden_rows->reserve((size_t) batch.n_tokens * view.width);
    for (int i = 0; i < batch.n_tokens; ++i) {
        auto it = rows_by_pos.find(batch.pos[i]);
        if (it == rows_by_pos.end()) {
            hidden_rows->clear();
            return false;
        }

        hidden_rows->insert(hidden_rows->end(), it->second, it->second + view.width);
    }

    return hidden_rows->size() == (size_t) batch.n_tokens * view.width;
}

static bool common_speculative_capture_target_features(
        common_speculative * spec,
        const common_speculative_feature_view & features);

static bool common_speculative_feature_view_from_hidden_rows(
        const std::vector<float> & hidden_rows,
        int32_t width,
        llama_seq_id seq_id,
        llama_pos pos_base,
        common_speculative_feature_view & view) {
    view = {};
    view.kind = COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE;
    view.width = width;

    if (width <= 0 || hidden_rows.empty() || hidden_rows.size() % (size_t) width != 0) {
        return false;
    }

    const size_t n_rows = hidden_rows.size() / (size_t) width;
    view.rows.reserve(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        view.rows.push_back({
            /* .seq_id = */ seq_id,
            /* .pos    = */ pos_base + (llama_pos) i,
            /* .data   = */ hidden_rows.data() + i * (size_t) width,
        });
    }

    return true;
}

static bool common_speculative_collect_target_batch_features(
        const common_speculative * spec,
        llama_context * ctx,
        const llama_batch & batch,
        common_speculative_feature_view & features) {
    features = {};
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_get_dflash_feature_view(ctx, batch, features);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    if (!llama_spec_get_hidden_feature_view(ctx, batch, features)) {
        return false;
    }

    return true;
}

static bool common_speculative_collect_target_seq_batch_features(
        const common_speculative * spec,
        llama_context * ctx,
        const llama_batch & batch,
        llama_seq_id seq_id,
        common_speculative_feature_view & features) {
    features = {};
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_get_dflash_feature_view_for_seq(ctx, batch, seq_id, features);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    if (!llama_spec_get_hidden_feature_view_for_seq(ctx, batch, seq_id, features)) {
        return false;
    }

    return true;
}

bool common_speculative_capture_output_hidden(
        common_speculative * spec,
        llama_context * ctx,
        int32_t output_index,
        llama_seq_id seq_id,
        llama_pos pos) {
    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    common_speculative_feature_view features;
    if (!llama_spec_get_hidden_feature_view_from_output_index(ctx, output_index, seq_id, pos, features)) {
        return false;
    }

    return common_speculative_capture_target_features(spec, features);
}

bool common_speculative_ensure_sequence_hidden(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos) {
    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP) || common_speculative_has_sequence_hidden(spec, seq_id)) {
        return true;
    }

    return common_speculative_capture_output_hidden(spec, ctx, -1, seq_id, pos);
}

common_speculative_draft_result common_speculative_draft_ex(
        common_speculative * spec,
        llama_context * ctx,
        common_params_speculative & params,
        const llama_tokens & prompt_tgt,
        llama_token id_last,
        llama_pos draft_base_pos,
        llama_seq_id draft_seq_id,
        const common_params_sampling * sampling) {
    common_speculative_draft_result result = {};

    if (spec != nullptr) {
        spec->draft_temperature = sampling != nullptr ? sampling->temp : 0.0f;
        spec->draft_seed = sampling != nullptr ? sampling->seed : LLAMA_DEFAULT_SEED;
    }

    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        if (!common_speculative_ensure_sequence_hidden(spec, ctx, draft_seq_id, draft_base_pos - 1)) {
            LOG_ERR("%s: seq_id=%d MTP hidden state is empty during speculation\n",
                    __func__, (int) draft_seq_id);
            return result;
        }
    }

    result.tokens = common_speculative_draft(
        spec,
        params,
        prompt_tgt,
        id_last,
        draft_base_pos,
        draft_seq_id);
    result.type = spec != nullptr && spec->curr_impl != nullptr
        ? spec->curr_impl->type
        : COMMON_SPECULATIVE_TYPE_NONE;
    result.target_only = spec != nullptr && spec->last_step_target_only;

    if (spec != nullptr && spec->curr_impl != nullptr &&
            spec->curr_impl->type == COMMON_SPECULATIVE_TYPE_DFLASH) {
        if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
            result.proposal_dists = dflash_state->proposal_dists;
        }
    }

    return result;
}

int common_speculative_get_configured_n_max(const common_speculative * spec) {
    if (spec == nullptr || spec->tuner == nullptr || !spec->tuner->has_target_only_arm()) {
        return 0;
    }
    return spec->tuner->configured_n_max;
}

static bool common_speculative_has_target_features(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [](const common_speculative_config & config) {
        return common_speculative_type_uses_target_features(config.type);
    });
}

// parse --draft-params into draft model/context parameters
static bool common_speculative_parse_params(const std::string & args, gpt_params & out, bool print_usage) {
    auto [argc, argv] = parse_command_line("llama " + args);
    const bool ok = gpt_params_parse(argc, argv, out);
    if (!ok && print_usage) {
        gpt_params_print_usage(argc, argv, out);
    }
    free_command_line(argc, argv);
    return ok;
}

void common_speculative_reset_draft_offload_defaults(gpt_params & params) {
    params.ncmoe = 0;
    params.tensor_buft_overrides.clear();
    params.offload_policy.clear();
    params.moe_cache_size = 0;
    params.ngram_file.clear();
    params.auto_vram = false;
    params.expert_vram_cache_mib = 0;
    params.expert_vram_reserve_mib = 0;
    params.expert_l2_ram_mib = -1;
    params.flash_kv_vram_mib = 0;
    params.defer_experts = false;
    params.defer_ple = false;
    params.swa_compress = false;
    params.dsv41_replay_keep = 0;
}

// apply -td/--threads-draft to a draft params copy
void common_speculative_apply_draft_threads(const common_params_speculative & spec, gpt_params & out) {
    if (spec.n_threads > 0) {
        out.n_threads = spec.n_threads;
        if (spec.n_threads_batch <= 0) {
            out.n_threads_batch = spec.n_threads; // follow -td
        }
    }
    if (spec.n_threads_batch > 0) {
        out.n_threads_batch = spec.n_threads_batch;
    }
}

// store the draft affinity from parsed --draft-params
static void common_speculative_apply_draft_affinity(const gpt_params & parsed, common_params_speculative & params) {
    if (!parsed.cpu_affinity_configured) {
        return;
    }
    // --cpu-affinity = hybrid E-cores
    params.cpu_affinity = parsed.cpu_affinity_auto
        ? cpu_affinity_resolve_draft({}, true)
        : cpu_affinity_resolve_draft(parsed.cpu_affinity, false);
    params.cpu_affinity_configured = true;
    if (params.cpu_affinity.empty()) {
        if (parsed.cpu_affinity_auto) {
            LOG_WRN("%s: no efficiency cores available for the draft affinity\n", __func__);
        }
    } else {
        std::string cpus;
        for (size_t i = 0; i < params.cpu_affinity.size(); ++i) {
            cpus += (i == 0 ? "" : ",") + std::to_string(params.cpu_affinity[i]);
        }
        LOG_INF("%s: draft CPU affinity: %s\n", __func__, cpus.c_str());
    }
    const int n_dft_threads = parsed.n_threads > 0 ? parsed.n_threads : (int) params.cpu_affinity.size();
    if (!params.cpu_affinity.empty() && n_dft_threads > (int) params.cpu_affinity.size()) {
        LOG_WRN("%s: draft uses %d threads on %zu pinned CPUs; consider -t %zu in --draft-params\n",
                __func__, n_dft_threads, params.cpu_affinity.size(), params.cpu_affinity.size());
    }
}

bool common_speculative_load_draft_model(
        common_params_speculative & params,
        const gpt_params         & params_base) {
    if (!params.has_dft()) {
        return true;
    }

    // never inherit the target affinity flags into the draft copy
    params.cpu_affinity.clear();
    params.cpu_affinity_configured = false;

    gpt_params params_dft = params_base;
    common_speculative_reset_draft_offload_defaults(params_dft);
    params_dft.cpu_affinity.clear();
    params_dft.cpu_affinity_auto = false;
    params_dft.cpu_affinity_configured = false;
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        params_dft.has_mtp = true;
    }
    params_dft.devices          = params.devices.empty() ? params_base.devices : params.devices;
    params_dft.model            = params.model;
    params_dft.n_gpu_layers     = params.n_gpu_layers;
    params_dft.cache_type_k     = params.cache_type_k.empty() ? params_base.cache_type_k : params.cache_type_k;
    params_dft.cache_type_v     = params.cache_type_v.empty() ? params_base.cache_type_v : params.cache_type_v;
    params_dft.cache_type_k_swa = "inherit";
    params_dft.cache_type_v_swa = "inherit";
    if (params.has_dflash_family_stage() && params_base.swa_compress) {
        params_dft.swa_compress = true;
    }


    LOG_INF("%s: draft uses isolated CPU-MoE/tensor/offload defaults\n", __func__);

    if (!params.params.empty()) {
        while (!params_dft.kv_overrides.empty() && params_dft.kv_overrides.back().key[0] == 0) {
            params_dft.kv_overrides.pop_back();
        }
        while (!params_dft.tensor_buft_overrides.empty() && params_dft.tensor_buft_overrides.back().pattern == nullptr) {
            params_dft.tensor_buft_overrides.pop_back();
        }
        while (params_dft.fit_margin_array.size() >= 2 &&
                params_dft.fit_margin_array[params_dft.fit_margin_array.size()-2] == -1 &&
                params_dft.fit_margin_array.back() == 0) {
            params_dft.fit_margin_array.pop_back();
            params_dft.fit_margin_array.pop_back();
        }
        if (!common_speculative_parse_params(params.params, params_dft, true)) {
            return false;
        }
    }
    common_speculative_apply_draft_threads(params, params_dft);
    common_speculative_apply_draft_affinity(params_dft, params);

    LOG_INF("%s: loading draft model '%s'\n", __func__, params_dft.model.c_str());

    if (params.has_dflash_family_stage() && params.n_ctx > 0) {
        params_dft.n_ctx = params.n_ctx;
    }
    if (params.has_dflash_family_stage() && params_dft.n_gpu_layers < 0) {
        params_dft.n_gpu_layers = params_base.n_gpu_layers;
    }
    if (params_dft.n_ctx == 0) {
        params_dft.n_ctx = params.n_ctx > 0 ? params.n_ctx : params_base.n_ctx / params_base.n_parallel;
    }
    params_dft.n_parallel = 1;

    params.mparams_dft.path = params_dft.model;

    llama_model_params mparams_dft = common_model_params_to_llama(params_dft);
    llama_model * loaded_model = llama_model_load_from_file(params_dft.model.c_str(), mparams_dft);
    if (loaded_model == nullptr) {
        LOG_ERR("%s: failed to load draft model '%s'\n", __func__, params.model.c_str());
        return false;
    }

    params.model_dft = loaded_model;
    params.cparams_dft = common_context_params_to_llama(params_dft);
    params.cparams_dft.moe_cache_size = 0;
    params.cuda_params = params_dft.cuda_params;
    params.offload_policy = params_dft.offload_policy;
    params.cparams_dft.cuda_params    = params.cuda_params.empty()    ? nullptr : (void *) params.cuda_params.data();
    params.cparams_dft.offload_policy = params.offload_policy.empty() ? nullptr : (void *) &params.offload_policy;
    // draft affinity; inherits the target one when not requested
    const std::vector<int32_t> & cpu_affinity_dft = params.cpu_affinity_configured
        ? params.cpu_affinity
        : params_base.cpu_affinity;
    params.cparams_dft.cpu_affinity   = cpu_affinity_dft.empty() ? nullptr : cpu_affinity_dft.data();
    params.cparams_dft.n_cpu_affinity = (int32_t) cpu_affinity_dft.size();
    return true;
}

bool common_speculative_prepare_mtp_runtime(
        common_params_speculative & params,
        const gpt_params         & params_base,
        const llama_model        * model,
        bool                       has_external_mtp) {
    if (!params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        return false;
    }

    const enum llama_mtp_package target_package = llama_model_mtp_package(model);
    const bool has_embedded_mtp = target_package == LLAMA_MTP_PACKAGE_EMBEDDED;
    if (target_package == LLAMA_MTP_PACKAGE_COMPANION ||
        target_package == LLAMA_MTP_PACKAGE_INVALID) {
        LOG_ERR("%s: the target GGUF is an MTP companion or invalid package, load a complete target model instead\n",
                __func__);
        return false;
    }
    if (target_package == LLAMA_MTP_PACKAGE_TARGET_ONLY && !has_external_mtp) {
        LOG_ERR("%s: target GGUF contains no MTP tail, provide a matching predictor-only companion with -md\n",
                __func__);
        return false;
    }

    if (llama_model_is_step35(model) && has_embedded_mtp &&
        !llama_model_step35_has_nextn_weights(model)) {
        LOG_ERR("%s: Step target is missing one or more complete MTP heads\n", __func__);
        return false;
    }
    if (!has_external_mtp && !has_embedded_mtp) {
        LOG_ERR("%s: MTP speculative stage requested, but the target package is not a complete embedded MTP model\n",
                __func__);
        return false;
    }

    if (!has_external_mtp) {
        gpt_params params_mtp = params_base;
        params_mtp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        common_speculative_apply_draft_threads(params, params_mtp);
        params.cparams_dft = common_context_params_to_llama(params_mtp);
        params.cparams_dft.moe_cache_size            = 0;
        params.cparams_dft.expert_vram_cache_bytes   = 0;
        params.cparams_dft.expert_vram_reserve_bytes = 0;
        params.cparams_dft.auto_vram                 = false;
        params.cparams_dft.flash_kv_vram_mib         = 0;
        params.cuda_params = params_mtp.cuda_params;
        params.offload_policy = params_mtp.offload_policy;
        params.cparams_dft.cuda_params    = params.cuda_params.empty()    ? nullptr : (void *) params.cuda_params.data();
        params.cparams_dft.offload_policy = params.offload_policy.empty() ? nullptr : (void *) &params.offload_policy;
        // same draft affinity as the external draft path
        const std::vector<int32_t> & cpu_affinity_dft = params.cpu_affinity_configured
            ? params.cpu_affinity
            : params_base.cpu_affinity;
        params.cparams_dft.cpu_affinity   = cpu_affinity_dft.empty() ? nullptr : cpu_affinity_dft.data();
        params.cparams_dft.n_cpu_affinity = (int32_t) cpu_affinity_dft.size();
    }

    params.cparams_dft.mtp         = true;
    params.cparams_dft.mtp_op_type = MTP_OP_WARMUP;
    params.cparams_dft.embeddings  = true;
    // MTP requests logits for at most one token per sequence (never the full ubatch),
    // so capping worst_case_tokens avoids reserving a full-ubatch vocab logits arena in VRAM.
    // Also cap n_ubatch to 256 so the 1-layer MTP context does not reserve oversized
    // intermediate activation buffers on the output GPU during prompt warmup.
    if (params.cparams_dft.worst_case_tokens <= 0) {
        params.cparams_dft.worst_case_tokens = std::max<int32_t>(1, (int32_t) params.cparams_dft.n_seq_max);
    }
    const uint32_t mtp_ubatch_cap = params.cparams_dft.n_seq_max > 1 ? 256u : 128u;
    if (params.cparams_dft.n_ubatch > mtp_ubatch_cap) {
        params.cparams_dft.n_ubatch = mtp_ubatch_cap;
    }

    return true;
}

common_speculative_init_status common_speculative_try_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        common_speculative      ** out_spec) {
    if (out_spec != nullptr) {
        *out_spec = nullptr;
    }

    if (!params.has_stage_chain()) {
        return COMMON_SPECULATIVE_INIT_SKIPPED;
    }

    common_speculative * spec = common_speculative_init(params, ctx_tgt);
    if (spec != nullptr) {
        if (out_spec != nullptr) {
            *out_spec = spec;
        }
        return COMMON_SPECULATIVE_INIT_READY;
    }

    const llama_model * model = ctx_tgt != nullptr ? llama_get_model(ctx_tgt) : nullptr;
    if (model != nullptr && llama_model_has_recurrent(model)) {
        return COMMON_SPECULATIVE_INIT_ERR_RECURRENT;
    }
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        return COMMON_SPECULATIVE_INIT_ERR_MTP;
    }
    return COMMON_SPECULATIVE_INIT_ERR_GENERIC;
}

bool common_speculative_prepare_startup(
        gpt_params & params_base,
        bool         allow_parallel_mtp) {
    auto & params = params_base.speculative;

    // resolve draft affinity for embedded stages (external: on load)
    params.cpu_affinity.clear();
    params.cpu_affinity_configured = false;
    if (!params.has_dft() && !params.params.empty()) {
        gpt_params params_dft = params_base;
        common_speculative_reset_draft_offload_defaults(params_dft);
        params_dft.cpu_affinity.clear();
        params_dft.cpu_affinity_auto = false;
        params_dft.cpu_affinity_configured = false;
        if (!common_speculative_parse_params(params.params, params_dft, false)) {
            return false; // invalid --draft-params must abort startup
        }
        common_speculative_apply_draft_threads(params, params_dft);
        common_speculative_apply_draft_affinity(params_dft, params);
    }

    if (!allow_parallel_mtp && params_base.n_parallel > 1 && params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        LOG_WRN("%s: MTP is not supported with parallel slots yet, removing the MTP stage to avoid cross-slot corruption. n_parallel=%d, stage_chain=%s\n",
                __func__, params_base.n_parallel, common_speculative_stage_chain_to_str(params).c_str());
        params.remove_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    }

    if (!params.needs_dft_model()) {
        params.clear_dft();
    }

    params_base.has_mtp = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);

    return true;
}

bool common_speculative_finalize_startup(
        gpt_params        & params_base,
        const llama_model * model) {
    auto & params = params_base.speculative;

    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) &&
        model != nullptr &&
        llama_model_is_deepseek4(model) &&
        llama_model_n_nextn_layer(model) > 1) {
        LOG_ERR("%s: DeepSeek-V4 MTP supports exactly one NextN predictor layer, got %d.\n",
                __func__, llama_model_n_nextn_layer(model));
        return false;
    }

    if (!params.needs_dft_model()) {
        params.clear_dft();
    }

    if (params.has_dft() && model != nullptr && llama_model_is_openpangu(model)) {
        LOG_ERR("%s: openPangu does not support an external draft model; it has its own MTP heads\n", __func__);
        return false;
    }

    if (params.has_dft()) {
        LLAMA_LOG_INFO("\n\n==================================loading DRAFT model==================================\n\n");
        if (!common_speculative_load_draft_model(params, params_base)) {
            return false;
        }

        const bool mtp_requested = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
        if (mtp_requested && model != nullptr && params.model_dft != nullptr) {
            const llama_model * companion = params.model_dft;
            const bool appended_contract = common_speculative_target_has_appended_mtp_contract(model);

            if (appended_contract &&
                llama_model_mtp_package(companion) != LLAMA_MTP_PACKAGE_COMPANION) {
                LOG_ERR("%s: -md for an MTP stage must be a predictor-only companion GGUF\n", __func__);
                return false;
            }

            if (llama_model_is_step35(model)) {
                if (!llama_model_is_step35(companion)) {
                    LOG_ERR("%s: Step MTP requires a Step companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 3) {
                    LOG_ERR("%s: Step MTP companion requires exactly three predictor heads, got %d\n",
                            __func__, n_heads);
                    return false;
                }

                if (!llama_model_step35_has_nextn_weights(companion)) {
                    LOG_ERR("%s: Step MTP companion is missing required predictor tensors\n", __func__);
                    return false;
                }
            } else if (llama_model_is_deepseek4(model)) {
                if (!llama_model_is_deepseek4(companion)) {
                    LOG_ERR("%s: DeepSeek-V4 MTP requires a DeepSeek-V4 companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: DeepSeek-V4 MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (llama_model_is_qwen35_family(model)) {
                // dense and MoE are separate architectures, so compare the arch itself
                if (std::strcmp(llama_model_arch_string(model), llama_model_arch_string(companion)) != 0) {
                    LOG_ERR("%s: Qwen3.5 MTP requires a companion of the same architecture, target is %s and companion is %s\n",
                            __func__, llama_model_arch_string(model), llama_model_arch_string(companion));
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: Qwen3.5 MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (llama_model_is_nemotron_h_family(model)) {
                if (std::strcmp(llama_model_arch_string(model), llama_model_arch_string(companion)) != 0) {
                    LOG_ERR("%s: Nemotron-H MTP requires a companion of the same architecture, target is %s and companion is %s\n",
                            __func__, llama_model_arch_string(model), llama_model_arch_string(companion));
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads < 1) {
                    LOG_ERR("%s: Nemotron-H MTP companion requires at least one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (llama_model_is_qwen4exp(model)) {
                if (!llama_model_is_qwen4exp(companion)) {
                    LOG_ERR("%s: Qwen4Exp MTP requires a Qwen4Exp companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: Qwen4Exp MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            }

            if (common_speculative_has_recognized_mtp_companion(model, companion)) {
                if (!common_speculative_are_compatible(model, companion)) {
                    LOG_ERR("%s: MTP target and companion vocabularies are incompatible\n", __func__);
                    return false;
                }

                const uint32_t target_width = llama_model_mtp_feature_width(model);
                const uint32_t companion_width = llama_model_mtp_feature_width(companion);

                if (target_width != companion_width) {
                    LOG_ERR("%s: MTP feature-width mismatch: target=%u companion=%u\n",
                            __func__, target_width, companion_width);
                    return false;
                }
            }
        }
    }

    params_base.has_mtp = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    const bool has_external_mtp = params_base.has_mtp && params.model_dft &&
        common_speculative_has_recognized_mtp_companion(model, params.model_dft);

    params_base.has_mtp = common_speculative_prepare_mtp_runtime(
        params,
        params_base,
        model,
        has_external_mtp);
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) && !params_base.has_mtp) {
        return false;
    }
    if (params_base.has_mtp) {
        params_base.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }

    return true;
}

bool common_speculative_before_draft(
        common_speculative * spec,
        llama_model * model,
        llama_context * ctx,
        common_sampler * sampler_src,
        const common_params_sampling & sparams,
        llama_seq_id seq_id,
        llama_pos n_past,
        llama_token sampled,
        int max_tokens,
        int ckpt_mode) {
    if (spec == nullptr) {
        return false;
    }

    // Verification samples/accepts only the returned prefix. Its sampler is
    // already committed when model-state recovery runs; no sampler snapshot is
    // needed. Keep these public arguments for existing callers.
    GGML_UNUSED(model);
    GGML_UNUSED(sampler_src);
    GGML_UNUSED(sparams);
    return common_speculative_checkpoint_save(
        spec->checkpoint,
        ctx,
        seq_id,
        n_past,
        sampled,
        max_tokens,
        ckpt_mode);
}

int32_t common_speculative_on_target_seq_batch(
        common_speculative * spec,
        llama_context * ctx_tgt,
        const llama_batch & batch,
        llama_seq_id seq_id,
        bool is_prompt_warmup) {
    if (ctx_tgt == nullptr || batch.n_tokens <= 0) {
        return 0;
    }

    // Self-speculative stages do not consume target hidden-state features.
    if (!common_speculative_has_target_features(spec)) {
        return 0;
    }

    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        llama_context * ctx_mtp = common_speculative_get_companion_ctx(spec);
        ctx_mtp = ctx_mtp ? ctx_mtp : ctx_tgt;
        if (ctx_mtp == nullptr) {
            return 0;
        }

        const int n_embd_src = common_speculative_ctx_mtp_n_embd(ctx_tgt);
        const int n_embd_dst = common_speculative_ctx_mtp_n_embd(ctx_mtp);
        if (n_embd_src <= 0 || n_embd_dst <= 0) {
            return -1;
        }

        if (n_embd_src != n_embd_dst) {
            LOG_ERR("MTP warmup hidden state width mismatch: n_embd_src = %d, n_embd_dst = %d\n", n_embd_src, n_embd_dst);
            return -1;
        }
    }

    common_speculative_feature_view feature_view;
    const llama_batch * batch_for_spec = &batch;
    llama_batch seq_batch = {};
    const bool needs_seq_split = is_prompt_warmup && !common_speculative_batch_is_exact_single_seq(batch, seq_id);

    if (needs_seq_split) {
        const int n_seq_tokens = common_speculative_copy_seq_batch(batch, seq_id, seq_batch);
        if (n_seq_tokens <= 0) {
            return n_seq_tokens < 0 ? -1 : 0;
        }

        if (!common_speculative_collect_target_seq_batch_features(spec, ctx_tgt, batch, seq_id, feature_view)) {
            llama_batch_free(seq_batch);
            return -1;
        }

        batch_for_spec = &seq_batch;
    } else {
        if (!common_speculative_collect_target_batch_features(spec, ctx_tgt, batch, feature_view)) {
            return -1;
        }
    }

    const int32_t ret = common_speculative_on_target_batch(spec, *batch_for_spec, feature_view, is_prompt_warmup);
    if (needs_seq_split) {
        llama_batch_free(seq_batch);
    }

    return ret;
}

bool common_speculative_copy_output_hidden_rows(
        const common_speculative * spec,
        llama_context * ctx,
        const std::vector<int32_t> & output_indices,
        std::vector<float> & hidden_rows) {
    hidden_rows.clear();
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_copy_dflash_rows_from_output_indices(ctx, output_indices, hidden_rows);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    return llama_spec_copy_hidden_rows_from_output_indices(ctx, output_indices, hidden_rows);
}

static bool common_speculative_build_commit_tokens(
        common_speculative_type spec_type_used,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        std::vector<llama_token> & commit_tokens) {
    commit_tokens.clear();
    if (ids.empty()) {
        return true;
    }

    if (spec_type_used == COMMON_SPECULATIVE_TYPE_MTP) {
        commit_tokens = ids;
        return true;
    }

    commit_tokens.reserve(ids.size());
    commit_tokens.push_back(sampled_before);
    if (ids.size() > 1) {
        commit_tokens.insert(commit_tokens.end(), ids.begin(), ids.end() - 1);
    }

    return commit_tokens.size() == ids.size();
}

static bool common_speculative_apply_hidden_rows(
        common_speculative * spec,
        llama_seq_id seq_id,
        llama_pos pos_base,
        const std::vector<llama_token> & ids,
        const std::vector<float> & hidden_rows) {
    const int32_t feature_width = common_speculative_feature_width(spec);
    if (feature_width <= 0 || ids.empty()) {
        return true;
    }

    const size_t expected_floats = ids.size() * (size_t) feature_width;
    if (hidden_rows.size() != expected_floats) {
        return false;
    }

    llama_batch accepted_batch = llama_batch_init(ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        common_batch_add(accepted_batch, ids[i], pos_base + (llama_pos) i, { seq_id }, true);
    }

    common_speculative_feature_view feature_view;
    const bool have_feature_view = common_speculative_feature_view_from_hidden_rows(
        hidden_rows, feature_width, seq_id, pos_base, feature_view);
    const int32_t ret = have_feature_view
        ? common_speculative_on_target_batch(spec, accepted_batch, feature_view, false)
        : -1;

    llama_batch_free(accepted_batch);
    return ret == 0;
}

bool common_speculative_commit_accepted_hidden_rows(
        common_speculative * spec,
        common_speculative_type spec_type_used,
        llama_seq_id seq_id,
        llama_pos pos_base,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        const std::vector<float> & hidden_rows) {
    if (common_speculative_feature_width(spec) <= 0 || ids.empty()) {
        return true;
    }

    std::vector<llama_token> commit_tokens;
    if (!common_speculative_build_commit_tokens(spec_type_used, sampled_before, ids, commit_tokens)) {
        return false;
    }

    return common_speculative_apply_hidden_rows(spec, seq_id, pos_base, commit_tokens, hidden_rows);
}

bool common_speculative_commit_accepted_output(
        common_speculative * spec,
        llama_context * ctx,
        common_speculative_type spec_type_used,
        llama_seq_id seq_id,
        llama_pos pos_base,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        const std::vector<int32_t> & output_indices) {
    if (common_speculative_feature_width(spec) <= 0 || ids.empty()) {
        return true;
    }

    std::vector<float> hidden_rows;
    if (!common_speculative_copy_output_hidden_rows(spec, ctx, output_indices, hidden_rows)) {
        return false;
    }

    return common_speculative_commit_accepted_hidden_rows(
        spec,
        spec_type_used,
        seq_id,
        pos_base,
        sampled_before,
        ids,
        hidden_rows);
}

static bool common_speculative_checkpoint_save(
        common_speculative_checkpoint & ckpt,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos n_past,
        llama_token sampled,
        int max_tokens,
        int ckpt_mode) {
    if (ckpt.valid) common_speculative_checkpoint_discard(ckpt, ctx);
    ckpt.clear();
    ckpt.seq_id = seq_id;
    ckpt.n_past = n_past;
    ckpt.sampled = sampled;

    const int actual_mode = llama_spec_ckpt_init(ctx, ckpt_mode, max_tokens);
    if (actual_mode == LLAMA_SPEC_CKPT_NONE) {
        return false;
    }
    ckpt.mode = actual_mode;

    ckpt.valid = llama_spec_ckpt_save_ex(ctx, seq_id, false);
    if (!ckpt.valid) {
        common_speculative_checkpoint_discard(ckpt, ctx);
        return false;
    }

    return true;
}

const common_speculative_checkpoint * common_speculative_get_checkpoint(const common_speculative * spec) {
    return spec != nullptr ? &spec->checkpoint : nullptr;
}

void common_speculative_checkpoint_discard(
        common_speculative_checkpoint & ckpt,
        llama_context * ctx) {
    // CPU and GPU-fallback windows are per sequence: discarding one must not
    // invalidate the windows owned by other sequences.
    const bool sequence_scoped = ckpt.seq_id >= 0 &&
        (ckpt.mode == LLAMA_SPEC_CKPT_CPU || ckpt.mode == LLAMA_SPEC_CKPT_GPU_FALLBACK);
    llama_spec_ckpt_discard_seq(ctx, ckpt.seq_id);
    ckpt.clear();
    if (!sequence_scoped) {
        llama_spec_ckpt_discard(ctx);
    }
}

bool common_speculative_checkpoint_restore(
        common_speculative_checkpoint & ckpt,
        common_speculative * spec,
        llama_context * ctx,
        common_sampler * sampler_dst,
        llama_seq_id seq_id,
        common_speculative_type spec_type_used,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        int n_draft,
        const std::vector<float> & mtp_hidden_state_pre,
        int32_t mtp_n_past_base) {
    if (!ckpt.valid) {
        return true;
    }

    if (ckpt.seq_id != seq_id) return false;
    // common_sampler_sample_and_accept_n stops at the first rejected draft.
    // sampler_dst therefore already includes exactly ids, including all RNG
    // draws, adaptive updates, grammar and accept-time state. Rewinding it and
    // accepting ids again loses sample-time state and can change later tokens.
    GGML_UNUSED(sampler_dst);
    const int step = (int) ids.size() - 1;
    const enum llama_spec_ckpt_restore_result restore_result = llama_spec_ckpt_restore_ex(
            ctx, seq_id, ckpt.n_past, ckpt.mode == LLAMA_SPEC_CKPT_PER_STEP ? step : 0);
    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
        LOG_ERR("%s: seq_id=%d speculative checkpoint restore failed\n", __func__, (int) seq_id);
        common_speculative_checkpoint_discard(ckpt, ctx);
        return false;
    }

    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_DIRECT) {
        if (common_speculative_has_target_features(spec) && !mtp_hidden_state_pre.empty()) {
            if (!common_speculative_commit_accepted_hidden_rows(
                    spec,
                    spec_type_used,
                    seq_id,
                    mtp_n_past_base,
                    sampled_before,
                    ids,
                    mtp_hidden_state_pre)) {
                common_speculative_clear_sequence_hidden(spec, seq_id);
            } else if (spec_type_used != COMMON_SPECULATIVE_TYPE_MTP) {
                LOG_DBG("%s: seq_id=%d synced MTP target hidden state from accepted-prefix rows after per-step restore\n",
                        __func__, (int) seq_id);
            }
        }

        LOG_DBG("%s: seq_id=%d per-step restore: step=%d (rejected %d drafts)\n",
                __func__, (int) seq_id, step, (int) (n_draft - (ids.size() - 1)));
    } else {
        if (!ids.empty()) {
            const int n_re = (int) ids.size();
            llama_batch re_batch = llama_batch_init(n_re, 0, 1);
            common_batch_add(re_batch, ckpt.sampled, ckpt.n_past, { seq_id }, n_re == 1);
            for (int j = 0; j < n_re - 1; ++j) {
                common_batch_add(re_batch, ids[j], ckpt.n_past + 1 + j, { seq_id }, j == n_re - 2);
            }

            if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
                for (int j = 0; j < re_batch.n_tokens; ++j) {
                    re_batch.logits[j] = true;
                }
                llama_set_embeddings(ctx, true);
            }

            const int ret = llama_decode(ctx, re_batch);
            if (ret != 0) {
                LOG_ERR("%s: seq_id=%d failed to re-decode accepted tokens after checkpoint restore: %d\n",
                        __func__, (int) seq_id, ret);
                llama_batch_free(re_batch);
                common_speculative_checkpoint_discard(ckpt, ctx);
                return false;
            }

            if (common_speculative_has_target_features(spec)) {
                std::vector<int32_t> redecoded_indices(n_re);
                for (int j = 0; j < n_re; ++j) {
                    redecoded_indices[j] = j;
                }

                if (!common_speculative_commit_accepted_output(
                        spec,
                        ctx,
                        spec_type_used,
                        seq_id,
                        ckpt.n_past,
                        sampled_before,
                        ids,
                        redecoded_indices)) {
                    common_speculative_clear_sequence_hidden(spec, seq_id);
                }
            }
            llama_batch_free(re_batch);

            LOG_DBG("%s: seq_id=%d spec checkpoint restored: re-decoded %d tokens (rejected %d drafts)\n",
                    __func__, (int) seq_id, n_re, (int) (n_draft - (ids.size() - 1)));
        }
    }

    common_speculative_checkpoint_discard(ckpt, ctx);
    return true;
}

bool common_speculative_commit(
        common_speculative * spec,
        llama_context * ctx,
        common_sampler * sampler_dst,
        llama_seq_id seq_id,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        int n_draft,
        llama_pos pos_base,
        const std::vector<int32_t> & accepted_output_indices) {
    GGML_ASSERT(spec != nullptr);
    GGML_ASSERT(!ids.empty());

    common_speculative_checkpoint & ckpt = spec->checkpoint;
    const common_speculative_type spec_type_used = spec->curr_impl != nullptr
        ? spec->curr_impl->type
        : COMMON_SPECULATIVE_TYPE_NONE;

    const int n_accepted = (int) ids.size() - 1;
    const bool any_rejected = n_accepted < n_draft;
    const bool deferred_commit = llama_spec_ckpt_is_deferred(ctx, seq_id);
    std::vector<float> mtp_hidden_state_pre;

    common_speculative_accept(spec, n_accepted);

    if (common_speculative_has_target_features(spec) &&
            (any_rejected || deferred_commit) &&
            ckpt.valid &&
            !accepted_output_indices.empty()) {
        if (!common_speculative_copy_output_hidden_rows(spec, ctx, accepted_output_indices, mtp_hidden_state_pre)) {
            mtp_hidden_state_pre.clear();
        }
    }

    if ((any_rejected || deferred_commit) && ckpt.valid) {
        const bool restored = common_speculative_checkpoint_restore(
            ckpt,
            spec,
            ctx,
            sampler_dst,
            seq_id,
            spec_type_used,
            sampled_before,
            ids,
            n_draft,
            mtp_hidden_state_pre,
            pos_base);
        return restored;
    }

    if (common_speculative_has_target_features(spec) && !accepted_output_indices.empty()) {
        if (!common_speculative_commit_accepted_output(
                spec,
                ctx,
                spec_type_used,
                seq_id,
                pos_base,
                sampled_before,
                ids,
                accepted_output_indices)) {
            common_speculative_clear_sequence_hidden(spec, seq_id);
        } else if (spec_type_used != COMMON_SPECULATIVE_TYPE_MTP) {
            LOG_DBG("%s: seq_id=%d synced MTP target hidden state from accepted-prefix rows\n",
                    __func__, (int) seq_id);
        }
    }

    llama_kv_cache_seq_rm(ctx, seq_id, pos_base + (llama_pos) (ids.size() - 1), -1);
    common_speculative_checkpoint_discard(ckpt, ctx);
    return true;
}

int common_speculative_before_draft_batch(
        llama_context * ctx,
        int ckpt_mode,
        std::vector<common_speculative_batch_draft_item> & items) {
    if (items.empty()) {
        return 0;
    }
    if (items.size() == 1) {
        auto & it = items[0];
        it.ok = it.spec != nullptr && it.sparams != nullptr && common_speculative_before_draft(
            it.spec, it.model, ctx, it.sampler_src, *it.sparams,
            it.seq_id, it.n_past, it.sampled, it.max_tokens, ckpt_mode);
        return it.ok ? 1 : 0;
    }

    int max_tokens_all = 0;
    std::vector<size_t> valid_indices;
    std::vector<llama_seq_id> seq_ids;
    valid_indices.reserve(items.size());
    seq_ids.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        auto & it = items[i];
        it.ok = false;
        if (it.spec == nullptr) {
            continue;
        }
        common_speculative_checkpoint & ckpt = it.spec->checkpoint;
        if (ckpt.valid) {
            common_speculative_checkpoint_discard(ckpt, ctx);
        }
        ckpt.clear();
        ckpt.seq_id = it.seq_id;
        ckpt.n_past = it.n_past;
        ckpt.sampled = it.sampled;
        if (it.max_tokens > max_tokens_all) {
            max_tokens_all = it.max_tokens;
        }
        valid_indices.push_back(i);
        seq_ids.push_back(it.seq_id);
    }
    if (valid_indices.empty()) {
        return 0;
    }

    const int actual_mode = llama_spec_ckpt_init(ctx, ckpt_mode, max_tokens_all);
    if (actual_mode == LLAMA_SPEC_CKPT_NONE) {
        return 0;
    }

    std::unique_ptr<bool[]> ok_buf(new bool[valid_indices.size()]());
    llama_spec_ckpt_save_batch(ctx, seq_ids.data(), (int) seq_ids.size(), false, ok_buf.get());

    int n_ok = 0;
    for (size_t k = 0; k < valid_indices.size(); ++k) {
        auto & it = items[valid_indices[k]];
        common_speculative_checkpoint & ckpt = it.spec->checkpoint;
        ckpt.mode = actual_mode;
        ckpt.valid = ok_buf[k];
        if (!ckpt.valid) {
            common_speculative_checkpoint_discard(ckpt, ctx);
            it.ok = false;
        } else {
            it.ok = true;
            ++n_ok;
        }
    }
    return n_ok;
}

int common_speculative_commit_batch(
        llama_context * ctx,
        std::vector<common_speculative_batch_commit_item> & items) {
    if (items.empty()) {
        return 0;
    }
    if (items.size() == 1) {
        auto & it = items[0];
        GGML_ASSERT(it.spec != nullptr && it.ids != nullptr && it.accepted_output_indices != nullptr);
        it.ok = common_speculative_commit(
            it.spec, ctx, it.sampler_dst, it.seq_id, it.sampled_before,
            *it.ids, it.n_draft, it.pos_base, *it.accepted_output_indices);
        return it.ok ? 1 : 0;
    }

    int n_ok = 0;
    std::vector<size_t> reject_indices;
    std::vector<llama_seq_id> reject_seqs;
    std::vector<llama_pos> reject_n_pasts;
    std::vector<int> reject_steps;
    reject_indices.reserve(items.size());
    reject_seqs.reserve(items.size());
    reject_n_pasts.reserve(items.size());
    reject_steps.reserve(items.size());

    // Phase A: Pre-capture accepted target hidden rows for native shared-ctx_mtp items BEFORE
    // any target rollback/replay touches ctx->embd or ctx->logits.
    std::vector<uint8_t> is_batched_mtp(items.size(), 0);
    std::vector<common_speculative_type> mtp_spec_type(items.size(), COMMON_SPECULATIVE_TYPE_NONE);
    std::vector<std::vector<float>> mtp_pre_hidden(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        auto & it = items[i];
        GGML_ASSERT(it.spec != nullptr && it.ids != nullptr && !it.ids->empty() && it.accepted_output_indices != nullptr);
        it.ok = false;

        if (!common_speculative_has_target_features(it.spec)) {
            continue;
        }
        auto * mtp_st = common_speculative_get_mtp_state(it.spec);
        if (mtp_st != nullptr && !common_speculative_has_dflash_family(it.spec) &&
            mtp_st->ctx_mtp != nullptr && !mtp_st->constant_draft_positions &&
            !llama_model_is_openpangu(llama_get_model(mtp_st->ctx_mtp))) {
            is_batched_mtp[i] = 1;
            mtp_spec_type[i] = it.spec->curr_impl != nullptr
                ? it.spec->curr_impl->type
                : COMMON_SPECULATIVE_TYPE_NONE;
            if (!it.accepted_output_indices->empty()) {
                if (!common_speculative_copy_output_hidden_rows(
                        it.spec, ctx, *it.accepted_output_indices, mtp_pre_hidden[i])) {
                    mtp_pre_hidden[i].clear();
                }
            }
        }
    }

    for (size_t i = 0; i < items.size(); ++i) {
        auto & it = items[i];

        // Non-batched target-feature stages (DFlash / openPangu / Gemma4-assistant) keep exact per-slot sync.
        if (common_speculative_has_target_features(it.spec) && !is_batched_mtp[i]) {
            it.ok = common_speculative_commit(
                it.spec, ctx, it.sampler_dst, it.seq_id, it.sampled_before,
                *it.ids, it.n_draft, it.pos_base, *it.accepted_output_indices);
            if (it.ok) ++n_ok;
            continue;
        }

        common_speculative_checkpoint & ckpt = it.spec->checkpoint;
        const int n_accepted = (int) it.ids->size() - 1;
        const bool any_rejected = n_accepted < it.n_draft;
        const bool deferred_commit = llama_spec_ckpt_is_deferred(ctx, it.seq_id);

        common_speculative_accept(it.spec, (uint16_t) n_accepted);

        if ((!any_rejected && !deferred_commit) || !ckpt.valid) {
            llama_kv_cache_seq_rm(ctx, it.seq_id, it.pos_base + (llama_pos) (it.ids->size() - 1), -1);
            common_speculative_checkpoint_discard(ckpt, ctx);
            it.ok = true;
            ++n_ok;
            continue;
        }

        if (ckpt.seq_id != it.seq_id) {
            common_speculative_checkpoint_discard(ckpt, ctx);
            it.ok = false;
            continue;
        }

        const int step = (int) it.ids->size() - 1;
        reject_indices.push_back(i);
        reject_seqs.push_back(it.seq_id);
        reject_n_pasts.push_back(ckpt.n_past);
        reject_steps.push_back(ckpt.mode == LLAMA_SPEC_CKPT_PER_STEP ? step : 0);
    }

    if (!reject_indices.empty()) {
        std::vector<enum llama_spec_ckpt_restore_result> restore_results(
            reject_indices.size(), LLAMA_SPEC_CKPT_RESTORE_FAILED);
        llama_spec_ckpt_restore_batch(
            ctx,
            reject_seqs.data(),
            reject_n_pasts.data(),
            reject_steps.data(),
            (int) reject_indices.size(),
            restore_results.data());

        std::vector<size_t> replay_indices;
        replay_indices.reserve(reject_indices.size());
        for (size_t k = 0; k < reject_indices.size(); ++k) {
            const size_t idx = reject_indices[k];
            auto & it = items[idx];
            common_speculative_checkpoint & ckpt = it.spec->checkpoint;
            const auto res = restore_results[k];
            if (res == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
                LOG_ERR("%s: seq_id=%d speculative checkpoint restore failed\n", __func__, (int) it.seq_id);
                common_speculative_checkpoint_discard(ckpt, ctx);
                it.ok = false;
            } else if (res == LLAMA_SPEC_CKPT_RESTORE_DIRECT || it.ids->empty()) {
                common_speculative_checkpoint_discard(ckpt, ctx);
                it.ok = true;
                ++n_ok;
            } else {
                replay_indices.push_back(idx);
            }
        }

        if (!replay_indices.empty()) {
            // Pack all rejecting sequences' accepted tokens into one batched llama_decode
            // (chunked only if total tokens exceed n_batch) with logits=false to skip
            // all unused LM-head projections.
            const int32_t n_batch_cap = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx));
            size_t cursor = 0;
            while (cursor < replay_indices.size()) {
                int32_t chunk_tokens = 0;
                size_t chunk_end = cursor;
                while (chunk_end < replay_indices.size()) {
                    const int32_t n_re = (int32_t) items[replay_indices[chunk_end]].ids->size();
                    if (chunk_tokens > 0 && chunk_tokens + n_re > n_batch_cap) {
                        break;
                    }
                    chunk_tokens += n_re;
                    ++chunk_end;
                    if (chunk_tokens >= n_batch_cap) {
                        break;
                    }
                }

                llama_batch re_batch = llama_batch_init(chunk_tokens, 0, 1);
                for (size_t r = cursor; r < chunk_end; ++r) {
                    auto & it = items[replay_indices[r]];
                    const common_speculative_checkpoint & ckpt = it.spec->checkpoint;
                    const auto & ids = *it.ids;
                    const int n_re = (int) ids.size();
                    common_batch_add(re_batch, ckpt.sampled, ckpt.n_past, { it.seq_id }, false);
                    for (int j = 0; j < n_re - 1; ++j) {
                        common_batch_add(re_batch, ids[j], ckpt.n_past + 1 + j, { it.seq_id }, false);
                    }
                }

                const int ret = llama_decode(ctx, re_batch);
                llama_batch_free(re_batch);

                if (ret != 0) {
                    LOG_ERR("%s: batched speculative replay failed for %zu sequences (%d tokens): %d\n",
                            __func__, chunk_end - cursor, chunk_tokens, ret);
                }
                for (size_t r = cursor; r < chunk_end; ++r) {
                    auto & it = items[replay_indices[r]];
                    common_speculative_checkpoint_discard(it.spec->checkpoint, ctx);
                    if (ret == 0) {
                        it.ok = true;
                        ++n_ok;
                    } else {
                        it.ok = false;
                    }
                }

                cursor = chunk_end;
            }
        }
    }

    // Phase C: Batched native GPU MTP accept update — packs all succeeded MTP slots sharing
    // one ctx_mtp into ONE llama_decode(ctx_mtp, accept_batch) with GPU argmax_prob, updating
    // MTP KV cache and pre-caching depth-0 next draft + hidden state for every slot!
    struct mtp_accept_group_entry {
        size_t item_idx = 0;
        common_speculative_state_mtp * state = nullptr;
        std::vector<llama_token> commit_tokens;
    };
    std::vector<llama_context *> mtp_ctxs;
    std::vector<std::vector<mtp_accept_group_entry>> mtp_groups;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!is_batched_mtp[i]) {
            continue;
        }
        auto & it = items[i];
        auto * mtp_st = common_speculative_get_mtp_state(it.spec);
        if (mtp_st == nullptr || mtp_st->ctx_mtp == nullptr) {
            continue;
        }
        if (!it.ok || it.ids->empty()) {
            common_speculative_clear_sequence_hidden(it.spec, it.seq_id);
            continue;
        }
        const size_t expected_floats = it.ids->size() * (size_t) mtp_st->n_embd;
        if (mtp_pre_hidden[i].size() != expected_floats) {
            common_speculative_clear_sequence_hidden(it.spec, it.seq_id);
            continue;
        }
        std::vector<llama_token> commit_tokens;
        if (!common_speculative_build_commit_tokens(mtp_spec_type[i], it.sampled_before, *it.ids, commit_tokens) ||
            commit_tokens.empty()) {
            common_speculative_clear_sequence_hidden(it.spec, it.seq_id);
            continue;
        }

        // Update stored target hidden state for this slot (last accepted token).
        const float * last_hidden = mtp_pre_hidden[i].data() + (commit_tokens.size() - 1) * (size_t) mtp_st->n_embd;
        mtp_st->target_hidden_by_seq[it.seq_id].assign(last_hidden, last_hidden + mtp_st->n_embd);
        mtp_st->target_hidden_pos_by_seq[it.seq_id] = it.pos_base + (llama_pos) commit_tokens.size() - 1;
        const int32_t resolved = mtp_st->resolved_heads();
        mtp_st->mtp_warmed_heads = mtp_st->mtp_warmed_heads > 0
            ? std::min(mtp_st->mtp_warmed_heads, resolved) : resolved;

        size_t g_idx = mtp_ctxs.size();
        for (size_t g = 0; g < mtp_ctxs.size(); ++g) {
            if (mtp_ctxs[g] == mtp_st->ctx_mtp) {
                g_idx = g;
                break;
            }
        }
        if (g_idx == mtp_ctxs.size()) {
            mtp_ctxs.push_back(mtp_st->ctx_mtp);
            mtp_groups.emplace_back();
        }
        mtp_groups[g_idx].push_back({ i, mtp_st, std::move(commit_tokens) });
    }

    for (size_t g = 0; g < mtp_ctxs.size(); ++g) {
        llama_context * ctx_mtp = mtp_ctxs[g];
        auto & grp = mtp_groups[g];
        if (grp.empty()) {
            continue;
        }
        const int32_t n_embd_mtp = grp[0].state->n_embd;
        const int32_t n_batch_mtp = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_mtp));
        constexpr size_t k_max_outputs_chunk = 64u;

        // Trim any stale speculative KV cells at/past pos_base for all slots in this group.
        for (const auto & e : grp) {
            const auto & it = items[e.item_idx];
            if (llama_kv_cache_seq_pos_max(ctx_mtp, it.seq_id) >= it.pos_base) {
                llama_kv_cache_seq_rm(ctx_mtp, it.seq_id, it.pos_base, -1);
            }
        }

        size_t cursor = 0;
        while (cursor < grp.size()) {
            int32_t chunk_tokens = 0;
            size_t chunk_end = cursor;
            while (chunk_end < grp.size() && (chunk_end - cursor) < k_max_outputs_chunk) {
                const int32_t nt = (int32_t) grp[chunk_end].commit_tokens.size();
                if (chunk_tokens > 0 && chunk_tokens + nt > n_batch_mtp) {
                    break;
                }
                chunk_tokens += nt;
                ++chunk_end;
                if (chunk_tokens >= n_batch_mtp) {
                    break;
                }
            }

            llama_batch accept_batch = llama_batch_init(chunk_tokens, 0, 1);
            std::vector<float> packed_hidden;
            packed_hidden.reserve((size_t) chunk_tokens * (size_t) n_embd_mtp);
            std::vector<int32_t> last_tok_indices;
            last_tok_indices.reserve(chunk_end - cursor);

            int32_t mtp_heads = grp[cursor].state->mtp_heads_active;
            for (size_t r = cursor; r < chunk_end; ++r) {
                const auto & e = grp[r];
                const auto & it = items[e.item_idx];
                const size_t nt = e.commit_tokens.size();
                for (size_t t = 0; t < nt; ++t) {
                    const bool is_last = (t + 1 == nt);
                    common_batch_add(accept_batch, e.commit_tokens[t], it.pos_base + (llama_pos) t, { it.seq_id }, is_last);
                }
                last_tok_indices.push_back(accept_batch.n_tokens - 1);
                const auto & hvec = mtp_pre_hidden[e.item_idx];
                packed_hidden.insert(packed_hidden.end(), hvec.begin(), hvec.end());
            }

            bool ok_decode = llama_set_draft_input_hidden_state_copy(
                ctx_mtp, packed_hidden.data(), packed_hidden.size());
            if (ok_decode) {
                llama_set_mtp_argmax_only(ctx_mtp, true);
                llama_set_mtp_n_heads(ctx_mtp, mtp_heads);
                llama_set_mtp_step_idx(ctx_mtp, 0);
                llama_set_mtp_op_type(ctx_mtp, MTP_OP_UPDATE_ACCEPTED);
                ok_decode = (llama_decode(ctx_mtp, accept_batch) == 0);
                llama_set_mtp_step_idx(ctx_mtp, 0);
                llama_set_mtp_n_heads(ctx_mtp, 0);
                llama_set_mtp_op_type(ctx_mtp, MTP_OP_NONE);
            }

            if (!ok_decode) {
                LOG_ERR("%s: batched MTP accept decode failed for %zu slots (%d tokens)\n",
                        __func__, chunk_end - cursor, chunk_tokens);
                for (size_t r = cursor; r < chunk_end; ++r) {
                    const auto & e = grp[r];
                    common_speculative_clear_sequence_hidden(items[e.item_idx].spec, items[e.item_idx].seq_id);
                }
            } else {
                for (size_t r = cursor; r < chunk_end; ++r) {
                    const auto & e = grp[r];
                    const auto & it = items[e.item_idx];
                    const int32_t tok_i = last_tok_indices[r - cursor];
                    auto & last = e.state->draft_cache_by_seq[it.seq_id];
                    if ((int) last.embd.size() != n_embd_mtp) {
                        last.embd.resize(n_embd_mtp);
                    }
                    const float * embd = llama_get_embeddings_ith(ctx_mtp, tok_i);
                    if (embd != nullptr) {
                        std::memcpy(last.embd.data(), embd, (size_t) n_embd_mtp * sizeof(float));
                        last.prob = 1.0f;
                        llama_token next_tok = -1;
                        float next_prob = 1.0f;
                        if (llama_get_mtp_argmax_token_prob_ith(ctx_mtp, tok_i, &next_tok, &next_prob)) {
                            last.last_id = (int) next_tok;
                            last.prob = next_prob;
                        } else {
                            last.last_id = common_sampler_sample_speculative(
                                nullptr, ctx_mtp, tok_i,
                                e.state->need_draft_prob ? &last.prob : nullptr);
                        }
                    } else {
                        last.last_id = -1;
                        last.prob = 0.0f;
                    }
                }
            }

            llama_batch_free(accept_batch);
            cursor = chunk_end;
        }
    }

    return n_ok;
}

void common_speculative_print_stats(const common_speculative * spec, double slot_tps, int n_decoded, int n_past, common_params_speculative * active_params) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());

    }

    if (spec->tuner && spec->tuner->enabled && slot_tps > 0.0 && n_decoded > 0) {
        auto * mutable_spec = const_cast<common_speculative *>(spec);
        if (active_params) {
            mutable_spec->tuner->end_of_request(slot_tps, n_past, *active_params);
        } else {
            common_params_speculative tmp_params;
            mutable_spec->tuner->end_of_request(slot_tps, n_past, tmp_params);
        }
    }
}

// ----------------------------------------------------------------------------
// MTP
// ----------------------------------------------------------------------------

static common_speculative_state_mtp * common_speculative_get_mtp_state(common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }

    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_MTP) {
            continue;
        }

        if (auto * mtp_state = dynamic_cast<common_speculative_state_mtp *>(impl.get())) {
            return mtp_state;
        }
    }

    return nullptr;
}

static const common_speculative_state_mtp * common_speculative_get_mtp_state(const common_speculative * spec) {
    return common_speculative_get_mtp_state(const_cast<common_speculative *>(spec));
}

static common_speculative_state_dflash * common_speculative_get_dflash_state(common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }

    for (auto & impl : spec->impls) {
        if (!common_speculative_type_is_dflash_family(impl->type)) {
            continue;
        }

        if (auto * dflash_state = dynamic_cast<common_speculative_state_dflash *>(impl.get())) {
            return dflash_state;
        }
    }

    return nullptr;
}

static const common_speculative_state_dflash * common_speculative_get_dflash_state(const common_speculative * spec) {
    return common_speculative_get_dflash_state(const_cast<common_speculative *>(spec));
}

static int32_t common_speculative_feature_width(const common_speculative * spec) {
    if (const auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        return dflash_state->n_target_features;
    }

    if (const auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
        return mtp_state->n_embd;
    }

    return 0;
}

static mtp_last_embd & mtp_get_last_embd(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    auto & last = state.draft_cache_by_seq[seq_id];
    if ((int) last.embd.size() != state.n_embd) {
        last.embd.resize(state.n_embd);
    }
    return last;
}

static void mtp_invalidate_cached_draft(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    auto it = state.draft_cache_by_seq.find(seq_id);
    if (it == state.draft_cache_by_seq.end()) {
        return;
    }

    it->second.last_id = -1;
    it->second.prob = 0.0f;
}

static void mtp_invalidate_cached_drafts(common_speculative_state_mtp & state) {
    for (auto & entry : state.draft_cache_by_seq) {
        entry.second.last_id = -1;
        entry.second.prob = 0.0f;
    }
}

static void mtp_store_target_hidden(
        common_speculative_state_mtp & state,
        llama_seq_id seq_id,
        const float * hidden,
        int32_t width) {
    if (hidden == nullptr || width <= 0) {
        return;
    }

    auto & stored = state.target_hidden_by_seq[seq_id];
    stored.assign(hidden, hidden + width);
}

static bool mtp_model_uses_recurrent_conditioning(const common_speculative_state_mtp & state) {
    if (state.ctx_mtp == nullptr) {
        return false;
    }
    return true;

    const llama_model * model = llama_get_model(state.ctx_mtp);
    if (!llama_model_has_recurrent(model)) {
        return false;
    }

    std::string arch{llama_model_arch_string(model)};
    return arch == "qwen35" || arch == "qwen35moe";
}

static void mtp_clear_target_hidden(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    state.target_hidden_by_seq.erase(seq_id);
    state.target_hidden_pos_by_seq.erase(seq_id);
    state.prompt_hidden_ckpts_by_seq.erase(seq_id);
    state.draft_cache_by_seq.erase(seq_id);
}

static bool common_speculative_capture_target_features(common_speculative * spec, const common_speculative_feature_view & features) {
    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr || features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || features.width <= 0) {
        return false;
    }

    bool captured = false;
    for (const auto & row : features.rows) {
        if (row.data == nullptr) {
            continue;
        }

        mtp_store_target_hidden(*mtp_state, row.seq_id, row.data, features.width);
        mtp_state->target_hidden_pos_by_seq[row.seq_id] = row.pos;
        mtp_invalidate_cached_draft(*mtp_state, row.seq_id);
        captured = true;
    }

    return captured;
}

bool common_speculative_has_sequence_hidden(const common_speculative * spec, llama_seq_id seq_id) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr) {
        return false;
    }

    auto it = mtp_state->target_hidden_by_seq.find(seq_id);
    return it != mtp_state->target_hidden_by_seq.end() && !it->second.empty();
}

void common_speculative_clear_sequence_hidden(common_speculative * spec, llama_seq_id seq_id) {
    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state != nullptr) {
        mtp_clear_target_hidden(*mtp_state, seq_id);
    }

    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        dflash_clear_target_features(*dflash_state);
    }

    if (auto * fs_state = common_speculative_get_fusespec_state(spec); fs_state != nullptr) {
        fs_state->reset_sequence();
    }
}

void common_speculative_clear_sequence(
        common_speculative * spec,
        llama_seq_id seq_id,
        bool clear_companion_ctx) {
    if (spec != nullptr) {
        spec->checkpoint.clear();
        spec->curr_impl = nullptr;
        spec->last_n_drafted = 0;
        spec->t_step_start_us = 0;
        spec->last_step_target_only = false;
    }

    common_speculative_clear_sequence_hidden(spec, seq_id);

    if (clear_companion_ctx) {
        if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
            auto * mtp_st = common_speculative_get_mtp_state(spec);
            if (mtp_st != nullptr && (!mtp_st->owns_ctx_mtp || llama_n_seq_max(ctx_mtp) > 1)) {
                llama_kv_cache_seq_rm(ctx_mtp, seq_id, -1, -1);
            } else {
                llama_kv_cache_clear(ctx_mtp);
            }
        }
    }
}

bool common_speculative_trim_sequence(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos_begin) {
    const bool target_trimmed = llama_kv_cache_seq_rm(ctx, seq_id, pos_begin, -1);
    if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
        return target_trimmed && llama_kv_cache_seq_rm(ctx_mtp, seq_id, pos_begin, -1);
    }

    return target_trimmed;
}

void common_speculative_clear_sequence_kv(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id) {
    common_speculative_clear_sequence(spec, seq_id);
    llama_kv_cache_seq_rm(ctx, seq_id, -1, -1);
    if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
        llama_kv_cache_seq_rm(ctx_mtp, seq_id, -1, -1);
    }
}

llama_context * common_speculative_get_companion_ctx(common_speculative * spec) {
    if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
        return mtp_state->ctx_mtp;
    }

    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        return dflash_state->ctx_dft;
    }

    return nullptr;
}

enum class common_speculative_mtp_transaction_state : uint8_t {
    prepared,
    published,
    rolled_back,
    finalized,
};

// Exactly one of these owners is off-side during a residency transaction. It
// starts as the prepared target owner; after publication it is the prior live
// owner. Destruction retires every resource and all cached sequence state held
// by that owner.
struct common_speculative_mtp_owner {
    llama_context * ctx_mtp = nullptr;
    common_sampler * sampler = nullptr;
    int32_t warmed_heads = 0;
    std::unordered_map<llama_seq_id, std::vector<float>> target_hidden_by_seq;
    std::unordered_map<llama_seq_id, mtp_last_embd> draft_cache_by_seq;

    common_speculative_mtp_owner() = default;
    common_speculative_mtp_owner(const common_speculative_mtp_owner &) = delete;
    common_speculative_mtp_owner & operator=(const common_speculative_mtp_owner &) = delete;

    ~common_speculative_mtp_owner() noexcept {
        if (sampler != nullptr) {
            common_sampler_free(sampler);
        }
        if (ctx_mtp != nullptr) {
            llama_free(ctx_mtp);
        }
    }
};

static_assert(noexcept(std::declval<decltype(common_speculative_mtp_owner::target_hidden_by_seq) &>().swap(
        std::declval<decltype(common_speculative_mtp_owner::target_hidden_by_seq) &>())));
static_assert(noexcept(std::declval<decltype(common_speculative_mtp_owner::draft_cache_by_seq) &>().swap(
        std::declval<decltype(common_speculative_mtp_owner::draft_cache_by_seq) &>())));

struct common_speculative_mtp_transaction {
    common_speculative_state_mtp * mtp_state = nullptr;
    std::unique_ptr<common_speculative_mtp_owner> alternate;
    common_speculative_mtp_transaction_state state =
            common_speculative_mtp_transaction_state::prepared;
    bool changes_owner = false;

    common_speculative_mtp_transaction() = default;
    common_speculative_mtp_transaction(const common_speculative_mtp_transaction &) = delete;
    common_speculative_mtp_transaction & operator=(const common_speculative_mtp_transaction &) = delete;

    void swap_owner() noexcept {
        GGML_ASSERT(mtp_state != nullptr);
        GGML_ASSERT(alternate != nullptr);

        std::swap(mtp_state->ctx_mtp, alternate->ctx_mtp);
        std::swap(mtp_state->smpl, alternate->sampler);
        std::swap(mtp_state->mtp_warmed_heads, alternate->warmed_heads);
        mtp_state->target_hidden_by_seq.swap(alternate->target_hidden_by_seq);
        mtp_state->draft_cache_by_seq.swap(alternate->draft_cache_by_seq);
    }

    void detach_owner() noexcept {
        if (mtp_state != nullptr && mtp_state->active_transaction == this) {
            mtp_state->active_transaction = nullptr;
        }
        mtp_state = nullptr;
    }
};

common_speculative_mtp_transaction_t common_speculative_mtp_prepare_residency(
        common_speculative * spec,
        bool                 target_resident) noexcept {
    try {
        auto * mtp_state = common_speculative_get_mtp_state(spec);
        if (mtp_state == nullptr || !mtp_state->owns_ctx_mtp || mtp_state->active_transaction != nullptr) {
            return nullptr;
        }

        if ((mtp_state->ctx_mtp == nullptr) != (mtp_state->smpl == nullptr)) {
            LOG_ERR("%s: inconsistent live MTP context/sampler ownership\n", __func__);
            return nullptr;
        }

        auto transaction = std::make_unique<common_speculative_mtp_transaction>();
        transaction->mtp_state = mtp_state;
        transaction->alternate = std::make_unique<common_speculative_mtp_owner>();

        const bool currently_resident = mtp_state->ctx_mtp != nullptr;
        transaction->changes_owner = currently_resident != target_resident;

        if (target_resident && !currently_resident) {
            if (mtp_state->model_mtp == nullptr) {
                return nullptr;
            }

            auto & prepared = *transaction->alternate;
            prepared.ctx_mtp = llama_init_from_model(mtp_state->model_mtp, mtp_state->cparams_mtp);
            if (prepared.ctx_mtp == nullptr) {
                return nullptr;
            }

            common_params_sampling sparams;
            sparams.samplers_sequence = { llama_sampler_type::DIST };
            prepared.sampler = common_sampler_init(mtp_state->model_mtp, sparams);
            if (prepared.sampler == nullptr) {
                return nullptr;
            }

            llama_set_mtp_target_context(prepared.ctx_mtp, mtp_state->ctx_tgt);

            // The immutable companion-model geometry must agree with the
            // metadata retained while suspended. Compute it during prepare so
            // publication remains a pure ownership swap.
            const int prepared_n_embd = llama_mtp_state_n_embd(prepared.ctx_mtp);
            const int prepared_n_heads = std::max(1, llama_model_n_nextn_layer(mtp_state->model_mtp));
            if (prepared_n_embd != mtp_state->n_embd || prepared_n_heads != mtp_state->n_heads_model) {
                LOG_ERR("%s: prepared MTP geometry changed while suspended\n", __func__);
                return nullptr;
            }
        }

        mtp_state->active_transaction = transaction.get();
        return transaction.release();
    } catch (const std::bad_alloc &) {
        LOG_ERR("%s: allocation failed while preparing MTP residency\n", __func__);
    } catch (const std::exception & err) {
        LOG_ERR("%s: exception while preparing MTP residency: %s\n", __func__, err.what());
    } catch (...) {
        LOG_ERR("%s: unknown exception while preparing MTP residency\n", __func__);
    }

    return nullptr;
}

bool common_speculative_mtp_transaction_publish(
        common_speculative_mtp_transaction_t transaction) noexcept {
    if (transaction == nullptr || transaction->mtp_state == nullptr ||
            transaction->alternate == nullptr ||
            transaction->mtp_state->active_transaction != transaction ||
            transaction->state != common_speculative_mtp_transaction_state::prepared) {
        return false;
    }

    if (transaction->changes_owner) {
        transaction->swap_owner();
    }
    transaction->state = common_speculative_mtp_transaction_state::published;
    return true;
}

bool common_speculative_mtp_transaction_rollback(
        common_speculative_mtp_transaction_t transaction) noexcept {
    if (transaction == nullptr || transaction->mtp_state == nullptr ||
            transaction->alternate == nullptr ||
            transaction->mtp_state->active_transaction != transaction ||
            transaction->state != common_speculative_mtp_transaction_state::published) {
        return false;
    }

    if (transaction->changes_owner) {
        transaction->swap_owner();
    }
    transaction->state = common_speculative_mtp_transaction_state::rolled_back;
    transaction->detach_owner();
    return true;
}

bool common_speculative_mtp_transaction_finalize(
        common_speculative_mtp_transaction_t transaction) noexcept {
    if (transaction == nullptr || transaction->mtp_state == nullptr ||
            transaction->alternate == nullptr ||
            transaction->mtp_state->active_transaction != transaction ||
            transaction->state != common_speculative_mtp_transaction_state::published) {
        return false;
    }

    // Retire the previous live owner before reopening the state for another
    // transaction. Owner destruction is allocation-free and noexcept.
    transaction->alternate.reset();
    transaction->state = common_speculative_mtp_transaction_state::finalized;
    transaction->detach_owner();
    return true;
}

void common_speculative_mtp_transaction_free(
        common_speculative_mtp_transaction_t transaction) noexcept {
    if (transaction == nullptr) {
        return;
    }

    if (transaction->state == common_speculative_mtp_transaction_state::published &&
            !common_speculative_mtp_transaction_rollback(transaction)) {
        LOG_ERR("%s: unable to safely roll back published MTP residency\n", __func__);
        return;
    }

    transaction->detach_owner();
    delete transaction;
}

static void common_speculative_reset_after_mtp_residency_change(common_speculative * spec) {
    spec->checkpoint.clear();
    spec->curr_impl = nullptr;
    spec->last_n_drafted = 0;
    spec->t_step_start_us = 0;
    spec->last_step_target_only = false;
}

static bool common_speculative_set_mtp_residency(common_speculative * spec, bool target_resident) {
    if (common_speculative_get_mtp_state(spec) == nullptr) {
        return true;
    }

    auto * transaction = common_speculative_mtp_prepare_residency(spec, target_resident);
    if (transaction == nullptr) {
        return false;
    }

    const bool committed =
            common_speculative_mtp_transaction_publish(transaction) &&
            common_speculative_mtp_transaction_finalize(transaction);
    common_speculative_mtp_transaction_free(transaction);

    if (committed) {
        common_speculative_reset_after_mtp_residency_change(spec);
    }
    return committed;
}

bool common_speculative_suspend_mtp(common_speculative * spec) {
    return common_speculative_set_mtp_residency(spec, false);
}

bool common_speculative_resume_mtp(common_speculative * spec) {
    return common_speculative_set_mtp_residency(spec, true);
}

bool common_speculative_mtp_resident(const common_speculative * spec) {
    const auto * state = common_speculative_get_mtp_state(spec);
    return state == nullptr || state->ctx_mtp != nullptr;
}

std::vector<const llama_context *> common_speculative_get_draft_contexts(const common_speculative * spec) {
    std::vector<const llama_context *> result;
    if (spec == nullptr) {
        return result;
    }

    for (const auto & impl : spec->impls) {
        const llama_context * ctx = nullptr;
        if (const auto * state = dynamic_cast<const common_speculative_state_draft *>(impl.get())) {
            ctx = state->ctx_dft;
        } else if (const auto * state = dynamic_cast<const common_speculative_state_mtp *>(impl.get())) {
            ctx = state->ctx_mtp;
        } else if (const auto * state = dynamic_cast<const common_speculative_state_dflash *>(impl.get())) {
            ctx = state->ctx_dft;
        }
        if (ctx != nullptr) {
            result.push_back(ctx);
        }
    }
    return result;
}

static int32_t mtp_accept_batch(
        common_speculative_state_mtp & state,
        const llama_batch & accepted_batch,
        llama_seq_id seq_id,
        const float * hidden_rows) {
    if (accepted_batch.n_tokens == 0 || hidden_rows == nullptr) {
        return 0;
    }

    const size_t hidden_rows_floats = (size_t) accepted_batch.n_tokens * state.n_embd;
    if (!llama_set_draft_input_hidden_state_copy(state.ctx_mtp, hidden_rows, hidden_rows_floats)) {
        return -1;
    }
    const bool use_gpu_argmax = !llama_model_is_openpangu(llama_get_model(state.ctx_mtp));
    llama_set_mtp_argmax_only(state.ctx_mtp, use_gpu_argmax);
    if (mtp_update_kv_cache(state.ctx_mtp, accepted_batch, false, state.mtp_heads_active) != 0) {
        return -1;
    }

    if (llama_model_is_openpangu(llama_get_model(state.ctx_mtp))) {
        // The one-token draft shortcut re-seeded below would skip re-decoding the last
        // sampled token next round, leaving a hole at its position. openPangu's KV cache
        // is position-addressed append-only (cell == position), so draft decodes must be
        // position-contiguous; decline the shortcut and let the next round decode the
        // sampled token normally.
        mtp_invalidate_cached_draft(state, seq_id);
        return 0;
    }

    auto & last = mtp_get_last_embd(state, seq_id);
    const float * embd = llama_get_embeddings_ith(state.ctx_mtp, accepted_batch.n_tokens - 1);
    if (embd != nullptr) {
        std::memcpy(last.embd.data(), embd, last.embd.size() * sizeof(float));
        if (!llama_set_draft_input_hidden_state_copy(state.ctx_mtp, last.embd.data(), last.embd.size())) {
            return -1;
        }
        last.prob = 1.0f;
        if (state.need_draft_prob && llama_get_mtp_argmax_token_prob(state.ctx_mtp, &last.last_id, &last.prob)) {
            // GPU single-pass online-softmax argmax_prob returned {id, p_max} in 8 bytes (no 1 MB logits copy!).
        } else if (!state.need_draft_prob && llama_get_mtp_argmax_token(state.ctx_mtp, &last.last_id)) {
            // GPU argmax already returned the exact top-1 token without 1 MB logits D2H copy.
        } else {
            last.last_id = common_sampler_sample_speculative(
                    nullptr, state.ctx_mtp, accepted_batch.n_tokens - 1,
                    state.need_draft_prob ? &last.prob : nullptr);
        }
    }

    return 0;
}

int32_t common_speculative_on_target_batch(
        common_speculative * spec,
        const llama_batch & batch,
        const common_speculative_feature_view & features,
    bool is_prompt_warmup) {
    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        if (features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || batch.n_tokens <= 0) {
            return 0;
        }

        if (features.width != dflash_state->n_target_features) {
            LOG_ERR("%s: DFlash feature width mismatch: got %d expected %d\n",
                    __func__, features.width, dflash_state->n_target_features);
            return -1;
        }

        if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[0] <= 0 || batch.seq_id[0] == nullptr) {
            return -1;
        }

        const llama_seq_id seq_id = batch.seq_id[0][0];
        for (int i = 0; i < batch.n_tokens; ++i) {
            if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
                return -1;
            }
        }

        if (!dflash_append_target_features(*dflash_state, features, seq_id)) {
            return -1;
        }
        return 0;
    }

    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr) {
        return 0;
    }

    if (features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || features.width <= 0 || batch.n_tokens <= 0) {
        return 0;
    }

    if (features.width != mtp_state->n_embd) {
        LOG_ERR("%s: MTP feature width mismatch: got %d expected %d\n",
                __func__, features.width, mtp_state->n_embd);
        return -1;
    }

    if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[0] <= 0 || batch.seq_id[0] == nullptr) {
        return -1;
    }

    const llama_seq_id seq_id = batch.seq_id[0][0];
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
            return -1;
        }
    }

    std::vector<float> hidden_rows_storage;
    if (!common_speculative_feature_view_copy_batch_rows(features, batch, seq_id, &hidden_rows_storage)) {
        return -1;
    }

    // snapshot the previous call's last hidden before the store below overwrites it (row-0 conditioning needs it)
    std::vector<float> prev_call_last_hidden;
    {
        const auto prev_it = mtp_state->target_hidden_by_seq.find(seq_id);
        if (prev_it != mtp_state->target_hidden_by_seq.end()) {
            prev_call_last_hidden = prev_it->second;
        }
    }

    const float * last_hidden = hidden_rows_storage.data() + (size_t) (batch.n_tokens - 1) * features.width;
    mtp_store_target_hidden(*mtp_state, seq_id, last_hidden, features.width);
    if (batch.pos != nullptr && batch.n_tokens > 0) {
        mtp_state->target_hidden_pos_by_seq[seq_id] = batch.pos[batch.n_tokens - 1];
    }

    // track the minimum head count the committed context has been warmed with: a fresh
    // position-0 warmup resets it, everything after can only narrow it
    {
        const int32_t resolved = mtp_state->resolved_heads();
        if (is_prompt_warmup && batch.pos != nullptr && batch.n_tokens > 0 && batch.pos[0] == 0) {
            mtp_state->mtp_warmed_heads = resolved;
        } else {
            mtp_state->mtp_warmed_heads = mtp_state->mtp_warmed_heads > 0
                ? std::min(mtp_state->mtp_warmed_heads, resolved) : resolved;
        }
    }

    if (mtp_state->constant_draft_positions) {
        mtp_invalidate_cached_draft(*mtp_state, seq_id);
        return 0;
    }

    if (!is_prompt_warmup) {
        return mtp_accept_batch(*mtp_state, batch, seq_id, hidden_rows_storage.data());
    }

    const bool uses_shifted_hidden_rows = mtp_model_uses_recurrent_conditioning(*mtp_state);
    std::vector<float> previous_hidden_storage;
    if (uses_shifted_hidden_rows) {
        if ((int32_t) prev_call_last_hidden.size() == features.width) {
            previous_hidden_storage = std::move(prev_call_last_hidden);
        } else {
            previous_hidden_storage.assign(features.width, 0.0f);
        }
    }

    const float * conditioned_hidden_rows = hidden_rows_storage.data();
    std::vector<float> conditioned_hidden_storage;
    if (uses_shifted_hidden_rows) {
        conditioned_hidden_storage.resize(hidden_rows_storage.size());
        std::copy(previous_hidden_storage.begin(), previous_hidden_storage.end(), conditioned_hidden_storage.begin());
        if (batch.n_tokens > 1) {
            std::copy(
                hidden_rows_storage.begin(),
                hidden_rows_storage.begin() + (size_t) (batch.n_tokens - 1) * features.width,
                conditioned_hidden_storage.begin() + features.width);
        }
        conditioned_hidden_rows = conditioned_hidden_storage.data();
    }

    if (!llama_set_draft_input_hidden_state_copy(mtp_state->ctx_mtp, conditioned_hidden_rows, hidden_rows_storage.size())) {
        return -1;
    }
    const int32_t ret = mtp_update_kv_cache(mtp_state->ctx_mtp, batch, true, mtp_state->mtp_heads_active);
    mtp_invalidate_cached_draft(*mtp_state, seq_id);
    return ret;
}

common_speculative_type common_speculative_current_type(const common_speculative * spec) {
    if (spec == nullptr || spec->curr_impl == nullptr) {
        return COMMON_SPECULATIVE_TYPE_NONE;
    }

    return spec->curr_impl->type;
}

common_speculative_metrics_snapshot common_speculative_get_metrics_snapshot(const common_speculative * spec) {
    common_speculative_metrics_snapshot snapshot;
    if (spec == nullptr) {
        return snapshot;
    }

    snapshot.stages.reserve(spec->impls.size());
    for (const auto & impl : spec->impls) {
        common_speculative_metrics_stage_snapshot stage;
        stage.type = impl->type;
        stage.n_call_begin = impl->n_call_begin;
        stage.n_call_draft = impl->n_call_draft;
        stage.n_call_accept = impl->n_call_accept;
        stage.n_gen_drafts = impl->n_gen_drafts;
        stage.n_acc_drafts = impl->n_acc_drafts;
        stage.n_gen_tokens = impl->n_gen_tokens;
        stage.n_acc_tokens = impl->n_acc_tokens;
        stage.drafted_by_position = impl->drafted_by_position;
        stage.accepted_by_position = impl->accepted_by_position;
        stage.t_begin_us = impl->t_begin_us;
        stage.t_draft_us = impl->t_draft_us;
        stage.t_accept_us = impl->t_accept_us;
        snapshot.stages.push_back(std::move(stage));
    }

    if (spec->tuner && spec->tuner->enabled && !spec->tuner->coords.empty() &&
            !spec->tuner->coords[0].arms.empty()) {
        const auto & depth = spec->tuner->coords[0];
        const int zero_idx = depth.find_nearest_arm(0.0f);
        snapshot.tuner_enabled = true;
        snapshot.tuner_current_depth = (int) depth.arms[depth.current_idx].value;
        snapshot.tuner_best_depth = (int) depth.arms[depth.best_idx].value;
        snapshot.tuner_net_tps_vs_no_speculation = depth.arms[depth.best_idx].Q - depth.arms[zero_idx].Q;
        snapshot.tuner_target_only_selections = spec->tuner->n_target_only_selections;
        snapshot.tuner_speculative_selections = spec->tuner->n_speculative_selections;
        snapshot.tuner_quarantines = spec->tuner->n_quarantines;
        snapshot.tuner_recovery_probes = spec->tuner->n_recovery_probes;
        snapshot.tuner_retune_reason = spec->tuner->last_retune_reason;
    }

    return snapshot;
}

void common_speculative_context_shift(
        common_speculative * spec,
        llama_seq_id         seq_id,
        llama_pos            kv_keep,
        llama_pos            kv_discard,
        llama_pos            kv_past) {
    if (spec != nullptr) {
        spec->last_step_target_only = false;
        spec->t_step_start_us = 0;
    }
    auto * dflash_state = common_speculative_get_dflash_state(spec);
    if (dflash_state == nullptr) {
        auto * ctx_mtp = common_speculative_get_companion_ctx(spec);
        if (ctx_mtp == nullptr) {
            return;
        }
        llama_kv_cache_seq_rm (ctx_mtp, seq_id, kv_keep, kv_keep + kv_discard);
        llama_kv_cache_seq_add(ctx_mtp, seq_id, kv_keep + kv_discard, kv_past, -kv_discard);
        if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
            mtp_invalidate_cached_draft(*mtp_state, seq_id);
        }
    }

    if (dflash_state != nullptr) {
        dflash_context_shift(*dflash_state, kv_keep, kv_discard, kv_past);
    }
}

std::vector<llama_token> mtp_speculative_gen_draft(
    common_speculative_state_mtp & state,
    struct common_sampler * smpl,
    struct llama_context * ctx,
    int n_draft,
    float p_min,
    int32_t mtp_heads,
    llama_token id_last,
    llama_pos n_past,
    llama_seq_id seq_id,
    bool constant_draft_positions) {

    llama_tokens drafts;
    drafts.reserve(n_draft);

    if (!smpl) return drafts;

    if (n_draft <= 0) {
        mtp_invalidate_cached_draft(state, seq_id);
        return drafts;
    }

    common_sampler_reset(smpl);

    if (llama_model_is_openpangu(llama_get_model(ctx)) &&
        llama_kv_cache_seq_pos_max(ctx, seq_id) >= n_past) {
        // Position-addressed cache: drafting restarts at n_past, so any rows at or beyond
        // it (the accepted-update writes one row past the accepted prefix) must be dropped
        // first to keep the draft decode position-contiguous with the cache head.
        llama_kv_cache_seq_rm(ctx, seq_id, n_past, -1);
    }

    const int n_embd = llama_mtp_state_n_embd(ctx);
    const int n_mtp_heads_model = std::max(1, llama_model_n_nextn_layer(llama_get_model(ctx)));
    const int n_mtp_heads = mtp_heads > 0
        ? std::max(1, std::min((int) mtp_heads, n_mtp_heads_model))
        : n_mtp_heads_model;

    llama_batch mtp_batch = llama_batch_init(1, 0, 1);
    llama_set_mtp_n_heads(ctx, n_mtp_heads);
    llama_set_mtp_op_type(ctx, MTP_OP_DRAFT_GEN);

    float prob = 1.0f;
    float cum_prob = 1.0f;
    const bool use_p_min = (p_min > 0.0f);
    const bool is_sparse_moe = llama_n_expert(llama_get_model(ctx)) >= 32;
    auto prob_ptr = use_p_min ? &prob : nullptr;
    // Always keep GPU argmax_prob + 64K draft shortlist active (returns {id, p_max} in 8 bytes!).
    llama_set_mtp_argmax_only(ctx, true);

    llama_token current_input_id = id_last;
    llama_pos current_n_past = n_past;

    auto & last = mtp_get_last_embd(state, seq_id);
    int i0 = 0;
    if (last.last_id >= 0) {
        cum_prob = last.prob;
        if (use_p_min && last.prob < p_min) {
            n_draft = 1;
        }
        current_input_id = last.last_id;
        last.last_id = -1;
        drafts.push_back(current_input_id);
        current_n_past++;
        if (!llama_set_draft_input_hidden_state_copy(ctx, last.embd.data(), last.embd.size())) {
            llama_batch_free(mtp_batch);
            llama_set_mtp_step_idx(ctx, 0);
            llama_set_mtp_n_heads(ctx, 0);
            llama_set_mtp_op_type(ctx, MTP_OP_NONE);
            return drafts;
        }
        i0 = 1;
    }

    int n_decode = 0;
    for (int i = i0; i < n_draft; ++i) {
        mtp_batch.n_tokens = 0;
        const llama_pos draft_pos = constant_draft_positions ? n_past : current_n_past;
        common_batch_add(mtp_batch, current_input_id, draft_pos, {seq_id}, true);
        llama_set_mtp_step_idx(ctx, std::min(i, n_mtp_heads - 1));

        ++n_decode;
        if (llama_decode(ctx, mtp_batch) != 0) {
            break;
        }

        llama_token id_next = -1;
        if (use_p_min && llama_get_mtp_argmax_token_prob(ctx, &id_next, &prob)) {
            // GPU single-pass online-softmax argmax_prob returned {id, p_max} in 8 bytes!
        } else if (!use_p_min && llama_get_mtp_argmax_token(ctx, &id_next)) {
            // GPU argmax already returned the exact top-1 token without 1 MB logits D2H copy.
        } else {
            id_next = common_sampler_sample_speculative(smpl, ctx, 0, prob_ptr);
        }

        if (use_p_min) {
            cum_prob *= prob;
            // On sparse MoEs (E >= 32), each extra draft token adds ~3-4 unique active experts
            // per layer, so prune based on cumulative survival probability P_k = prod_{j<=k} p_j.
            if (i > 0 && (prob < p_min || (is_sparse_moe && cum_prob < p_min))) {
                break;
            }
        }

        drafts.push_back(id_next);

        if (i + 1 >= n_draft) {
            break;
        }

        const float * emb = llama_get_embeddings_ith(ctx, 0);
        if (!emb) {
            break;
        }

        // Keep a stable copy because later decode steps reuse ctx->embd storage.
        memcpy(last.embd.data(), emb, n_embd * sizeof(float));
        if (!llama_set_draft_input_hidden_state_copy(ctx, last.embd.data(), last.embd.size())) {
            break;
        }

        current_input_id = id_next;
        current_n_past++;

        if (use_p_min && (prob < p_min || (is_sparse_moe && cum_prob < p_min))) {
            break;
        }
    }
    llama_batch_free(mtp_batch);
    llama_set_mtp_step_idx(ctx, 0);
    llama_set_mtp_n_heads(ctx, 0);
    llama_set_mtp_op_type(ctx, MTP_OP_NONE);

    // Purge the metadata for the draft tokens.
    // This prevents cache state corruption where two cells map to the same logical position.
    // If the state contained in `last` had a valid token id and probability, it means that we
    // have previously run an "accept" batch, where the token sampled from the main model was included.
    // Even in that case, the token at `n_past` is already committed and must remain in the KV cache,
    // so we only discard the speculative tail starting at `n_past + 1`.
    if (n_decode > 0) {
        llama_kv_cache_seq_rm(ctx, seq_id, n_past + 1, n_past + n_decode + 2);
    }

    return drafts;
}

void common_speculative_mtp_save_prompt_hidden_checkpoint(
        common_speculative * spec,
        llama_seq_id seq_id,
        llama_pos pos) {
    auto * mtp_st = common_speculative_get_mtp_state(spec);
    if (mtp_st == nullptr || pos < 0) {
        return;
    }
    const auto pos_it = mtp_st->target_hidden_pos_by_seq.find(seq_id);
    const auto hid_it = mtp_st->target_hidden_by_seq.find(seq_id);
    if (pos_it == mtp_st->target_hidden_pos_by_seq.end() ||
        hid_it == mtp_st->target_hidden_by_seq.end() ||
        (int) hid_it->second.size() != mtp_st->n_embd) {
        return;
    }
    if (pos_it->second == pos) {
        auto & ckpts = mtp_st->prompt_hidden_ckpts_by_seq[seq_id];
        if (ckpts.size() >= 8u) {
            ckpts.clear();
        }
        ckpts[pos] = hid_it->second;
    }
}

bool common_speculative_mtp_copy_prefix(
        common_speculative * dst_spec,
        llama_seq_id dst_seq,
        const common_speculative * src_spec,
        llama_seq_id src_seq,
        llama_pos p_start,
        llama_pos p_end) {
    auto * dst_mtp = common_speculative_get_mtp_state(dst_spec);
    const auto * src_mtp = common_speculative_get_mtp_state(src_spec);
    if (dst_mtp == nullptr || src_mtp == nullptr ||
        dst_mtp->ctx_mtp == nullptr || dst_mtp->ctx_mtp != src_mtp->ctx_mtp ||
        dst_mtp->constant_draft_positions || p_end <= p_start) {
        return false;
    }
    llama_context * ctx_mtp = dst_mtp->ctx_mtp;
    if (llama_kv_cache_seq_pos_max(ctx_mtp, src_seq) < p_end - 1) {
        return false;
    }

    const std::vector<float> * donor_hidden = nullptr;
    const llama_pos target_pos = p_end - 1;
    const auto pos_it = src_mtp->target_hidden_pos_by_seq.find(src_seq);
    const auto hid_it = src_mtp->target_hidden_by_seq.find(src_seq);
    if (pos_it != src_mtp->target_hidden_pos_by_seq.end() &&
        pos_it->second == target_pos &&
        hid_it != src_mtp->target_hidden_by_seq.end() &&
        (int) hid_it->second.size() == dst_mtp->n_embd) {
        donor_hidden = &hid_it->second;
    } else {
        const auto ckpt_seq_it = src_mtp->prompt_hidden_ckpts_by_seq.find(src_seq);
        if (ckpt_seq_it != src_mtp->prompt_hidden_ckpts_by_seq.end()) {
            const auto ckpt_pos_it = ckpt_seq_it->second.find(target_pos);
            if (ckpt_pos_it != ckpt_seq_it->second.end() &&
                (int) ckpt_pos_it->second.size() == dst_mtp->n_embd) {
                donor_hidden = &ckpt_pos_it->second;
            }
        }
    }
    if (donor_hidden == nullptr) {
        return false;
    }

    llama_kv_cache_seq_rm(ctx_mtp, dst_seq, p_start, -1);
    if (p_start > 0) {
        llama_kv_cache_seq_cp(ctx_mtp, 0, dst_seq, 0, p_start);
    }
    llama_kv_cache_seq_cp(ctx_mtp, src_seq, dst_seq, p_start, p_end);
    dst_mtp->target_hidden_by_seq[dst_seq] = *donor_hidden;
    dst_mtp->target_hidden_pos_by_seq[dst_seq] = target_pos;
    dst_mtp->mtp_warmed_heads = src_mtp->mtp_warmed_heads;
    mtp_invalidate_cached_draft(*dst_mtp, dst_seq);
    return true;
}

int common_speculative_mtp_draft_batch(
        llama_context * ctx_tgt,
        std::vector<common_speculative_mtp_draft_item> & items) {
    if (items.size() < 2u || ctx_tgt == nullptr) {
        return 0;
    }

    // Group eligible standalone-MTP items by shared ctx_mtp.
    struct draft_slot_state {
        size_t item_idx = 0;
        common_speculative * spec = nullptr;
        common_speculative_state_mtp * state = nullptr;
        int n_draft = 0;
        float p_min = 0.0f;
        bool use_p_min = false;
        int32_t mtp_heads = 1;
        llama_pos n_past = 0;
        llama_seq_id seq_id = 0;
        llama_token cur_tok = LLAMA_TOKEN_NULL;
        llama_pos cur_pos = 0;
        float cum_prob = 1.0f;
        int start_depth = 0;
        int n_decode = 0;
        bool done = false;
        std::vector<float> cur_hidden;
        llama_tokens drafts;
    };

    std::vector<llama_context *> mtp_ctxs;
    std::vector<std::vector<size_t>> groups;
    for (size_t i = 0; i < items.size(); ++i) {
        auto & it = items[i];
        it.handled = false;
        if (it.spec == nullptr || it.params == nullptr || it.spec->impls.size() != 1u ||
            it.spec->impls[0]->type != COMMON_SPECULATIVE_TYPE_MTP ||
            (it.spec->tuner && it.spec->tuner->enabled)) {
            continue;
        }
        auto * mtp_st = common_speculative_get_mtp_state(it.spec);
        if (mtp_st == nullptr || mtp_st->ctx_mtp == nullptr || mtp_st->smpl == nullptr ||
            mtp_st->constant_draft_positions ||
            llama_model_is_openpangu(llama_get_model(mtp_st->ctx_mtp))) {
            continue;
        }
        size_t g_idx = mtp_ctxs.size();
        for (size_t g = 0; g < mtp_ctxs.size(); ++g) {
            if (mtp_ctxs[g] == mtp_st->ctx_mtp) {
                g_idx = g;
                break;
            }
        }
        if (g_idx == mtp_ctxs.size()) {
            mtp_ctxs.push_back(mtp_st->ctx_mtp);
            groups.emplace_back();
        }
        groups[g_idx].push_back(i);
    }

    int n_handled = 0;
    const llama_model * tgt_model = llama_get_model(ctx_tgt);
    const bool target_is_moe = tgt_model != nullptr && llama_model_largest_expert_component(tgt_model) > 0;
    const int32_t sparse_room = llama_flash_kv_sparse_page_room(ctx_tgt);
    static const int expert_aware_env = []() {
        const char * e = std::getenv("ESE_SPEC_EXPERT_AWARE");
        if (e == nullptr) return -1;
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
        return 1;
    }();
    const bool expert_aware_depth = expert_aware_env == 1 || (expert_aware_env < 0 && target_is_moe);

    for (size_t g = 0; g < mtp_ctxs.size(); ++g) {
        if (groups[g].size() < 2u) {
            continue;
        }
        llama_context * ctx_mtp = mtp_ctxs[g];
        const int n_embd = llama_mtp_state_n_embd(ctx_mtp);
        const int n_mtp_heads_model = std::max(1, llama_model_n_nextn_layer(llama_get_model(ctx_mtp)));
        const bool is_sparse_moe = llama_n_expert(llama_get_model(ctx_mtp)) >= 32;
        const int64_t t_batch_start = ggml_time_us();

        std::vector<draft_slot_state> st;
        st.reserve(groups[g].size());
        int global_max_draft = 0;

        for (size_t idx : groups[g]) {
            auto & it = items[idx];
            auto * spec = it.spec;
            auto * mtp_st = common_speculative_get_mtp_state(spec);
            spec->draft_temperature = it.sampling != nullptr ? it.sampling->temp : 0.0f;
            spec->draft_seed = it.sampling != nullptr ? it.sampling->seed : LLAMA_DEFAULT_SEED;
            spec->t_step_start_us = t_batch_start;
            spec->last_step_target_only = false;
            spec->curr_impl = nullptr;

            if (!common_speculative_ensure_sequence_hidden(spec, ctx_tgt, it.seq_id, it.draft_base_pos - 1)) {
                it.result = {};
                it.handled = true;
                ++n_handled;
                continue;
            }

            const auto runtime_stages = it.params->get_resolved_stages();
            const bool use_overrides = common_speculative_stage_chain_matches(runtime_stages, spec->configs);
            const auto & runtime_stage = use_overrides ? runtime_stages[0] : spec->configs[0].stage;
            common_params_speculative impl_params = common_speculative_get_runtime_params(
                spec->configs[0], *it.params, runtime_stage);

            if (sparse_room > 0) {
                const int max_draft_in_page = std::max(0, (int) sparse_room - 1);
                if (max_draft_in_page == 0) {
                    it.result = {};
                    it.handled = true;
                    ++n_handled;
                    continue;
                }
                if (impl_params.n_max > max_draft_in_page) {
                    impl_params.n_max = max_draft_in_page;
                }
            }
            if (expert_aware_depth && spec->ema_accept_steps >= 8u && spec->ema_accept_len >= 0.0 &&
                impl_params.n_max > 2) {
                const int adaptive_cap = std::max(
                    std::max(1, impl_params.n_min),
                    (int) std::ceil(spec->ema_accept_len * 1.5 + 1.5));
                if (adaptive_cap < impl_params.n_max) {
                    impl_params.n_max = adaptive_cap;
                }
            }

            if (impl_params.n_max <= 0) {
                mtp_invalidate_cached_draft(*mtp_st, it.seq_id);
                it.result = {};
                it.handled = true;
                ++n_handled;
                continue;
            }

            const llama_pos mtp_pos_max = llama_kv_cache_seq_pos_max(ctx_mtp, it.seq_id);
            const bool has_base = it.draft_base_pos >= 0;
            const llama_pos n_past = has_base ? it.draft_base_pos : (mtp_pos_max >= 0 ? mtp_pos_max + 1 : 0);
            const auto hid_it = mtp_st->target_hidden_by_seq.find(it.seq_id);
            if (hid_it == mtp_st->target_hidden_by_seq.end() || (int) hid_it->second.size() != n_embd) {
                it.result = {};
                it.handled = true;
                ++n_handled;
                continue;
            }

            mtp_st->mtp_heads_active = std::max<int32_t>(0, impl_params.mtp_heads);
            mtp_st->need_draft_prob = impl_params.p_min > 0.0f;

            draft_slot_state s;
            s.item_idx = idx;
            s.spec = spec;
            s.state = mtp_st;
            s.n_draft = impl_params.n_max;
            s.p_min = impl_params.p_min;
            s.use_p_min = impl_params.p_min > 0.0f;
            s.mtp_heads = impl_params.mtp_heads > 0
                ? std::max(1, std::min((int) impl_params.mtp_heads, n_mtp_heads_model))
                : n_mtp_heads_model;
            s.n_past = n_past;
            s.seq_id = it.seq_id;
            s.drafts.reserve(s.n_draft);

            auto & last = mtp_get_last_embd(*mtp_st, it.seq_id);
            if (last.last_id >= 0) {
                s.cum_prob = last.prob;
                if (s.use_p_min && last.prob < s.p_min) {
                    s.n_draft = 1;
                }
                s.cur_tok = (llama_token) last.last_id;
                last.last_id = -1;
                s.drafts.push_back(s.cur_tok);
                s.cur_pos = n_past + 1;
                s.cur_hidden = last.embd;
                s.start_depth = 1;
                if ((int) s.drafts.size() >= s.n_draft) {
                    s.done = true;
                }
            } else {
                s.cur_tok = it.id_last;
                s.cur_pos = n_past;
                s.cur_hidden = hid_it->second;
                s.start_depth = 0;
            }

            if (!s.done && s.n_draft > global_max_draft) {
                global_max_draft = s.n_draft;
            }
            st.push_back(std::move(s));
        }

        if (!st.empty() && global_max_draft > 0) {
            const int32_t n_batch_mtp = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_mtp));
            const size_t max_chunk = (size_t) std::min<int32_t>(64, n_batch_mtp);
            llama_batch mtp_batch = llama_batch_init((int32_t) std::min(st.size(), max_chunk), 0, 1);
            std::vector<float> packed_hidden;
            std::vector<size_t> active;
            active.reserve(st.size());

            llama_set_mtp_argmax_only(ctx_mtp, true);
            llama_set_mtp_op_type(ctx_mtp, MTP_OP_DRAFT_GEN);

            for (int d = 0; d < global_max_draft; ++d) {
                active.clear();
                for (size_t k = 0; k < st.size(); ++k) {
                    if (!st[k].done && d >= st[k].start_depth && (int) st[k].drafts.size() < st[k].n_draft) {
                        active.push_back(k);
                    }
                }
                if (active.empty()) {
                    if (d == 0) {
                        continue;
                    }
                    break;
                }

                for (size_t c0 = 0; c0 < active.size(); c0 += max_chunk) {
                    const size_t c1 = std::min(active.size(), c0 + max_chunk);
                    const size_t cnt = c1 - c0;
                    mtp_batch.n_tokens = 0;
                    packed_hidden.clear();
                    packed_hidden.reserve(cnt * (size_t) n_embd);

                    int32_t heads = st[active[c0]].mtp_heads;
                    for (size_t a = c0; a < c1; ++a) {
                        const auto & s = st[active[a]];
                        common_batch_add(mtp_batch, s.cur_tok, s.cur_pos, { s.seq_id }, true);
                        packed_hidden.insert(packed_hidden.end(), s.cur_hidden.begin(), s.cur_hidden.end());
                    }

                    if (!llama_set_draft_input_hidden_state_copy(ctx_mtp, packed_hidden.data(), packed_hidden.size())) {
                        for (size_t a = c0; a < c1; ++a) st[active[a]].done = true;
                        continue;
                    }
                    llama_set_mtp_n_heads(ctx_mtp, heads);
                    llama_set_mtp_step_idx(ctx_mtp, std::min(d, heads - 1));
                    llama_set_mtp_op_type(ctx_mtp, MTP_OP_DRAFT_GEN);

                    if (llama_decode(ctx_mtp, mtp_batch) != 0) {
                        for (size_t a = c0; a < c1; ++a) st[active[a]].done = true;
                        continue;
                    }

                    for (size_t a = c0; a < c1; ++a) {
                        auto & s = st[active[a]];
                        const int32_t tok_i = (int32_t) (a - c0);
                        s.n_decode++;

                        llama_token id_next = -1;
                        float prob = 1.0f;
                        if (llama_get_mtp_argmax_token_prob_ith(ctx_mtp, tok_i, &id_next, &prob)) {
                            // GPU multi-row online-softmax argmax_prob
                        } else {
                            common_sampler_reset(s.state->smpl);
                            id_next = common_sampler_sample_speculative(
                                s.state->smpl, ctx_mtp, tok_i, s.use_p_min ? &prob : nullptr);
                        }

                        if (s.use_p_min) {
                            s.cum_prob *= prob;
                            if (d > 0 && (prob < s.p_min || (is_sparse_moe && s.cum_prob < s.p_min))) {
                                s.done = true;
                                continue;
                            }
                        }

                        s.drafts.push_back(id_next);

                        if ((int) s.drafts.size() >= s.n_draft ||
                            (s.use_p_min && (prob < s.p_min || (is_sparse_moe && s.cum_prob < s.p_min)))) {
                            s.done = true;
                            continue;
                        }

                        const float * emb = llama_get_embeddings_ith(ctx_mtp, tok_i);
                        if (emb == nullptr) {
                            s.done = true;
                            continue;
                        }
                        s.cur_hidden.assign(emb, emb + n_embd);
                        s.cur_tok = id_next;
                        s.cur_pos++;
                    }
                }
            }

            llama_batch_free(mtp_batch);
            llama_set_mtp_step_idx(ctx_mtp, 0);
            llama_set_mtp_n_heads(ctx_mtp, 0);
            llama_set_mtp_op_type(ctx_mtp, MTP_OP_NONE);
        }

        const int64_t t_batch_us = ggml_time_us() - t_batch_start;
        const int64_t per_slot_us = st.empty() ? 0 : (t_batch_us / (int64_t) st.size());
        for (auto & s : st) {
            if (s.n_decode > 0) {
                llama_kv_cache_seq_rm(ctx_mtp, s.seq_id, s.n_past + 1, s.n_past + s.n_decode + 2);
            }
            s.state->t_draft_us += per_slot_us;
            s.state->n_call_draft++;
            if (!s.drafts.empty()) {
                s.spec->curr_impl = s.state;
                s.state->n_gen_drafts++;
                s.state->n_gen_tokens += s.drafts.size();
                s.state->drafted_by_position.resize(std::max(s.state->drafted_by_position.size(), s.drafts.size()));
                s.state->accepted_by_position.resize(s.state->drafted_by_position.size());
                for (size_t di = 0; di < s.drafts.size(); ++di) {
                    s.state->drafted_by_position[di]++;
                }
            }
            auto & it = items[s.item_idx];
            it.result.tokens = std::move(s.drafts);
            it.result.type = it.result.tokens.empty() ? COMMON_SPECULATIVE_TYPE_NONE : COMMON_SPECULATIVE_TYPE_MTP;
            it.result.target_only = false;
            it.handled = true;
            ++n_handled;
        }
    }

    return n_handled;
}


int32_t mtp_update_kv_cache(struct llama_context * ctx, const llama_batch& batch, bool is_prompt_warmup, int32_t mtp_heads) {
    if (batch.n_tokens == 0) {
        return 0;
    }

    llama_seq_id seq_id    = batch.seq_id[0][0];
    llama_pos    start_pos = batch.pos[0];

    if (llama_kv_cache_seq_pos_max(ctx, seq_id) >= start_pos) {
        llama_kv_cache_seq_rm(ctx, seq_id, start_pos, -1);
    }

    LOG_DBG("[MTP-UPDATE|%s] Updating %d tokens for seq_id %d from pos %d...\n",
            is_prompt_warmup ? "PROMPT_WARMUP" : "GEN_ACCEPTED", batch.n_tokens, seq_id, (int)start_pos);

    // Warmup only updates MTP state and does not need logits.
    // Accepted-token updates need only the final logit for the next draft.
    llama_batch mtp_batch = batch;
    for (int i = 0; i < mtp_batch.n_tokens; ++i) {
        mtp_batch.logits[i] = false;
    }
    if (!is_prompt_warmup) {
        mtp_batch.logits[mtp_batch.n_tokens-1] = true;
    }
    if (is_prompt_warmup) {
        llama_set_mtp_n_heads(ctx, mtp_heads);
        llama_set_mtp_step_idx(ctx, 0);
        llama_set_mtp_op_type(ctx, MTP_OP_WARMUP);
    } else {
        llama_set_mtp_n_heads(ctx, mtp_heads);
        llama_set_mtp_step_idx(ctx, 0);
        llama_set_mtp_op_type(ctx, MTP_OP_UPDATE_ACCEPTED);
    }

    const int32_t ret = llama_decode(ctx, mtp_batch);
    llama_set_mtp_step_idx(ctx, 0);
    llama_set_mtp_n_heads(ctx, 0);
    llama_set_mtp_op_type(ctx, MTP_OP_NONE);
    return ret;
}

common_speculative_round_result common_speculative_run_round(
        common_speculative * spec,
        llama_model * model,
        llama_context * ctx,
        common_sampler * sampler,
        llama_context * ctx_guidance,
        common_params_speculative params,
        const common_params_sampling & sparams,
        llama_seq_id seq_id,
        llama_pos n_past,
        int n_predict_budget,
        bool have_carry,
        const llama_tokens & draft_history,
        llama_token carry_token) {
    common_speculative_round_result result;

    if (spec == nullptr || n_predict_budget == 1) {
        return result;
    }

    if (auto * fs_state = common_speculative_get_fusespec_state(spec); fs_state != nullptr && fs_state->ready) {
        return common_speculative_run_round_fusespec(
                spec, fs_state, model, ctx, sampler, ctx_guidance,
                params, sparams, seq_id, n_past, n_predict_budget,
                have_carry, carry_token);
    }

    const int n_ctx = llama_n_ctx(ctx);
    const int n_batch = llama_n_batch(ctx);
    int max_usable_draft = params.get_max_stage_n_max();
    if (max_usable_draft <= 0) {
        max_usable_draft = params.n_max;
    }
    const int configured_n_max = common_speculative_get_configured_n_max(spec);
    if (configured_n_max > 0) {
        max_usable_draft = std::min(max_usable_draft, configured_n_max);
    }
    if (n_predict_budget >= 0) {
        max_usable_draft = std::min(max_usable_draft, n_predict_budget - 2);
    }
    max_usable_draft = std::min(max_usable_draft, n_ctx - (int) n_past - 2);
    max_usable_draft = std::min(max_usable_draft, n_batch - 1);

    // A normal speculative round needs room for the sampled token, at least one
    // draft position, and the verification carry.
    if (max_usable_draft <= 0) {
        return result;
    }

    params.n_max = std::max(0, max_usable_draft);
    params.n_min = std::min(std::max(0, params.n_min), params.n_max);
    for (auto & stage : params.stages) {
        if (stage.has_n_max_override()) {
            stage.n_max = std::min(stage.n_max, params.n_max);
        }
        if (stage.has_n_min_override()) {
            const int stage_max = stage.has_n_max_override() ? stage.n_max : params.n_max;
            stage.n_min = std::min(stage.n_min, stage_max);
        }
    }

    result.attempted = true;
    result.sampled_before_from_carry = have_carry;
    if (have_carry) {
        result.sampled_before = carry_token;
    } else {
        result.sampled_before = common_sampler_sample_legacy(sampler, ctx, ctx_guidance);
        common_sampler_accept(sampler, ctx, result.sampled_before, true);
    }
    result.sampled_before_ready = true;

    if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
        bool has_mtp_stage = false;
        bool need_prob = false;
        for (const auto & stage : params.stages) {
            if (stage.type == COMMON_SPECULATIVE_TYPE_MTP) {
                has_mtp_stage = true;
                const float eff_p_min = stage.has_p_min_override() ? stage.p_min : params.p_min;
                need_prob = need_prob || eff_p_min > 0.0f;
            }
        }
        mtp_state->need_draft_prob = has_mtp_stage ? need_prob : (params.p_min > 0.0f);
    }

    auto draft_result = common_speculative_draft_ex(
        spec,
        ctx,
        params,
        draft_history,
        result.sampled_before,
        n_past,
        seq_id,
        &sparams);
    auto & draft = draft_result.tokens;
    auto & proposal_dists = draft_result.proposal_dists;
    const int min_usable_draft = params.get_min_usable_stage_n_min();
    if ((int) draft.size() < min_usable_draft || (draft.empty() && !draft_result.target_only)) {
        return result;
    }

    if (!proposal_dists.empty() && proposal_dists.size() != draft.size()) {
        result.failed = true;
        result.error = "DFlash2 proposal distribution count does not match draft";
        return result;
    }

    if (common_speculative_needs_checkpoint(model)) {
        if (!common_speculative_before_draft(
                spec,
                model,
                ctx,
                sampler,
                sparams,
                seq_id,
                n_past,
                result.sampled_before,
                (int) draft.size() + 1,
                params.spec_ckpt_mode)) {
            draft.clear();
        }
    }

    if (draft.empty() && !draft_result.target_only) {
        return result;
    }

    llama_batch verify_batch = llama_batch_init((int) draft.size() + 1, 0, 1);
    std::vector<int> verify_indices;
    verify_indices.reserve(draft.size() + 1);

    common_batch_add(verify_batch, result.sampled_before, n_past, { seq_id }, true);
    verify_indices.push_back(0);
    for (size_t i = 0; i < draft.size(); ++i) {
        common_batch_add(verify_batch, draft[i], n_past + 1 + (llama_pos) i, { seq_id }, true);
        verify_indices.push_back((int) i + 1);
    }

    if (llama_decode(ctx, verify_batch) != 0) {
        if (spec != nullptr) {
            spec->checkpoint.clear();
        }
        llama_batch_free(verify_batch);
        result.failed = true;
        result.error = "speculative verify decode failed";
        return result;
    }
    std::vector<llama_token> ids;
    try {
        ids = proposal_dists.empty()
            ? common_sampler_sample_and_accept_n(sampler, ctx, verify_indices, draft)
            : common_sampler_sample_and_accept_n(sampler, ctx, verify_indices, draft, proposal_dists);
    } catch (const std::exception & e) {
        if (spec != nullptr) {
            spec->checkpoint.clear();
        }
        llama_batch_free(verify_batch);
        result.failed = true;
        result.error = e.what();
        return result;
    }

    std::vector<int32_t> accepted_output_indices;
    if (!ids.empty()) {
        accepted_output_indices.assign(verify_indices.begin(), verify_indices.begin() + ids.size());
    }

    if (!ids.empty()) {
        if (!common_speculative_commit(
                spec,
                ctx,
                sampler,
                seq_id,
                result.sampled_before,
                ids,
                (int) draft.size(),
                n_past + 1,
                accepted_output_indices)) {
            llama_batch_free(verify_batch);
            result.failed = true;
            result.error = "speculative commit failed";
            return result;
        }
        result.ids = std::move(ids);
        result.used_speculative = true;
    }

    llama_batch_free(verify_batch);
    return result;
}
