#include "common.h"
#include "suffix-tree.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static common_speculative_stage_params make_stage(
        common_speculative_type type,
        int32_t n_max = -1,
        int32_t n_min = -1) {
    common_speculative_stage_params st;
    st.type = type;
    st.n_max = n_max;
    st.n_min = n_min;
    return st;
}

static bool parse_args(const std::vector<std::string> & args, gpt_params & params) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (const auto & a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    return gpt_params_parse((int) argv.size(), argv.data(), params);
}

static void test_chain_validation() {
    std::string err;

    // 1. Valid two-stage hybrid cascades: SAM (suffix) -> DFlash / DSpark / MTP / Draft
    {
        common_params_speculative p;
        p.model = "dummy-dflash.gguf";
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_DFLASH, 8, 0),
        };
        assert(common_speculative_validate_chain(p, &err));
        assert(p.has_composite_stage_chain());
        assert(p.has_dflash_family_stage());
        assert(p.uses_target_features());
        assert(p.needs_dft_model());
        assert(common_speculative_stage_chain_to_str(p) == "suffix -> dflash");
    }

    {
        common_params_speculative p;
        p.model = "dummy-dspark.gguf";
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_DSPARK, 4, 0),
        };
        assert(common_speculative_validate_chain(p, &err));
        assert(p.has_composite_stage_chain());
        assert(p.has_dflash_family_stage());
        assert(p.uses_target_features());
        assert(common_speculative_stage_chain_to_str(p) == "suffix -> dspark");
    }

    {
        common_params_speculative p;
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_MTP, 1, 0),
        };
        assert(common_speculative_validate_chain(p, &err));
        assert(p.has_composite_stage_chain());
        assert(!p.has_dflash_family_stage());
        assert(p.uses_target_features());
        assert(!p.needs_dft_model());
        assert(common_speculative_stage_chain_to_str(p) == "suffix -> mtp");
    }

    {
        common_params_speculative p;
        p.model = "dummy-draft.gguf";
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_DRAFT, 8, 0),
        };
        assert(common_speculative_validate_chain(p, &err));
        assert(p.has_composite_stage_chain());
        assert(!p.has_dflash_family_stage());
        assert(!p.uses_target_features());
        assert(common_speculative_stage_chain_to_str(p) == "suffix -> draft");
    }

    {
        common_params_speculative p;
        p.model = "dummy-dflash.gguf";
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, 16, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_DFLASH, 8, 0),
        };
        assert(common_speculative_validate_chain(p, &err));
        assert(common_speculative_stage_chain_to_str(p) == "ngram-mod -> dflash");
    }

    // 2. Invalid cascades must still fail validation
    {
        // Missing -md for dflash fallback
        common_params_speculative p;
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_DFLASH, 8, 0),
        };
        assert(!common_speculative_validate_chain(p, &err));
    }

    {
        // Non-self-spec first stage
        common_params_speculative p;
        p.model = "dummy-dflash.gguf";
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_DFLASH, 8, 0),
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
        };
        assert(!common_speculative_validate_chain(p, &err));
    }

    {
        // Two self-spec stages
        common_params_speculative p;
        p.stages = {
            make_stage(COMMON_SPECULATIVE_TYPE_SUFFIX, 6, 2),
            make_stage(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, 8, 2),
        };
        assert(!common_speculative_validate_chain(p, &err));
    }

    // 3. CLI parsing with canonical "sam" alias -> "dflash" and "mtp"
    {
        gpt_params gp;
        const bool ok = parse_args({
            "test-speculative-cascade",
            "--model-draft", "dummy-dflash.gguf",
            "--spec-type", "sam:n_max=6,n_min=2",
            "--spec-type", "dflash:n_max=8",
        }, gp);
        assert(ok);
        assert(gp.speculative.has_composite_stage_chain());
        assert(gp.speculative.has_dflash_family_stage());
        assert(common_speculative_stage_chain_to_str(gp.speculative) == "suffix -> dflash");
        const auto resolved = gp.speculative.get_resolved_stages();
        assert(resolved.size() == 2);
        assert(resolved[0].type == COMMON_SPECULATIVE_TYPE_SUFFIX);
        assert(resolved[0].n_max == 6 && resolved[0].n_min == 2);
        assert(resolved[1].type == COMMON_SPECULATIVE_TYPE_DFLASH);
        assert(resolved[1].n_max == 8);
    }

    {
        gpt_params gp;
        const bool ok = parse_args({
            "test-speculative-cascade",
            "--spec-type", "sam:n_max=6,n_min=2",
            "--spec-type", "mtp:n_max=1,p_min=0.0",
        }, gp);
        assert(ok);
        assert(gp.speculative.has_composite_stage_chain());
        assert(common_speculative_stage_chain_to_str(gp.speculative) == "suffix -> mtp");
    }

    // 4. Workspace-Prewarmed SAM alias (workspace=/path/to/repo)
    {
        gpt_params gp;
        const bool ok = parse_args({
            "test-speculative-cascade",
            "--spec-type", "sam:n_max=6,n_min=2,workspace=/tmp/ese_test_workspace",
        }, gp);
        assert(ok);
        assert(gp.speculative.type == COMMON_SPECULATIVE_TYPE_SUFFIX);
        assert(gp.speculative.suffix_corpus == "/tmp/ese_test_workspace");
        assert(gp.speculative.n_max == 6 && gp.speculative.n_min == 2);
    }

    std::cout << "PASS: speculative cascade chain validation & CLI parsing\n";
}

static void test_sam_stage1_hit_and_fallback() {
    common_suffix_tree sam(64);
    // Repeated structured pattern followed by novel tokens
    const std::vector<llama_token> history = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        101, 102, 103, 104, 105,
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        201, 202, 203, 204, 205,
        10, 20, 30, 40, 50,
    };
    sam.extend(history.data(), (int) history.size());

    // Strong match on [10, 20, 30, 40, 50] -> should speculate [60, 70, 80, 90, 100] (>= n_min=2)
    auto draft = sam.speculate(history.data(), (int) history.size(), /*max_spec=*/6, /*min_prob=*/0.1f, /*min_count=*/1, /*min_match_len=*/5);
    assert(draft.size() >= 5);
    assert(draft[0] == 60 && draft[1] == 70 && draft[2] == 80 && draft[3] == 90 && draft[4] == 100);

    // Novel tail -> empty draft (cleanly hands off to Stage 2 DFlash/MTP)
    const std::vector<llama_token> novel = { 901, 902, 903, 904, 905, 906 };
    sam.extend(novel.data(), (int) novel.size());
    std::vector<llama_token> full = history;
    full.insert(full.end(), novel.begin(), novel.end());
    auto empty_draft = sam.speculate(full.data(), (int) full.size(), /*max_spec=*/6, /*min_prob=*/0.1f, /*min_count=*/1, /*min_match_len=*/5);
    assert(empty_draft.empty());

    std::cout << "PASS: SAM Stage-1 match & clean fallback handoff\n";
}

static void test_sam_workspace_directory_prewarm() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "ese_test_sam_workspace_dir";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "src", ec);
    fs::create_directories(root / ".git", ec);
    fs::create_directories(root / "build", ec);

    {
        std::ofstream f(root / "src" / "engine.cpp");
        f << "ggml_cuda_gpu_expert_cache_stream_token_alpha_beta\n";
    }
    {
        std::ofstream f(root / ".git" / "config");
        f << "secret_git_only_token_never_ingested\n";
    }
    {
        std::ofstream f(root / "build" / "generated.cpp");
        f << "ignored_build_dir_token_never_ingested\n";
    }
    {
        std::ofstream f(root / "src" / "binary.cpp", std::ios::binary);
        const char raw[] = { 'b', 'i', 'n', '\0', 's', 'k', 'i', 'p', 'p', 'e', 'd' };
        f.write(raw, sizeof(raw));
    }

    // Simple byte-level tokenizer for deterministic unit testing
    auto byte_tokenize = [](const std::string & s) -> std::vector<llama_token> {
        std::vector<llama_token> out;
        out.reserve(s.size());
        for (unsigned char c : s) {
            out.push_back((llama_token) c + 100);
        }
        return out;
    };

    common_suffix_tree sam(64);
    assert(sam.load_corpus(root.string(), byte_tokenize));
    assert(sam.token_count() > 20);

    // Turn-1 query matching prefix of src/engine.cpp should speculate the remainder immediately!
    const auto q_ok = byte_tokenize("ggml_cuda_gpu_expert_");
    const auto d_ok = sam.speculate(q_ok.data(), (int) q_ok.size(), /*max_spec=*/8, /*min_prob=*/0.1f, /*min_count=*/1, /*min_match_len=*/5);
    const auto expected = byte_tokenize("cache_st");
    assert(d_ok.size() >= expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(d_ok[i] == expected[i]);
    }

    // Content inside .git/, build/, or NUL-containing binary file must NOT be ingested
    const auto q_git = byte_tokenize("secret_git_only_");
    assert(sam.speculate(q_git.data(), (int) q_git.size(), 6, 0.1f, 1, 5).empty());

    const auto q_bld = byte_tokenize("ignored_build_dir_");
    assert(sam.speculate(q_bld.data(), (int) q_bld.size(), 6, 0.1f, 1, 5).empty());

    fs::remove_all(root, ec);
    std::cout << "PASS: Workspace-prewarmed SAM recursive ingestion & Turn-1 drafting\n";
}

int main() {
    test_chain_validation();
    test_sam_stage1_hit_and_fallback();
    test_sam_workspace_directory_prewarm();
    return 0;
}
