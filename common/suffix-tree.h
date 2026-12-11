#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

// Linear-time O(N) Suffix Automaton (SAM) for self-speculative suffix decoding.
//
// Replaces the O(N * max_depth) heap-allocating trie with a compact flat-array
// Suffix Automaton (<= 2N - 1 states, <= 3N - 4 transitions):
//   - O(1) amortized extend() and ~100x lower RAM at 1M context (~100 MiB vs >10 GiB)
//   - Unlimited match depth across the full token history (no 64-token truncation)
//   - Tracks occurrence counts plus both latest and previous end positions so
//     recency-weighted tie-breaking never self-matches the live tail
//
// Reference: "Suffix Decoding" (Saxena et al., 2024) — arXiv:2411.04975

class common_suffix_tree {
public:
    explicit common_suffix_tree(int max_depth = 64);
    ~common_suffix_tree();

    // Append tokens to the history and extend the Suffix Automaton online in O(n_tokens).
    void extend(const llama_token * tokens, int n_tokens);

    void clear();

    // Generate draft tokens by matching the longest historical suffix of context in O(n_context).
    std::vector<llama_token> speculate(
            const llama_token * context, int n_context,
            int max_spec_tokens,
            float min_token_prob  = 0.1f,
            int   min_match_count = 1,
            int   min_match_len   = 5) const;

    // Load an offline corpus or workspace directory to pre-warm the automaton before any request.
    // Supported formats: .json, .bin, or a source workspace directory (recursive walk)
    bool load_corpus(
            const std::string & path,
            std::function<std::vector<llama_token>(const std::string &)> tokenize_fn = {});

    int    max_depth()   const { return _max_depth; }
    int    token_count() const { return (int) _tokens.size(); }
    size_t state_count() const { return _states.size(); }

private:
    static constexpr uint16_t k_small_edge_limit = 8;
    static constexpr int      k_max_link_prop    = 64;

    struct sam_edge {
        llama_token tok;
        int32_t     next;
        int32_t     next_edge;
    };

    struct sam_state {
        int32_t  len       = 0;
        int32_t  link      = -1;
        int32_t  last_pos  = -1;
        int32_t  prev_pos  = -1;
        uint32_t count     = 0;
        int32_t  edge_head = -1;
        int32_t  map_idx   = -1;
        uint16_t edge_cnt  = 0;
    };

    int _max_depth;
    int32_t _last = 0;

    std::vector<llama_token> _tokens;
    std::vector<sam_state>   _states;
    std::vector<sam_edge>    _edges;
    std::vector<std::unordered_map<llama_token, int32_t>> _big_maps;

    int32_t _alloc_state(int32_t len, int32_t link, int32_t last_pos, int32_t prev_pos, uint32_t count);
    int32_t _find_edge(int32_t state, llama_token tok) const;
    void    _add_edge(int32_t state, llama_token tok, int32_t target);
    void    _set_edge(int32_t state, llama_token tok, int32_t target);
    void    _copy_edges(int32_t src_state, int32_t dst_state);
    void    _extend_one(llama_token tok, int32_t pos);
};
