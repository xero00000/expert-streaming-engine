#include "suffix-tree.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

common_suffix_tree::common_suffix_tree(int max_depth)
    : _max_depth(max_depth)
{
    clear();
}

common_suffix_tree::~common_suffix_tree() = default;

void common_suffix_tree::clear() {
    _tokens.clear();
    _states.clear();
    _edges.clear();
    _big_maps.clear();
    _states.push_back(sam_state{}); // state 0 = root (len=0, link=-1)
    _last = 0;
}

int32_t common_suffix_tree::_alloc_state(
        int32_t len, int32_t link, int32_t last_pos, int32_t prev_pos, uint32_t count) {
    const int32_t id = (int32_t) _states.size();
    sam_state st;
    st.len      = len;
    st.link     = link;
    st.last_pos = last_pos;
    st.prev_pos = prev_pos;
    st.count    = count;
    _states.push_back(st);
    return id;
}

int32_t common_suffix_tree::_find_edge(int32_t state, llama_token tok) const {
    const sam_state & st = _states[(size_t) state];
    if (st.map_idx >= 0) {
        const auto & m = _big_maps[(size_t) st.map_idx];
        auto it = m.find(tok);
        return it == m.end() ? -1 : it->second;
    }
    for (int32_t e = st.edge_head; e >= 0; e = _edges[(size_t) e].next_edge) {
        if (_edges[(size_t) e].tok == tok) {
            return _edges[(size_t) e].next;
        }
    }
    return -1;
}

void common_suffix_tree::_add_edge(int32_t state, llama_token tok, int32_t target) {
    sam_state & st = _states[(size_t) state];
    if (st.map_idx >= 0) {
        auto & m = _big_maps[(size_t) st.map_idx];
        auto [it, inserted] = m.emplace(tok, target);
        if (!inserted) {
            it->second = target;
        } else {
            if (st.edge_cnt < UINT16_MAX) st.edge_cnt++;
        }
        return;
    }

    if (st.edge_cnt >= k_small_edge_limit) {
        const int32_t midx = (int32_t) _big_maps.size();
        _big_maps.emplace_back();
        auto & m = _big_maps.back();
        m.reserve((size_t) st.edge_cnt + 8u);
        for (int32_t e = st.edge_head; e >= 0; e = _edges[(size_t) e].next_edge) {
            m.emplace(_edges[(size_t) e].tok, _edges[(size_t) e].next);
        }
        m[tok] = target;
        st.map_idx   = midx;
        st.edge_head = -1;
        st.edge_cnt  = (uint16_t) std::min<size_t>(m.size(), UINT16_MAX);
        return;
    }

    const int32_t eidx = (int32_t) _edges.size();
    _edges.push_back(sam_edge{ tok, target, st.edge_head });
    st.edge_head = eidx;
    st.edge_cnt++;
}

void common_suffix_tree::_set_edge(int32_t state, llama_token tok, int32_t target) {
    const sam_state & st = _states[(size_t) state];
    if (st.map_idx >= 0) {
        _big_maps[(size_t) st.map_idx][tok] = target;
        return;
    }
    for (int32_t e = st.edge_head; e >= 0; e = _edges[(size_t) e].next_edge) {
        if (_edges[(size_t) e].tok == tok) {
            _edges[(size_t) e].next = target;
            return;
        }
    }
}

void common_suffix_tree::_copy_edges(int32_t src_state, int32_t dst_state) {
    const int32_t src_map  = _states[(size_t) src_state].map_idx;
    const int32_t src_head = _states[(size_t) src_state].edge_head;
    const uint16_t src_cnt = _states[(size_t) src_state].edge_cnt;

    if (src_map >= 0) {
        const int32_t midx = (int32_t) _big_maps.size();
        _big_maps.push_back(_big_maps[(size_t) src_map]);
        _states[(size_t) dst_state].map_idx   = midx;
        _states[(size_t) dst_state].edge_head = -1;
        _states[(size_t) dst_state].edge_cnt  = src_cnt;
        return;
    }

    int32_t head = -1;
    uint16_t cnt = 0;
    for (int32_t e = src_head; e >= 0; e = _edges[(size_t) e].next_edge) {
        const llama_token tok = _edges[(size_t) e].tok;
        const int32_t     nxt = _edges[(size_t) e].next;
        const int32_t eidx = (int32_t) _edges.size();
        _edges.push_back(sam_edge{ tok, nxt, head });
        head = eidx;
        cnt++;
    }
    _states[(size_t) dst_state].edge_head = head;
    _states[(size_t) dst_state].edge_cnt  = cnt;
}

void common_suffix_tree::_extend_one(llama_token tok, int32_t pos) {
    const int32_t cur = _alloc_state(_states[(size_t) _last].len + 1, -1, pos, -1, 1u);
    int32_t p = _last;
    while (p != -1 && _find_edge(p, tok) == -1) {
        _add_edge(p, tok, cur);
        p = _states[(size_t) p].link;
    }
    if (p == -1) {
        _states[(size_t) cur].link = 0;
    } else {
        const int32_t q = _find_edge(p, tok);
        if (_states[(size_t) p].len + 1 == _states[(size_t) q].len) {
            _states[(size_t) cur].link = q;
        } else {
            const sam_state q_snap = _states[(size_t) q];
            const int32_t clone = _alloc_state(
                _states[(size_t) p].len + 1,
                q_snap.link,
                q_snap.last_pos,
                q_snap.prev_pos,
                q_snap.count);
            _copy_edges(q, clone);
            while (p != -1 && _find_edge(p, tok) == q) {
                _set_edge(p, tok, clone);
                p = _states[(size_t) p].link;
            }
            _states[(size_t) q].link   = clone;
            _states[(size_t) cur].link = clone;
        }
    }

    // Propagate occurrence count & recency (prev_pos, last_pos) up the suffix-link chain.
    // Bounded by k_max_link_prop to guarantee strict O(1) worst-case per token even on
    // pathological single-token repetitions while keeping the deepest matches exact.
    int32_t v = _states[(size_t) cur].link;
    for (int depth = 0; v > 0 && depth < k_max_link_prop; ++depth) {
        sam_state & vst = _states[(size_t) v];
        if (vst.last_pos != pos) {
            vst.prev_pos = vst.last_pos;
            vst.last_pos = pos;
        }
        vst.count++;
        v = vst.link;
    }

    _last = cur;
}

void common_suffix_tree::extend(const llama_token * tokens, int n_tokens) {
    if (tokens == nullptr || n_tokens <= 0) return;

    const size_t old_size = _tokens.size();
    const size_t new_size = old_size + (size_t) n_tokens;
    if (_tokens.capacity() < new_size) {
        _tokens.reserve(std::max(new_size, _tokens.capacity() * 2u));
    }
    if (_states.capacity() < new_size * 2u + 1u) {
        _states.reserve(std::max(new_size * 2u + 1u, _states.capacity() * 2u));
    }
    if (_edges.capacity() < new_size * 3u) {
        _edges.reserve(std::max(new_size * 3u, _edges.capacity() * 2u));
    }

    for (int i = 0; i < n_tokens; ++i) {
        const int32_t pos = (int32_t) _tokens.size();
        _tokens.push_back(tokens[i]);
        _extend_one(tokens[i], pos);
    }
}

std::vector<llama_token> common_suffix_tree::speculate(
        const llama_token * context, int n_context,
        int max_spec_tokens,
        float min_token_prob,
        int   min_match_count,
        int   min_match_len) const {

    std::vector<llama_token> best_draft;

    const int32_t n_hist = (int32_t) _tokens.size();
    if (n_hist <= 1 || context == nullptr || n_context <= 0 || max_spec_tokens <= 0) {
        return best_draft;
    }

    // Single linear O(n_context) walk through the Suffix Automaton to find the
    // exact longest matching suffix across the entire token history.
    int32_t u = 0;
    int32_t match_len = 0;
    for (int i = 0; i < n_context; ++i) {
        const llama_token tok = context[i];
        int32_t nxt = _find_edge(u, tok);
        while (u > 0 && nxt < 0) {
            u = _states[(size_t) u].link;
            match_len = _states[(size_t) u].len;
            nxt = _find_edge(u, tok);
        }
        if (nxt >= 0) {
            u = nxt;
            match_len++;
        } else {
            u = 0;
            match_len = 0;
        }
    }

    const int32_t tail_pos = n_hist - 1;
    const int32_t min_len  = std::max(1, min_match_len);

    auto valid_occ_pos = [tail_pos](const sam_state & st) -> int32_t {
        if (st.last_pos >= 0 && st.last_pos < tail_pos) return st.last_pos;
        if (st.prev_pos >= 0 && st.prev_pos < tail_pos) return st.prev_pos;
        return -1;
    };

    auto eff_hist_count = [tail_pos](const sam_state & st) -> uint32_t {
        uint32_t c = st.count;
        if (st.last_pos == tail_pos && c > 0u) {
            c -= 1u;
        }
        if (c == 0u && ((st.last_pos >= 0 && st.last_pos < tail_pos) || (st.prev_pos >= 0 && st.prev_pos < tail_pos))) {
            c = 1u;
        }
        return c;
    };

    float best_score = 0.0f;
    int32_t cand = u;
    int32_t cand_len = match_len;
    int evaluated = 0;
    constexpr int k_max_candidates = 12;

    while (cand > 0 && cand_len >= min_len && evaluated < k_max_candidates) {
        const sam_state & cst = _states[(size_t) cand];
        const int32_t occ = valid_occ_pos(cst);
        const uint32_t cnt = eff_hist_count(cst);

        if (occ >= 0 && (int) cnt >= min_match_count) {
            ++evaluated;
            const int draft_limit = std::min(max_spec_tokens, (int) cand_len + 8);
            std::vector<llama_token> draft;
            draft.reserve((size_t) draft_limit);

            float score = 0.0f;
            float prob  = 1.0f;
            int32_t cur = cand;
            int32_t cur_pos = occ;

            for (int step = 0; step < draft_limit; ++step) {
                const sam_state & st = _states[(size_t) cur];
                const uint32_t cur_cnt = eff_hist_count(st);

                // Fast path: unique historical match -> copy continuation directly from _tokens[].
                if (cur_cnt <= 1u) {
                    if (cur_pos < 0 || cur_pos + 1 >= n_hist) break;
                    const llama_token tok = _tokens[(size_t) (cur_pos + 1)];
                    if (prob < min_token_prob) break;
                    score += prob;
                    draft.push_back(tok);
                    cur_pos++;
                    const int32_t nxt = _find_edge(cur, tok);
                    if (nxt >= 0) {
                        cur = nxt;
                    } else {
                        // Continue linear copy along the unique historical occurrence
                        for (int k = step + 1; k < draft_limit && cur_pos + 1 < n_hist; ++k) {
                            score += prob;
                            draft.push_back(_tokens[(size_t) (++cur_pos)]);
                        }
                        break;
                    }
                    continue;
                }

                // Multi-occurrence state: pick highest-count continuation (breaking ties by recency).
                llama_token best_tok = -1;
                int32_t     best_nxt = -1;
                uint32_t    best_cnt = 0u;
                int32_t     best_pos = -1;
                uint64_t    sum_cnt  = 0u;

                auto consider_edge = [&](llama_token tok, int32_t nxt) {
                    if (nxt < 0) return;
                    const sam_state & nst = _states[(size_t) nxt];
                    const int32_t npos = (nst.last_pos >= 0 && nst.last_pos <= tail_pos)
                        ? (nst.last_pos == tail_pos && nst.prev_pos >= 0 ? nst.prev_pos : nst.last_pos)
                        : -1;
                    // Exclude a transition that only appeared as the live tail append itself
                    // (wait: a continuation ending at tail_pos IS a valid historical continuation
                    // of a prefix that ended at tail_pos - 1!).
                    const uint32_t ncnt = nst.count;
                    if (ncnt == 0u) return;
                    sum_cnt += ncnt;
                    if (ncnt > best_cnt || (ncnt == best_cnt && npos > best_pos)) {
                        best_cnt = ncnt;
                        best_tok = tok;
                        best_nxt = nxt;
                        best_pos = npos;
                    }
                };

                if (st.map_idx >= 0) {
                    for (const auto & kv : _big_maps[(size_t) st.map_idx]) {
                        consider_edge(kv.first, kv.second);
                    }
                } else {
                    for (int32_t e = st.edge_head; e >= 0; e = _edges[(size_t) e].next_edge) {
                        consider_edge(_edges[(size_t) e].tok, _edges[(size_t) e].next);
                    }
                }

                if (best_nxt < 0 || sum_cnt == 0u) break;

                const double denom = (double) std::max<uint64_t>(sum_cnt, (uint64_t) cur_cnt);
                prob *= (float) ((double) best_cnt / denom);
                if (prob < min_token_prob) break;

                score += prob;
                draft.push_back(best_tok);
                cur = best_nxt;
                cur_pos = valid_occ_pos(_states[(size_t) cur]);
            }

            if (score > best_score && !draft.empty()) {
                best_score = score;
                best_draft = std::move(draft);
                if (best_score >= (float) max_spec_tokens - 1e-4f) {
                    break; // Maximum possible score achieved on longest match
                }
            }
        }

        cand = cst.link;
        if (cand > 0) {
            cand_len = _states[(size_t) cand].len;
        }
    }

    return best_draft;
}

static void _extract_texts(const json & node, std::vector<std::string> & out) {
    if (node.is_string()) {
        const std::string s = node.get<std::string>();
        if (!s.empty()) out.push_back(s);
    } else if (node.is_array()) {
        for (const auto & item : node) {
            _extract_texts(item, out);
        }
    } else if (node.is_object()) {
        if (node.contains("content") && node["content"].is_string()) {
            const std::string s = node["content"].get<std::string>();
            if (!s.empty()) out.push_back(s);
        } else if (node.contains("messages")) {
            _extract_texts(node["messages"], out);
        }
    }
}

namespace {

constexpr size_t   SUFFIX_CORPUS_BINARY_CHUNK_TOKENS = 1u << 15;
constexpr uint64_t SUFFIX_CORPUS_MAX_TOKENS          = 16ull * 1024ull * 1024ull;

static bool suffix_corpus_check_limit(const std::string & path, size_t n_tokens) {
    if ((uint64_t) n_tokens <= SUFFIX_CORPUS_MAX_TOKENS) {
        return true;
    }

    LOG_ERR("load_corpus: refusing suffix corpus '%s' - token count %zu exceeds SAM limit %llu\n",
            path.c_str(),
            n_tokens,
            (unsigned long long) SUFFIX_CORPUS_MAX_TOKENS);
    return false;
}

static double suffix_elapsed_ms(const std::chrono::steady_clock::time_point & started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

static bool suffix_workspace_skip_dir(const std::string & name) {
    if (name.empty()) {
        return true;
    }
    if (name[0] == '.') {
        return true;
    }
    if (name == "node_modules" || name == "target" || name == "__pycache__" ||
            name == "dist" || name == "vendor" || name == "third_party" ||
            name == "build" || name.rfind("build_", 0) == 0 || name.rfind("build-", 0) == 0) {
        return true;
    }
    return false;
}

static bool suffix_workspace_allowed_file(const std::filesystem::path & p) {
    const std::string fname = p.filename().string();
    if (fname == "CMakeLists.txt" || fname == "Makefile" || fname == "Dockerfile" || fname == "Cargo.toml") {
        return true;
    }
    std::string ext = p.extension().string();
    for (char & ch : ext) {
        ch = (char) std::tolower((unsigned char) ch);
    }
    static const char * k_exts[] = {
        ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx",
        ".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".java",
        ".kt", ".cs", ".rb", ".php", ".swift", ".scala", ".lua", ".sh", ".bash",
        ".ps1", ".sql", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".cmake",
        ".html", ".css", ".scss", ".xml", ".proto", ".ini", ".cfg"
    };
    for (const char * k : k_exts) {
        if (ext == k) {
            return true;
        }
    }
    return false;
}

} // namespace

bool common_suffix_tree::load_corpus(
        const std::string & path,
        std::function<std::vector<llama_token>(const std::string &)> tokenize_fn) {

    const auto load_started = std::chrono::steady_clock::now();

    // Directory workspace mode: recursively pre-warm the SAM from source/config/doc files.
    {
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec) && !ec) {
            if (!tokenize_fn) {
                LOG_ERR("%s: workspace corpus directory requires a tokenizer (path: '%s')\n",
                        __func__, path.c_str());
                return false;
            }
            size_t max_bytes = 4u * 1024u * 1024u; // default 4 MiB workspace cap
            if (const char * env_mib = std::getenv("ESE_SAM_WORKSPACE_MAX_MIB")) {
                const long v = std::strtol(env_mib, nullptr, 10);
                if (v > 0 && v <= 64) {
                    max_bytes = (size_t) v * 1024u * 1024u;
                }
            }
            constexpr size_t k_max_single_file = 256u * 1024u;

            std::vector<std::filesystem::path> files;
            std::filesystem::recursive_directory_iterator it(
                    path, std::filesystem::directory_options::skip_permission_denied, ec);
            std::filesystem::recursive_directory_iterator end;
            while (!ec && it != end) {
                const auto & entry = *it;
                std::error_code entry_ec;
                if (entry.is_directory(entry_ec) && !entry_ec) {
                    if (suffix_workspace_skip_dir(entry.path().filename().string())) {
                        it.disable_recursion_pending();
                    }
                } else if (entry.is_regular_file(entry_ec) && !entry_ec) {
                    if (suffix_workspace_allowed_file(entry.path())) {
                        const auto sz = entry.file_size(entry_ec);
                        if (!entry_ec && sz > 0 && sz <= k_max_single_file) {
                            files.push_back(entry.path());
                        }
                    }
                }
                it.increment(ec);
            }
            std::sort(files.begin(), files.end());

            size_t ingested_files = 0;
            size_t ingested_bytes = 0;
            size_t total_tokens = 0;
            for (const auto & fp : files) {
                if (ingested_bytes >= max_bytes) {
                    break;
                }
                std::ifstream ifs(fp, std::ios::binary);
                if (!ifs.is_open()) {
                    continue;
                }
                std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (content.empty() || content.find('\0') != std::string::npos) {
                    continue;
                }
                if (ingested_bytes + content.size() > max_bytes) {
                    content.resize(max_bytes - ingested_bytes);
                }
                auto tokens = tokenize_fn(content);
                if (tokens.empty()) {
                    continue;
                }
                const size_t projected_tokens = total_tokens + tokens.size();
                if (!suffix_corpus_check_limit(path, projected_tokens)) {
                    break;
                }
                extend(tokens.data(), (int) tokens.size());
                total_tokens = projected_tokens;
                ingested_bytes += content.size();
                ++ingested_files;
            }

            if (total_tokens == 0) {
                LOG_WRN("%s: no text tokens extracted from workspace directory '%s'\n",
                        __func__, path.c_str());
                clear();
                return false;
            }
            LOG_INF("load_corpus: done loading suffix SAM workspace '%s' - %zu files (%.2f MiB), %zu tokens (%zu states) in %.1f ms\n",
                    path.c_str(), ingested_files, (double) ingested_bytes / (1024.0 * 1024.0),
                    total_tokens, _states.size(), suffix_elapsed_ms(load_started));
            return true;
        }
    }

    bool is_json = path.size() >= 5 &&
                   path.compare(path.size() - 5, 5, ".json") == 0;

    if (is_json) {
        if (!tokenize_fn) {
            LOG_ERR("%s: JSON corpus requires a tokenizer but none was provided (path: '%s')\n",
                    __func__, path.c_str());
            return false;
        }
        std::ifstream f(path);
        if (!f.is_open()) {
            LOG_ERR("%s: failed to open corpus file '%s'\n", __func__, path.c_str());
            return false;
        }
        json root;
        try {
            f >> root;
        } catch (const json::exception & e) {
            LOG_ERR("%s: JSON parse error in '%s': %s\n", __func__, path.c_str(), e.what());
            return false;
        }
        std::vector<std::string> texts;
        _extract_texts(root, texts);
        if (texts.empty()) {
            LOG_WRN("%s: no text content found in corpus '%s'\n", __func__, path.c_str());
            return false;
        }

        LOG_INF("load_corpus: loading suffix SAM JSON corpus '%s' (%zu texts)\n",
            path.c_str(), texts.size());

        size_t total_tokens = 0;

        for (size_t i = 0; i < texts.size(); ++i) {
            const auto & text = texts[i];
            auto tokens = tokenize_fn(text);
            if (!tokens.empty()) {
                const size_t projected_tokens = total_tokens + tokens.size();
                if (!suffix_corpus_check_limit(path, projected_tokens)) {
                    clear();
                    return false;
                }

                extend(tokens.data(), (int) tokens.size());
                total_tokens = projected_tokens;
            }
        }

        if (total_tokens == 0) {
            LOG_WRN("%s: no tokens were extracted from suffix corpus '%s'\n",
                    __func__, path.c_str());
            clear();
            return false;
        }

        LOG_INF("load_corpus: done loading suffix SAM JSON corpus '%s' - %zu texts, %zu tokens (%zu states) in %.1f ms\n",
            path.c_str(), texts.size(), total_tokens, _states.size(), suffix_elapsed_ms(load_started));
        return true;
    }

    // Binary format: raw int32 token IDs
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LOG_ERR("%s: failed to open corpus file '%s'\n", __func__, path.c_str());
        return false;
    }

    size_t total_tokens_est = 0;
    if (std::fseek(fp, 0, SEEK_END) == 0) {
        const long file_size = std::ftell(fp);
        if (file_size >= 0) {
            total_tokens_est = (size_t) file_size / sizeof(int32_t);
            if ((size_t) file_size % sizeof(int32_t) != 0) {
                LOG_WRN("%s: suffix corpus '%s' has %zu trailing bytes; ignoring the remainder\n",
                        __func__, path.c_str(), (size_t) file_size % sizeof(int32_t));
            }
        }
        std::rewind(fp);
    }

    if (total_tokens_est > 0 && !suffix_corpus_check_limit(path, total_tokens_est)) {
        std::fclose(fp);
        return false;
    }

    LOG_INF("load_corpus: loading suffix SAM binary corpus '%s' (%zu tokens)\n",
            path.c_str(), total_tokens_est);

    std::vector<int32_t> raw_tokens(SUFFIX_CORPUS_BINARY_CHUNK_TOKENS);
    std::vector<llama_token> tokens(SUFFIX_CORPUS_BINARY_CHUNK_TOKENS);

    size_t total_tokens = 0;

    while (true) {
        const size_t n_read = std::fread(raw_tokens.data(), sizeof(int32_t), raw_tokens.size(), fp);
        if (n_read == 0) {
            break;
        }

        const size_t projected_tokens = total_tokens + n_read;
        if (!suffix_corpus_check_limit(path, projected_tokens)) {
            std::fclose(fp);
            clear();
            return false;
        }

        for (size_t i = 0; i < n_read; ++i) {
            tokens[i] = raw_tokens[i];
        }

        extend(tokens.data(), (int) n_read);
        total_tokens = projected_tokens;
    }

    const bool read_error = std::ferror(fp) != 0;
    std::fclose(fp);

    if (read_error) {
        LOG_ERR("%s: read error while loading suffix corpus '%s'\n", __func__, path.c_str());
        clear();
        return false;
    }

    if (total_tokens == 0) {
        LOG_WRN("%s: suffix corpus file '%s' is empty\n", __func__, path.c_str());
        return false;
    }

    LOG_INF("load_corpus: done loading suffix SAM binary corpus '%s' - %zu tokens (%zu states) in %.1f ms\n",
            path.c_str(), total_tokens, _states.size(), suffix_elapsed_ms(load_started));
    return true;
}
