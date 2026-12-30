#pragma warning(disable : 4996)
#include "server-context.h"
#include "server-common.h"
#include "server-chat.h"
#include "server-cors-proxy.h"
#include "chat.h"

#include "common.h"
#include "resource-planner.h"
#include "speculative.h"
#include "mtmd.h"
#include "sampling.h"
#include "llama.h"
#include "llama-vocab.h"
#include <fstream>
       

// mime type for sending response
#define MIMETYPE_JSON "application/json; charset=utf-8"

// Tee llama/ggml log output to --log-file (when set) and stderr. Gated on
// log_target_changed() so it's a no-op unless --log-file was passed (LOG_TARGET
// is non-null by default). The stdout/stderr guard mirrors LOG_TEE_IMPL and
// avoids doubled output when fopen() falls back to stderr.
static void llama_log_tee_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (text == nullptr) {
        return;
    }
    if (log_target_changed()) {
        FILE * tgt = LOG_TARGET;
        if (tgt != nullptr && tgt != stdout && tgt != stderr) {
            fprintf(tgt, "%s", text);
            fflush(tgt);
        }
    }
    fputs(text, stderr);
    fflush(stderr);
}


#ifndef NDEBUG
// crash the server in debug mode, otherwise send an http 500 error
#define CPPHTTPLIB_NO_EXCEPTIONS 1
#endif

#include <nlohmann/json.hpp>
#include "index.html.gz.hpp"
#include "index_llamacpp.html.gz.hpp"
#include "loading.html.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <set>
#include <map>
#include <mutex>
#include <thread>
#include <signal.h>
#include <memory>
#include <random>
#include <algorithm>
#include <src/llama-impl.h>
#ifdef SQLITE3_MODERN_CPP_SUPPORT
#include <sqlite_modern_cpp.h>

struct DatabaseHandle {
    sqlite::database db;

    DatabaseHandle(const std::string& path) : db(path) {
        db << "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY, data TEXT)";
        db << "CREATE TABLE IF NOT EXISTS templates (key TEXT PRIMARY KEY, data TEXT)";
        db << "CREATE TABLE IF NOT EXISTS names (key TEXT PRIMARY KEY, data TEXT)";
    }
};
#endif

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;
constexpr int HTTP_POLLING_SECONDS = 1;

bool server_verbose = false;
bool server_log_json = true;

static bool server_prompt_has_multimodal_data(const json & value) {
    if (value.is_object()) {
        if (value.contains("multimodal_data")) {
            return true;
        }
        for (const auto & item : value.items()) {
            if (server_prompt_has_multimodal_data(item.value())) {
                return true;
            }
        }
    } else if (value.is_array()) {
        for (const auto & item : value) {
            if (server_prompt_has_multimodal_data(item)) {
                return true;
            }
        }
    }
    return false;
}

static bool server_resource_plan_allows_multimodal(
        bool transient_managed,
        const std::string & plan_text) {
    if (!transient_managed) {
        return true;
    }
    const json plan = json::parse(plan_text, nullptr, false);
    if (plan.is_discarded() || !plan.contains("transient_policy")) {
        return false;
    }
    common_transient_policy policy = COMMON_TRANSIENT_POLICY_OFF;
    if (!common_parse_transient_policy(
            plan.at("transient_policy").get<std::string>(), policy)) {
        return false;
    }
    return policy == COMMON_TRANSIENT_POLICY_SHARED ||
        policy == COMMON_TRANSIENT_POLICY_MULTIMODAL_ONLY;
}

struct server_transient_prompt_guard {
    server_context & ctx;
    std::shared_ptr<server_transient_lease_group> group;
    bool handed_off = false;

    server_transient_prompt_guard(server_context & ctx, bool multimodal) : ctx(ctx) {
        if (!multimodal || !ctx.transient_enabled()) {
            return;
        }
        auto candidate = std::make_shared<server_transient_lease_group>();
        candidate->leases.reserve(1);
        std::string error;
        // A normal publish is prepared now so tokenization can use mmproj. It
        // is rolled back unless ownership is transferred into queued tasks;
        // successful inference commits it, avoiding restoration of stale MTP
        // cache state against a target context changed by the image request.
        const uint64_t lease = ctx.acquire_transient_on_owner(true, false, error);
        if (lease == 0) {
            throw std::runtime_error("multimodal residency is temporarily unavailable: " + error);
        }
        candidate->leases.push_back(lease);
        group = std::move(candidate);
    }

    void prepare_tasks(size_t count) {
        if (!group) return;
        if (count == 0) {
            throw std::runtime_error("multimodal request produced no inference tasks");
        }
        group->leases.reserve(count);
        while (group->leases.size() < count) {
            std::string error;
            const uint64_t lease = ctx.acquire_transient_on_owner(
                true, false, error);
            if (lease == 0) {
                throw std::runtime_error(
                    "failed to pin multimodal residency for inference task: " + error);
            }
            group->leases.push_back(lease);
        }
        group->remaining = count;
    }

    void attach_task(server_task & task) const noexcept {
        if (group) task.transient_lease_group = group;
    }

    void handoff() noexcept {
        handed_off = true;
    }

    ~server_transient_prompt_guard() {
        if (!group || handed_off) return;
        try {
            // Secondary leases are pins only. Drop them first, then roll back
            // the transaction-owning first lease because no task was queued.
            for (size_t i = group->leases.size(); i > 1; --i) {
                std::string error;
                if (!ctx.release_transient_on_owner(group->leases[i - 1], false, error)) {
                    SRV_ERR("failed to release unposted task pin: %s\n", error.c_str());
                }
            }
            if (!group->leases.empty()) {
                std::string error;
                if (!ctx.release_transient_on_owner(group->leases.front(), false, error)) {
                    SRV_ERR("failed to roll back unhanded prompt residency: %s\n", error.c_str());
                }
            }
        } catch (const std::exception & exception) {
            SRV_ERR("prompt residency owner-thread release threw: %s\n", exception.what());
        } catch (...) {
            SRV_ERR("%s\n", "prompt residency owner-thread release threw an unknown exception");
        }
    }
};


enum server_state {
    SERVER_STATE_LOADING_MODEL,  // Server is starting up, model not fully loaded yet
    SERVER_STATE_READY,          // Server is ready and model is loaded
    SERVER_STATE_ERROR           // An error occurred, load_model failed
};


static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
    case STOP_TYPE_EOS:   return "eos";
    case STOP_TYPE_WORD:  return "word";
    case STOP_TYPE_LIMIT: return "limit";
    default:              return "none";
    }
}


inline std::string get_model_name(std::string path)
{
    std::string filename = path.substr(path.find_last_of("/\\") + 1);
    return filename;
};


static json format_final_response_oaicompat(const json& request, json result, const std::string& completion_id, bool streaming = false) {
    bool stopped_word = result.count("stopped_word") != 0;
    bool stopped_eos = json_value(result, "stopped_eos", false);
    int num_tokens_predicted = json_value(result, "tokens_predicted", 0);
    int num_prompt_tokens = json_value(result, "tokens_evaluated", 0);
    std::string content = json_value(result, "content", std::string(""));

    std::string finish_reason = "length";
    if (stopped_word || stopped_eos) {
        finish_reason = "stop";
    }

    json choices =
        streaming ? json::array({ json{{"finish_reason", finish_reason},
                                        {"index", 0},
                                        {"delta", json::object()}} })
        : json::array({ json{{"finish_reason", finish_reason},
                              {"index", 0},
                              {"message", json{{"content", content},
                                               {"role", "assistant"}}}} });

    std::time_t t = std::time(0);

    json res = json{
        {"choices", choices},
        {"created", t},
        {"model",
            json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL))},
        {"object", streaming ? "chat.completion.chunk" : "chat.completion"},
        {"usage", json {
            {"completion_tokens", num_tokens_predicted},
            {"prompt_tokens",     num_prompt_tokens},
            {"total_tokens",      num_tokens_predicted + num_prompt_tokens}
        }},
        {"id", completion_id}
    };

    if (server_verbose) {
        res["__verbose"] = result;
    }

    if (result.contains("completion_probabilities")) {
        res["completion_probabilities"] = json_value(result, "completion_probabilities", json::array());
    }

    return res;
}

// return value is vector as there is one case where we might need to generate two responses
static std::vector<json> format_partial_response_oaicompat(server_task_result task_result, const std::string& completion_id) {
    json result = task_result.data;
    std::cout << result.dump(4) << std::endl;
    if (!result.contains("model") || !result.contains("oaicompat_token_ctr")) {
        return std::vector<json>({ result });
    }

    bool first = json_value(result, "oaicompat_token_ctr", 0) == 0;
    std::string modelname = json_value(result, "model", std::string(DEFAULT_OAICOMPAT_MODEL));

    bool stopped_word = json_value(result, "stopped_word", false);
    bool stopped_eos = json_value(result, "stopped_eos", false);
    bool stopped_limit = json_value(result, "stopped_limit", false);
    std::string content = json_value(result, "content", std::string(""));

    std::string finish_reason;
    if (stopped_word || stopped_eos) {
        finish_reason = "stop";
    }
    if (stopped_limit) {
        finish_reason = "length";
    }

    std::time_t t = std::time(0);

    json choices;

    if (!finish_reason.empty()) {
        choices = json::array({ json{{"finish_reason", finish_reason},
                                    {"index", 0},
                                    {"delta", json::object()}} });
    }
    else {
        if (first) {
            if (content.empty()) {
                choices = json::array({ json{{"finish_reason", nullptr},
                                            {"index", 0},
                                            {"delta", json{{"role", "assistant"}}}} });
            }
            else {
                // We have to send this as two updates to conform to openai behavior
                json initial_ret = json{ {"choices", json::array({json{
                                        {"finish_reason", nullptr},
                                        {"index", 0},
                                        {"delta", json{
                                            {"role", "assistant"}
                                        }}}})},
                            {"created", t},
                            {"id", completion_id},
                            {"model", modelname},
                            {"object", "chat.completion.chunk"} };

                json second_ret = json{
                            {"choices", json::array({json{{"finish_reason", nullptr},
                                                            {"index", 0},
                                                            {"delta", json{
                                                            {"content", content}}}
                                                            }})},
                            {"created", t},
                            {"id", completion_id},
                            {"model", modelname},
                            {"object", "chat.completion.chunk"} };

                return std::vector<json>({ initial_ret, second_ret });
            }
        }
        else {
            // Some idiosyncrasy in task processing logic makes several trailing calls
            // with empty content, we ignore these at the calee site.
            if (content.empty()) {
                return std::vector<json>({ json::object() });
            }

            choices = json::array({ json{
                {"finish_reason", nullptr},
                {"index", 0},
                {"delta",
                json{
                    {"content", content},
                }},
            } });
        }
    }

    json ret = json{
        {"choices", choices},
        {"created", t},
        {"id",      completion_id},
        {"model",   modelname},
        {"object",  "chat.completion.chunk"}
    };

    if (task_result.timings.prompt_n != -1) {
        ret.push_back({ "timings", task_result.timings.to_json() });
    }

    //
    if (!finish_reason.empty()) {
        int num_tokens_predicted = json_value(result, "tokens_predicted", 0);
        int num_prompt_tokens = json_value(result, "tokens_evaluated", 0);
        ret.push_back({ "usage", json {
            {"completion_tokens", num_tokens_predicted},
            {"prompt_tokens",     num_prompt_tokens},
            {"total_tokens",      num_tokens_predicted + num_prompt_tokens}
        } });
    }

    return std::vector<json>({ ret });
}


static json format_embeddings_response_oaicompat(const json& request, const json& embeddings, bool use_base64 = false) {
    json data = json::array();
    int32_t n_tokens = 0;
    int i = 0;
    for (const auto& elem : embeddings) {
        json embedding_obj;

        if (use_base64) {
            const auto& vec = json_value(elem, "embedding", json::array()).get<std::vector<float>>();
            const char* data_ptr = reinterpret_cast<const char*>(vec.data());
            size_t data_size = vec.size() * sizeof(float);
            embedding_obj = {
                {"embedding", base64::encode(data_ptr, data_size)},
                {"index", i++},
                {"object", "embedding"},
                {"encoding_format", "base64"}
            };
        }
        else {
            embedding_obj = {
                {"embedding", json_value(elem, "embedding", json::array())},
                {"index", i++},
                {"object", "embedding"}
            };
        }
        data.push_back(embedding_obj);
        n_tokens += json_value(elem, "tokens_evaluated", 0);
    }
    json res = json{
        {"model", json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL))},
        {"object", "list"},
        {"usage", json {
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"data", data}
    };

    return res;
}

static void log_server_request(const httplib::Request & req, const httplib::Response & res) {
    // skip GH copilot requests when using default port
    if (req.path == "/v1/health" || req.path == "/v1/completions") {
        return;
    }

    LOG_INFO("request", {
        {"remote_addr", req.remote_addr},
        {"remote_port", req.remote_port},
        {"status",      res.status},
        {"method",      req.method},
        {"path",        req.path},
        {"params",      req.params},
    });

    LOG_VERBOSE("request", {
        {"request",  req.body},
        {"response", res.body},
    });
}

// generator-like API for server responses, support pooling connection state and aggregating results
struct server_response_reader {
    std::unordered_set<int> id_tasks;
    server_context& ctx_server;
    size_t received_count = 0;
    bool cancelled = false;

    server_response_reader(server_context& ctx_server) : ctx_server(ctx_server) {}
    ~server_response_reader() noexcept {
        stop();
    }

    void post_tasks(std::vector<server_task>&& tasks) {       
        id_tasks = server_task::get_list_id(tasks);
        try {
            ctx_server.queue_results.add_waiting_tasks(tasks);
            ctx_server.queue_tasks.post(std::move(tasks));
        } catch (...) {
            ctx_server.queue_results.remove_waiting_task_ids(id_tasks);
            id_tasks.clear();
            throw;
        }
    }
    
    bool has_next() {
        return !cancelled && received_count < id_tasks.size();
    }

    // cancel-cascade fix: true only if one of THIS reader's tasks is on a
    // slot (the active decode). Used to gate llama_decode_stop() so a queued/
    // deferred task's disconnect cannot abort another task's active decode via
    // the process-global stop_internal_decode flag. Best-effort cross-thread
    // read (slots are not resized at runtime; same race class as the global).
    bool any_task_on_slot() const {
        for (const auto & slot : ctx_server.slots) {
            if (slot.is_processing() && id_tasks.count(slot.id_task)) return true;
        }
        return false;
    }

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    server_task_result_ptr next(const std::function<bool()>& should_stop) {
        while (true) {
            server_task_result_ptr result = ctx_server.queue_results.recv_with_timeout(id_tasks, HTTP_POLLING_SECONDS);
            if (result == nullptr) {
                if (!ctx_server.queue_results.is_running()) {
                    SRV_DBG("%s", "stopping response wait because the server is shutting down\n");
                    return nullptr;
                }
                // timeout, check stop condition
                if (should_stop()) {
                    SRV_DBG("%s", "stopping wait for next result due to should_stop condition\n");
                    return nullptr;
                }
            }
            else {
                if (result->is_error()) {
                    stop(); // cancel remaining tasks
                    SRV_DBG("%s", "received error result, stopping further processing\n");
                    return result;
                }
                if (result->is_stop()) {
                    received_count++;
                }
                return result;
            }
        }

        // should not reach here
    }

    struct batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error; // nullptr if no error
    };

    batch_response wait_for_all(const std::function<bool()>& should_stop) {
        batch_response batch_res;
        batch_res.results.resize(id_tasks.size());
        while (has_next()) {
            auto res = next(should_stop);
            if (res == nullptr) {
                batch_res.is_terminated = true;
                return batch_res;
            }
            if (res->error) {
                batch_res.error = std::move(res);
                return batch_res;
            }
            const size_t idx = res->get_index();
            GGML_ASSERT(idx < batch_res.results.size() && "index out of range");
            GGML_ASSERT(batch_res.results[idx] == nullptr && "duplicate result received");
            batch_res.results[idx] = std::move(res);
        }
        return batch_res;
    }

    void stop() noexcept {
        ctx_server.queue_results.remove_waiting_task_ids(id_tasks);
        if (has_next() && !cancelled) {
            // if tasks is not finished yet, cancel them
            cancelled = true;
            try {
                std::vector<server_task> cancel_tasks;
                cancel_tasks.reserve(id_tasks.size());
                for (const auto& id_task : id_tasks) {
                    SRV_WRN("cancel task, id_task = %d\n", id_task);
                    server_task task(SERVER_TASK_TYPE_CANCEL);
                    task.id_target = id_task;
                    ctx_server.queue_results.remove_waiting_task_id(id_task);
                    cancel_tasks.push_back(std::move(task));
                }
                // Push to the beginning of the queue, so it has highest priority.
                // Closed admission during shutdown is expected: after the HTTP
                // worker joins, owner-thread shutdown drains the original tasks
                // and any exact transient leases they carry.
                ctx_server.queue_tasks.post(std::move(cancel_tasks), true);
            } catch (const std::exception & exception) {
                SRV_DBG("failed to enqueue response cancellation: %s\n", exception.what());
            } catch (...) {
                SRV_DBG("%s", "failed to enqueue response cancellation\n");
            }
        }
        else {
            SRV_DBG("%s", "all tasks already finished, no need to cancel\n");
        }
    }
};

auto res_err = [](httplib::Response& res, json error_data) {
    json final_response{ {"error", error_data} };
    res.set_content(safe_json_to_str(final_response), MIMETYPE_JSON);
    res.status = json_value(error_data, "code", 500);
};

auto res_ok = [](httplib::Response& res, const json& data) {
    // Token probability candidates can contain incomplete UTF-8 byte pieces,
    // just as streamed tokens can. Use the established safe response encoder.
    res.set_content(safe_json_to_str(data), "application/json; charset=utf-8");
    res.status = 200;
};

std::function<void(int)> shutdown_handler;
std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

static void log_prompt(const gpt_params & params_base, const json & body) {
    if (params_base.minilog) {
        LOG_TEE("Prompt:\n%s\n", body.dump(4).c_str());
    }
}

static bool server_parse_resource_plan(
        const json & value,
        common_resource_plan & plan,
        std::string & error) {
    try {
        if (!value.is_object() || !value.at("devices").is_array()) {
            error = "resolved resource plan is not an object with devices";
            return false;
        }
        if (!common_parse_memory_policy(value.at("policy").get<std::string>(), plan.policy) ||
                !common_parse_resource_backend(value.at("backend").get<std::string>(), plan.backend) ||
                !common_parse_kv_quality(value.at("kv_quality").get<std::string>(), plan.kv_quality)) {
            error = "resolved resource plan contains an unknown policy, backend, or KV quality";
            return false;
        }
        plan.context = value.at("context").get<uint32_t>();
        plan.slots = value.at("slots").get<uint32_t>();
        plan.batch = value.at("batch").get<uint32_t>();
        plan.ubatch = value.at("ubatch").get<uint32_t>();
        plan.kv_native_sizing = value.value("kv_native_sizing",false);
        plan.ram_capacity_bytes = value.at("ram_capacity_bytes").get<uint64_t>();
        plan.ram_planned_bytes = value.at("ram_planned_bytes").get<uint64_t>();
        plan.host_graph_metadata_bytes = value.value("host_graph_metadata_bytes", uint64_t(0));
        plan.host_context_metadata_bytes = value.value("host_context_metadata_bytes", uint64_t(0));
        plan.host_graph_workspace_bytes = value.value("host_graph_workspace_bytes", uint64_t(0));
        plan.expert_ram_bytes = value.at("expert_ram_bytes").get<uint64_t>();
        plan.qwen4exp_ple_ram_bytes = value.value("qwen4exp_ple_ram_bytes", uint64_t(0));
        plan.aux_ram_bytes = value.at("aux_ram_bytes").get<uint64_t>();
        plan.io_staging_bytes = value.at("io_staging_bytes").get<uint64_t>();
        plan.transient_device = value.at("transient_device").get<int>();
        if (!common_parse_transient_policy(
                value.at("transient_policy").get<std::string>(),
                plan.transient_policy)) {
            error = "resolved resource plan contains an unknown transient policy";
            return false;
        }
        plan.transient_mtp_bytes = value.at("transient_mtp_bytes").get<uint64_t>();
        plan.transient_multimodal_bytes =
            value.at("transient_multimodal_bytes").get<uint64_t>();
        plan.transient_capacity_bytes = value.at("transient_capacity_bytes").get<uint64_t>();
        plan.expert_prefill_staging_enabled = value.at("expert_prefill_staging_enabled").get<bool>();
        plan.transient_swap = value.at("transient_swap").get<bool>();
        plan.draft_resident = value.at("draft_resident").get<bool>();
        plan.reason = value.at("reason").get<std::string>();
        plan.devices.clear();
        for (const auto & item : value.at("devices")) {
            plan.devices.push_back({
                item.at("id").get<int>(),
                item.at("capacity_bytes").get<uint64_t>(),
                item.at("reserve_bytes").get<uint64_t>(),
                item.at("dense_bytes").get<uint64_t>(),
                item.at("graph_bytes").get<uint64_t>(),
                item.at("kv_bytes").get<uint64_t>(),
                item.at("expert_cache_bytes").get<uint64_t>(),
                item.at("expert_prefill_staging_bytes").get<uint64_t>(),
                item.at("transient_bytes").get<uint64_t>(),
                item.at("planned_bytes").get<uint64_t>(),
                item.at("headroom_bytes").get<uint64_t>(),
            });
        }
        return true;
    } catch (const std::exception & exception) {
        error = std::string("cannot parse resolved resource plan: ") + exception.what();
        return false;
    }
}

static std::string render_memory_metrics(const json & memory) {
    std::stringstream out;
    const auto emit = [&](const char * name, const char * help, const json & row, const char * key, const std::string & labels) {
        if (!row.contains(key)) {
            return;
        }
        out << "# HELP llamacpp:" << name << " " << help << "\n"
            << "# TYPE llamacpp:" << name << " gauge\n"
            << "llamacpp:" << name << "{" << labels << "} " << row.at(key).get<double>() << "\n";
    };
    for (const auto & row : memory) {
        std::string labels = "name=\"" + row.value("name", std::string()) + "\"";
        emit("memory_model_bytes",   "Model memory bytes per buffer.",   row, "model",   labels);
        emit("memory_context_bytes", "Context memory bytes per buffer.", row, "context", labels);
        emit("memory_compute_bytes", "Compute memory bytes per buffer.", row, "compute", labels);
        emit("memory_mmproj_bytes",  "Multimodal projector bytes per buffer.", row, "mmproj", labels);
        emit("memory_device_total_bytes", "Total device memory bytes.", row, "total", labels);
        emit("memory_device_free_bytes",  "Free device memory bytes.",  row, "free",  labels);
    }
    return out.str();
}

int main(int argc, char ** argv) {
#if SERVER_VERBOSE != 1
    log_disable();
#endif
    // own arguments required by this example
    gpt_params params;

    if (!gpt_params_parse(argc, argv, params)) {
        gpt_params_print_usage(argc, argv, params);
        return 1;
    }

    // parse arguments from environment variables
    gpt_params_parse_from_env(params);

    // Tee llama/ggml logs to --log-file; installed before model load so that
    // load-time logs are captured too.
    llama_log_set(llama_log_tee_callback, nullptr);

    // Route common_log (SLT_*/SRV_*/QUE_*/RES_*/bare LOG_* slot+queue output) to
    // --log-file via its native file sink. The worker tees to stderr and file
    // (common/log.cpp), so this captures every common_log line in one call
    // instead of mirroring each macro. Share LOG_TARGET's already-opened FILE*
    // so there's a single handle on the file (a second fopen would truncate and
    // the two handles' writes would corrupt each other).
    if (log_target_changed()) {
        FILE * tgt = LOG_TARGET;
        if (tgt != nullptr && tgt != stdout && tgt != stderr) {
            common_log_set_file_ptr(common_log_main(), tgt);
        }
    }

    // TODO: not great to use extern vars
    server_log_json = params.log_json;
    server_verbose = params.verbosity > 0;


    // struct that contains llama context and inference
    server_context ctx_server;

    if (!params.system_prompt.empty()) {
        ctx_server.system_prompt_set(params.system_prompt);
    }

    if (params.model_alias == "unknown") {
        params.model_alias = params.model;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INFO("build info", {
        {"build",  LLAMA_BUILD_NUMBER},
        {"commit", LLAMA_COMMIT}
    });

    LOG_INFO("system info", {
        {"n_threads",       params.n_threads},
        {"n_threads_batch", params.n_threads_batch},
        {"total_threads",   std::thread::hardware_concurrency()},
        {"system_info",     llama_print_system_info()},
    });

    std::unique_ptr<httplib::Server> svr;
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    if (params.ssl_file_key != "" && params.ssl_file_cert != "") {
        LOG_INFO("Running with SSL", {{"key", params.ssl_file_key}, {"cert", params.ssl_file_cert}});
        svr.reset(
            new httplib::SSLServer(params.ssl_file_cert.c_str(), params.ssl_file_key.c_str())
        );
    } else {
        LOG_INFO("Running without SSL", {});
        svr.reset(new httplib::Server());
    }
#else
    svr.reset(new httplib::Server());
#endif

    std::atomic<server_state> state{SERVER_STATE_LOADING_MODEL};

    svr->set_default_headers({{"Server", "ik_llama.cpp"}});

    svr->set_logger(log_server_request);



    svr->set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        std::string message;
        try {
            std::rethrow_exception(std::move(ep));
        } catch (std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        json formatted_error = format_error_response(message, ERROR_TYPE_SERVER);
        LOG_ERROR("Got exception", formatted_error);
        res_err(res, formatted_error);
    });

    svr->set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.status == 404) {
            res_err(res, format_error_response("File Not Found", ERROR_TYPE_NOT_FOUND));
        }
        // for other error codes, we skip processing here because it's already done by res_err()
    });

    // set timeouts and change hostname and port
    svr->set_read_timeout (params.timeout_read);
    svr->set_write_timeout(params.timeout_write);

    if (!svr->bind_to_port(params.hostname, params.port)) {
        fprintf(stderr, "\ncouldn't bind to server socket: hostname=%s port=%d\n\n", params.hostname.c_str(), params.port);
        return 1;
    }

    std::unordered_map<std::string, std::string> log_data;

    log_data["hostname"] = params.hostname;
    log_data["port"]     = std::to_string(params.port);

    if (params.api_keys.size() == 1) {
        auto key = params.api_keys[0];
        log_data["api_key"] = "api_key: ****" + key.substr(std::max((int)(key.length() - 4), 0));
    } else if (params.api_keys.size() > 1) {
        log_data["api_key"] = "api_key: " + std::to_string(params.api_keys.size()) + " keys loaded";
    }

    // Necessary similarity of prompt for slot selection
    ctx_server.slot_prompt_similarity = params.slot_prompt_similarity;
    ctx_server.cache_ram_n_min = params.cache_ram_n_min;
    ctx_server.cache_ram_similarity = params.cache_ram_similarity;
#ifdef SQLITE3_MODERN_CPP_SUPPORT
    auto db_handle = std::make_shared<DatabaseHandle>(params.sql_save_file);
    bool sqlite_extension_loaded = false;
    if (!params.sqlite_zstd_ext_file.empty()) {
        auto* conn = db_handle->db.connection().get();
        sqlite3_enable_load_extension(conn, 1);
        char* errmsg = nullptr;
        const int rc = sqlite3_load_extension(
            conn,
            params.sqlite_zstd_ext_file.c_str(),
            nullptr,
            &errmsg
        );
        if(rc != SQLITE_OK) {
            const std::string err = errmsg ? errmsg : "Unknown extension error";
            sqlite3_free(errmsg);
            LOG_WARNING("Failed to load extension", {{"err", err}});
        }
        else {
            sqlite_extension_loaded = true;
        }
        sqlite3_enable_load_extension(conn, 0);
    }
#else
    auto db_handle = false;
#endif
    // load the model
    if (!ctx_server.load_model(params)) {
        state.store(SERVER_STATE_ERROR);
        return 1;
    } else {
        try {
            ctx_server.init();
        } catch (const std::exception & e) {
            LOG_ERROR("server init failed", {{"error", e.what()}});
            state.store(SERVER_STATE_ERROR);
            return 1;
        }
        state.store(SERVER_STATE_READY);
    }

    LOG_INFO("model loaded", {});

    const auto model_meta = ctx_server.model_meta();

    // print sample chat example to make it clear which template is used

    //    LOG_INFO("chat template", {
    //    {"chat_template", common_chat_templates_source(ctx_server.chat_templates.get())},
    //});

    //LOG_INFO("chat template", {
    //    {"chat_example", common_chat_format_example(ctx_server.chat_templates.get(), ctx_server.params_base.use_jinja, {}).c_str()
    //    },
    //        {"built_in",     params.chat_template.empty()},
    //    });
    //
    // Middlewares
    //

    auto middleware_validate_api_key = [&params](const httplib::Request & req, httplib::Response & res) {
        static const std::unordered_set<std::string> public_endpoints = {
            "/health",
            "/v1/health",
            "/models",
            "/v1/models",
            "/api/tags"
        };

        // If API key is not set, skip validation
        if (params.api_keys.empty()) {
            return true;
        }

        // If path is public or is static file, skip validation
        if (public_endpoints.find(req.path) != public_endpoints.end() || req.path == "/") {
            return true;
        }

        // Check for API key in the header
        auto auth_header = req.get_header_value("Authorization");

        std::string prefix = "Bearer ";
        if (auth_header.substr(0, prefix.size()) == prefix) {
            std::string received_api_key = auth_header.substr(prefix.size());
            if (std::find(params.api_keys.begin(), params.api_keys.end(), received_api_key) != params.api_keys.end()) {
                return true; // API key is valid
            }
        }

        auth_header = req.get_header_value("X-Api-Key");

        if (std::find(params.api_keys.begin(), params.api_keys.end(), auth_header) != params.api_keys.end()) {
            return true; // API key is valid
        }

        // API key is invalid or not provided
        res.status = 401;
        res.set_content(
            (json {
                {"error", {
                    {"message", "Invalid API Key"},
                    {"type", "authentication_error"},
                    {"code", 401}
                }}
            }).dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json; charset=utf-8"
        );
        LOG_WARNING("Unauthorized: Invalid API Key\n", {});
        return false;
    };

    auto middleware_server_state = [&state](const httplib::Request& req, httplib::Response& res) {
        server_state current_state = state.load();
        if (current_state == SERVER_STATE_LOADING_MODEL) {
            auto tmp = string_split<std::string>(req.path, '.');
            if (req.path == "/" || tmp.back() == "html") {
                res.set_content(reinterpret_cast<const char*>(loading_html), loading_html_len, "text/html; charset=utf-8");
                res.status = 503;
            }
            else if (req.path == "/models" || req.path == "/v1/models" || req.path == "/api/tags") {
                // allow the models endpoint to be accessed during loading
                return true;
            }
            else {
                res_err(res, format_error_response("Loading model", ERROR_TYPE_UNAVAILABLE));
            }
            return false;
        }
        return true;
    };

    // register server middlewares
    svr->set_pre_routing_handler([&middleware_validate_api_key, &middleware_server_state](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
        // If this is OPTIONS request, skip validation because browsers don't include Authorization header
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Credentials", "true");
            res.set_header("Access-Control-Allow-Methods", "GET, POST");
            res.set_header("Access-Control-Allow-Headers", "*");
            res.set_content("", "text/html"); // blank response, no data
            return httplib::Server::HandlerResponse::Handled; // skip further processing
        }
        if (!middleware_server_state(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_validate_api_key(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
        });

    //
    // Route handlers (or controllers)
    //

    const auto handle_health = [&](const httplib::Request & req, httplib::Response & res) {
        server_state current_state = state.load();
        switch (current_state) {
            case SERVER_STATE_READY:
                {
                    // request slots data using task queue
                    server_task task;
                    task.id   = ctx_server.queue_tasks.get_new_id();
                    task.type = SERVER_TASK_TYPE_METRICS;
                    task.id_target = -1;

                    ctx_server.queue_results.add_waiting_task_id(task.id);
                    ctx_server.queue_tasks.post(std::move(task));

                    // get the result
                    server_task_result result = ctx_server.queue_results.recv(task.id);
                    ctx_server.queue_results.remove_waiting_task_id(task.id);

                    const int n_idle_slots       = result.data.at("idle");
                    const int n_processing_slots = result.data.at("processing");

                    json health = {
                        {"status",           "ok"},
                        {"slots_idle",       n_idle_slots},
                        {"slots_processing", n_processing_slots}
                    };

                    res.status = 200; // HTTP OK
                    if (params.endpoint_slots && req.has_param("include_slots")) {
                        health["slots"] = result.data.at("slots");
                    }

                    if (n_idle_slots == 0) {
                        health["status"] = "no slot available";
                        if (req.has_param("fail_on_no_slot")) {
                            res.status = 503; // HTTP Service Unavailable
                        }
                    }

                    res.set_content(health.dump(), "application/json");

                    const char * hotswap_env = std::getenv("LLAMA_HOTSWAP_ENABLED");
                    if (hotswap_env) {
                        // WARNING: llama_reload_changed_tensors is NOT thread-safe with active inference.
                        // Best effort: only attempt the reload when no slot is processing (a request
                        // arriving between the metrics snapshot and the reload can still race it).
                        if (n_processing_slots > 0) {
                            LOG_INFO("hotswap: skipping tensor reload, slots are processing", {{"processing", n_processing_slots}});
                        } else if (llama_reload_changed_tensors(ctx_server.ctx)) {
                            // KV cache entries and cached prompts were computed with the
                            // previous weights; drop them so they cannot be reused.
                            ctx_server.kv_cache_clear();
                            for (auto & slot : ctx_server.slots) {
                                slot.cache_tokens.clear();
                            }
                            LOG_INFO("hotswap: tensors reloaded; KV cache and cached prompts cleared", {});
                        }
                    }

                    break;
                }
            case SERVER_STATE_LOADING_MODEL:
                {
                    res_err(res, format_error_response("Loading model", ERROR_TYPE_UNAVAILABLE));
                } break;
            case SERVER_STATE_ERROR:
                {
                    res_err(res, format_error_response("Model failed to load", ERROR_TYPE_SERVER));
                } break;
        }
    };

    const auto handle_slots = [&](const httplib::Request &, httplib::Response & res) {
        if (!params.endpoint_slots) {
            res_err(res, format_error_response("This server does not support slots endpoint.", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        // request slots data using task queue
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        // get the result
        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);

        res.set_content(result.data.at("slots").dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    const auto request_ese_resources = [&ctx_server](uint32_t kv_context = 0) {
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;
        if (kv_context != 0) task.data["kv_preparation_context"] = kv_context;

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));
        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);
        return result;
    };

    const auto handle_ese_resources = [&request_ese_resources](const httplib::Request &, httplib::Response & res) {
        // Resource internals are owned by the inference loop. Route the read
        // through its task queue so the HTTP worker never races graph/cache
        // mutation and the snapshot itself adds no device synchronization.
        server_task_result result = request_ese_resources();
        if (result.error) {
            res_err(res, result.data);
            return;
        }
        res_ok(res, result.data.at("resources"));
    };

    std::mutex ese_rebalance_mutex;
    const auto handle_ese_rebalance = [&ctx_server, &request_ese_resources, &ese_rebalance_mutex](
            const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> rebalance_lock(ese_rebalance_mutex);
        try {
            const std::string current_plan_text = ctx_server.resource_plan_json();
            if (current_plan_text.empty()) {
                res_err(res, format_error_response(
                    "runtime rebalance requires a resolved ESE resource plan",
                    ERROR_TYPE_NOT_SUPPORTED));
                return;
            }
            const json body = json::parse(req.body);
            if (!body.is_object() || !body.contains("dry_run") || !body["dry_run"].is_boolean()) {
                res_err(res, format_error_response(
                    "dry_run must be an explicit boolean",
                    ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            const bool dry_run = body["dry_run"].get<bool>();
            static const std::set<std::string> allowed = {
                "dry_run", "context", "expert_cache_bytes_per_device",
                "transient_policy",
            };
            for (const auto & item : body.items()) {
                if (allowed.count(item.key()) == 0) {
                    res_err(res, format_error_response(
                        "unknown rebalance field: " + item.key(),
                        ERROR_TYPE_INVALID_REQUEST));
                    return;
                }
            }

            common_resource_rebalance_request request;
            if (body.contains("context")) {
                if (!body["context"].is_number_unsigned() ||
                        body["context"].get<uint64_t>() == 0 ||
                        body["context"].get<uint64_t>() > UINT32_MAX) {
                    res_err(res, format_error_response(
                        "context must be an unsigned 32-bit token count",
                        ERROR_TYPE_INVALID_REQUEST));
                    return;
                }
                request.context = body["context"].get<uint32_t>();
            }
            if (body.contains("expert_cache_bytes_per_device")) {
                if (!body["expert_cache_bytes_per_device"].is_number_unsigned()) {
                    res_err(res, format_error_response(
                        "expert_cache_bytes_per_device must be an unsigned byte count",
                        ERROR_TYPE_INVALID_REQUEST));
                    return;
                }
                request.set_expert_cache_bytes_per_device = true;
                request.expert_cache_bytes_per_device =
                    body["expert_cache_bytes_per_device"].get<uint64_t>();
            }
            if (body.contains("transient_policy")) {
                if (!body["transient_policy"].is_string() ||
                        !common_parse_transient_policy(
                            body["transient_policy"].get<std::string>(),
                            request.transient_policy)) {
                    res_err(res, format_error_response(
                        "transient_policy must be one of shared, mtp-only, multimodal-only, or off",
                        ERROR_TYPE_INVALID_REQUEST));
                    return;
                }
                request.set_transient_policy = true;
            }

            const json current_json = json::parse(current_plan_text);
            common_resource_plan current;
            common_resource_plan target;
            std::string error;
            if (!server_parse_resource_plan(current_json,current,error)) {
                res_err(res,format_error_response(error,ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            if (current.kv_native_sizing) {
                const auto cp=common_context_params_to_llama(ctx_server.params_base);
                if (!common_resource_bind_native_cache_query(current,ctx_server.model,cp.idx_type_k,cp.mla_attn,cp.flash_attn)) {
                    res_err(res,format_error_response("cannot retain native cache sizing metadata",ERROR_TYPE_SERVER));
                    return;
                }
            }
            if (!common_resource_rebalance_target(current, request, target, error)) {
                res_err(res, format_error_response(error, ERROR_TYPE_INVALID_REQUEST));
                return;
            }

            server_task_result live = request_ese_resources(target.context != current.context ? target.context : 0);
            if (live.error) {
                res_err(res, live.data);
                return;
            }
            const json & resources = live.data.at("resources");
            const uint64_t used_cells = resources.at("kv").at("used_cells").get<uint64_t>();
            if (target.context < used_cells) {
                res_err(res, format_error_response(
                    "target context is smaller than the occupied KV cell count",
                    ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            const uint64_t max_context = resources.at("kv").at("max_capacity_tokens").get<uint64_t>();
            if (target.context > max_context) {
                res_err(res, format_error_response(
                    "target context exceeds the server's load-time KV maximum",
                    ERROR_TYPE_INVALID_REQUEST));
                return;
            }

            // Preparation peaks use realized live cache allocations rather
            // than trusting only the serialized policy. This covers legacy
            // slot mode and same-target repair requests whose physical cache
            // can legitimately differ from the plan being reconciled.
            common_resource_plan preparation_current = current;
            common_resource_plan preparation_target = target;
            for (auto & device : preparation_current.devices) {
                if (device.id < 0) {
                    continue;
                }
                const auto realized = std::find_if(
                    resources.at("devices").begin(),
                    resources.at("devices").end(),
                    [&device](const json & item) {
                        return item.value("id", -1) == device.id;
                    });
                if (realized == resources.at("devices").end()) {
                    res_err(res, format_error_response(
                        "live resource snapshot omitted an accelerator from the plan",
                        ERROR_TYPE_SERVER));
                    return;
                }
                const uint64_t allocated = realized->at("expert_cache")
                    .at("allocated_bytes").get<uint64_t>();
                if (device.planned_bytes < device.expert_cache_bytes ||
                        allocated > UINT64_MAX -
                            (device.planned_bytes - device.expert_cache_bytes)) {
                    res_err(res, format_error_response(
                        "realized expert-cache accounting overflows the current plan",
                        ERROR_TYPE_SERVER));
                    return;
                }
                device.planned_bytes =
                    device.planned_bytes - device.expert_cache_bytes + allocated;
                device.expert_cache_bytes = allocated;
                const uint64_t usable = device.capacity_bytes >= device.reserve_bytes
                    ? device.capacity_bytes - device.reserve_bytes : 0;
                device.headroom_bytes = device.planned_bytes <= usable
                    ? usable - device.planned_bytes : 0;

                // A KV-only transaction keeps the realized expert cache as-is;
                // mirror it into the accounting target so the peak counts the
                // live bytes without inventing an expert replacement.
                if (!request.set_expert_cache_bytes_per_device) {
                    auto target_device = std::find_if(
                        preparation_target.devices.begin(),
                        preparation_target.devices.end(),
                        [&device](const common_resource_device_plan & item) {
                            return item.id == device.id;
                        });
                    if (target_device == preparation_target.devices.end() ||
                            target_device->planned_bytes < target_device->expert_cache_bytes ||
                            allocated > UINT64_MAX -
                                (target_device->planned_bytes - target_device->expert_cache_bytes)) {
                        res_err(res, format_error_response(
                            "realized expert-cache accounting cannot be applied to the target plan",
                            ERROR_TYPE_SERVER));
                        return;
                    }
                    target_device->planned_bytes =
                        target_device->planned_bytes - target_device->expert_cache_bytes + allocated;
                    target_device->expert_cache_bytes = allocated;
                    const uint64_t target_usable =
                        target_device->capacity_bytes >= target_device->reserve_bytes
                        ? target_device->capacity_bytes - target_device->reserve_bytes : 0;
                    target_device->headroom_bytes =
                        target_device->planned_bytes <= target_usable
                        ? target_usable - target_device->planned_bytes : 0;
                }
            }

            std::vector<common_resource_device_memory> tracked_memory;
            common_resource_host_memory tracked_host;
            for (const auto & device : preparation_current.devices) {
                if (device.id >= 0) tracked_memory.push_back({device.id, 0, 0});
            }
            for (const auto & pool : resources.at("memory_inventory").at("pools")) {
                if (pool.at("device_id").is_null()) {
                    res_err(res, format_error_response(
                        "tracked accelerator memory has no supported device mapping",
                        ERROR_TYPE_NOT_SUPPORTED));
                    return;
                }
                const int id = pool.at("device_id").get<int>();
                if (id < 0) {
                    uint64_t * total = nullptr;
                    switch (pool.at("category").get<int>()) {
                        case LLAMA_RESOURCE_MEMORY_WEIGHTS: total = &tracked_host.weights_bytes; break;
                        case LLAMA_RESOURCE_MEMORY_PLE_CACHE: total = &tracked_host.ple_cache_bytes; break;
                        case LLAMA_RESOURCE_MEMORY_GRAPH:
                        case LLAMA_RESOURCE_MEMORY_CHECKPOINT:
                        case LLAMA_RESOURCE_MEMORY_OUTPUT:
                        case LLAMA_RESOURCE_MEMORY_HOST_METADATA:
                        case LLAMA_RESOURCE_MEMORY_HOST_JOURNAL:
                        case LLAMA_RESOURCE_MEMORY_HANDOFF:
                        case LLAMA_RESOURCE_MEMORY_PLE_STAGING:
                            total = &tracked_host.fixed_bytes;
                            break;
                        default: break;
                    }
                    const uint64_t bytes = pool.at("bytes").get<uint64_t>();
                    if (total && bytes > UINT64_MAX - *total) {
                        res_err(res, format_error_response(
                            "tracked host memory overflows 64-bit accounting", ERROR_TYPE_SERVER));
                        return;
                    }
                    if (total) *total += bytes;
                    continue;
                }
                auto device = std::find_if(tracked_memory.begin(), tracked_memory.end(),
                        [id](const common_resource_device_memory & row) { return row.id == id; });
                if (device == tracked_memory.end()) {
                    res_err(res, format_error_response(
                        "tracked accelerator memory lies outside the resource plan",
                        ERROR_TYPE_SERVER));
                    return;
                }
                const int category = pool.at("category").get<int>();
                uint64_t * total = nullptr;
                switch (category) {
                    case LLAMA_RESOURCE_MEMORY_WEIGHTS:
                        total = &device->weights_bytes;
                        break;
                    case LLAMA_RESOURCE_MEMORY_GRAPH:
                    case LLAMA_RESOURCE_MEMORY_CUDA_POOL:
                    case LLAMA_RESOURCE_MEMORY_CHECKPOINT:
                    case LLAMA_RESOURCE_MEMORY_OUTPUT:
                    case LLAMA_RESOURCE_MEMORY_HANDOFF:
                        total = &device->fixed_bytes;
                        break;
                    default: break;
                }
                const uint64_t bytes = pool.at("bytes").get<uint64_t>();
                if (total && bytes > UINT64_MAX - *total) {
                    res_err(res, format_error_response(
                        "tracked accelerator memory overflows 64-bit accounting",
                        ERROR_TYPE_SERVER));
                    return;
                }
                if (total) *total += bytes;
            }
            if (!common_resource_reconcile_device_memory(
                        preparation_current, preparation_target, tracked_memory, error)) {
                res_err(res, format_error_response(error, ERROR_TYPE_SERVER));
                return;
            }

            if (current.transient_device >= 0 && resources.contains("transient")) {
                auto live_device = std::find_if(
                    preparation_current.devices.begin(), preparation_current.devices.end(),
                    [&current](const common_resource_device_plan & item) {
                        return item.id == current.transient_device;
                    });
                if (live_device == preparation_current.devices.end()) {
                    res_err(res, format_error_response(
                        "resource plan omitted its configured transient device",
                        ERROR_TYPE_SERVER));
                    return;
                }
                if (live_device->transient_bytes != current.transient_capacity_bytes) {
                    res_err(res, format_error_response(
                        "serialized transient capacity disagrees with its device plan",
                        ERROR_TYPE_SERVER));
                    return;
                }
                // Shared-mode requests can swap the resident owner after this
                // HTTP snapshot but before the owner-thread task runs. Keep the
                // stable configured capacity (max module bound) on both sides
                // instead of narrowing admission to the point-in-time owner.
            } else if (request.set_transient_policy &&
                    (target.transient_capacity_bytes != 0 ||
                     current.transient_mtp_bytes != 0 ||
                     current.transient_multimodal_bytes != 0)) {
                res_err(res, format_error_response(
                    "transient policy requires a configured runtime module manager",
                    ERROR_TYPE_NOT_SUPPORTED));
                return;
            }

            const bool transient_policy_change = current.transient_policy !=
                    target.transient_policy ||
                current.transient_capacity_bytes != target.transient_capacity_bytes;
            bool transient_manager_mismatch = false;
            if (request.set_transient_policy && resources.contains("transient")) {
                common_transient_policy live_policy = COMMON_TRANSIENT_POLICY_OFF;
                if (!common_parse_transient_policy(
                        resources.at("transient").at("policy").get<std::string>(),
                        live_policy)) {
                    res_err(res, format_error_response(
                        "live transient manager reported an unknown policy",
                        ERROR_TYPE_SERVER));
                    return;
                }
                transient_manager_mismatch = live_policy != target.transient_policy;
            }
            const bool transient_operation = request.set_transient_policy &&
                resources.contains("transient") &&
                (transient_policy_change || transient_manager_mismatch);

            common_resource_preparation_peak preparation_peak;
            common_resource_kv_preparation native_kv;
            std::map<int32_t, uint64_t> live_kv;
            for (const auto & pool : resources.at("memory_inventory").at("pools")) {
                if (pool.at("category").get<int>() != LLAMA_RESOURCE_MEMORY_KV) continue;
                const int32_t id = pool.at("device_id").get<int32_t>();
                const uint64_t bytes = pool.at("bytes").get<uint64_t>();
                if (bytes > UINT64_MAX-live_kv[id]) {
                    res_err(res, format_error_response("live KV storage overflows accounting", ERROR_TYPE_SERVER));
                    return;
                }
                live_kv[id] += bytes;
            }
            for (const auto & entry : live_kv) native_kv.current.push_back({entry.first, entry.second});
            if (target.context != current.context) {
                if (!resources.contains("kv_preparation") || resources.at("kv_preparation").is_null()) {
                    res_err(res, format_error_response("native KV replacement sizing is unavailable for this layout",
                        ERROR_TYPE_NOT_SUPPORTED));
                    return;
                }
                const auto & receipt = resources.at("kv_preparation");
                native_kv.host_metadata_bytes = receipt.at("host_metadata_bytes").get<uint64_t>();
                native_kv.host_staging_bytes = receipt.at("host_staging_bytes").get<uint64_t>();
                for (const auto & row : receipt.at("devices"))
                    native_kv.target.push_back({row.at("id").get<int32_t>(), row.at("kv_bytes").get<uint64_t>()});
            } else {
                native_kv.target = native_kv.current;
            }
            if (!common_resource_rebalance_preparation_peak(
                        preparation_current, preparation_target,
                        preparation_peak, error,
                        request.set_expert_cache_bytes_per_device,
                        transient_operation, &tracked_host, &native_kv)) {
                res_err(res, format_error_response(error, ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            const json preparation_peak_json = json::parse(
                    common_resource_preparation_peak_json(preparation_peak));
            json target_json = json::parse(common_resource_plan_json(target));
            if (dry_run) {
                res_ok(res, {
                    {"status", "validated"},
                    {"dry_run", true},
                    {"mutated", false},
                    {"validation_scope", "budget-occupancy-runtime-and-preparation-peak"},
                    {"safe_point", resources.at("safe_point")},
                    {"current_plan", current_json},
                    {"target_plan", target_json},
                    {"preparation_peak", preparation_peak_json},
                });
                return;
            }

            const bool context_change = current.context != target.context;
            bool expert_cache_change = false;
            for (size_t index = 0; index < current.devices.size(); ++index) {
                expert_cache_change |= current.devices[index].expert_cache_bytes !=
                    target.devices[index].expert_cache_bytes;
            }
            // An explicit same-plan expert target is a reconciliation request:
            // the owner thread must verify realized per-device allocations
            // (and an explicit zero must disable legacy slot mode) instead of
            // trusting only the serialized policy.
            const bool expert_cache_operation = expert_cache_change ||
                    request.set_expert_cache_bytes_per_device;
            if (!context_change && !expert_cache_operation && !transient_operation) {
                res_ok(res, {
                    {"status", "committed"},
                    {"dry_run", false},
                    {"mutated", false},
                    {"transaction", "prepare-migrate-commit"},
                    {"scope", "none"},
                    {"current_plan", current_json},
                });
                return;
            }

            const unsigned operation_count = unsigned(context_change) +
                unsigned(expert_cache_operation) + unsigned(transient_operation);
            std::string scope;
            if (operation_count == 3) scope = "kv-expert-and-transient";
            else if (context_change && expert_cache_operation) scope = "kv-and-expert";
            else if (context_change && transient_operation) scope = "kv-and-transient";
            else if (expert_cache_operation && transient_operation) scope = "expert-and-transient";
            else if (context_change) scope = "kv-only";
            else if (expert_cache_operation) scope = "expert-cache-only";
            else scope = "transient-only";

            if (!context_change && !expert_cache_change && !transient_policy_change) {
                // Same-target reconciliation repairs realized state without
                // manufacturing a logical-plan mutation.
                target.reason = current.reason;
            } else {
                target.reason = operation_count > 1
                    ? "idle-only atomic multi-pool resource replacement target"
                    : (transient_operation
                        ? "idle-only prepared transient-policy replacement target"
                        : (expert_cache_operation
                            ? "idle-only prepared expert-cache replacement target"
                            : "idle-only runtime KV rebalance target"));
            }
            target_json = json::parse(common_resource_plan_json(target));
            server_task task;
            task.id = ctx_server.queue_tasks.get_new_id();
            task.id_multi = -1;
            task.id_target = -1;
            task.type = SERVER_TASK_TYPE_RESOURCE_REBALANCE;
            json current_kv_storage = json::array();
            for (const auto & row : native_kv.current)
                current_kv_storage.push_back({{"id", row.device_id}, {"kv_bytes", row.kv_bytes}});
            json device_memory_limits = json::array();
            for (const auto & device : preparation_current.devices) {
                if (device.id >= 0) device_memory_limits.push_back({
                    {"id", device.id},
                    {"weights_bytes", device.dense_bytes},
                    {"fixed_bytes", device.graph_bytes},
                });
            }
            task.data = {
                {"target_context", target.context},
                {"target_expert_cache_bytes_per_device",
                    request.set_expert_cache_bytes_per_device
                        ? request.expert_cache_bytes_per_device : uint64_t(0)},
                {"target_transient_policy",
                    common_transient_policy_name(target.transient_policy)},
                {"replace_kv", context_change},
                {"replace_expert", expert_cache_operation},
                {"replace_transient", transient_operation},
                {"scope", scope},
                {"expected_previous_plan", current_plan_text},
                {"previous_plan", current_json},
                {"target_plan", target_json},
                {"device_memory_limits", std::move(device_memory_limits)},
                {"host_memory_limits", {
                    {"weights_bytes", preparation_peak.ram_host_weights_limit_bytes},
                    {"fixed_bytes", preparation_peak.ram_host_fixed_limit_bytes},
                    {"ple_cache_bytes", preparation_peak.ram_host_ple_cache_limit_bytes},
                }},
                {"kv_preparation", target.context != current.context ? resources.at("kv_preparation") : json(nullptr)},
                {"current_kv_storage", std::move(current_kv_storage)},
            };
            ctx_server.queue_results.add_waiting_task_id(task.id);
            ctx_server.queue_tasks.post(std::move(task));
            server_task_result result = ctx_server.queue_results.recv(task.id);
            ctx_server.queue_results.remove_waiting_task_id(task.id);
            if (result.error) {
                res_err(res, result.data);
                return;
            }
            result.data["previous_plan"] = current_json;
            result.data["preparation_peak"] = preparation_peak_json;
            res_ok(res, result.data);
        } catch (const std::exception & exception) {
            res_err(res, format_error_response(
                std::string("invalid rebalance request: ") + exception.what(),
                ERROR_TYPE_INVALID_REQUEST));
        }
    };

    const auto handle_metrics = [&](const httplib::Request &, httplib::Response & res) {
        if (!params.endpoint_metrics) {
            res_err(res, format_error_response("This server does not support metrics endpoint.", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        // request slots data using task queue
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;
        task.metrics_memory = true;
        task.data.push_back({{"reset_bucket", true}});

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        // get the result
        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);

        json data = result.data;

        const uint64_t n_prompt_tokens_processed = data.at("n_prompt_tokens_processed");
        const uint64_t t_prompt_processing       = data.at("t_prompt_processing");

        const uint64_t n_tokens_predicted  = data.at("n_tokens_predicted");
        const uint64_t t_tokens_generation = data.at("t_tokens_generation");

        const int32_t kv_cache_used_cells = data.at("kv_cache_used_cells");

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) data.at("n_prompt_tokens_processed_total")}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) data.at("t_prompt_processing_total") / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) data.at("n_tokens_predicted_total")}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) data.at("t_tokens_generation_total") / 1.e3}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  n_prompt_tokens_processed ? 1.e3 / t_prompt_processing * n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  n_tokens_predicted ? 1.e3 / t_tokens_generation * n_tokens_predicted : 0.}
            },{
                    {"name",  "kv_cache_usage_ratio"},
                    {"help",  "KV-cache usage. 1 means 100 percent usage."},
                    {"value",  1. * kv_cache_used_cells /
                        data.at("resources").at("kv").at("capacity_tokens").get<uint64_t>()}
            },{
                    {"name",  "kv_cache_tokens"},
                    {"help",  "KV-cache tokens."},
                    {"value",  (uint64_t) data.at("kv_cache_tokens_count")}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of request processing."},
                    {"value",  (uint64_t) data.at("processing")}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of request deferred."},
                    {"value",  (uint64_t) data.at("deferred")}
            }}}
        };

        if (data.contains("ese")) {
            const auto & ese = data.at("ese");
            auto & gauges = all_metrics_def["gauge"];
            gauges.push_back({{"name", "ese_rss_bytes"}, {"help", "Process resident host RAM in bytes."}, {"value", ese.at("process").at("rss_bytes")}});
            gauges.push_back({{"name", "ese_peak_rss_bytes"}, {"help", "Process peak host RSS (VmHWM) in bytes."}, {"value", ese.at("process").at("peak_rss_bytes")}});
            gauges.push_back({{"name", "ese_vram_used_bytes"}, {"help", "Active GPU VRAM used in bytes."}, {"value", ese.at("process").at("vram_used_bytes")}});
            gauges.push_back({{"name", "ese_pinned_host_bytes"}, {"help", "Pinned host RAM allocated by ESE in bytes."}, {"value", ese.at("process").at("pinned_host_bytes")}});
            gauges.push_back({{"name", "ese_expert_l1_hit_ratio"}, {"help", "GPU VRAM L1 expert cache hit ratio."}, {"value", ese.at("experts").at("l1_hit_ratio")}});
            gauges.push_back({{"name", "ese_expert_l2_hit_ratio"}, {"help", "Bounded Pinned RAM L2 expert cache hit ratio."}, {"value", ese.at("experts").at("l2_hit_ratio")}});
            gauges.push_back({{"name", "ese_expert_l3_dio_bytes"}, {"help", "NVMe L3 io_uring O_DIRECT bytes streamed."}, {"value", ese.at("experts").at("l3_dio_bytes")}});
            gauges.push_back({{"name", "ese_flash_kv_sparse_hit_ratio"}, {"help", "FlashKV sparse page cache hit ratio."}, {"value", ese.at("flash_kv").at("sparse_hit_ratio")}});
            gauges.push_back({{"name", "ese_radix_shared_cells"}, {"help", "Live Radix CoW shared physical KV cells."}, {"value", ese.at("radix").at("shared_cells")}});
            gauges.push_back({{"name", "ese_radix_saved_bytes"}, {"help", "KV memory bytes saved via live Radix CoW sharing."}, {"value", ese.at("radix").at("saved_bytes")}});
            gauges.push_back({{"name", "ese_radix_cow_tokens_saved"}, {"help", "Cumulative prompt tokens skipped via Radix CoW."}, {"value", ese.at("radix").at("cow_tokens_saved")}});
        }

        const std::string plan_json = ctx_server.resource_plan_json();
        if (!plan_json.empty()) {
            const json resource_plan = json::parse(plan_json);
            auto & gauges = all_metrics_def["gauge"];
            gauges.push_back({
                {"name", "resource_context_tokens"},
                {"help", "Context capacity selected by the global resource controller."},
                {"value", resource_plan.at("context")},
            });
            gauges.push_back({
                {"name", "resource_ram_planned_bytes"},
                {"help", "RAM bytes committed by the global resource plan."},
                {"value", resource_plan.at("ram_planned_bytes")},
            });
            gauges.push_back({
                {"name", "resource_transient_capacity_bytes"},
                {"help", "Shared transient-module capacity selected by the global resource controller."},
                {"value", resource_plan.at("transient_capacity_bytes")},
            });
            for (const auto & device : resource_plan.at("devices")) {
                const int device_id = device.at("id");
                const std::string device_name = device_id < 0 ? "host" : std::to_string(device_id);
                gauges.push_back({
                    {"name", "resource_device_" + device_name + "_headroom_bytes"},
                    {"help", "Uncommitted bytes above the configured reserve on this device."},
                    {"value", device.at("headroom_bytes")},
                });
            }
        }

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        prometheus << render_memory_metrics(data.at("memory"));

        const int64_t t_start = data.at("t_start");
        res.set_header("Process-Start-Time-Unix", std::to_string(t_start));

        res.set_content(prometheus.str(), "text/plain; version=0.0.4");
        res.status = 200; // HTTP OK
    };

    const auto handle_ese_telemetry = [&](const httplib::Request &, httplib::Response & res) {
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;
        task.metrics_memory = false;
        task.data.push_back({{"reset_bucket", false}});

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);
        if (result.error) {
            res_err(res, result.data);
            return;
        }
        const json & data = result.data;
        const uint64_t n_pp = data.value("n_prompt_tokens_processed_total", uint64_t(0));
        const uint64_t t_pp = data.value("t_prompt_processing_total", uint64_t(0));
        const uint64_t n_tg = data.value("n_tokens_predicted_total", uint64_t(0));
        const uint64_t t_tg = data.value("t_tokens_generation_total", uint64_t(0));
        json payload = data.contains("ese") ? data.at("ese") : json::object();
        payload["throughput"] = {
            {"prompt_tps",       t_pp > 0 ? (1.e3 * double(n_pp) / double(t_pp)) : 0.0},
            {"decode_tps",       t_tg > 0 ? (1.e3 * double(n_tg) / double(t_tg)) : 0.0},
            {"prompt_tokens",    n_pp},
            {"predicted_tokens", n_tg},
        };
        payload["counts"] = {
            {"idle",       data.value("idle", 0)},
            {"processing", data.value("processing", 0)},
            {"deferred",   data.value("deferred", 0)},
        };
        json slot_summary = json::array();
        if (data.contains("slots") && data.at("slots").is_array()) {
            for (const auto & s : data.at("slots")) {
                const uint64_t n_dec = s.contains("next_token") ? s.at("next_token").value("n_decoded", uint64_t(0)) : 0;
                const double t_gen   = s.value("t_token_generation", 0.0);
                const uint64_t d_tot = s.value("n_draft_total", uint64_t(0));
                const uint64_t d_acc = s.value("n_draft_accepted", uint64_t(0));
                slot_summary.push_back({
                    {"id",                  s.value("id", 0)},
                    {"state",               s.value("state", 0)},
                    {"n_past",              s.value("n_past", 0)},
                    {"n_prompt_tokens",     s.value("n_prompt_tokens", 0)},
                    {"n_prompt_cached",     s.value("n_prompt_tokens_cache", 0)},
                    {"radix_shared_tokens", s.value("radix_shared_tokens", 0)},
                    {"n_decoded",           n_dec},
                    {"tps",                 t_gen > 0.0 ? (1.e3 * double(n_dec) / t_gen) : 0.0},
                    {"spec_accept_ratio",   d_tot > 0 ? (double(d_acc) / double(d_tot)) : 0.0},
                });
            }
        }
        payload["slots"] = std::move(slot_summary);
        res.set_content(payload.dump(), "application/json; charset=utf-8");
        res.status = 200;
    };

    const auto handle_memory = [&](const httplib::Request &, httplib::Response & res) {
        if (!params.endpoint_memory) {
            res_err(res, format_error_response("This server does not support memory endpoint. Start it with `--memory`", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;
        task.metrics_memory = true;

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);

        res.set_content(json {
            { "n_layer", result.data.at("n_layer") },
            { "data",    result.data.at("memory")  },
        }.dump(), "application/json");
        res.status = 200;
    };

    const auto handle_slots_save = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_SAVE;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_restore = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_RESTORE;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_erase = [&ctx_server](const httplib::Request & /* req */, httplib::Response & res, int id_slot) {
        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_ERASE;
        task.data = {
            { "id_slot", id_slot },
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_save_gdn = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        if (params.slot_save_path.empty()) {
            res_err(res, format_error_response("--slot-save-path is required for save-gdn", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_SAVE_GDN;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_restore_gdn = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        if (params.slot_save_path.empty()) {
            res_err(res, format_error_response("--slot-save-path is required for restore-gdn", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_RESTORE_GDN;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_clear_gdn = [&ctx_server](const httplib::Request & /* req */, httplib::Response & res, int id_slot) {
        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_CLEAR_GDN;
        task.data = {
            { "id_slot", id_slot },
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_action = [&handle_slots_save, &handle_slots_restore, &handle_slots_erase,
                                      &handle_slots_save_gdn, &handle_slots_restore_gdn, &handle_slots_clear_gdn, &params](const httplib::Request & req, httplib::Response & res) {
        std::string id_slot_str = req.path_params.at("id_slot");
        int id_slot;

        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res_err(res, format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        std::string action = req.get_param_value("action");

        if (action == "save") {
            if (params.slot_save_path.empty()) {
                res_err(res, format_error_response("--slot-save-path is required for save", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            handle_slots_save(req, res, id_slot);
        } else if (action == "restore") {
            if (params.slot_save_path.empty()) {
                res_err(res, format_error_response("--slot-save-path is required for restore", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            handle_slots_restore(req, res, id_slot);
        } else if (action == "erase") {
            handle_slots_erase(req, res, id_slot);
        } else if (action == "save-gdn") {
            handle_slots_save_gdn(req, res, id_slot);
        } else if (action == "restore-gdn") {
            handle_slots_restore_gdn(req, res, id_slot);
        } else if (action == "clear-gdn") {
            handle_slots_clear_gdn(req, res, id_slot);
        } else {
            res_err(res, format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        }
    };

    const auto handle_props = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        std::string template_key = "tokenizer.chat_template", curr_tmpl;
        int32_t tlen = llama_model_meta_val_str(ctx_server.model, template_key.c_str(), nullptr, 0);
        if (tlen > 0) {
            std::vector<char> curr_tmpl_buf(tlen + 1, 0);
            if (llama_model_meta_val_str(ctx_server.model, template_key.c_str(), curr_tmpl_buf.data(), curr_tmpl_buf.size()) == tlen) {
                curr_tmpl = std::string(curr_tmpl_buf.data(), tlen);
            }
        }
        std::string tmpl_default = common_chat_templates_source(ctx_server.chat_params.tmpls.get(), "");
        std::string tmpl_tools = common_chat_templates_source(ctx_server.chat_params.tmpls.get(), "tool_use");
        const auto hybrid_guard_code = llama_get_expert_hybrid_guard_status(ctx_server.ctx);
        const char * hybrid_guard_status = hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_MONITORING ?
                "monitoring" : hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_DISABLED ?
                "disabled" : "revoked";
        const char * hybrid_guard_reason = hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_REVOKED_FALLBACK ?
                "forced-fallback" : hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_REVOKED_CPU_DRIFT ?
                "cpu-drift" : hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_REVOKED_UPLOAD_DRIFT ?
                "upload-drift" : hybrid_guard_code == LLAMA_EXPERT_HYBRID_GUARD_MONITORING ?
                "within-calibrated-bounds" : "not-active";

        const auto published_resources = ctx_server.published_resource_state();
        const bool allow_multimodal = server_resource_plan_allows_multimodal(
            ctx_server.transient_enabled(), published_resources.second);
        json data = {
            { "system_prompt",               ctx_server.system_prompt.c_str() },
            { "model_alias",                 ctx_server.params_base.model_alias },
            { "model_path",                  ctx_server.params_base.model},
            { "default_generation_settings", ctx_server.default_generation_settings_for_props },
            { "total_slots",                 ctx_server.params_base.n_parallel },
            { "model_name",                  get_model_name(ctx_server.params_base.model)},
            { "chat_template",               tmpl_default },
            { "chat_template_caps",      ctx_server.chat_template_caps },
            { "bos_token",                   common_token_to_piece(ctx_server.ctx, llama_token_bos(ctx_server.model), /* special= */ true)},
            { "eos_token",                   common_token_to_piece(ctx_server.ctx, llama_token_eos(ctx_server.model), /* special= */ true)},
            { "model_path",                  ctx_server.params_base.model },
            { "modalities",                  json {
                {"vision", ctx_server.chat_params.allow_image && allow_multimodal},
                {"audio",  ctx_server.chat_params.allow_audio && allow_multimodal},
            } },
            { "n_ctx",                       published_resources.first },
            { "n_ctx_max",                   ctx_server.n_ctx_max },
            { "cors_proxy_enabled",          ctx_server.params_base.webui_mcp_proxy},
            { "expert_hybrid_guard", json {
                { "status", hybrid_guard_status },
                { "reason", hybrid_guard_reason },
                { "gpu_route_positions", ctx_server.params_base.expert_hybrid_gpu_experts },
                { "cpu_ns_per_expert", ctx_server.params_base.expert_hybrid_cpu_ns_per_expert },
                { "upload_ns_per_expert", ctx_server.params_base.expert_hybrid_upload_ns_per_expert },
                { "maximum_drift_ppm", ctx_server.params_base.expert_hybrid_maximum_drift_ppm },
                { "minimum_cpu_calls", ctx_server.params_base.expert_hybrid_minimum_cpu_calls },
            } },

        };

        const std::string & plan_json = published_resources.second;
        if (!plan_json.empty()) {
            data["resource_plan"] = json::parse(plan_json);
        }

        if (ctx_server.params_base.use_jinja) {
            if (!tmpl_tools.empty()) {
                data["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res.set_content(data.dump(), "application/json; charset=utf-8");
    };

    const auto handle_props_simple = [&ctx_server](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
        int n_past = 0;
        int slot_id = 0;
        for (server_slot& slot : ctx_server.slots) {
            if (slot.n_past > n_past) {
                n_past = slot.n_past;
                slot_id = slot.id;
            }
        }
        const auto published_resources = ctx_server.published_resource_state();
        const bool allow_multimodal = server_resource_plan_allows_multimodal(
            ctx_server.transient_enabled(), published_resources.second);
        json data = {
            { "model_name",                  get_model_name(ctx_server.params_base.model)},
            { "model_path",                  ctx_server.params_base.model },
            { "modalities",                  json {
                {"vision", ctx_server.chat_params.allow_image && allow_multimodal},
                {"audio",  ctx_server.chat_params.allow_audio && allow_multimodal},
            } },
             { "n_ctx",                       published_resources.first },
             { "n_ctx_max",                   ctx_server.n_ctx_max }
        };
        res.set_content(data.dump(), "application/json; charset=utf-8");
    };


    // handle completion-like requests (completion, chat, infill)
    // we can optionally provide a custom format for partial results and final results
    const auto handle_completions_impl = [&ctx_server, &params](
        server_task_type type,
        json& data,
        const std::vector<raw_buffer>& files,
        const std::function<bool()>& is_connection_closed,
        httplib::Response& res,
        oaicompat_type oaicompat) -> void {
            GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

            const auto completion_id = gen_chatcmplid();
            // need to store the reader as a pointer, so that it won't be destroyed when the handle returns
            // use shared_ptr as it's shared between the chunked_content_provider() and on_complete()
            const auto rd = std::make_shared<server_response_reader>(ctx_server);

            try {
                std::vector<server_task> tasks;

                const auto& prompt = data.at("prompt");
                server_transient_prompt_guard transient_prompt(
                    ctx_server, !files.empty() || server_prompt_has_multimodal_data(prompt));

                // process prompt
                std::vector<server_tokens> inputs;

                if (oaicompat && ctx_server.mctx != nullptr) {
                    // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
                    inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
                }
                else {
                    // Everything else, including multimodal completions.
                    inputs = tokenize_input_prompts(llama_get_vocab(ctx_server.ctx), ctx_server.mctx, prompt, true, true);
                }
                tasks.reserve(inputs.size());
                transient_prompt.prepare_tasks(inputs.size());
                const std::string requested_model_name = json_value(data, "model", std::string());
                const std::string fallback_model_name = get_model_name(ctx_server.params_base.model);
                const std::string oaicompat_model_name = requested_model_name.empty()
                    ? fallback_model_name
                    : requested_model_name;
                for (size_t i = 0; i < inputs.size(); i++) {
                    server_task task = server_task(type);

                    task.id = ctx_server.queue_tasks.get_new_id();
                    task.index = i;

                    task.tokens = std::move(inputs[i]);
                    task.data = data;
                    //task.params = server_task::params_from_json_cmpl(
                    //    ctx_server.ctx,
                    //    ctx_server.params,
                    //    data);
                    task.id_slot = json_value(data, "id_slot", -1);

                    // OAI-compat
                    task.params.oaicompat = oaicompat;
                    task.params.oaicompat_cmpl_id = completion_id;
                    task.params.oaicompat_model = oaicompat_model_name;
                    tasks.push_back(std::move(task));
                    transient_prompt.attach_task(tasks.back());
                }

                rd->post_tasks(std::move(tasks));
                transient_prompt.handoff();
            }
            catch (const std::exception& e) {
                res_err(res, format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            bool stream = json_value(data, "stream", false);
            if (!stream) {
                // non-stream, wait for the results
                auto all_results = rd->wait_for_all(is_connection_closed);
                if (all_results.is_terminated) {
                    if (rd->any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
                    return; // connection is closed
                }
                else if (all_results.error) {
                    res_err(res, all_results.error->to_json());
                    return;
                }
                else {
                    json arr = json::array();
                    for (auto& res : all_results.results) {
                        GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                        arr.push_back(res->to_json());
                    }
                    // if single request, return single object instead of array
                    res_ok(res, arr.size() == 1 ? arr[0] : arr);
                }
            }
            else {
                // in streaming mode, the first error must be treated as non-stream response
                // this is to match the OAI API behavior
                // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
                server_task_result_ptr first_result = rd->next(is_connection_closed);
                if (first_result == nullptr) {
                    if (rd->any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
                    return; // connection is closed
                }
                else if (first_result->is_error()) {
                    res_err(res, first_result->to_json());
                    return;
                }
                else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(first_result.get()) != nullptr
                    );
                }
                // next responses are streamed
                json first_result_json = first_result->to_json();
                const auto chunked_content_provider = [first_result_json, rd, oaicompat](size_t, httplib::DataSink& sink) mutable -> bool {
                    const auto sse = [oaicompat, &sink](const json& res) {
                        if (oaicompat == OAICOMPAT_TYPE_ANTHROPIC) {
                            return server_sent_anthropic_event(sink, res);
                        }
                        else if (oaicompat == OAICOMPAT_TYPE_RESP) {
                            return server_sent_oai_resp_event(sink, res);
                        }
                        else {
                            return server_sent_event(sink, res);
                        }
                    };
                    // flush the first result as it's not an error
                    if (!first_result_json.empty()) {
                        if (!sse(first_result_json)) {
                            sink.done();
                            return false; // sending failed, go to on_complete()
                        }
                        first_result_json.clear(); // mark as sent
                        // the first result can already be the final one, e.g. when the whole
                        // generation is an incomplete UTF-8 character that was never sent
                        if (!rd->has_next()) {
                            if (oaicompat != OAICOMPAT_TYPE_ANTHROPIC && oaicompat != OAICOMPAT_TYPE_NONE && oaicompat != OAICOMPAT_TYPE_RESP) {
                                static const std::string ev_done = "data: [DONE]\n\n";
                                sink.write(ev_done.data(), ev_done.size());
                            }
                            sink.done();
                            return false; // no more data, go to on_complete()
                        }
                    }

                    // receive subsequent results
                    auto result = rd->next([&sink] { return !sink.is_writable(); });
                    if (result == nullptr) {
                        sink.done();
                        return false; // connection is closed, go to on_complete()
                    }

                    // send the results
                    json res_json = result->to_json();
                    bool ok = false;
                    if (result->is_error()) {
                        ok = server_sent_event(sink, json{ { "error", result->to_json() } });
                        sink.done();
                        return false; // go to on_complete()
                    }
                    else {
                        GGML_ASSERT(
                            dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                            || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                        );
                        ok = sse(res_json);
                    }

                    if (!ok) {
                        sink.done();
                        return false; // sending failed, go to on_complete()
                    }

                    // check if there is more data
                    if (!rd->has_next()) {
                        if (oaicompat != OAICOMPAT_TYPE_ANTHROPIC && oaicompat != OAICOMPAT_TYPE_NONE && oaicompat != OAICOMPAT_TYPE_RESP) {
                            static const std::string ev_done = "data: [DONE]\n\n";
                            sink.write(ev_done.data(), ev_done.size());
                        }
                        sink.done();
                        return false; // no more data, go to on_complete()
                    }

                    // has next data, continue
                    return true;
                };

                auto on_complete = [rd](bool) {
                    rd->stop();
                };
                res.set_chunked_content_provider("text/event-stream", chunked_content_provider, on_complete);
            }
    };

    const auto handle_completions = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto data = json::parse(req.body);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_NONE);
    };

    const auto handle_completions_oai = [&ctx_server, &handle_completions_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(body);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_COMPLETION);
    };

    const auto handle_models = [&params, &model_meta, &ctx_server](const httplib::Request & req, httplib::Response & res) {
        const int32_t active_context = ctx_server.n_ctx_published.load(std::memory_order_acquire);
        json codex_model = {
            {"slug", params.model_alias},
            {"display_name", params.model_alias},
            {"description", nullptr},
            {"default_reasoning_level", nullptr},
            {"supported_reasoning_levels", json::array()},
            {"shell_type", "default"},
            {"visibility", "list"},
            {"supported_in_api", true},
            {"priority", 0},
            {"additional_speed_tiers", json::array()},
            {"service_tiers", json::array()},
            {"default_service_tier", nullptr},
            {"availability_nux", nullptr},
            {"upgrade", nullptr},
            {"base_instructions", ""},
            {"model_messages", nullptr},
            {"supports_reasoning_summaries", false},
            {"default_reasoning_summary", "auto"},
            {"support_verbosity", false},
            {"default_verbosity", nullptr},
            {"apply_patch_tool_type", nullptr},
            {"web_search_tool_type", "text"},
            {"truncation_policy", {
                {"mode", "tokens"},
                {"limit", active_context},
            }},
            {"supports_parallel_tool_calls", false},
            {"supports_image_detail_original", false},
            {"context_window", active_context},
            {"max_context_window", active_context},
            {"load_time_max_context_window", ctx_server.n_ctx_max},
            {"auto_compact_token_limit", (active_context * 9) / 10},
            {"effective_context_window_percent", 95},
            {"experimental_supported_tools", json::array()},
            {"input_modalities", json::array({"text"})},
            {"supports_search_tool", false},
            {"use_responses_lite", false},
            {"auto_review_model_override", nullptr},
            {"tool_mode", nullptr},
            {"multi_agent_version", nullptr},
        };

        json models = {
            {"object", "list"},
            {"data", {
                 {
                     {"id",       params.model_alias},
                     {"object",   "model"},
                     {"created",  std::time(0)},
                     {"owned_by", "llamacpp"},
                     {"meta",     model_meta},
                     {"max_model_len", active_context}, //vllm specs
                 },
             }},
            {"models", json::array({codex_model})},
        };

        res.set_content(models.dump(), "application/json; charset=utf-8");
    };



    const auto handle_chat_completions = [&ctx_server, &params, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files;
        json data = oaicompat_chat_params_parse(body, ctx_server.chat_params, files);
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_CHAT);
    };

    const auto handle_responses = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files;
        json body_parsed = server_chat_convert_responses_to_chatcmpl(body);
        json data = oaicompat_chat_params_parse(body_parsed, ctx_server.chat_params, files);
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_RESP);
    };

    const auto handle_anthropic_messages = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        std::vector<raw_buffer> files;
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            ctx_server.chat_params,
            files);
        return handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_ANTHROPIC);
    };

    const auto handle_anthropic_count_tokens = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        std::vector<raw_buffer> files;
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            ctx_server.chat_params,
            files);
        json prompt = body_parsed.at("prompt");
        llama_tokens tokens = tokenize_mixed(llama_get_vocab(ctx_server.ctx), prompt, true, true);
        res_ok(res, { {"input_tokens", static_cast<int>(tokens.size())} });
        return res;
    };

    // same with handle_chat_completions, but without inference part
    const auto handle_apply_template = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files; // dummy, unused
        json data = oaicompat_chat_params_parse(body,ctx_server.chat_params, files);
        res_ok(res, { { "prompt", std::move(data.at("prompt")) } });
    };

    const auto handle_infill = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json data = json::parse(req.body);
        //avoid double submits
        //const int id_task = ctx_server.queue_tasks.get_new_id();
        //server_tokens token; // dummy tokens
        //ctx_server.queue_results.add_waiting_task_id(id_task);
        //ctx_server.request_completion(id_task, -1, data, true, false, token);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_NONE); // infill is not OAI compatible
    };

    const auto handle_tokenize = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        std::vector<llama_token> tokens;
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            tokens = ctx_server.tokenize(body.at("content"), add_special);
        }
        const json data = format_tokenizer_response(tokens);
        return res.set_content(data.dump(), "application/json; charset=utf-8");
    };

    const auto handle_detokenize = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const std::vector<llama_token> tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.ctx, tokens);
        }

        const json data = format_detokenized_response(content);
        return res.set_content(safe_json_to_str(data), "application/json; charset=utf-8");
    };

    const auto handle_embeddings_impl = [&ctx_server](const httplib::Request& req, httplib::Response& res, oaicompat_type oaicompat) {
        if (!ctx_server.params_base.embedding) {
            res_err(res, format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        if (oaicompat != OAICOMPAT_TYPE_NONE && llama_pooling_type(ctx_server.ctx) == LLAMA_POOLING_TYPE_NONE) {
            res_err(res, format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        const json body = json::parse(req.body);

        // for the shape of input/content, see tokenize_input_prompts()
        json prompt;
        if (body.count("input") != 0) {
            prompt = body.at("input");
        }
        else if (body.contains("content")) {
            oaicompat = OAICOMPAT_TYPE_NONE; // "content" field is not OAI compatible
            prompt = body.at("content");
        }
        else {
            res_err(res, format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        bool use_base64 = false;
        if (body.count("encoding_format") != 0) {
            const std::string& format = body.at("encoding_format");
            if (format == "base64") {
                use_base64 = true;
            }
            else if (format != "float") {
                res_err(res, format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
        }
        auto vocab = llama_get_vocab(ctx_server.ctx);
        server_transient_prompt_guard transient_prompt(ctx_server, server_prompt_has_multimodal_data(prompt));
        auto tokenized_prompts = tokenize_input_prompts(vocab, ctx_server.mctx, prompt, true, true);
        for (const auto& tokens : tokenized_prompts) {
            // this check is necessary for models that do not add BOS token to the input
            if (tokens.empty()) {
                res_err(res, format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
        }

        int embd_normalize = 2; // default to Euclidean/L2 norm
        if (body.count("embd_normalize") != 0) {
            embd_normalize = body.at("embd_normalize");
            if (llama_pooling_type(ctx_server.ctx) == LLAMA_POOLING_TYPE_NONE) {
                SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", llama_pooling_type(ctx_server.ctx));
            }
        }

        // create and queue the task
        json responses = json::array();
        server_response_reader rd(ctx_server);
        {
            std::vector<server_task> tasks;
            tasks.reserve(tokenized_prompts.size());
            transient_prompt.prepare_tasks(tokenized_prompts.size());
            for (size_t i = 0; i < tokenized_prompts.size(); i++) {
                server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

                task.id = ctx_server.queue_tasks.get_new_id();
                task.index = i;
                task.tokens = std::move(tokenized_prompts[i]);

                // OAI-compat
                task.params.oaicompat = oaicompat;
                task.params.embd_normalize = embd_normalize;
                task.embedding = true; // probably not needed
                tasks.push_back(std::move(task));
                transient_prompt.attach_task(tasks.back());
            }
            rd.post_tasks(std::move(tasks));
            transient_prompt.handoff();
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.is_connection_closed);

        // collect results
        if (all_results.is_terminated) {
            if (rd.any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
            return; // connection is closed
        }
        else if (all_results.error) {
            res_err(res, all_results.error->to_json());
            return;
        }
        else {
            for (auto& res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = oaicompat == OAICOMPAT_TYPE_EMBEDDING
            ? format_embeddings_response_oaicompat(body, responses, use_base64)
            : json(responses);
        res_ok(res, root);

    };

    const auto handle_embeddings = [&ctx_server, &handle_embeddings_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        handle_embeddings_impl(req, res, OAICOMPAT_TYPE_NONE);
    };

    const auto handle_embeddings_oai = [&ctx_server, &handle_embeddings_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        handle_embeddings_impl(req, res, OAICOMPAT_TYPE_EMBEDDING);
    };

    const auto handle_systemone = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res) {
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res_err(res, format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        const json body = json::parse(req.body);
        std::vector<server_decision_question> questions;
        size_t n_images = 0;
        try {
            questions = decision.parse_questions(body);
            n_images  = decision.count_images(body);
        } catch (const std::invalid_argument & e) {
            res_err(res, format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        if (n_images > 0) {
            res_err(res, format_error_response("This server does not support image input for decisions", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }
        const json & state = body.at("state");

        // one task per variant of each question
        server_response_reader rd(ctx_server);
        {
            std::vector<server_task> tasks;
            for (const auto & question : questions) {
                for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = ctx_server.queue_tasks.get_new_id();
                    task.index = tasks.size();
                    decision.fill_task(state, questions, question, variant, task);
                    tasks.push_back(std::move(task));
                }
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.is_connection_closed);

        if (all_results.is_terminated) {
            if (rd.any_task_on_slot()) llama_decode_stop();
            return; // connection is closed
        }
        else if (all_results.error) {
            res_err(res, all_results.error->to_json());
            return;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores);
        }

        res_ok(res, json{
            {"model",   params.model_alias},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
    };

    const auto handle_lora_adapters_list = [&](const httplib::Request & req, httplib::Response & res) {
        json result = json::array();
        for (size_t i = 0; i < ctx_server.lora_adapters.size(); ++i) {
            auto & la = ctx_server.lora_adapters[i];
            result.push_back({
                {"id", i},
                {"path", la.path},
                {"scale", la.scale},
            });
        }
        res.set_content(result.dump(), "application/json");
        res.status = 200; // HTTP OK
    };


    const auto handle_lora_adapters_apply = [&](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        const std::vector<json> body = json::parse(req.body);
        int max_idx = ctx_server.lora_adapters.size();

        // clear existing value
        for (auto & la : ctx_server.lora_adapters) {
            la.scale = 0.0f;
        }

        // set value
        for (auto entry : body) {
            int id      = entry.at("id");
            float scale = entry.at("scale");
            if (0 <= id && id < max_idx) {
                ctx_server.lora_adapters[id].scale = scale;
            } else {
                throw std::runtime_error("invalid adapter id");
            }
        }

        server_task task;
        task.type = SERVER_TASK_TYPE_SET_LORA;
        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    // Control vector handlers
    const auto handle_control_vectors_list = [&](const httplib::Request & req, httplib::Response & res) {
        json result = json::array();
        for (size_t i = 0; i < ctx_server.control_vectors.size(); ++i) {
            auto & cv = ctx_server.control_vectors[i];
            result.push_back({
                {"id", i},
                {"path", cv.path},
                {"scale", cv.scale},
                {"layer_start", cv.layer_start},
                {"layer_end", cv.layer_end},
                {"applied", cv.applied},
            });
        }
        res.set_content(result.dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    const auto handle_control_vectors_load = [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        server_task task;
        task.type = SERVER_TASK_TYPE_LOAD_CONTROL_VECTOR;
        task.data = body;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto handle_control_vectors_unload = [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        server_task task;
        task.type = SERVER_TASK_TYPE_UNLOAD_CONTROL_VECTOR;
        task.data = body;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto handle_control_vectors_apply = [&](const httplib::Request & req, httplib::Response & res) {
        const std::vector<json> body = json::parse(req.body);
        int max_idx = ctx_server.control_vectors.size();

        // Update scales for existing control vectors
        for (auto & cv : ctx_server.control_vectors) {
            cv.scale = 0.0f;  // Reset all scales first
        }

        // Set new scales
        for (auto entry : body) {
            int id = entry.at("id");
            float scale = entry.at("scale");
            if (0 <= id && id < max_idx) {
                ctx_server.control_vectors[id].scale = scale;

                // Optionally update layer range
                if (entry.contains("layer_start")) {
                    ctx_server.control_vectors[id].layer_start = entry.at("layer_start");
                }
                if (entry.contains("layer_end")) {
                    ctx_server.control_vectors[id].layer_end = entry.at("layer_end");
                }
            } else {
                res.set_content(json{{ "success", false }, { "error", "Invalid control vector id" }}.dump(), "application/json");
                res.status = 400;
                return;
            }
        }

        server_task task;
        task.type = SERVER_TASK_TYPE_SET_CONTROL_VECTOR;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto list_saved_prompts = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        json response = json::array();

        try {
            for (const auto& entry : fs::directory_iterator(params.slot_save_path)) {
                if (!entry.is_regular_file() || entry.file_size() < 12) {
                    continue;
                }

                std::ifstream file(entry.path(), std::ios::binary);
                if (!file) continue;

                uint32_t magic, version, n_token_count;
                file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
                file.read(reinterpret_cast<char*>(&version), sizeof(version));
                file.read(reinterpret_cast<char*>(&n_token_count), sizeof(n_token_count));

                if (magic != LLAMA_STATE_SEQ_MAGIC ||
                    version != LLAMA_STATE_SEQ_VERSION ||
                    entry.file_size() < (12 + (n_token_count * sizeof(llama_token)))) {
                    continue;
                }

                std::vector<llama_token> tokens(n_token_count);
                file.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * sizeof(llama_token));

                //C++17 is not modern enough to have a nice and portable way to get the mtime of a file
                //so the following seems to be needed
                auto ftime = fs::last_write_time(entry.path());
                auto system_time = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                    ftime - fs::file_time_type::clock::now() + std::chrono::system_clock::now()
                );
                std::time_t c_time = std::chrono::system_clock::to_time_t(system_time);
                std::tm tm_struct;
                #if defined(_WIN32)
                localtime_s(&tm_struct, &c_time);
                #else
                localtime_r(&c_time, &tm_struct);
                #endif
                std::ostringstream oss;
                oss << std::put_time(&tm_struct, "%Y-%m-%d %H:%M:%S");
                auto str_time = oss.str();


                response.push_back({
                    {"filename", entry.path().filename().string()},
                    {"filesize", entry.file_size()},
                    {"mtime", str_time},
                    {"token_count", n_token_count},
                    {"prompt", tokens_to_str(ctx_server.ctx, tokens)}
                });
            }
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    const auto list_slot_prompts = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        json response = json::array();
        for (server_slot & slot : ctx_server.slots) {
            response.push_back({
                {"slot_id", slot.id},
                {"token_count", slot.cache_tokens.size()},
                {"prompt", slot.cache_tokens.detokenize(ctx_server.ctx, true) }
            });
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };


    const auto delete_saved_prompt = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res)-> void {
        json response;
        namespace fs = std::filesystem;

        try {
            const json body = json::parse(req.body);
            const std::string filename_str = body.at("filename");

            // prevent directory traversal attacks
            if (filename_str.find("..") != std::string::npos || filename_str.find('/') != std::string::npos || filename_str.find('\\') != std::string::npos) {
                res.status = 400;
                response = {{"error", "Invalid filename format."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            const fs::path file_to_delete = fs::path(params.slot_save_path) / fs::path(filename_str);

            if (!fs::exists(file_to_delete) || !fs::is_regular_file(file_to_delete)) {
                res.status = 404;
                response = {{"error", "File not found."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            if (fs::remove(file_to_delete)) {
                response = {
                    {"status", "deleted"},
                    {"filename", filename_str}
                };
            } else {
                res.status = 500;
                response = {{"error", "Failed to delete the file."}};
            }
        } catch (const json::parse_error& e) {
            res.status = 400;
            response = {{"error", "Invalid JSON request body."}};
        } catch (const json::out_of_range& e) {
            res.status = 400;
            response = {{"error", "Missing 'filename' key in request body."}};
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    const auto rename_saved_prompt = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res)-> void {
        json response;
        namespace fs = std::filesystem;

        try {
            const json body = json::parse(req.body);
            const std::string old_filename_str = body.at("old_filename");
            const std::string new_filename_str = body.at("new_filename");

            if (old_filename_str.find("..") != std::string::npos || old_filename_str.find_first_of("/\\") != std::string::npos ||
                new_filename_str.find("..") != std::string::npos || new_filename_str.find_first_of("/\\") != std::string::npos) {
                res.status = 400;
                response = {{"error", "Invalid filename format."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            const fs::path old_path = fs::path(params.slot_save_path) / old_filename_str;
            const fs::path new_path = fs::path(params.slot_save_path) / new_filename_str;

            if (!fs::exists(old_path) || !fs::is_regular_file(old_path)) {
                res.status = 404;
                response = {{"error", "Source file not found."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            if (fs::exists(new_path)) {
                res.status = 409;
                response = {{"error", "Destination filename already exists."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            std::error_code ec;
            fs::rename(old_path, new_path, ec);

            if (ec) {
                res.status = 500;
                response = {{"error", "Failed to rename file: " + ec.message()}};
            } else {
                response = {
                    {"status", "renamed"},
                    {"old_filename", old_filename_str},
                    {"new_filename", new_filename_str}
                };
            }

        } catch (const json::parse_error& e) {
            res.status = 400;
            response = {{"error", "Invalid JSON request body."}};
        } catch (const json::out_of_range& e) {
            res.status = 400;
            response = {{"error", "Missing 'old_filename' or 'new_filename' in request body."}};
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }

        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    auto handle_static_file = [](unsigned char * content, size_t len, const char * mime_type) {
        return [content, len, mime_type](const httplib::Request &, httplib::Response & res) {
            res.set_content(reinterpret_cast<const char*>(content), len, mime_type);
            return false;
        };
    };
#ifdef SQLITE3_MODERN_CPP_SUPPORT
    const auto handle_version = [&params, sqlite_extension_loaded](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            json{{"version", 4},
            {"features", {{"sql", !params.sql_save_file.empty()}, {"zstd_compression", sqlite_extension_loaded}}}}.dump(),
            "application/json"
        );
    };
#else
    const auto handle_version = [](const httplib::Request&, httplib::Response& res)-> void {
        res.set_content(
             json{{"version", 4},
             {"features", {{"sql", false}, {"zstd_compression", false}}}}.dump(),
             "application/json"
        );
    };
#endif

#ifdef SQLITE3_MODERN_CPP_SUPPORT
    auto db_handler = [db_handle](auto func) {
        return [func, db_handle](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Access-Control-Allow-Origin", "*");
            try {
                const json body = !req.body.empty() ? json::parse(req.body) : json::object();
                func(*db_handle, body, req, res);
            } catch(const std::exception& e) {
                res.status = 500;
                res.set_content(
                    json{{"ok", false}, {"message", e.what()}}.dump(),
                    "application/json"
                );
            }
        };
    };
#else
    auto db_handler = [db_handle](auto func) {
        return [func, db_handle](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Access-Control-Allow-Origin", "*");
            res.status = 500;
            res.set_content(
                json{{"ok", false}, {"message", "Sqlite3 support was not enabled. Recompile with '-DLLAMA_SERVER_SQLITE3=ON'"}}.dump(),
                "application/json"
            );
        };
    };
#endif

    const auto normalize_store_name = [](const std::string& storeName) {
        if(storeName.empty()) return std::string("sessions");

        std::string normalized;
        normalized.reserve(storeName.size());

        for(char c : storeName) {
            if(std::isalpha(static_cast<unsigned char>(c))) {
                normalized.push_back(std::tolower(static_cast<unsigned char>(c)));
            }
        }

        return normalized.empty() ? "sessions" : normalized;
    };

    const auto get_key_string = [](const json& j) {
        return j.is_string() ? j.get<std::string>() : j.dump();
    };


    const auto handle_load = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        std::string data;
        const std::string store = normalize_store_name(body["storeName"]);
        db.db << "SELECT data FROM " + store + " WHERE key = ?" << get_key_string(body["key"]) >> data;
        if(data.empty()) {
            res.status = 404;
            res.set_content(json{{"ok", false}, {"message", "Key not found"}}.dump(), "application/json");
        } else {
            json response{{"ok", true}};
            response["result"] = (store == "names") ? json(data) : json::parse(data);
            res.set_content(response.dump(), "application/json");
        }
    });

    const auto handle_save = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        const std::string store = normalize_store_name(body["storeName"]);
        const std::string data = (store == "names") ? body["data"].get<std::string>() : body["data"].dump();
        db.db << "INSERT OR REPLACE INTO " + store + " (key, data) VALUES (?, ?)" << get_key_string(body["key"]) << data;
        res.set_content(json{{"ok", true}, {"result", "Data saved successfully"}}.dump(), "application/json");
    });

    const auto handle_rename = db_handler([get_key_string](auto& db, const json& body, auto&, auto& res) {
        db.db << "UPDATE names SET data = ? WHERE key = ?"
            << body["newName"].get<std::string>()
            << get_key_string(body["key"]);
        res.set_content(json{{"ok", true}, {"result", "Session renamed successfully"}}.dump(), "application/json");
    });

    const auto handle_all = db_handler([normalize_store_name](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT key, data FROM " + normalize_store_name(body["storeName"]) >>
            [&](const std::string& key, const std::string& data) {
                result[key] = json::parse(data);
            };
        res.set_content(json{{"ok", true}, {"result", result}}.dump(), "application/json");
    });

    const auto handle_sessions = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT key, data FROM names" >> [&](const std::string& key, const std::string& data) {
            result[key] = data;
        };
        res.set_content(json{{"ok", true}, {"result", result}}.dump(), "application/json");
    });

    const auto handle_delete = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        db.db << "DELETE FROM " + normalize_store_name(body["storeName"]) + " WHERE key = ?"
            << get_key_string(body["key"]);
        res.set_content(json{{"ok", true}, {"result", "Session deleted successfully"}}.dump(), "application/json");
    });

    const auto handle_vacuum = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "VACUUM";
        res.set_content(json{"ok", true}.dump(), "application/json");
    });

    const auto handle_zstd_get_configs = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT id, config FROM _zstd_configs" >> [&](const std::string id, const std::string& config) {
            result[id] = config;
        };
        res.set_content(json{{"ok", true}, {"configs", result}}.dump(), "application/json");
    });

    const auto handle_zstd_maintenance = db_handler([](auto& db, const json& body, auto&, auto& res) {
        std::string data;
        if (body["duration"].is_null()) {
            db.db << "select zstd_incremental_maintenance(?, ?)" <<  nullptr << body["db_load"].get<double>() >> data;
        }
        else {
            db.db << "select zstd_incremental_maintenance(?, ?)" << body["duration"].get<double>() << body["db_load"].get<double>() >> data;
        }
        json response{{"ok", true}};
        response["result"] = json::parse(data);
        res.set_content(response.dump(), "application/json");
    });

    const auto handle_zstd_enable = db_handler([](auto& db, const json& body, auto&, auto& res) {
        db.db << "select zstd_enable_transparent('{\"table\": \"" + body["table"].get<std::string>() + "\",\"column\": \"" + body["column"].get<std::string>() + "\", \"compression_level\": " + std::to_string(body["compression_level"].get<int>()) + ", \"dict_chooser\": \"''a''\", \"train_dict_samples_ratio\": " + std::to_string(body["train_dict_samples_ratio"].get<int>()) + "}')";
        res.set_content(json{"ok", true}.dump(), "application/json");
    });

    const auto handle_zstd_config_update = db_handler([](auto& db, const json& body, auto&, auto& res) {
        std::string patch_json = "{\"compression_level\": " + std::to_string(body["compression_level"].get<int>()) + ", \"train_dict_samples_ratio\": " + std::to_string(body["train_dict_samples_ratio"].get<int>()) + "}";
        db.db << "update _zstd_configs set config = json_patch(config, '" + patch_json + "')";
        res.set_content(json{{"ok", true}}.dump(), "application/json");
    });

    //
    // Router
    //
    if (params.webui == COMMON_WEBUI_NONE) {
        LLAMA_LOG_INFO("Web UI is disabled\n");
    }
    else {
        // register static assets routes
        if (!params.public_path.empty()) {
            // Set the base directory for serving static files
            svr->set_base_dir(params.public_path);
        }

        {
            // register static assets routes
            if (!params.public_path.empty()) {
                // Set the base directory for serving static files
                bool is_found = svr->set_mount_point("/", params.public_path);
                if (!is_found) {
                    GGML_ABORT("%s: static assets path not found: %s\n", __func__, params.public_path.c_str());
                    return 1;
                }
            }
            else {

                // using embedded static index.html
                svr->Get("/", [params](const httplib::Request& req, httplib::Response& res) {
                    if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
                        res.set_content("Error: gzip is not supported by this browser", "text/plain");
                    }
                    else {
                        res.set_header("Content-Encoding", "gzip");
                        // COEP and COOP headers, required by pyodide (python interpreter)
                        res.set_header("Cross-Origin-Embedder-Policy", "require-corp");
                        res.set_header("Cross-Origin-Opener-Policy", "same-origin");
                        if (params.webui == COMMON_WEBUI_AUTO) {
                            res.set_content(reinterpret_cast<const char*>(index_html_gz), index_html_gz_len, "text/html; charset=utf-8");
                        }
                        else if (params.webui == COMMON_WEBUI_LLAMACPP) {
                            res.set_content(reinterpret_cast<const char*>(index_llamacpp_html_gz), index_llamacpp_html_gz_len, "text/html; charset=utf-8");
                        }
                        else {
                            res.set_content(reinterpret_cast<const char*>(index_html_gz), index_html_gz_len, "text/html; charset=utf-8");
                        }
                    }
                    return false;
                    });
            }
        }
    }
    // register API routes
    svr->Get ("/health",              handle_health);
    svr->Get ("/metrics",             handle_metrics);
    svr->Get ("/memory",              handle_memory);
    svr->Get ("/props",               handle_props);
    svr->Get("/v1/props",             handle_props_simple);
    svr->Get("/v1/ese/resources",     handle_ese_resources);
    svr->Get("/v1/ese/telemetry",     handle_ese_telemetry);
    svr->Get("/ese/telemetry",        handle_ese_telemetry);
    svr->Post("/v1/ese/resources/rebalance", handle_ese_rebalance);
    svr->Get ("/v1/models",           handle_models);
    svr->Get ("/models",              handle_models);
    svr->Post("/completion",          handle_completions); // legacy
    svr->Post("/completions", handle_completions); // legacy
    svr->Post("/v1/completions",     handle_completions_oai);
    svr->Post("/chat/completions",    handle_chat_completions);
    svr->Post("/v1/chat/completions", handle_chat_completions);
    svr->Post("/v1/responses",        handle_responses);
    svr->Post("/responses",           handle_responses);
    svr->Post("/v1/messages",         handle_anthropic_messages);
    svr->Post("/v1/messages/count_tokens", handle_anthropic_count_tokens);
    svr->Post("/infill",              handle_infill);
    svr->Post("/embedding",           handle_embeddings); // legacy
    svr->Post("/embeddings",          handle_embeddings);
    svr->Post("/v1/embeddings",       handle_embeddings_oai);
    svr->Post("/v1/systemone",        handle_systemone);
    svr->Post("/tokenize",            handle_tokenize);
    svr->Post("/detokenize",          handle_detokenize);
    svr->Post("/apply-template",      handle_apply_template);
    // LoRA adapters hotswap
    svr->Get ("/lora-adapters",       handle_lora_adapters_list);
    svr->Post("/lora-adapters",       handle_lora_adapters_apply);
    // Control vectors
    svr->Get ("/control-vectors",       handle_control_vectors_list);
    svr->Post("/control-vectors/load",   handle_control_vectors_load);
    svr->Post("/control-vectors/unload", handle_control_vectors_unload);
    svr->Post("/control-vectors/apply",  handle_control_vectors_apply);
    // Save & load slots
    svr->Get ("/slots",               handle_slots);
    svr->Get ("/slots/list",          list_slot_prompts);
    if (!params.slot_save_path.empty() || !params.gdn_cartridge.empty()) {
        svr->Post("/slots/:id_slot",  handle_slots_action);
    }
    if (!params.slot_save_path.empty()) {
        // these endpoints rely on slot_save_path existing
        svr->Get ("/list",            list_saved_prompts);
        svr->Post("/delete_prompt",   delete_saved_prompt);
        svr->Post("/rename_prompt",   rename_saved_prompt);

    }

    svr->Get ("/version", handle_version);
    if (!params.sql_save_file.empty()) {
        // these endpoints rely on sql_save_file existing
        svr->Post("/load", handle_load);
        svr->Post("/save", handle_save);
        svr->Post("/rename", handle_rename);
        svr->Post("/all", handle_all);
        svr->Post("/sessions", handle_sessions);
        svr->Get ("/sessions", handle_sessions);
        svr->Post("/delete", handle_delete);
        //VACUUM is there for the extension but does not require the extension
        svr->Get ("/vacuum", handle_vacuum);
#ifdef SQLITE3_MODERN_CPP_SUPPORT
        if (sqlite_extension_loaded) {
            svr->Get ("/zstd_get_configs", handle_zstd_get_configs);
            svr->Post("/zstd_incremental_maintenance", handle_zstd_maintenance);
            svr->Post("/zstd_enable_transparent", handle_zstd_enable);
            svr->Post("/zstd_update_transparent", handle_zstd_config_update);
        }
#endif
    }

    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    if (params.webui_mcp_proxy) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS proxy is enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be removed or changed in future versions\n");
        SRV_WRN("%s", "-----------------\n");
        svr->Get("/cors-proxy", proxy_handler_get);
        svr->Post("/cors-proxy", proxy_handler_post);
    }
    //
    // Start the server
    //
    if (params.n_threads_http < 1) {
        // +2 threads for monitoring endpoints
        params.n_threads_http = std::max(params.n_parallel + 2, (int32_t) std::thread::hardware_concurrency() - 1);
    }
    log_data["n_threads_http"] =  std::to_string(params.n_threads_http);
    svr->new_task_queue = [&params] { return new httplib::ThreadPool(params.n_threads_http); };

    LOG_INFO("HTTP server listening", log_data);

    // run the HTTP server in a thread - see comment below
    std::thread t([&]() {
        if (!svr->listen_after_bind()) {
            state.store(SERVER_STATE_ERROR);
            return 1;
        }

        return 0;
    });

    ctx_server.queue_tasks.on_new_task([&ctx_server](server_task && task) {
        ctx_server.process_single_task(std::move(task));
        });
    ctx_server.queue_tasks.on_finish_multitask(std::bind(
        &server_context::on_finish_multitask, &ctx_server, std::placeholders::_1));
    ctx_server.queue_tasks.on_update_slots(std::bind(
        &server_context::update_slots, &ctx_server));
    ctx_server.queue_results.on_multitask_update(std::bind(
        &server_queue::update_multitask,
        &ctx_server.queue_tasks,
        std::placeholders::_1,
        std::placeholders::_2,
        std::placeholders::_3
    ));

    shutdown_handler = [&](int) {
        ctx_server.queue_tasks.terminate();
    };

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    ctx_server.queue_tasks.start_loop();

    svr->stop();
    ctx_server.queue_results.terminate();
    t.join();

    ctx_server.shutdown_transient_residency();
    llama_backend_free();

    return 0;
}
