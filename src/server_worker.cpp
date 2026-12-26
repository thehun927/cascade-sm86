#include "server_worker.h"

#include "common.h"
#include "engine.h"
#include "json_min.h"
#include "model_config.h"
#include "safetensors_loader.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/prctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace cascade {

namespace {

bool is_c3k_file(const std::string& p) {
    return p.size() >= 4 && p.compare(p.size() - 4, 4, ".c3k") == 0;
}

ModelConfig load_model_for_serving(const std::string& model_path,
                                   ModelWeights& weights,
                                   const LoadOptions& opts) {
    if (is_c3k_file(model_path)) {
        weights.load_c3k(model_path, opts, /*verify_core_checksums=*/false);
        return weights.config();
    }
    const auto cfg = load_model_config(model_path);
    weights.load_safetensors(model_path, cfg, opts);
    return cfg;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string format_i32_array(const std::vector<int32_t>& a) {
    std::string out;
    out.reserve(a.size() * 7 + 2);
    out.push_back('[');
    for (size_t i = 0; i < a.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(a[i]);
    }
    out.push_back(']');
    return out;
}

std::set<std::string> split_csv(const std::string& s) {
    std::set<std::string> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.insert(item);
    }
    return res;
}

std::string get_self_exe_path(const char* argv0) {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
    return argv0 ? std::string(argv0) : std::string("cascade_engine");
}

std::string dirname_of(const std::string& p) {
    const size_t pos = p.find_last_of('/');
    return (pos == std::string::npos) ? std::string(".") : p.substr(0, pos);
}

bool file_exists(const std::string& p) {
    return access(p.c_str(), R_OK) == 0;
}

int64_t require_worker_int(const JsonValue& v, const char* name, int64_t lo, int64_t hi) {
    if (!v.is_number() || v.is_float) {
        throw std::runtime_error(std::string("Worker param '") + name + "' must be an integer");
    }
    if (v.int_val < lo || v.int_val > hi) {
        throw std::runtime_error(std::string("Worker param '") + name + "' out of range [" +
                                 std::to_string(lo) + ", " + std::to_string(hi) + "]: " +
                                 std::to_string(v.int_val));
    }
    return v.int_val;
}

float require_worker_f32(const JsonValue& v, const char* name, float lo, float hi, bool lo_exclusive = false) {
    if (!v.is_number()) {
        throw std::runtime_error(std::string("Worker param '") + name + "' must be a number");
    }
    if (!std::isfinite(v.num_val)) {
        throw std::runtime_error(std::string("Worker param '") + name + "' must be finite");
    }
    const double max_f32 = static_cast<double>(std::numeric_limits<float>::max());
    if (std::abs(v.num_val) > max_f32) {
        throw std::runtime_error(std::string("Worker param '") + name + "' overflows float32");
    }
    const float f = static_cast<float>(v.num_val);
    if (!std::isfinite(f)) {
        throw std::runtime_error(std::string("Worker param '") + name + "' narrowed to non-finite float32");
    }
    const bool ok = lo_exclusive ? (f > lo && f <= hi) : (f >= lo && f <= hi);
    if (!ok) {
        throw std::runtime_error(std::string("Worker param '") + name + "' out of range");
    }
    return f;
}

std::vector<int32_t> parse_worker_input_ids(const JsonValue& req, int vocab_size, int max_seq_len) {
    const auto& arr_val = req.at("input_ids");
    if (!arr_val.is_array()) {
        throw std::runtime_error("Worker param 'input_ids' must be an array");
    }
    const auto& arr = arr_val.arr_val;
    if (arr.empty()) {
        throw std::runtime_error("Worker param 'input_ids' must not be empty");
    }
    if (max_seq_len > 0 && static_cast<int64_t>(arr.size()) > static_cast<int64_t>(max_seq_len)) {
        throw std::runtime_error("Worker param 'input_ids' exceeds context limit");
    }
    std::vector<int32_t> input_ids;
    input_ids.reserve(arr.size());
    for (const auto& x : arr) {
        const int64_t tid = require_worker_int(x, "input_ids[]", 0, static_cast<int64_t>(vocab_size) - 1);
        input_ids.push_back(static_cast<int32_t>(tid));
    }
    return input_ids;
}

GenerateParams parse_worker_generate_params(const JsonValue& req, int vocab_size) {
    if (!req.is_object()) {
        throw std::runtime_error("Worker request must be a JSON object");
    }
    GenerateParams gparams;
    if (req.has("max_tokens")) {
        gparams.max_tokens = static_cast<int>(
            require_worker_int(req.at("max_tokens"), "max_tokens", 0, std::numeric_limits<int>::max()));
    }
    if (req.has("temperature")) {
        gparams.temperature = require_worker_f32(req.at("temperature"), "temperature", 0.0f, 2.0f, false);
    }
    if (req.has("top_p")) {
        gparams.top_p = require_worker_f32(req.at("top_p"), "top_p", 0.0f, 1.0f, /*lo_exclusive=*/true);
    }
    if (req.has("frequency_penalty")) {
        gparams.frequency_penalty = require_worker_f32(req.at("frequency_penalty"), "frequency_penalty", -2.0f, 2.0f, false);
    }
    if (req.has("presence_penalty")) {
        gparams.presence_penalty = require_worker_f32(req.at("presence_penalty"), "presence_penalty", -2.0f, 2.0f, false);
    }
    if (req.has("repeat_window")) {
        gparams.repeat_window = static_cast<int>(require_worker_int(req.at("repeat_window"), "repeat_window", 0, 65536));
    }
    if (req.has("repeat_count")) {
        gparams.repeat_count = static_cast<int>(require_worker_int(req.at("repeat_count"), "repeat_count", 0, 1024));
    }
    if (req.has("repeat_max_period")) {
        gparams.repeat_max_period = static_cast<int>(
            require_worker_int(req.at("repeat_max_period"), "repeat_max_period", 0, 65536));
    }
    if (req.has("has_seed")) {
        const auto& hs = req.at("has_seed");
        if (!hs.is_bool()) {
            throw std::runtime_error("Worker param 'has_seed' must be a boolean");
        }
        if (hs.bool_val) {
            if (!req.has("seed")) {
                throw std::runtime_error("Worker param 'seed' missing when has_seed=true");
            }
            const auto& sv = req.at("seed");
            const int64_t seed_i64 = require_worker_int(
                sv, "seed", std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max());
            gparams.has_seed = true;
            gparams.seed = static_cast<uint64_t>(seed_i64);
        }
    }
    if (req.has("eos_ids")) {
        const auto& ev = req.at("eos_ids");
        if (!ev.is_array()) {
            throw std::runtime_error("Worker param 'eos_ids' must be an array");
        }
        gparams.eos_token_ids.clear();
        for (const auto& e : ev.arr_val) {
            const int64_t eid = require_worker_int(e, "eos_ids[]", 0, static_cast<int64_t>(vocab_size) - 1);
            gparams.eos_token_ids.push_back(static_cast<int32_t>(eid));
        }
    }
    if (req.has("clear_expert_cache")) {
        const auto& cv = req.at("clear_expert_cache");
        if (!cv.is_bool()) {
            throw std::runtime_error("Worker param 'clear_expert_cache' must be a boolean");
        }
        gparams.clear_expert_cache = cv.bool_val;
    }
    if (req.has("cache_prompt")) {
        const auto& cp = req.at("cache_prompt");
        if (!cp.is_bool()) {
            throw std::runtime_error("Worker param 'cache_prompt' must be a boolean");
        }
        gparams.cache_prompt = cp.bool_val;
    }
    return gparams;
}

int parse_strict_flag_int(const char* raw, const char* flag_name) {
    if (raw == nullptr || raw[0] == '\0') {
        throw std::runtime_error(std::string("Invalid integer value for ") + flag_name + ": empty");
    }
    const char* p = raw;
    if (*p == '-' || *p == '+') ++p;
    if (*p < '0' || *p > '9') {
        throw std::runtime_error(std::string("Invalid integer value for ") + flag_name + ": " + raw);
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' ||
        v < static_cast<long long>(std::numeric_limits<int>::min()) ||
        v > static_cast<long long>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string("Invalid integer value for ") + flag_name + ": " + raw);
    }
    return static_cast<int>(v);
}

} // namespace

int run_generate_cli(int argc, char** argv) {
    if (argc < 5) {
        throw std::runtime_error(
            "Usage: --generate <model.c3k> <prompts.json> <out.json> "
            "[--ids id1,id2,...] [--ctx 262144] [--chunk 512] [--max-bg-promos 1] "
            "[--cpu-share 1.0] [--cpu-threads 8] [--temperature 0.0] [--top-p 1.0] "
            "[--max-tokens N] [--no-graphs]");
    }
    const std::string model_path = argv[2];
    const std::string prompts_json_path = argv[3];
    const std::string out_json_path = argv[4];

    int max_seq_len = 262144;
    int max_chunk = 512;
    int max_tokens_override = -1;
    float temperature = 0.0f;
    float top_p = 1.0f;
    std::set<std::string> filter_ids;

    EngineOptions eopts;
    eopts.moe_cache_mib = -1;
    eopts.cpu_miss_share = 1.0f;
    eopts.cpu_threads = 8;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;
    eopts.use_cuda_graphs = true;
    // max_bg_promos_per_tok defaults to 1 (Slice C promoted default)

    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ids") == 0 && i + 1 < argc) filter_ids = split_csv(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_seq_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) max_chunk = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-bg-promos") == 0 && i + 1 < argc) eopts.max_bg_promos_per_tok = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--cpu-share") == 0 && i + 1 < argc) eopts.cpu_miss_share = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--cpu-threads") == 0 && i + 1 < argc) eopts.cpu_threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) temperature = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens_override = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-graphs") == 0) eopts.use_cuda_graphs = false;
        else if (std::strcmp(argv[i], "--spec-ngram") == 0) eopts.spec_ngram = true;
        else if (std::strcmp(argv[i], "--spec-ngram-n") == 0 && i + 1 < argc) eopts.spec_ngram_min = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--kv-int8") == 0) eopts.kv_int8 = true;
    }

    const auto doc = parse_json_file(prompts_json_path);
    std::vector<int32_t> default_eos = {11, 2};
    if (doc.has("eos_token_ids") && doc.at("eos_token_ids").is_array()) {
        default_eos.clear();
        for (const auto& v : doc.at("eos_token_ids").arr_val) {
            default_eos.push_back(static_cast<int32_t>(v.int_val));
        }
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;

    ModelWeights weights;
    load_model_for_serving(model_path, weights, lopts);
    CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[generate] Loaded in %.2fs | ctx=%d chunk=%d bg=%d cache=%d slots | VRAM free=%.1f/%.1f MiB\n",
                load_s, max_seq_len, max_chunk, eopts.max_bg_promos_per_tok,
                engine.expert_cache().num_slots(),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::fflush(stdout);

    struct OutRec {
        std::string id;
        int max_new_tokens;
        GenerateResult res;
    };
    std::vector<OutRec> records;

    const auto& prompts = doc.at("prompts").arr_val;
    for (const auto& p : prompts) {
        const std::string pid = p.at("id").str_val;
        if (!filter_ids.empty() && filter_ids.find(pid) == filter_ids.end()) continue;

        std::vector<int32_t> input_ids;
        for (const auto& x : p.at("input_ids").arr_val) {
            input_ids.push_back(static_cast<int32_t>(x.int_val));
        }
        int max_new = p.has("max_new_tokens") ? static_cast<int>(p.at("max_new_tokens").int_val) : 256;
        if (max_tokens_override > 0) max_new = max_tokens_override;

        GenerateParams gparams;
        gparams.max_tokens = max_new;
        gparams.temperature = temperature;
        gparams.top_p = top_p;
        gparams.eos_token_ids = default_eos;
        gparams.clear_expert_cache = true;

        const auto r = engine.generate(input_ids, gparams);
        if (eopts.spec_ngram) {
            const double trig_pct = (r.spec_rounds > 0) ? (100.0 * static_cast<double>(r.spec_triggered_rounds) / static_cast<double>(r.spec_rounds)) : 0.0;
            const double acc_pct = (r.spec_draft_proposed > 0) ? (100.0 * static_cast<double>(r.spec_draft_accepted) / static_cast<double>(r.spec_draft_proposed)) : 0.0;
            const double tpr = (r.spec_rounds > 0) ? (static_cast<double>(std::max(0, r.completion_tokens - 1)) / static_cast<double>(r.spec_rounds)) : 1.0;
            std::printf("[generate] %-26s prompt=%5d gen=%4d (%-6s eos=%2d) dec=%.2fs (%6.2f t/s) | trig=%4.1f%% acc=%4.1f%% tok/r=%.2f\n",
                        pid.c_str(), r.prompt_tokens, r.completion_tokens, r.stop_reason.c_str(), r.eos_token_hit,
                        r.decode_s, r.decode_tps, trig_pct, acc_pct, tpr);
        } else {
            std::printf("[generate] %-26s prompt=%5d gen=%4d (%-6s eos=%2d) pf=%.2fs (%.1f t/s) dec=%.2fs (%.2f t/s)\n",
                        pid.c_str(), r.prompt_tokens, r.completion_tokens, r.stop_reason.c_str(), r.eos_token_hit,
                        r.prefill_s, r.prefill_tps, r.decode_s, r.decode_tps);
        }
        std::fflush(stdout);
        records.push_back({pid, max_new, r});
    }

    std::ofstream ofs(out_json_path);
    if (!ofs) throw std::runtime_error("Failed to open output file: " + out_json_path);
    ofs << "{\n";
    ofs << "  \"model\": \"" << json_escape(model_path) << "\",\n";
    ofs << "  \"ctx\": " << max_seq_len << ",\n";
    ofs << "  \"chunk\": " << max_chunk << ",\n";
    ofs << "  \"max_bg_promos\": " << eopts.max_bg_promos_per_tok << ",\n";
    ofs << "  \"cache_slots\": " << engine.expert_cache().num_slots() << ",\n";
    ofs << "  \"load_s\": " << load_s << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        const auto& r = rec.res;
        ofs << "    {\n";
        ofs << "      \"id\": \"" << json_escape(rec.id) << "\",\n";
        ofs << "      \"prompt_tokens\": " << r.prompt_tokens << ",\n";
        ofs << "      \"max_new_tokens\": " << rec.max_new_tokens << ",\n";
        ofs << "      \"completion_tokens\": " << r.completion_tokens << ",\n";
        ofs << "      \"stop_reason\": \"" << json_escape(r.stop_reason) << "\",\n";
        ofs << "      \"eos_token_hit\": " << r.eos_token_hit << ",\n";
        ofs << "      \"prefill_s\": " << r.prefill_s << ",\n";
        ofs << "      \"seed_s\": " << r.seed_s << ",\n";
        ofs << "      \"decode_s\": " << r.decode_s << ",\n";
        ofs << "      \"prefill_tps\": " << r.prefill_tps << ",\n";
        ofs << "      \"decode_tps\": " << r.decode_tps << ",\n";
        ofs << "      \"spec_rounds\": " << r.spec_rounds << ",\n";
        ofs << "      \"spec_triggered_rounds\": " << r.spec_triggered_rounds << ",\n";
        ofs << "      \"spec_draft_proposed\": " << r.spec_draft_proposed << ",\n";
        ofs << "      \"spec_draft_accepted\": " << r.spec_draft_accepted << ",\n";
        ofs << "      \"generated_ids\": " << format_i32_array(r.generated_ids) << "\n";
        ofs << "    }" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();
    return 0;
}

int run_serve_worker(int argc, char** argv) {
    if (argc < 3) {
        throw std::runtime_error(
            "Usage: --serve-worker <model.c3k> [--ctx 262144] [--chunk 512] "
            "[--max-bg-promos 1] [--cpu-share 1.0] [--cpu-threads 8] [--no-graphs] "
            "[--prefix-cache] [--prefix-cache-span 8192] [--prefix-cache-max-checkpoints 32]");
    }

    // Ensure worker terminates cleanly if parent HTTP server process exits unexpectedly (no leaked GPU VRAM).
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    std::signal(SIGPIPE, SIG_IGN);

    // Isolate JSON-lines protocol channel on dup'd original stdout; route any library/loader stdout to stderr.
    const int proto_fd = dup(STDOUT_FILENO);
    if (proto_fd < 0) throw std::runtime_error("dup(STDOUT_FILENO) failed");
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) throw std::runtime_error("dup2(stderr, stdout) failed");
    FILE* proto_fp = fdopen(proto_fd, "w");
    if (!proto_fp) throw std::runtime_error("fdopen(proto_fd) failed");

    const std::string model_path = argv[2];
    int max_seq_len = 262144;
    int max_chunk = 512;

    EngineOptions eopts;
    eopts.moe_cache_mib = -1;
    eopts.cpu_miss_share = 1.0f;
    eopts.cpu_threads = 8;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;
    eopts.use_cuda_graphs = true;
    // max_bg_promos_per_tok defaults to 1 (Slice C default)

    auto require_value = [&](int& i) -> const char* {
        if (i + 1 >= argc) {
            throw std::runtime_error(std::string("Missing value for --serve-worker flag: ") + argv[i]);
        }
        return argv[++i];
    };

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ctx") == 0) max_seq_len = std::atoi(require_value(i));
        else if (std::strcmp(argv[i], "--chunk") == 0) max_chunk = std::atoi(require_value(i));
        else if (std::strcmp(argv[i], "--max-bg-promos") == 0) eopts.max_bg_promos_per_tok = std::atoi(require_value(i));
        else if (std::strcmp(argv[i], "--cpu-share") == 0) eopts.cpu_miss_share = std::strtof(require_value(i), nullptr);
        else if (std::strcmp(argv[i], "--cpu-threads") == 0) eopts.cpu_threads = std::atoi(require_value(i));
        else if (std::strcmp(argv[i], "--no-graphs") == 0) eopts.use_cuda_graphs = false;
        else if (std::strcmp(argv[i], "--spec-ngram") == 0) eopts.spec_ngram = true;
        else if (std::strcmp(argv[i], "--spec-ngram-n") == 0) eopts.spec_ngram_min = std::atoi(require_value(i));
        else if (std::strcmp(argv[i], "--kv-int8") == 0) eopts.kv_int8 = true;
        else if (std::strcmp(argv[i], "--prefix-cache") == 0) eopts.prefix_cache = true;
        else if (std::strcmp(argv[i], "--prefix-cache-span") == 0)
            eopts.prefix_cache_span = parse_strict_flag_int(require_value(i), "--prefix-cache-span");
        else if (std::strcmp(argv[i], "--prefix-cache-max-checkpoints") == 0)
            eopts.prefix_cache_max_checkpoints = parse_strict_flag_int(require_value(i), "--prefix-cache-max-checkpoints");
        else {
            throw std::runtime_error(std::string("Unknown --serve-worker argument: ") + argv[i]);
        }
    }

    if (max_chunk <= 0) {
        throw std::runtime_error("Invalid value for --chunk: must be >= 1");
    }
    if (eopts.prefix_cache_span < max_chunk ||
        (eopts.prefix_cache_span % max_chunk) != 0 ||
        eopts.prefix_cache_span > 32768) {
        throw std::runtime_error(
            "Invalid value for --prefix-cache-span (" + std::to_string(eopts.prefix_cache_span) +
            "): must satisfy span >= chunk (" + std::to_string(max_chunk) +
            "), span % chunk == 0, and span <= 32768");
    }
    if (eopts.prefix_cache_max_checkpoints < 1) {
        throw std::runtime_error(
            "Invalid value for --prefix-cache-max-checkpoints (" +
            std::to_string(eopts.prefix_cache_max_checkpoints) + "): must be >= 1");
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;

    ModelWeights weights;
    const auto cfg = load_model_for_serving(model_path, weights, lopts);
    CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double free_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
    const double total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);

    std::fprintf(stderr,
                 "[serve-worker] Ready in %.2fs | model=%s ctx=%d chunk=%d bg=%d cpu_share=%.2f(t=%d) graphs=%d | "
                 "cache=%d slots | VRAM free=%.1f/%.1f MiB\n",
                 load_s, model_path.c_str(), max_seq_len, max_chunk, eopts.max_bg_promos_per_tok,
                 eopts.cpu_miss_share, eopts.cpu_threads, eopts.use_cuda_graphs ? 1 : 0,
                 engine.expert_cache().num_slots(), free_mib, total_mib);
    std::fflush(stderr);

    std::fprintf(proto_fp,
                 "{\"event\":\"ready\",\"ctx\":%d,\"chunk\":%d,\"vocab_size\":%d,"
                 "\"cache_slots\":%d,\"max_bg_promos\":%d,\"spec_ngram\":%s,\"kv_int8\":%s,"
                 "\"prefix_cache\":%s,\"prefix_cache_span\":%d,\"prefix_cache_max_checkpoints\":%d,"
                 "\"load_s\":%.4f,\"vram_free_mib\":%.1f,\"vram_total_mib\":%.1f}\n",
                 max_seq_len, max_chunk, cfg.vocab_size,
                 engine.expert_cache().num_slots(), eopts.max_bg_promos_per_tok,
                 eopts.spec_ngram ? "true" : "false", eopts.kv_int8 ? "true" : "false",
                 eopts.prefix_cache ? "true" : "false",
                 eopts.prefix_cache_span, eopts.prefix_cache_max_checkpoints,
                 load_s, free_mib, total_mib);
    std::fflush(proto_fp);

    // Background stdin reader so {"cmd":"cancel","id":"..."} interrupts an in-flight generation promptly (~1 token).
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<std::string> pending_lines;
    std::unordered_set<std::string> cancelled_ids;
    std::string active_req_id;
    std::atomic<bool> cancel_active{false};
    bool stdin_eof = false;

    std::thread reader_thread([&]() {
        std::string rline;
        while (std::getline(std::cin, rline)) {
            if (rline.empty()) continue;
            if (rline.size() < 512) {
                try {
                    const auto msg = parse_json(rline);
                    const std::string cmd = (msg.has("cmd") && msg.at("cmd").is_string())
                        ? msg.at("cmd").str_val : std::string("generate");
                    if (cmd == "cancel") {
                        const std::string cid = (msg.has("id") && msg.at("id").is_string())
                            ? msg.at("id").str_val : std::string("");
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (cid.empty() || active_req_id == cid) {
                            cancel_active.store(true, std::memory_order_release);
                        } else {
                            if (cancelled_ids.size() > 1024) cancelled_ids.clear();
                            cancelled_ids.insert(cid);
                        }
                        continue;
                    }
                    if (cmd == "shutdown") {
                        {
                            std::lock_guard<std::mutex> lk(q_mtx);
                            cancel_active.store(true, std::memory_order_release);
                            pending_lines.push_back(std::move(rline));
                        }
                        q_cv.notify_one();
                        break;
                    }
                } catch (...) {
                    // Let main thread report structured JSON parse error
                }
            }
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                pending_lines.push_back(std::move(rline));
            }
            q_cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            stdin_eof = true;
            cancel_active.store(true, std::memory_order_release);
        }
        q_cv.notify_one();
    });

    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            q_cv.wait(lk, [&]() { return !pending_lines.empty() || stdin_eof; });
            if (pending_lines.empty()) break;
            line = std::move(pending_lines.front());
            pending_lines.pop_front();
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            const auto req = parse_json(line);
            if (!req.is_object()) {
                throw std::runtime_error("Worker request must be a JSON object");
            }
            std::string cmd = "generate";
            if (req.has("cmd")) {
                if (!req.at("cmd").is_string()) {
                    throw std::runtime_error("Worker param 'cmd' must be a string");
                }
                cmd = req.at("cmd").str_val;
            }
            if (cmd == "shutdown") {
                std::fprintf(stderr, "[serve-worker] Received shutdown command\n");
                break;
            }
            if (cmd == "ping") {
                std::fprintf(proto_fp, "{\"event\":\"pong\"}\n");
                std::fflush(proto_fp);
                continue;
            }
            if (req.has("id")) {
                if (!req.at("id").is_string()) {
                    throw std::runtime_error("Worker param 'id' must be a string");
                }
                req_id = req.at("id").str_val;
            }

            const std::vector<int32_t> input_ids = parse_worker_input_ids(req, cfg.vocab_size, max_seq_len);
            const GenerateParams gparams = parse_worker_generate_params(req, cfg.vocab_size);
            bool stream = false;
            if (req.has("stream")) {
                if (!req.at("stream").is_bool()) {
                    throw std::runtime_error("Worker param 'stream' must be a boolean");
                }
                stream = req.at("stream").bool_val;
            }
            const std::string esc_id = json_escape(req_id);

            bool already_cancelled = false;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (!req_id.empty() && cancelled_ids.erase(req_id) > 0) {
                    already_cancelled = true;
                } else {
                    active_req_id = req_id;
                    cancel_active.store(false, std::memory_order_release);
                }
            }
            if (already_cancelled) {
                std::fprintf(proto_fp,
                             "{\"event\":\"done\",\"id\":\"%s\",\"generated_ids\":[],"
                             "\"stop_reason\":\"cancelled\",\"eos_token_hit\":-1,"
                             "\"cancelled\":true,\"repeat_breaker\":false,\"repeat_period\":0,\"repeat_window\":0,\"repeat_count\":0,"
                             "\"prompt_tokens\":%zu,\"completion_tokens\":0,"
                             "\"cached_tokens\":0,\"restore_s\":0.0,"
                             "\"prefix_cache_tokens\":%d,\"prefix_cache_checkpoints\":%d,"
                             "\"prefill_s\":0.0,\"seed_s\":0.0,\"decode_s\":0.0,"
                             "\"prefill_tps\":0.0,\"decode_tps\":0.0}\n",
                             esc_id.c_str(), input_ids.size(),
                             engine.prefix_cache().valid_kv_len(),
                             engine.prefix_cache().num_span_checkpoints());
                std::fflush(proto_fp);
                std::fprintf(stderr, "[serve-worker] dropped_disconnected: id=%s prompt=%zu\n",
                             req_id.c_str(), input_ids.size());
                std::fflush(stderr);
                continue;
            }

            std::function<bool(int32_t, int)> on_tok = nullptr;
            if (stream) {
                on_tok = [&](int32_t tok, int step) -> bool {
                    if (cancel_active.load(std::memory_order_acquire)) return false;
                    if (std::fprintf(proto_fp, "{\"event\":\"tok\",\"id\":\"%s\",\"tok\":%d,\"step\":%d}\n",
                                     esc_id.c_str(), tok, step) < 0) {
                        return false;
                    }
                    return std::fflush(proto_fp) == 0;
                };
            } else {
                on_tok = [&](int32_t /*tok*/, int step) -> bool {
                    if (cancel_active.load(std::memory_order_acquire)) return false;
                    const int done_n = step + 1;
                    if (step == 0 || (done_n & 15) == 0) {
                        std::fprintf(proto_fp, "{\"event\":\"progress\",\"id\":\"%s\",\"completion_tokens\":%d}\n",
                                     esc_id.c_str(), done_n);
                        std::fflush(proto_fp);
                    }
                    return true;
                };
            }

            int last_pf_reported = -1;
            auto on_prefill_progress = [&](int done_toks, int total_toks) {
                if (cancel_active.load(std::memory_order_acquire)) return;
                const bool should_emit =
                    (last_pf_reported < 0) ||
                    (done_toks >= total_toks && done_toks > last_pf_reported) ||
                    (done_toks - last_pf_reported >= 512);
                if (!should_emit) return;
                last_pf_reported = done_toks;
                if (std::fprintf(proto_fp,
                                 "{\"event\":\"progress\",\"id\":\"%s\",\"phase\":\"prefill\","
                                 "\"prefill_tokens_done\":%d,\"prompt_tokens\":%d}\n",
                                 esc_id.c_str(), done_toks, total_toks) < 0 ||
                    std::fflush(proto_fp) != 0) {
                    cancel_active.store(true, std::memory_order_release);
                }
            };

            bool cache_event_emitted = false;
            auto on_cache_event = [&](int cached_tokens, double restore_s) {
                cache_event_emitted = true;
                if (std::fprintf(proto_fp,
                                 "{\"event\":\"cache\",\"id\":\"%s\",\"cached_tokens\":%d,\"restore_s\":%.6f}\n",
                                 esc_id.c_str(), cached_tokens, restore_s) < 0 ||
                    std::fflush(proto_fp) != 0) {
                    cancel_active.store(true, std::memory_order_release);
                }
            };

            const auto res = engine.generate(input_ids, gparams, on_tok, &cancel_active, on_prefill_progress,
                                             on_cache_event);
            const bool was_cancelled = cancel_active.load(std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                active_req_id.clear();
                cancel_active.store(false, std::memory_order_release);
            }
            if (!cache_event_emitted) {
                std::fprintf(proto_fp,
                             "{\"event\":\"cache\",\"id\":\"%s\",\"cached_tokens\":%d,\"restore_s\":%.6f}\n",
                             esc_id.c_str(), res.cached_tokens, res.restore_s);
                std::fflush(proto_fp);
            }
            const std::string stop_reason_out =
                (was_cancelled && (res.stop_reason == "stop" || res.stop_reason == "cancelled"))
                    ? std::string("cancelled") : res.stop_reason;
            const std::string ids_str = format_i32_array(res.generated_ids);
            std::fprintf(proto_fp,
                         "{\"event\":\"done\",\"id\":\"%s\",\"generated_ids\":%s,"
                         "\"stop_reason\":\"%s\",\"eos_token_hit\":%d,"
                         "\"cancelled\":%s,"
                         "\"repeat_breaker\":%s,\"repeat_period\":%d,\"repeat_window\":%d,\"repeat_count\":%d,"
                         "\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                         "\"cached_tokens\":%d,\"restore_s\":%.6f,"
                         "\"prefix_cache_tokens\":%d,\"prefix_cache_checkpoints\":%d,"
                         "\"prefill_s\":%.6f,\"seed_s\":%.6f,\"decode_s\":%.6f,"
                         "\"prefill_tps\":%.3f,\"decode_tps\":%.3f}\n",
                         esc_id.c_str(), ids_str.c_str(),
                         json_escape(stop_reason_out).c_str(), res.eos_token_hit,
                         (stop_reason_out == "cancelled") ? "true" : "false",
                         res.repeat_breaker_fired ? "true" : "false",
                         res.repeat_period, res.repeat_window, res.repeat_count,
                         res.prompt_tokens, res.completion_tokens,
                         res.cached_tokens, res.restore_s,
                         engine.prefix_cache().valid_kv_len(),
                         engine.prefix_cache().num_span_checkpoints(),
                         res.prefill_s, res.seed_s, res.decode_s,
                         res.prefill_tps, res.decode_tps);
            std::fflush(proto_fp);

            if (stop_reason_out == "cancelled") {
                std::fprintf(stderr,
                             "[serve-worker] cancelled_disconnected: id=%s prompt=%d gen=%d/%d pf=%.2fs dec=%.2fs\n",
                             req_id.c_str(), res.prompt_tokens, res.completion_tokens, gparams.max_tokens,
                             res.prefill_s, res.decode_s);
            } else if (res.repeat_breaker_fired) {
                std::fprintf(stderr,
                             "[serve-worker] repeat_breaker fired: id=%s period=%d window=%d repeats=%d completion_tokens=%d\n",
                             req_id.c_str(), res.repeat_period, res.repeat_window, res.repeat_count,
                             res.completion_tokens);
            }
            std::fprintf(stderr,
                         "[serve-worker] id=%s prompt=%d gen=%d/%d (%s) cached=%d/%d restore=%.2fms temp=%.2f fp=%.2f pp=%.2f pf=%.2fs (%.1f t/s) dec=%.2fs (%.2f t/s)\n",
                         req_id.c_str(), res.prompt_tokens, res.completion_tokens, gparams.max_tokens,
                         stop_reason_out.c_str(),
                         res.cached_tokens, res.prompt_tokens, res.restore_s * 1000.0,
                         gparams.temperature, gparams.frequency_penalty, gparams.presence_penalty,
                         res.prefill_s, res.prefill_tps, res.decode_s, res.decode_tps);
            std::fflush(stderr);
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                active_req_id.clear();
                cancel_active.store(false, std::memory_order_release);
            }
            std::fprintf(proto_fp, "{\"event\":\"error\",\"id\":\"%s\",\"message\":\"%s\"}\n",
                         json_escape(req_id).c_str(), json_escape(e.what()).c_str());
            std::fflush(proto_fp);
            std::fprintf(stderr, "[serve-worker] ERROR id=%s: %s\n", req_id.c_str(), e.what());
            std::fflush(stderr);

            // Detect sticky/fatal CUDA context errors so /health flips to 503 instead of returning 200 OK
            // while every subsequent request fails with 500. Use _Exit(2) to avoid deadlocking on reader_thread
            // (blocked in std::getline(cin)) or running CUDA destructors on a poisoned context.
            const cudaError_t last_err = cudaGetLastError();
            const cudaError_t sync_err = cudaDeviceSynchronize();
            const cudaError_t sticky_err = (sync_err != cudaSuccess) ? sync_err : last_err;
            const bool fatal_cuda =
                (sticky_err != cudaSuccess) ||
                (std::strstr(e.what(), "CUDA error") != nullptr) ||
                (std::strstr(e.what(), "cuBLAS error") != nullptr);
            if (fatal_cuda) {
                std::fprintf(stderr,
                             "[serve-worker] FATAL CUDA/device error (last=%s, sync=%s); "
                             "exiting worker non-zero so /health flips to 503\n",
                             cudaGetErrorString(last_err), cudaGetErrorString(sync_err));
                std::fflush(stderr);
                std::fclose(proto_fp);
                std::_Exit(2);
            }
        }
    }

    if (reader_thread.joinable()) reader_thread.join();
    std::fclose(proto_fp);
    return 0;
}

int run_serve_launcher(int argc, char** argv) {
    const std::string self_exe = get_self_exe_path(argc > 0 ? argv[0] : nullptr);
    // Locate repo root relative to build/cascade_engine (or CWD fallback)
    std::string root = dirname_of(dirname_of(self_exe));
    std::string py_bin = root + "/.venv/bin/python3";
    std::string srv_py = root + "/tools/cascade_server.py";
    if (!file_exists(srv_py)) {
        root = ".";
        py_bin = ".venv/bin/python3";
        srv_py = "tools/cascade_server.py";
    }
    if (!file_exists(py_bin)) {
        throw std::runtime_error("Cannot find .venv/bin/python3 (checked " + py_bin + ")");
    }
    if (!file_exists(srv_py)) {
        throw std::runtime_error("Cannot find tools/cascade_server.py (checked " + srv_py + ")");
    }

    std::vector<std::string> args_storage;
    args_storage.push_back(py_bin);
    args_storage.push_back(srv_py);
    args_storage.push_back("--engine");
    args_storage.push_back(self_exe);

    // Optional positional model path right after --serve (if argv[2] doesn't start with '-')
    int idx = 2;
    if (idx < argc && argv[idx][0] != '-') {
        args_storage.push_back("--model");
        args_storage.push_back(argv[idx]);
        ++idx;
    }
    for (; idx < argc; ++idx) {
        args_storage.push_back(argv[idx]);
    }

    std::vector<char*> c_argv;
    c_argv.reserve(args_storage.size() + 1);
    for (auto& s : args_storage) c_argv.push_back(s.data());
    c_argv.push_back(nullptr);

    execv(py_bin.c_str(), c_argv.data());
    throw std::runtime_error("execv failed for " + py_bin);
}

int run_test_guardrails() {
    auto check = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[test-guardrails] FAIL: %s\n", msg);
            std::exit(1);
        }
    };

    // 1. Exact period P=64, W=64, K=3 fires at exact token 192 (3*64)
    {
        RepeatCycleDetector det(64, 3, 1024);
        std::vector<int32_t> seq;
        int fired_at = -1, fired_p = 0;
        for (int i = 0; i < 256; ++i) {
            seq.push_back(1000 + (i % 64));
            const int p = det.push_and_check(seq);
            if (p > 0) { fired_at = static_cast<int>(seq.size()); fired_p = p; break; }
        }
        check(fired_at == 192 && fired_p == 64, "P=64 must fire at token 192 with period 64");
        std::printf("[test-guardrails] P=64 verbatim cycle -> fired at tok %d (p=%d): PASS\n", fired_at, fired_p);
    }

    // 2. Multi-sentence paragraph cycle P=110 (downstream long-form client failure shape) fires at 2*110+64=284
    {
        RepeatCycleDetector det(64, 3, 1024);
        std::vector<int32_t> seq;
        int fired_at = -1, fired_p = 0;
        // 35 unique preamble tokens followed by verbatim 110-token loop
        for (int i = 0; i < 35; ++i) {
            seq.push_back(5000 + i);
            check(det.push_and_check(seq) == 0, "preamble must not fire");
        }
        for (int i = 0; i < 400; ++i) {
            seq.push_back(2000 + (i % 110));
            const int p = det.push_and_check(seq);
            if (p > 0) { fired_at = static_cast<int>(seq.size()); fired_p = p; break; }
        }
        check(fired_at == 35 + 2 * 110 + 64 && fired_p == 110, "P=110 cycle after preamble must fire at 35+284=319");
        std::printf("[test-guardrails] P=110 multi-sentence cycle -> fired at tok %d (p=%d): PASS\n", fired_at, fired_p);
    }

    // 3. Short stuck cycle P=10 fires at 2*10+64=84; P=1 fires at 66
    {
        RepeatCycleDetector det10(64, 3, 1024);
        std::vector<int32_t> seq;
        int fired_at = -1, fired_p = 0;
        for (int i = 0; i < 200; ++i) {
            seq.push_back(300 + (i % 10));
            const int p = det10.push_and_check(seq);
            if (p > 0) { fired_at = static_cast<int>(seq.size()); fired_p = p; break; }
        }
        check(fired_at == 84 && fired_p == 10, "P=10 cycle must fire at tok 84");
        std::printf("[test-guardrails] P=10 short cycle -> fired at tok %d (p=%d): PASS\n", fired_at, fired_p);

        RepeatCycleDetector det1(64, 3, 1024);
        seq.clear();
        fired_at = -1; fired_p = 0;
        for (int i = 0; i < 100; ++i) {
            seq.push_back(42);
            const int p = det1.push_and_check(seq);
            if (p > 0) { fired_at = static_cast<int>(seq.size()); fired_p = p; break; }
        }
        check(fired_at == 66 && fired_p == 1, "P=1 stuck token must fire at tok 66");
        std::printf("[test-guardrails] P=1 stuck token -> fired at tok %d (p=%d): PASS\n", fired_at, fired_p);
    }

    // 4. Non-looping and 2-copy-only sequences must NEVER fire
    {
        RepeatCycleDetector det(64, 3, 1024);
        std::vector<int32_t> seq;
        for (int i = 0; i < 128; ++i) {
            seq.push_back(1000 + (i % 64)); // only 2 copies!
            check(det.push_and_check(seq) == 0, "2 copies only must not fire");
        }
        for (int i = 0; i < 1000; ++i) {
            seq.push_back(10000 + i);
            check(det.push_and_check(seq) == 0, "non-repeating sequence must not fire");
        }
        // Repeated 64-tok phrase with DIFFERENT middle text (non-contiguous gap) must NOT fire!
        RepeatCycleDetector det_gap(64, 3, 1024);
        std::vector<int32_t> gseq;
        for (int rep = 0; rep < 3; ++rep) {
            for (int j = 0; j < 64; ++j) {
                gseq.push_back(700 + j);
                check(det_gap.push_and_check(gseq) == 0, "non-contiguous gap repeat must not fire");
            }
            for (int j = 0; j < 20; ++j) {
                gseq.push_back(9000 + rep * 100 + j); // different separator each time!
                check(det_gap.push_and_check(gseq) == 0, "gap separator must not fire");
            }
        }
        std::printf("[test-guardrails] Non-looping / 2-copy / gapped non-cycle -> 0 false fires: PASS\n");
    }

    // 5. OpenAI frequency_penalty & presence_penalty logit adjustments
    {
        std::vector<float> logits = {5.0f, 4.8f, 4.5f, 1.0f};
        std::vector<int32_t> counts = {3, 1, 0, 0};
        std::vector<int32_t> seen = {0, 1};
        // Zero penalties -> bit-exact no-op
        auto l0 = logits;
        apply_logit_penalties(l0, seen, counts, 0.0f, 0.0f);
        check(l0 == logits, "0.0 penalties must leave logits bit-identical");
        // frequency_penalty=0.4, presence_penalty=0.2:
        // tok 0: 5.0 - (0.4*3 + 0.2) = 3.6
        // tok 1: 4.8 - (0.4*1 + 0.2) = 4.2
        // tok 2: 4.5 (unseen -> becomes new greedy argmax!)
        apply_logit_penalties(logits, seen, counts, 0.4f, 0.2f);
        check(std::abs(logits[0] - 3.6f) < 1e-6f && std::abs(logits[1] - 4.2f) < 1e-6f && logits[2] == 4.5f,
              "penalty arithmetic mismatch");
        int best = 0;
        for (int i = 1; i < 4; ++i) if (logits[i] > logits[best]) best = i;
        check(best == 2, "greedy argmax after penalty should switch from tok 0 to unseen tok 2");
        std::printf("[test-guardrails] frequency_penalty=0.4 / presence_penalty=0.2 logit shift & greedy flip: PASS\n");
    }

    // 6. Non-finite logit detection in sample_next_token_f32 (must throw instead of returning token 0)
    {
        std::mt19937_64 rng(42);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();

        // Finite logits succeed normally
        std::vector<float> ok_logits = {-1.0f, 2.5f, 9.0f, 1.0f};
        check(sample_next_token_f32(ok_logits, 0.0f, 1.0f, rng) == 2, "finite greedy argmax mismatch");

        auto expect_throws = [&](const std::vector<float>& bad, float temp, float top_p, const char* label) {
            bool threw = false;
            try {
                (void)sample_next_token_f32(bad, temp, top_p, rng);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            check(threw, label);
        };
        expect_throws({qnan, qnan, qnan, qnan}, 0.0f, 1.0f, "all-NaN greedy must throw");
        expect_throws({1.0f, qnan, 2.0f, 0.5f}, 0.0f, 1.0f, "single-NaN greedy must throw");
        expect_throws({1.0f, pinf, 2.0f, 0.5f}, 0.0f, 1.0f, "+Inf greedy must throw");
        expect_throws({1.0f, ninf, 2.0f, 0.5f}, 0.0f, 1.0f, "-Inf greedy must throw");
        expect_throws({qnan, qnan, qnan, qnan}, 0.7f, 0.9f, "all-NaN stochastic must throw");
        expect_throws({1.0f, qnan, 2.0f, 0.5f}, 0.7f, 0.9f, "single-NaN stochastic must throw");
        expect_throws({1.0f, pinf, 2.0f, 0.5f}, 0.7f, 1.0f, "+Inf stochastic must throw");
        std::printf("[test-guardrails] Non-finite logit abort (NaN/+Inf/-Inf greedy & stochastic): PASS\n");
    }

    // 7. JSON numeric parsing safety (UB-free float->int64 bounds & strtoll ERANGE checks)
    {
        auto expect_json_throws = [&](const std::string& raw, const char* label) {
            bool threw = false;
            try {
                (void)parse_json(raw);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            check(threw, label);
        };
        // Out-of-range floats that previously triggered UB in static_cast<int64_t>
        expect_json_throws("1e40", "1e40 must throw");
        expect_json_throws("-1e40", "-1e40 must throw");
        expect_json_throws("9223372036854775808.0", "+2^63 float must throw");
        expect_json_throws("-9223372036854777856.0", "below -2^63 float must throw");
        expect_json_throws("1e309", "double overflow 1e309 must throw");
        // Integer overflow (strtoll ERANGE)
        expect_json_throws("9223372036854775808", "INT64_MAX+1 must throw");
        expect_json_throws("-9223372036854775809", "INT64_MIN-1 must throw");
        expect_json_throws("99999999999999999999999999", "huge integer must throw");
        // Malformed numbers
        expect_json_throws("-", "bare minus must throw");
        expect_json_throws("1.", "trailing dot must throw");
        expect_json_throws("1e", "empty exponent must throw");
        expect_json_throws("1e+", "empty signed exponent must throw");
        // Valid boundary numbers succeed
        const auto vmax = parse_json("9223372036854775807");
        check(vmax.is_number() && !vmax.is_float && vmax.int_val == std::numeric_limits<int64_t>::max(), "INT64_MAX");
        const auto vmin = parse_json("-9223372036854775808");
        check(vmin.is_number() && !vmin.is_float && vmin.int_val == std::numeric_limits<int64_t>::min(), "INT64_MIN");
        const auto vfmin = parse_json("-9223372036854775808.0");
        check(vfmin.is_number() && vfmin.is_float && vfmin.int_val == std::numeric_limits<int64_t>::min(), "-2^63 float");
        const auto veps = parse_json("1e-05");
        check(veps.is_number() && veps.is_float && std::abs(veps.num_val - 1e-5) < 1e-12, "1e-05 float");
        std::printf("[test-guardrails] JSON numeric UB/ERANGE bounds check: PASS\n");
    }

    // 8. Worker-side defense-in-depth numeric parameter validation
    {
        constexpr int kTestVocab = 131072;
        auto expect_param_throws = [&](const std::string& raw, const char* label) {
            bool threw = false;
            try {
                const auto doc = parse_json(raw);
                (void)parse_worker_generate_params(doc, kTestVocab);
                if (doc.has("input_ids")) {
                    (void)parse_worker_input_ids(doc, kTestVocab, 262144);
                }
            } catch (const std::runtime_error&) {
                threw = true;
            }
            check(threw, label);
        };
        expect_param_throws("{\"temperature\":1e40}", "worker temp 1e40 must fail");
        expect_param_throws("{\"temperature\":1e18}", "worker temp 1e18 must fail");
        expect_param_throws("{\"temperature\":2.5}", "worker temp 2.5 must fail");
        expect_param_throws("{\"temperature\":-0.1}", "worker temp -0.1 must fail");
        expect_param_throws("{\"temperature\":\"0.5\"}", "worker temp string must fail");
        expect_param_throws("{\"top_p\":0.0}", "worker top_p 0.0 must fail");
        expect_param_throws("{\"top_p\":1e-300}", "worker top_p FP32 underflow must fail");
        expect_param_throws("{\"top_p\":1.5}", "worker top_p 1.5 must fail");
        expect_param_throws("{\"frequency_penalty\":2.5}", "worker fp 2.5 must fail");
        expect_param_throws("{\"presence_penalty\":-2.5}", "worker pp -2.5 must fail");
        expect_param_throws("{\"max_tokens\":-1}", "worker negative max_tokens must fail");
        expect_param_throws("{\"max_tokens\":3000000000}", "worker max_tokens > INT32_MAX must fail");
        expect_param_throws("{\"max_tokens\":10.5}", "worker float max_tokens must fail");
        expect_param_throws("{\"repeat_window\":-1}", "worker negative repeat_window must fail");
        expect_param_throws("{\"repeat_window\":100000}", "worker huge repeat_window must fail");
        expect_param_throws("{\"repeat_count\":-1}", "worker negative repeat_count must fail");
        expect_param_throws("{\"repeat_count\":5000}", "worker huge repeat_count must fail");
        expect_param_throws("{\"repeat_max_period\":-1}", "worker negative repeat_max_period must fail");
        expect_param_throws("{\"repeat_max_period\":100000}", "worker huge repeat_max_period must fail");
        expect_param_throws("{\"has_seed\":true,\"seed\":1.5}", "worker float seed must fail");
        expect_param_throws("{\"eos_ids\":[-1]}", "worker negative eos_id must fail");
        expect_param_throws("{\"eos_ids\":[131072]}", "worker oob eos_id must fail");
        expect_param_throws("{\"input_ids\":[4294967297]}", "worker int32-wrap input_id must fail");
        expect_param_throws("{\"cache_prompt\":1}", "worker int cache_prompt must fail");
        expect_param_throws("{\"cache_prompt\":\"true\"}", "worker string cache_prompt must fail");
        expect_param_throws("{\"cache_prompt\":null}", "worker null cache_prompt must fail");
        // Valid params succeed
        const auto valid_doc = parse_json(
            "{\"input_ids\":[1,2,3],\"max_tokens\":128,\"temperature\":0.7,\"top_p\":0.9,"
            "\"frequency_penalty\":0.4,\"presence_penalty\":-0.2,\"repeat_window\":64,"
            "\"repeat_count\":3,\"repeat_max_period\":1024,\"has_seed\":true,\"seed\":-42,"
            "\"eos_ids\":[11,2],\"clear_expert_cache\":true,\"cache_prompt\":false}");
        const auto vp = parse_worker_generate_params(valid_doc, kTestVocab);
        const auto vids = parse_worker_input_ids(valid_doc, kTestVocab, 262144);
        check(vp.max_tokens == 128 && std::abs(vp.temperature - 0.7f) < 1e-6f &&
              std::abs(vp.top_p - 0.9f) < 1e-6f && vp.has_seed && vp.seed == static_cast<uint64_t>(int64_t(-42)) &&
              !vp.cache_prompt && vids.size() == 3 && vids[0] == 1, "valid worker params mismatch");
        std::printf("[test-guardrails] Worker defense-in-depth numeric param validation: PASS\n");
    }

    std::printf("[test-guardrails] ALL 8 C++ GUARDRAIL CORE CHECKS PASS\n");
    return 0;
}

} // namespace cascade
