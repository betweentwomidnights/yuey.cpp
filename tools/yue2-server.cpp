// yue2-server: gary4local-style HTTP service for YuE2 generation, covers, and
// audio-to-score transcription. Every compute request returns a session id at
// once; a single worker thread runs jobs in order and clients poll
// /poll_status/<id>, the same contract sa3-server and the gary4local Python
// services expose to gary4juce. See docs/server.md.
#include "yue2/audio.h"
#include "yue2/continuation_splice.h"
#include "yue2/generation_pipeline.h"
#include "yue2/mert2_encoder.h"
#include "yue2/runtime_info.h"
#include "yue2/score_transform.h"
#include "yue2/transcription.h"

#include "server/base64.h"
#include "server/flac.h"
#include "server/http.h"
#include "server/json.h"
#include "server/policy.h"
#include "server/prompts.h"
#include "server/progress.h"
#include "server/training.h"
#include "yue2_ui_html.h"
#include "yue2_train_html.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace json = yue2::server::json;
using yue2::server::HttpRequest;
using yue2::server::HttpResponse;

constexpr int kDefaultPort = 8007;
// The VAE emits one 64-channel latent frame per 1920 samples at 48 kHz, and
// each semantic codec token becomes one frame.
constexpr double kSemanticTokensPerSecond = 25.0;
constexpr auto kFinishedJobLifetime = std::chrono::minutes(5);
// Automatic tier selection prefers precision; small GPUs pass --encoding.
const std::vector<std::string> kEncodingPreference = {"BF16", "F16", "Q8_0", "Q5_K_M", "Q4_K_M", "F32"};

std::atomic<bool> stop_requested{false};

void stop_signal(int) { stop_requested.store(true); }

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
        value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string upper(std::string value) {
    for (auto & c : value) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return value;
}

std::string environment(const char * name) {
    const char * value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

std::string real(double value) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output.precision(17);
    output << value;
    return output.str();
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string json_path(const fs::path & path) {
    return path.empty() ? "null" : json::quote(path.string());
}

std::uint64_t random_u64() {
    static std::mutex mutex;
    static std::mt19937_64 generator(
        std::random_device{}() ^
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::lock_guard<std::mutex> lock(mutex);
    return generator();
}

std::string random_session_id() {
    char buffer[33];
    std::snprintf(buffer, sizeof buffer, "%016llx%016llx",
        static_cast<unsigned long long>(random_u64()), static_cast<unsigned long long>(random_u64()));
    return buffer;
}

// ---------------------------------------------------------------------------
// Configuration

struct Configuration {
    fs::path training_config;
    yue2::server::HttpServerOptions http;
    fs::path models_dir = "models";
    fs::path adapters_dir;
    std::string encoding = "auto";
    fs::path generation_model;
    fs::path vae;
    fs::path tokenizer;
    fs::path transcription_model;
    fs::path semantic_tokenizer_model;
    std::string semantic_tokenizer = "mothersuperior-v9";
    // /continue's splice_source for requests that leave it out.
    bool splice_source = false;
    std::string device;
    int threads = 0;
    bool keep_models = false;
    bool force_unload = false;
    // Ceiling on planner-chosen length. Zero lets a request run to the model's
    // own ending, which suits a local install and not a shared backend.
    double natural_max_seconds = 180.0;
    // Latent frames per VAE decode window. The decode buffer grows with it:
    // 3.2 GB at the upstream 1024, 1.7 GB at 512. Beside a DAW on an 8 GB card
    // 1024 is what ran out of memory at the end of a song; 512 keeps the
    // decode below the generation stages' own peak at no measured cost in
    // time, and differs from 1024 only by accumulation noise (-58 dB RMS).
    std::int64_t vae_tile_frames = 512;
    double planning_overrun = 2.0;
    std::uint32_t planning_loop_bars = 16;
    // Defaults for instrumental requests that leave these fields out, so a
    // supervisor such as gary4local can set them for every client.
    std::string instrumental_method = "transfer";
    bool use_instrumental_adapter = true;
    std::vector<yue2::LoraAdapterSpec> loras;
    std::vector<yue2::LoraAdapterSpec> instrumental_loras;
    std::vector<yue2::LoraAdapterSpec> continuation_loras;
};

bool has(int argc, char ** argv, std::string_view name) {
    for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) == name) return true;
    }
    return false;
}

std::string option(int argc, char ** argv, std::string_view name) {
    for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) != name) continue;
        if (index + 1 == argc || std::string_view(argv[index + 1]).rfind("--", 0) == 0) {
            throw std::invalid_argument(std::string(name) + " requires a value");
        }
        return argv[index + 1];
    }
    return {};
}

std::vector<std::string> options(int argc, char ** argv, std::string_view name) {
    std::vector<std::string> output;
    for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) != name) continue;
        if (index + 1 == argc || std::string_view(argv[index + 1]).rfind("--", 0) == 0) {
            throw std::invalid_argument(std::string(name) + " requires a value");
        }
        output.emplace_back(argv[++index]);
    }
    return output;
}

yue2::LoraAdapterSpec lora_spec(const std::string & value) {
    yue2::LoraAdapterSpec output;
    const auto separator = value.rfind('=');
    if (separator == std::string::npos) {
        output.path = value;
        return output;
    }
    output.path = value.substr(0, separator);
    std::size_t used = 0;
    output.strength = std::stof(value.substr(separator + 1), &used);
    if (output.path.empty() || used != value.size() - separator - 1 ||
        !std::isfinite(output.strength)) {
        throw std::invalid_argument("--lora expects PATH or PATH=SCALE");
    }
    return output;
}

void usage(const char * executable) {
    std::cout
        << "Usage: " << executable << " [options]\n\n"
        << "Models (resolved by the GGUF naming convention; loaded on first use):\n"
        << "  --models-dir DIR             Default ./models (YUE2_MODELS_DIR)\n"
        << "  --encoding ENC               auto, BF16, F16, F32, Q8_0, Q5_K_M, Q4_K_M (YUE2_ENCODING)\n"
        << "  --model PATH --vae PATH --tokenizer PATH --transcription-model PATH\n"
        << "                               Explicit files instead of resolution\n"
        << "  --semantic-tokenizer-model PATH\n"
        << "                               Real-audio continuation tokenizer GGUF\n"
        << "  --semantic-tokenizer NAME    /continue default: mothersuperior-v9 or wannabe-v3\n"
        << "                               (YUE2_SEMANTIC_TOKENIZER)\n"
        << "  --splice-source              /continue puts the recording back over the opening unless a\n"
        << "                               request says otherwise (YUE2_SPLICE_SOURCE=1)\n"
        << "  --adapters-dir DIR           LoRA discovery, default models dir (YUE2_ADAPTERS_DIR)\n"
        << "  --lora PATH[=SCALE]          Default adapter for requests without \"loras\"; repeatable\n"
        << "  --instrumental-lora REF[=SCALE]\n"
        << "                               Adapter added whenever instrumental=true; repeatable\n"
        << "  --continuation-lora REF[=SCALE]\n"
        << "                               Matching real-audio NAR adapter for /continue; repeatable\n"
        << "  --instrumental-method M      transfer or rest, for requests that omit it (YUE2_INSTRUMENTAL_METHOD)\n"
        << "  --no-instrumental-adapter    Leave the instrumental adapter off unless a request asks\n"
        << "                               (YUE2_USE_INSTRUMENTAL_ADAPTER=0)\n"
        << "  --keep-models                Keep models resident between jobs by default\n"
        << "  --force-unload               Ignore per-request keep_models and unload after every job\n"
        << "  --device NAME                cpu, cuda, or another GGML backend (YUE2_DEVICE)\n"
        << "  --vae-tile-frames N          Latent frames per VAE decode window (default 512, YUE2_VAE_TILE_FRAMES)\n"
        << "  --threads N                  CPU worker threads\n\n"
        << "Server:\n"
        << "  --host IPV4                  Bind address (default 127.0.0.1)\n"
        << "  --port N                     Port (default 8007, YUE2_PORT)\n"
        << "  --max-body-mb N              Upload limit (default 512)\n\n"
        << "One-shot:\n"
        << "  --props                      Print the GET /props document and exit without serving\n"
        << "  --version                    Print the engine version and exit\n\n"
        << "Routes: GET /, GET /health, GET /props, GET /loras, POST /plan, POST /generate, POST /cover, POST /continue, POST /transcribe,\n"
        << "        GET /poll_status/<id>[?consume=1], POST /cancel/<id>, POST /unload,\n"
        << "        POST /score/transform\n";
}

// The real-audio tokenizers /continue can read its source with. The first came
// with the continuation adapter and needs it; the second is optional, was made
// for the stock NAR, and is picked by --semantic-tokenizer or per request.
constexpr const char * kMothersuperiorTokenizer = "mothersuperior-v9";
constexpr const char * kWannabeTokenizer = "wannabe-v3";

void check_semantic_tokenizer(const std::string & name) {
    if (name != kMothersuperiorTokenizer && name != kWannabeTokenizer) {
        throw std::invalid_argument("semantic_tokenizer must be mothersuperior-v9 or wannabe-v3");
    }
}

Configuration parse_configuration(int argc, char ** argv) {
    Configuration result;
    const auto pick = [&](std::string_view flag, const char * variable) {
        auto value = option(argc, argv, flag);
        return value.empty() ? environment(variable) : value;
    };
    result.http.port = kDefaultPort;
    if (const auto value = option(argc, argv, "--host"); !value.empty()) result.http.host = value;
    if (const auto value = pick("--port", "YUE2_PORT"); !value.empty()) result.http.port = std::stoi(value);
    if (const auto value = option(argc, argv, "--max-body-mb"); !value.empty()) {
        const auto megabytes = std::stoull(value);
        if (megabytes == 0 || megabytes > std::numeric_limits<std::uint64_t>::max() / (1024 * 1024)) {
            throw std::invalid_argument("invalid --max-body-mb");
        }
        result.http.max_request_body_bytes = megabytes * 1024 * 1024;
    }
    if (const auto value = pick("--models-dir", "YUE2_MODELS_DIR"); !value.empty()) result.models_dir = value;
    const auto adapters = pick("--adapters-dir", "YUE2_ADAPTERS_DIR");
    result.adapters_dir = adapters.empty() ? result.models_dir : fs::path(adapters);
    if (const auto value = pick("--encoding", "YUE2_ENCODING"); !value.empty()) {
        result.encoding = upper(value) == "AUTO" ? "auto" : upper(value);
        if (result.encoding != "auto" &&
            std::find(kEncodingPreference.begin(), kEncodingPreference.end(), result.encoding) ==
                kEncodingPreference.end()) {
            throw std::invalid_argument("--encoding must be auto, BF16, F16, F32, Q8_0, Q5_K_M, or Q4_K_M");
        }
    }
    result.generation_model = option(argc, argv, "--model");
    result.training_config = option(argc, argv, "--training-config");
    result.vae = option(argc, argv, "--vae");
    result.tokenizer = option(argc, argv, "--tokenizer");
    result.transcription_model = option(argc, argv, "--transcription-model");
    result.semantic_tokenizer_model = pick(
        "--semantic-tokenizer-model", "YUE2_SEMANTIC_TOKENIZER_MODEL");
    if (const auto value = pick("--semantic-tokenizer", "YUE2_SEMANTIC_TOKENIZER"); !value.empty()) {
        check_semantic_tokenizer(value);
        result.semantic_tokenizer = value;
    }
    const auto splice_source = upper(environment("YUE2_SPLICE_SOURCE"));
    result.splice_source = has(argc, argv, "--splice-source") ||
        splice_source == "1" || splice_source == "TRUE";
    result.device = option(argc, argv, "--device");
    if (const auto value = option(argc, argv, "--threads"); !value.empty()) result.threads = std::stoi(value);
    if (result.threads < 0) throw std::invalid_argument("--threads cannot be negative");
    result.keep_models = has(argc, argv, "--keep-models");
    const auto force_unload = upper(environment("YUE2_FORCE_UNLOAD"));
    result.force_unload = has(argc, argv, "--force-unload") ||
        force_unload == "1" || force_unload == "TRUE";
    if (result.force_unload) result.keep_models = false;
    {
        auto value = option(argc, argv, "--natural-max-seconds");
        if (value.empty()) value = environment("YUE2_NATURAL_MAX_SECONDS");
        if (!value.empty()) {
            result.natural_max_seconds = std::stod(value);
            if (!(result.natural_max_seconds >= 0.0) ||
                result.natural_max_seconds > 900.0) {
                throw std::invalid_argument(
                    "--natural-max-seconds must be in [0, 900] seconds");
            }
        }
    }
    {
        auto value = option(argc, argv, "--vae-tile-frames");
        if (value.empty()) value = environment("YUE2_VAE_TILE_FRAMES");
        if (!value.empty()) {
            result.vae_tile_frames = std::stoll(value);
            if (result.vae_tile_frames < 32 || result.vae_tile_frames > 24576) {
                throw std::invalid_argument("--vae-tile-frames must be in [32, 24576]");
            }
        }
    }
    {
        auto value = option(argc, argv, "--instrumental-method");
        if (value.empty()) value = environment("YUE2_INSTRUMENTAL_METHOD");
        if (!value.empty()) {
            if (value != "transfer" && value != "rest") {
                throw std::invalid_argument("--instrumental-method must be transfer or rest");
            }
            result.instrumental_method = value;
        }
        const auto adapter = upper(environment("YUE2_USE_INSTRUMENTAL_ADAPTER"));
        if (has(argc, argv, "--no-instrumental-adapter") || adapter == "0" || adapter == "FALSE") {
            result.use_instrumental_adapter = false;
        }
    }
    {
        auto value = option(argc, argv, "--planning-loop-bars");
        if (value.empty()) value = environment("YUE2_PLANNING_LOOP_BARS");
        if (!value.empty()) {
            const auto parsed = std::stoul(value);
            if (parsed > 1024) {
                throw std::invalid_argument("--planning-loop-bars must be at most 1024; 0 disables it");
            }
            result.planning_loop_bars = static_cast<std::uint32_t>(parsed);
        }
    }
    {
        auto value = option(argc, argv, "--planning-overrun");
        if (value.empty()) value = environment("YUE2_PLANNING_OVERRUN");
        if (!value.empty()) {
            result.planning_overrun = std::stod(value);
            if (!(result.planning_overrun >= 0.0) || result.planning_overrun > 100.0) {
                throw std::invalid_argument(
                    "--planning-overrun must be in [0, 100]; 0 disables the stop");
            }
        }
    }
    for (const auto & value : options(argc, argv, "--lora")) result.loras.push_back(lora_spec(value));
    for (const auto & value : options(argc, argv, "--instrumental-lora")) {
        result.instrumental_loras.push_back(lora_spec(value));
    }
    if (const auto value = environment("YUE2_INSTRUMENTAL_LORA"); !value.empty()) {
        result.instrumental_loras.push_back(lora_spec(value));
    }
    for (const auto & value : options(argc, argv, "--continuation-lora")) {
        result.continuation_loras.push_back(lora_spec(value));
    }
    if (const auto value = environment("YUE2_CONTINUATION_LORA"); !value.empty()) {
        result.continuation_loras.push_back(lora_spec(value));
    }
    return result;
}

// ---------------------------------------------------------------------------
// Model and adapter resolution

std::vector<fs::path> gguf_files(const fs::path & directory) {
    std::vector<fs::path> output;
    std::error_code error;
    if (!fs::is_directory(directory, error)) return output;
    const auto collect = [&](const fs::path & folder) {
        for (const auto & entry : fs::directory_iterator(folder, error)) {
            if (entry.is_regular_file(error) && entry.path().extension() == ".gguf") {
                output.push_back(entry.path());
            }
        }
    };
    collect(directory);
    // One level deeper covers the converter's models/YuE2-3B-GGUF/ layout.
    for (const auto & entry : fs::directory_iterator(directory, error)) {
        if (entry.is_directory(error)) collect(entry.path());
    }
    std::sort(output.begin(), output.end());
    return output;
}

std::optional<fs::path> find_component(
    const fs::path & directory,
    const std::string & component,
    const std::vector<std::string> & encodings) {
    const auto found = yue2::find_model_file(
        yue2::inspect_model_files(directory.string()), component, encodings);
    return found ? std::optional<fs::path>(found->path) : std::nullopt;
}

struct GenerationPaths {
    fs::path model;
    fs::path vae;
    fs::path tokenizer;
};

GenerationPaths resolve_generation(
    const Configuration & configuration,
    const std::string & requested_encoding = {}) {
    GenerationPaths paths;
    if (!configuration.generation_model.empty()) {
        paths.model = configuration.generation_model;
    } else {
        const auto & encoding = requested_encoding.empty() ? configuration.encoding : requested_encoding;
        const auto encodings = encoding == "auto"
            ? kEncodingPreference
            : std::vector<std::string>{encoding};
        const auto found = find_component(configuration.models_dir, "generation", encodings);
        if (!found) {
            throw std::runtime_error(
                "no YuE2 generation GGUF (" +
                (encoding == "auto" ? std::string("any encoding") : encoding) +
                ") under " + configuration.models_dir.string());
        }
        paths.model = *found;
    }
    if (!configuration.vae.empty()) {
        paths.vae = configuration.vae;
    } else if (const auto found = find_component(configuration.models_dir, "vae", {"F16", "F32"})) {
        paths.vae = *found;
    } else {
        throw std::runtime_error("no yue2-vae GGUF under " + configuration.models_dir.string());
    }
    if (!configuration.tokenizer.empty()) {
        paths.tokenizer = configuration.tokenizer;
    } else {
        // The converter writes sidecars/; the published repo and the models
        // scripts put yue2-qwen.tiktoken flat beside the GGUFs.
        const auto folder = paths.model.parent_path();
        for (const fs::path & candidate : {
                 folder / "sidecars" / "yue2-qwen.tiktoken", folder / "yue2-qwen.tiktoken",
                 folder / "qwen.tiktoken",
                 configuration.models_dir / "sidecars" / "yue2-qwen.tiktoken",
                 configuration.models_dir / "yue2-qwen.tiktoken",
                 configuration.models_dir / "qwen.tiktoken"}) {
            std::error_code error;
            if (fs::is_regular_file(candidate, error)) {
                paths.tokenizer = candidate;
                break;
            }
        }
        if (paths.tokenizer.empty()) {
            throw std::runtime_error("no qwen.tiktoken beside " + paths.model.string());
        }
    }
    return paths;
}

fs::path resolve_transcription(const Configuration & configuration) {
    if (!configuration.transcription_model.empty()) return configuration.transcription_model;
    if (const auto found = find_component(configuration.models_dir, "transcription", {"F16", "F32"})) {
        return *found;
    }
    throw std::runtime_error("no sheetsage2-mert2 GGUF under " + configuration.models_dir.string());
}

fs::path resolve_semantic_tokenizer(const Configuration & configuration, const std::string & name) {
    if (name == kWannabeTokenizer) {
        if (const auto found = find_component(
                configuration.models_dir, "causal-semantic-tokenizer", {"F16", "F32"})) {
            return *found;
        }
        throw std::runtime_error(
            "no yue2-wannabe-tokenizer GGUF under " + configuration.models_dir.string());
    }
    if (!configuration.semantic_tokenizer_model.empty()) {
        return configuration.semantic_tokenizer_model;
    }
    if (const auto found = find_component(
            configuration.models_dir, "semantic-tokenizer", {"F16", "F32"})) {
        return *found;
    }
    throw std::runtime_error(
        "no yue2 semantic-tokenizer GGUF under " + configuration.models_dir.string());
}

// <name>-v1.0-F16-LoRA.gguf -> <name>
std::string adapter_name(const std::string & filename) {
    constexpr std::string_view kSuffix = "-LoRA.gguf";
    if (!ends_with(filename, kSuffix)) return {};
    std::string stem = filename.substr(0, filename.size() - kSuffix.size());
    auto dash = stem.rfind('-');
    if (dash == std::string::npos) return stem;
    stem.resize(dash); // Encoding
    dash = stem.rfind('-');
    if (dash != std::string::npos && dash + 1 < stem.size() && stem[dash + 1] == 'v') stem.resize(dash);
    return stem;
}

std::vector<std::pair<std::string, fs::path>> list_adapters(const fs::path & directory) {
    std::vector<std::pair<std::string, fs::path>> output;
    for (const auto & file : gguf_files(directory)) {
        const auto name = adapter_name(file.filename().string());
        if (!name.empty()) output.emplace_back(name, file);
    }
    return output;
}

std::string loras_json(const std::vector<yue2::LoraAdapterSpec> & adapters) {
    std::string output = "[";
    for (const auto & spec : adapters) {
        if (output.size() > 1) output += ',';
        output += "{\"name\":" + json::quote(adapter_name(fs::path(spec.path).filename().string())) +
            ",\"path\":" + json_path(spec.path) + ",\"strength\":" + real(spec.strength) + "}";
    }
    return output + "]";
}

fs::path resolve_adapter(const Configuration & configuration, const std::string & reference) {
    std::error_code error;
    const fs::path candidate(reference);
    if (candidate.extension() == ".gguf") {
        if (fs::is_regular_file(candidate, error)) return candidate;
        if (fs::is_regular_file(configuration.adapters_dir / candidate, error)) {
            return configuration.adapters_dir / candidate;
        }
        throw std::invalid_argument("LoRA adapter not found: " + reference);
    }
    for (const auto & [name, path] : list_adapters(configuration.adapters_dir)) {
        if (name == reference) return path;
    }
    throw std::invalid_argument("unknown LoRA adapter: " + reference);
}

void discover_published_adapters(Configuration & configuration) {
    for (const auto & [name, path] : list_adapters(configuration.adapters_dir)) {
        if (name == "yue2-instrumental-cot-full" &&
            configuration.instrumental_loras.empty()) {
            configuration.instrumental_loras.push_back({path.string(), 1.0F});
            std::cerr << "[yue2-server] discovered instrumental adapter: "
                      << path.string() << '\n';
        } else if (name == "yue2-realaudio-nar-v9" &&
                   configuration.continuation_loras.empty()) {
            configuration.continuation_loras.push_back({path.string(), 1.0F});
            std::cerr << "[yue2-server] discovered continuation adapter: "
                      << path.string() << '\n';
        }
    }
}

// ---------------------------------------------------------------------------
// Request parsing helpers

bool present(const json::Value & object, std::string_view key) {
    const auto * value = object.find(key);
    return value && value->type != json::Type::null;
}

std::string first_string(const json::Value & object, std::initializer_list<std::string_view> keys) {
    for (const auto key : keys) {
        if (present(object, key)) return json::string(object, key);
    }
    return {};
}

std::string header(const HttpRequest & request, const std::string & name) {
    const auto found = request.headers.find(name);
    return found == request.headers.end() ? std::string{} : found->second;
}

bool query_flag(const std::string & query, std::string_view name) {
    std::size_t start = 0;
    while (start <= query.size()) {
        const auto end = std::min(query.find('&', start), query.size());
        const std::string_view pair(query.data() + start, end - start);
        if (pair == name || pair == std::string(name) + "=1" || pair == std::string(name) + "=true") {
            return true;
        }
        start = end + 1;
    }
    return false;
}

json::Value parse_object(const std::string & body) {
    json::Value root;
    try {
        root = json::parse(body);
    } catch (const std::exception & error) {
        throw std::invalid_argument(std::string("invalid JSON: ") + error.what());
    }
    if (root.type != json::Type::object) throw std::invalid_argument("request body must be a JSON object");
    return root;
}

yue2::SymbolicMode symbolic_mode(const std::string & value) {
    if (value == "off") return yue2::SymbolicMode::off;
    if (value == "melody") return yue2::SymbolicMode::melody;
    if (value == "full") return yue2::SymbolicMode::full;
    throw std::invalid_argument("symbolic_mode must be off, melody, or full");
}

bool melody_only(const std::string & value) {
    if (value.empty() || value == "melody") return true;
    if (value == "full") return false;
    throw std::invalid_argument("transcription mode must be melody or full");
}

// The one float-to-16-bit rule, so the WAV and FLAC paths carry identical
// samples: FLAC decodes to exactly what the WAV would have held.
std::int16_t pcm16(float sample) {
    const float clamped = std::isfinite(sample) ? std::clamp(sample, -1.0F, 1.0F) : 0.0F;
    return static_cast<std::int16_t>(std::lrint(clamped * 32767.0F));
}

// 16-bit PCM is what the gary4local services return and gary4juce expects.
std::vector<std::uint8_t> encode_wav_pcm16(
    const std::vector<float> & samples,
    std::int32_t sample_rate,
    std::int32_t channels) {
    const std::uint64_t data_bytes = static_cast<std::uint64_t>(samples.size()) * 2;
    if (data_bytes > std::numeric_limits<std::uint32_t>::max() - 36) {
        throw std::runtime_error("audio is too long for a WAV file");
    }
    std::vector<std::uint8_t> output;
    output.reserve(44 + static_cast<std::size_t>(data_bytes));
    const auto text = [&](const char * value) { output.insert(output.end(), value, value + 4); };
    const auto u16 = [&](std::uint32_t value) {
        output.push_back(static_cast<std::uint8_t>(value & 255));
        output.push_back(static_cast<std::uint8_t>((value >> 8) & 255));
    };
    const auto u32 = [&](std::uint32_t value) {
        u16(value & 0xffff);
        u16(value >> 16);
    };
    text("RIFF");
    u32(static_cast<std::uint32_t>(36 + data_bytes));
    text("WAVE");
    text("fmt ");
    u32(16);
    u16(1);
    u16(static_cast<std::uint32_t>(channels));
    u32(static_cast<std::uint32_t>(sample_rate));
    u32(static_cast<std::uint32_t>(sample_rate * channels * 2));
    u16(static_cast<std::uint32_t>(channels * 2));
    u16(16);
    text("data");
    u32(static_cast<std::uint32_t>(data_bytes));
    for (const float sample : samples) u16(static_cast<std::uint16_t>(pcm16(sample)));
    return output;
}

// Lossless and roughly half the size of the WAV, for the network: a finished
// song is otherwise tens of megabytes of base64 in one poll response.
std::vector<std::uint8_t> encode_flac_pcm16(
    const std::vector<float> & samples,
    std::int32_t sample_rate,
    std::int32_t channels) {
    std::vector<std::int16_t> pcm(samples.size());
    std::transform(samples.begin(), samples.end(), pcm.begin(), pcm16);
    return yue2::server::encode_flac_pcm16(
        pcm, static_cast<std::uint32_t>(sample_rate), static_cast<std::uint32_t>(channels));
}

// What `audio_format` accepts, so a client can ask for FLAC only from a server
// that answers it; older servers reject the value outright.
const std::string kAudioFormatsJson =
    "\"audio_formats\":[\"wav\",\"wav_float\",\"flac\",\"auto\"]";

// The ops POST /score/transform takes, so a score editor shows only the
// buttons this server can apply.
const std::string kScoreTransformsJson =
    "\"score_transforms\":[\"half_time\",\"double_time\",\"transpose\","
    "\"melody_to_instrument\",\"swap_lanes\",\"drop_chords\",\"rephrase_6_8\",\"rephrase_4_4\"]";

HttpResponse failure(int status, const std::string & message) {
    return yue2::server::json_response(
        "{\"success\":false,\"error\":" + json::quote(message) + "}", status);
}

// ---------------------------------------------------------------------------
// Jobs

enum class JobKind { plan, generate, cover, continue_audio, transcribe };

const char * job_kind_name(JobKind kind) {
    switch (kind) {
        case JobKind::plan: return "plan";
        case JobKind::generate: return "generate";
        case JobKind::cover: return "cover";
        case JobKind::continue_audio: return "continue";
        case JobKind::transcribe: return "transcribe";
    }
    return "job";
}

struct Job {
    std::string id;
    JobKind kind = JobKind::generate;

    // Request, fixed at submission.
    yue2::SongRequest song;
    yue2::GenerationRunOptions run;
    std::vector<yue2::LoraAdapterSpec> loras;
    std::vector<yue2::LoraAdapterSpec> render_loras;
    yue2::audio::MonoAudio input;
    yue2::TranscriptionOptions transcription;
    std::uint32_t continuation_bars = 0;
    // /continue: the upload in its own channels, spliced back over the rebuilt
    // opening, and whether the flow is held to its latents on the way there.
    yue2::audio::PcmAudio source;
    bool splice_source = false;
    bool anchor_source = false;
    yue2::ContinuationSpliceOptions splice_options;
    bool keep_models = false;
    std::string audio_format = "wav";      // always concrete once parsed
    std::string inbound_format;             // the upload's container, when there is one
    std::string encoding = "auto";
    std::atomic<bool> cancel{false};

    // Progress and result, guarded by ServerState::jobs_mutex_.
    std::string status = "queued";
    std::string stage = "queued";
    int progress = 0;
    std::uint32_t step = 0;
    std::uint32_t total_steps = 0;
    std::string audio_data;
    std::string abc;
    std::string midi_data;
    std::string melody_midi_data;
    std::string vocal_midi_data;
    std::string instrumental_midi_data;
    std::string chords_midi_data;
    std::string events_json;
    std::string error;
    bool cancelled = false;
    std::size_t semantic_frames = 0;
    std::size_t semantic_prefix_frames = 0;
    bool instrumental_adapter = false;
    bool continuation_adapter = false;
    std::string semantic_tokenizer;
    double tokenizer_gain_db = 0.0;
    yue2::ContinuationSpliceResult splice;
    std::size_t anchored_frames = 0;
    bool abc_truncated = false;
    bool abc_repaired = false;
    bool semantic_truncated = false;
    std::uint32_t score_bars = 0;
    double score_duration_seconds = 0.0;
    std::uint32_t semantic_budget = 0;
    double duration_seconds = 0.0;
    std::chrono::steady_clock::time_point finished;

    // Where the time went, one entry per stage as update() saw it, so every
    // job can log a one-line summary that a tester can copy out of
    // gary4local without setting any debug variables.
    struct StageTime {
        std::string name;
        std::chrono::steady_clock::time_point started;
        double seconds = 0.0;
        std::uint32_t step = 0;
        std::uint32_t total = 0;
    };
    std::vector<StageTime> timeline;

    bool done() const { return status == "completed" || status == "failed"; }
};

void set_midi_exports(Job & job, const yue2::TranscriptionMidiExports & exports) {
    const auto encode = [](const std::vector<std::uint8_t> & data) {
        return data.empty()
            ? std::string{}
            : yue2::server::base64_encode(data.data(), data.size());
    };
    job.midi_data = encode(exports.transcription);
    job.melody_midi_data = encode(exports.melody);
    job.vocal_midi_data = encode(exports.vocal);
    job.instrumental_midi_data = encode(exports.instrumental);
    job.chords_midi_data = encode(exports.chords);
}

void append_midi_json(std::string & body, const Job & job) {
    if (job.midi_data.empty()) return;
    body += ",\"midi_data\":\"" + job.midi_data +
        "\",\"midi_files\":{\"transcription.mid\":\"" + job.midi_data +
        "\",\"melody.mid\":\"" + job.melody_midi_data +
        "\",\"melody_vocal.mid\":\"" + job.vocal_midi_data +
        "\",\"melody_instrumental.mid\":\"" + job.instrumental_midi_data + "\"";
    if (!job.chords_midi_data.empty()) {
        body += ",\"chords.mid\":\"" + job.chords_midi_data + "\"";
    }
    body += "}";
}

class ServerState {
public:
    explicit ServerState(Configuration configuration)
        : configuration_(std::move(configuration)), training_(configuration_.training_config), worker_([this]() { work(); }) {}

    ~ServerState() {
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            stopping_ = true;
            if (running_) running_->cancel.store(true);
        }
        jobs_ready_.notify_all();
        worker_.join();
    }

    ServerState(const ServerState &) = delete;
    ServerState & operator=(const ServerState &) = delete;

    HttpResponse handle(const HttpRequest & request) {
        try {
            const auto & path = request.path;
            const bool get = request.method == "GET";
            const bool post = request.method == "POST";
            if (path == "/" || path == "/index.html") return get ? ui() : not_allowed();
            if (path == "/training" || path == "/training/") {
                if (!get) return not_allowed();
                HttpResponse response; response.content_type = "text/html; charset=utf-8";
                response.body.assign(reinterpret_cast<const char *>(yue2::ui::train_html), yue2::ui::train_html_size);
                response.headers.emplace("Cache-Control", "no-cache"); return response;
            }
            if (starts_with(path, "/training/api")) {
                std::lock_guard<std::mutex> admission(admission_mutex_);
                return training_.handle(request, [this]() {
                    std::lock_guard<std::mutex> jobs(jobs_mutex_);
                    if (running_ || !queue_.empty()) return false;
                    std::unique_lock<std::mutex> models(models_mutex_, std::try_to_lock);
                    if (!models.owns_lock()) return false;
                    release_models(); return true;
                });
            }
            if (path == "/health") return get ? health() : not_allowed();
            if (path == "/props") return get ? props() : not_allowed();
            if (path == "/loras") return get ? loras() : not_allowed();
            if (path == "/plan") return post ? submit(request, JobKind::plan) : not_allowed();
            if (path == "/generate") return post ? submit(request, JobKind::generate) : not_allowed();
            if (path == "/cover") return post ? submit(request, JobKind::cover) : not_allowed();
            if (path == "/continue") return post ? submit(request, JobKind::continue_audio) : not_allowed();
            // Style prompts for a client's dice button. Static, so no job and no
            // model load: a client may call it before anything is warm.
            if (path == "/prompts") {
                if (!get) return not_allowed();
                return yue2::server::json_response(yue2::server::dice_prompts_json());
            }

            if (path == "/transcribe") return post ? submit(request, JobKind::transcribe) : not_allowed();
            if (path == "/unload") return post ? unload() : not_allowed();
            if (path == "/score/transform") return post ? transform_score(request) : not_allowed();
            if (starts_with(path, "/poll_status/")) {
                return get ? poll(path.substr(std::strlen("/poll_status/")), request.query) : not_allowed();
            }
            if (starts_with(path, "/cancel/")) {
                return post ? cancel(path.substr(std::strlen("/cancel/"))) : not_allowed();
            }
            return failure(404, "route not found");
        } catch (const std::invalid_argument & error) {
            return failure(400, error.what());
        } catch (const std::exception & error) {
            return failure(500, error.what());
        }
    }

private:
    static HttpResponse not_allowed() { return failure(405, "method is not allowed for this route"); }

    // --- HTTP handlers ------------------------------------------------------

    HttpResponse ui() {
        HttpResponse response;
        response.content_type = "text/html; charset=utf-8";
        response.body.assign(
            reinterpret_cast<const char *>(yue2::ui::index_html), yue2::ui::index_html_size);
        response.headers.emplace("Cache-Control", "no-cache");
        response.headers.emplace("X-Content-Type-Options", "nosniff");
        return response;
    }

    HttpResponse health() {
        std::string generation;
        try {
            const auto paths = resolve_generation(configuration_);
            generation = "{\"available\":true,\"loaded\":" + json_bool(generator_loaded_.load()) +
                ",\"model\":" + json_path(paths.model) + ",\"vae\":" + json_path(paths.vae) +
                ",\"tokenizer\":" + json_path(paths.tokenizer) + "}";
        } catch (const std::exception & error) {
            generation = "{\"available\":false,\"loaded\":false,\"error\":" + json::quote(error.what()) + "}";
        }
        std::string transcription;
        try {
            transcription = "{\"available\":true,\"loaded\":" + json_bool(transcriber_loaded_.load()) +
                ",\"model\":" + json_path(resolve_transcription(configuration_)) + "}";
        } catch (const std::exception & error) {
            transcription = "{\"available\":false,\"loaded\":false,\"error\":" + json::quote(error.what()) + "}";
        }
        std::string continuation;
        try {
            continuation = "{\"available\":true,\"model\":" +
                json_path(resolve_semantic_tokenizer(configuration_, configuration_.semantic_tokenizer)) +
                ",\"tokenizer\":" + json::quote(configuration_.semantic_tokenizer) +
                ",\"adapter_configured\":" +
                json_bool(!configuration_.continuation_loras.empty()) + "}";
        } catch (const std::exception & error) {
            continuation = "{\"available\":false,\"error\":" +
                json::quote(error.what()) + "}";
        }
        bool busy = false;
        std::size_t queued = 0;
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            busy = static_cast<bool>(running_);
            queued = queue_.size();
        }
        const auto device = configuration_.device.empty() ? environment("YUE2_DEVICE") : configuration_.device;
        busy = busy || training_.active();
        return yue2::server::json_response(
            "{\"status\":\"ok\",\"service\":\"yue2\",\"api_version\":1,\"version\":" + json::quote(yue2::version()) +
            ",\"device\":" + json::quote(device.empty() ? "auto" : device) +
            ",\"encoding\":" + json::quote(configuration_.encoding) +
            ",\"models_dir\":" + json_path(configuration_.models_dir) +
            ",\"keep_models\":" + json_bool(configuration_.keep_models) +
            ",\"force_unload\":" + json_bool(configuration_.force_unload) +
            "," + yue2::server::generation_policy_json(generation_policy()) +
            ",\"busy\":" + json_bool(busy) + ",\"queued\":" + std::to_string(queued) +
            ",\"generation\":" + generation + ",\"transcription\":" + transcription +
            ",\"continuation\":" + continuation + "," + kAudioFormatsJson +
            "," + kScoreTransformsJson + "}");
    }

    HttpResponse props() {
        const auto devices = yue2::available_devices();
        std::uint64_t accelerator_total = 0;
        std::uint64_t accelerator_free = 0;
        bool have_accelerator = false;
        bool have_discrete = false;
        for (const auto & device : devices) {
            const bool discrete = device.type == yue2::DeviceType::gpu;
            const bool integrated = device.type == yue2::DeviceType::integrated_gpu;
            if (!discrete && (!integrated || have_discrete)) continue;
            have_accelerator = true;
            if ((discrete && !have_discrete) || device.memory_total_bytes > accelerator_total) {
                have_discrete = discrete;
                accelerator_total = device.memory_total_bytes;
                accelerator_free = device.memory_free_bytes;
            }
        }

        const auto files = yue2::inspect_model_files(configuration_.models_dir.string());
        const auto tiers = yue2::quantization_tiers(files, accelerator_total, accelerator_free);
        std::string body =
            "{\"success\":true,\"service\":\"yue2\",\"api_version\":1,\"version\":" +
            json::quote(yue2::version()) +
            ",\"continuation_tokenizer\":" + json::quote(configuration_.semantic_tokenizer) +
            ",\"continuation_splice_source\":" + json_bool(configuration_.splice_source) +
            ",\"capabilities\":{\"plan\":true,\"generate\":true,\"transcribe\":true,\"cover\":true,\"continue\":true,"
            "\"planning_controls\":true,\"render_loras\":true,\"instrumental\":true,"
            "\"instrumental_adapter\":" + json_bool(!configuration_.instrumental_loras.empty()) + ","
            "\"continuation_adapter\":" + json_bool(!configuration_.continuation_loras.empty()) + ","
            "\"instrumental_best_effort\":" + json_bool(configuration_.instrumental_loras.empty()) + ","
            "\"vocal_rest_experiment\":true,"
            "\"instrumental_methods\":[\"transfer\",\"rest\"],"
            "\"score_editing\":true,\"score_aligned_generation\":true,\"score_sampling\":true,"
            "\"continuation_splice\":true,"
            "\"semantic_tokenizers\":" + semantic_tokenizers_json() + ","
            "\"model_downloads\":false," + kAudioFormatsJson + "," + kScoreTransformsJson +
            "},\"devices\":[";
        for (std::size_t index = 0; index < devices.size(); ++index) {
            const auto & device = devices[index];
            if (index) body.push_back(',');
            body += "{\"index\":" + std::to_string(device.index) +
                ",\"name\":" + json::quote(device.name) +
                ",\"description\":" + json::quote(device.description) +
                ",\"backend\":" + json::quote(device.backend) +
                ",\"id\":" + json::quote(device.id) +
                ",\"type\":" + json::quote(yue2::device_type_name(device.type)) +
                ",\"memory_free_bytes\":" + std::to_string(device.memory_free_bytes) +
                ",\"memory_total_bytes\":" + std::to_string(device.memory_total_bytes) + "}";
        }
        body += "],\"hardware\":{\"accelerator_available\":" + json_bool(have_accelerator) +
            ",\"memory_free_bytes\":" + std::to_string(accelerator_free) +
            ",\"memory_total_bytes\":" + std::to_string(accelerator_total) +
            ",\"recommended_encoding\":" +
            json::quote(yue2::recommended_quantization(accelerator_total)) + "},\"models\":{\"directory\":" +
            json_path(configuration_.models_dir) + ",\"tiers\":[";
        for (std::size_t index = 0; index < tiers.size(); ++index) {
            const auto & tier = tiers[index];
            if (index) body.push_back(',');
            body += "{\"encoding\":" + json::quote(tier.encoding) +
                ",\"label\":" + json::quote(tier.label) +
                ",\"estimated_model_bytes\":" + std::to_string(tier.estimated_model_bytes) +
                ",\"recommended_vram_bytes\":" + std::to_string(tier.recommended_vram_bytes) +
                ",\"installed\":" + json_bool(tier.installed) +
                ",\"model\":" + (tier.model_path.empty() ? std::string("null") : json::quote(tier.model_path)) +
                ",\"installed_bytes\":" + std::to_string(tier.installed_bytes) +
                ",\"fits_total_memory\":" + json_bool(tier.fits_total_memory) +
                ",\"fits_free_memory\":" + json_bool(tier.fits_free_memory) +
                ",\"recommended\":" + json_bool(tier.recommended) + "}";
        }
        body += "],\"files\":[";
        for (std::size_t index = 0; index < files.size(); ++index) {
            const auto & file = files[index];
            if (index) body.push_back(',');
            body += "{\"name\":" + json::quote(file.name) +
                ",\"path\":" + json::quote(file.path) +
                ",\"component\":" + json::quote(file.component) +
                ",\"encoding\":" + json::quote(file.encoding) +
                ",\"size_bytes\":" + std::to_string(file.size_bytes) +
                ",\"metadata_classified\":" + json_bool(file.metadata_classified) + "}";
        }
        body += "]},\"defaults\":{\"encoding\":" + json::quote(configuration_.encoding) +
            ",\"device\":" + json::quote(configuration_.device.empty() ? "auto" : configuration_.device) +
            ",\"keep_models\":" + json_bool(configuration_.keep_models) +
            ",\"force_unload\":" + json_bool(configuration_.force_unload) +
            "," + yue2::server::generation_policy_json(generation_policy()) + "}}";
        return yue2::server::json_response(std::move(body));
    }

    HttpResponse loras() {
        std::string body = "{\"success\":true,\"adapters_dir\":" + json_path(configuration_.adapters_dir) +
            ",\"loras\":[";
        std::size_t index = 0;
        for (const auto & [name, path] : list_adapters(configuration_.adapters_dir)) {
            if (index) body.push_back(',');
            body += "{\"index\":" + std::to_string(index++) + ",\"name\":" + json::quote(name) +
                ",\"path\":" + json_path(path);
            auto metadata = path; metadata.replace_extension(".training.json");
            if (fs::exists(metadata)) {
                try { body += ",\"training\":" + json::stringify(json::parse(yue2::server::training::read(metadata))); }
                catch (const std::exception &) { /* An incomplete sidecar does not hide legacy adapters. */ }
            }
            body += "}";
        }
        body += "]}";
        return yue2::server::json_response(std::move(body));
    }

    HttpResponse submit(const HttpRequest & request, JobKind kind) {
        std::lock_guard<std::mutex> admission(admission_mutex_);
        if (training_.active()) return failure(409, "training owns the device; stop it or wait for completion");
        if (header(request, "content-type").rfind("application/json", 0) != 0) {
            return failure(415, "send application/json");
        }
        const auto root = parse_object(request.body);
        auto job = std::make_shared<Job>();
        job->kind = kind;
        job->keep_models = configuration_.force_unload
            ? false : json::boolean(root, "keep_models", configuration_.keep_models);

        if ((kind == JobKind::cover || kind == JobKind::continue_audio) &&
            (present(root, "abc") || present(root, "abc_prefix") || present(root, "planning"))) {
            throw std::invalid_argument(
                kind == JobKind::cover
                    ? "/cover scores audio_data itself; use /generate to supply abc"
                    : "/continue transcribes and extends audio_data itself; abc, abc_prefix, and planning are not accepted");
        }
        if (kind == JobKind::cover || kind == JobKind::continue_audio ||
            kind == JobKind::transcribe) {
            const auto encoded = json::string(root, "audio_data");
            if (encoded.empty()) throw std::invalid_argument("audio_data (base64 WAV or FLAC) is required");
            const auto upload = yue2::server::base64_decode(encoded);
            job->inbound_format = yue2::audio::sniff_audio_container(upload.data(), upload.size());
            try {
                job->input = yue2::audio::decode_audio_mono(upload.data(), upload.size());
            } catch (const std::exception & error) {
                throw std::invalid_argument(std::string("audio_data is not a readable WAV or FLAC: ") + error.what());
            }
            if (job->input.samples.empty()) throw std::invalid_argument("audio_data contains no samples");
            if (kind == JobKind::continue_audio) {
                parse_splice(root, *job, upload, configuration_.splice_source);
            }
            job->transcription.melody_only = melody_only(first_string(root, {"transcription_mode", "mode"}));
            // A clip sent here nearly always starts on bar one, but SheetSage2's
            // tracker often finds its first downbeat late, and the lead-in became
            // a short bar of rests at the start of every render. Covers and
            // transcriptions drop it; audio continuation keeps it, because its
            // score has to stay on the source audio's timeline.
            const auto pickup = json::string(
                root, "pickup", kind == JobKind::continue_audio ? "keep" : "drop");
            if (pickup != "keep" && pickup != "drop") {
                throw std::invalid_argument("pickup must be keep or drop");
            }
            job->transcription.pickup = pickup == "drop" ? yue2::Pickup::drop : yue2::Pickup::keep;
        }
        if (kind != JobKind::transcribe) {
            parse_song(root, *job);
            refuse_overlong_source(*job);
        }

        job->id = random_session_id();
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            prune_locked();
            jobs_[job->id] = job;
            queue_.push_back(job);
        }
        jobs_ready_.notify_one();
        std::string body = "{\"success\":true,\"session_id\":" + json::quote(job->id);
        if (kind != JobKind::transcribe) body += ",\"seed\":" + std::to_string(job->song.seed);
        body += ",\"status\":\"queued\"}";
        return yue2::server::json_response(std::move(body));
    }

    // Named as in sa3.cpp, so a client's controls carry over. Off unless the
    // request or the server's default asks for it: without it /continue returns
    // the model's whole render.
    static void parse_splice(const json::Value & root, Job & job,
        const std::vector<std::uint8_t> & upload, bool splice_by_default) {
        job.splice_source = json::boolean(root, "splice_source", splice_by_default);
        job.anchor_source = json::boolean(root, "anchor_source", job.splice_source);
        auto & options = job.splice_options;
        // An anchored render is already at the source's level, so the source
        // goes back exactly as sent; only an unanchored one needs matching.
        options.gain_match = json::boolean(root, "splice_gain_match", !job.anchor_source);
        options.crossfade_seconds = json::number(root, "splice_xfade", options.crossfade_seconds);
        options.overlap_seconds = json::number(root, "mask_overlap", options.overlap_seconds);
        if (!(options.crossfade_seconds >= 0.0) || options.crossfade_seconds > 1.0) {
            throw std::invalid_argument("splice_xfade must be in [0, 1] seconds");
        }
        if (!(options.overlap_seconds >= 0.0) || options.overlap_seconds > 10.0) {
            throw std::invalid_argument("mask_overlap must be in [0, 10] seconds");
        }
        if (!job.splice_source && !job.anchor_source) return;
        // Beyond stereo, the mono downmix the models already hear stands in.
        if (yue2::audio::audio_info(upload.data(), upload.size()).channels > 2) {
            job.source = {job.input.samples, job.input.sample_rate, 1};
        } else {
            job.source = yue2::audio::decode_audio_pcm(upload.data(), upload.size());
        }
    }

    // A continuation keeps every source bar, and a cover is as long as its
    // source, so a long source used to buy a long render whatever the
    // natural-length ceiling said: a two-minute clip continued took ten
    // minutes. Both are refused here, from the decoded audio or the prefix's
    // own score, before transcription or any model loads.
    static void refuse_overlong_source(const Job & job) {
        using yue2::server::SourceUse;
        const double ceiling = job.song.natural_max_seconds;
        std::string refusal;
        if (job.kind == JobKind::continue_audio || job.kind == JobKind::cover) {
            const double seconds = job.input.sample_rate > 0
                ? static_cast<double>(job.input.samples.size()) / job.input.sample_rate
                : 0.0;
            refusal = yue2::server::source_length_refusal(
                job.kind == JobKind::cover ? SourceUse::cover : SourceUse::continuation,
                job.kind == JobKind::cover ? "/cover" : "/continue", seconds, ceiling);
        } else if (job.song.abc_prefix && ceiling > 0.0) {
            // A planning header has no bars; only a scored prefix continues.
            const auto prefix = yue2::inspect_abc_score(*job.song.abc_prefix, true);
            if (prefix.bars != 0) {
                refusal = yue2::server::source_length_refusal(
                    SourceUse::continuation,
                    job.kind == JobKind::plan ? "/plan abc_prefix" : "/generate abc_prefix",
                    prefix.duration_seconds, ceiling);
            }
        }
        if (!refusal.empty()) throw std::invalid_argument(refusal);
    }

    void parse_song(const json::Value & root, Job & job) {
        auto & song = job.song;
        job.encoding = upper(json::string(root, "encoding", configuration_.encoding));
        if (job.encoding.empty()) job.encoding = "auto";
        if (job.encoding != "AUTO" &&
            std::find(kEncodingPreference.begin(), kEncodingPreference.end(), job.encoding) ==
                kEncodingPreference.end()) {
            throw std::invalid_argument(
                "encoding must be auto, BF16, F16, F32, Q8_0, Q5_K_M, or Q4_K_M");
        }
        if (job.encoding == "AUTO") job.encoding = "auto";
        song.style = first_string(root, {"style", "caption", "prompt", "tags"});
        song.lyrics = json::string(root, "lyrics");
        song.instrumental = json::boolean(root, "instrumental", false);
        song.experimental_vocal_rest = json::boolean(root, "experimental_vocal_rest", false);
        const auto method = json::string(
            root, "instrumental_method", configuration_.instrumental_method);
        if (method != "transfer" && method != "rest") {
            throw std::invalid_argument("instrumental_method must be transfer or rest");
        }
        song.instrumental_method = method == "rest"
            ? yue2::InstrumentalMethod::rest : yue2::InstrumentalMethod::transfer;
        song.target_bars = json::u32(root, "target_bars", 0);
        if (job.kind == JobKind::continue_audio) {
            job.continuation_bars = json::u32(root, "continuation_bars", 0);
            if (job.continuation_bars > 256) {
                throw std::invalid_argument("continuation_bars must be in [1,256], or zero for natural length");
            }
            if (job.continuation_bars != 0 && song.target_bars != 0) {
                throw std::invalid_argument(
                    "continuation_bars and target_bars are mutually exclusive");
            }
            if (job.continuation_bars != 0) {
                song.ending_mode = yue2::EndingMode::natural;
                song.target_bars = 0;
            }
        }
        song.outro_bars = json::u32(root, "outro_bars", 4);
        // The operator ceiling is a maximum, not a default: a request may ask
        // for less, or for none when the operator allows none, but it can
        // never buy itself more than the backend is willing to render.
        song.planning_loop_bars = configuration_.planning_loop_bars;
        if (present(root, "planning_loop_bars")) {
            song.planning_loop_bars = json::u32(root, "planning_loop_bars", 0);
            if (song.planning_loop_bars > 1024) {
                throw std::invalid_argument("planning_loop_bars must be at most 1024; 0 disables it");
            }
        }
        song.planning_overrun = configuration_.planning_overrun;
        if (present(root, "planning_overrun")) {
            const double requested = json::number(root, "planning_overrun", 0.0);
            if (!(requested >= 0.0) || requested > 100.0) {
                throw std::invalid_argument(
                    "planning_overrun must be in [0, 100]; 0 disables the stop");
            }
            song.planning_overrun = requested;
        }
        song.natural_max_seconds = configuration_.natural_max_seconds;
        if (present(root, "natural_max_seconds")) {
            const double requested = json::number(root, "natural_max_seconds", 0.0);
            if (!(requested >= 0.0) || requested > 900.0) {
                throw std::invalid_argument(
                    "natural_max_seconds must be in [0, 900] seconds");
            }
            if (configuration_.natural_max_seconds <= 0.0) {
                song.natural_max_seconds = requested;
            } else if (requested <= 0.0) {
                song.natural_max_seconds = configuration_.natural_max_seconds;
            } else {
                song.natural_max_seconds =
                    std::min(requested, configuration_.natural_max_seconds);
            }
        }
        const auto ending = json::string(
            root, "ending", song.target_bars == 0 ? "natural" : "outro");
        if (ending == "natural") song.ending_mode = yue2::EndingMode::natural;
        else if (ending == "outro") song.ending_mode = yue2::EndingMode::outro;
        else throw std::invalid_argument("ending must be natural or outro");
        if (song.target_bars != 0 && song.ending_mode != yue2::EndingMode::outro) {
            throw std::invalid_argument("target_bars requires ending outro");
        }
        if (song.ending_mode == yue2::EndingMode::outro && song.target_bars == 0) {
            throw std::invalid_argument("ending outro requires target_bars");
        }
        if (song.target_bars != 0 &&
            (song.outro_bars == 0 || song.outro_bars > song.target_bars)) {
            throw std::invalid_argument("outro_bars must be within target_bars");
        }
        if (song.instrumental && !song.lyrics.empty()) {
            throw std::invalid_argument("instrumental is mutually exclusive with lyrics");
        }
        if (song.instrumental && song.experimental_vocal_rest) {
            throw std::invalid_argument(
                "instrumental already includes the vocal-rest intervention");
        }
        const auto abc = json::string(root, "abc");
        if (job.kind == JobKind::cover && !abc.empty()) {
            throw std::invalid_argument("/cover scores audio_data itself; use /generate to supply abc");
        }
        if (!abc.empty()) song.abc = abc;
        const auto abc_prefix = json::string(root, "abc_prefix");
        if (job.kind == JobKind::cover && !abc_prefix.empty()) {
            throw std::invalid_argument("/cover transcribes its own planning score; abc_prefix is not accepted");
        }
        const auto * planning = root.find("planning");
        if (planning && planning->type != json::Type::null) {
            if (job.kind == JobKind::cover) {
                throw std::invalid_argument("/cover transcribes its own score; planning controls are not accepted");
            }
            if (planning->type != json::Type::object) {
                throw std::invalid_argument("planning must be an object");
            }
            if (!abc.empty() || !abc_prefix.empty()) {
                throw std::invalid_argument("planning is mutually exclusive with abc and abc_prefix");
            }
            yue2::PlanningHeader header;
            header.bpm = json::u32(*planning, "bpm", 0);
            header.meter_numerator = json::u32(*planning, "meter_numerator", 4);
            header.meter_denominator = json::u32(*planning, "meter_denominator", 4);
            header.key = json::string(*planning, "key");
            song.abc_prefix = yue2::make_planning_abc_prefix(header);
        } else if (!abc.empty() && !abc_prefix.empty()) {
            throw std::invalid_argument("abc and abc_prefix are mutually exclusive");
        }
        if (!abc_prefix.empty() && !song.abc_prefix) song.abc_prefix = abc_prefix;
        const bool scored = job.kind == JobKind::cover ||
            job.kind == JobKind::continue_audio || song.abc.has_value();
        auto mode = first_string(root, {"symbolic_mode", "cot"});
        if (mode.empty()) {
            // A supplied or transcribed score conditions melody by default, as
            // the upstream cover workflow recommends; without one YuE2 plans a
            // full score first.
            mode = (job.kind == JobKind::cover || job.kind == JobKind::continue_audio)
                ? (job.transcription.melody_only ? "melody" : "full")
                : (scored ? "melody" : "full");
        }
        song.symbolic_mode = symbolic_mode(mode);
        if ((scored || song.abc_prefix.has_value()) &&
            song.symbolic_mode == yue2::SymbolicMode::off) {
            throw std::invalid_argument(
                "a score or planning prefix requires symbolic_mode melody or full");
        }

        const auto * seed = root.find("seed");
        const bool random = !seed || seed->type == json::Type::null ||
            (!seed->text.empty() && seed->text.front() == '-');
        song.seed = random ? (random_u64() & 0x7fffffffULL) : json::u64(root, "seed", 0);
        if (present(root, "guidance_scale")) {
            song.guidance_scale = static_cast<float>(json::number(root, "guidance_scale", 1.0));
        }

        auto & run = job.run;
        if (present(root, "duration") || present(root, "max_seconds")) {
            const double seconds = present(root, "max_seconds")
                ? json::number(root, "max_seconds", 0.0)
                : json::number(root, "duration", 0.0);
            if (!(seconds > 0.0) || seconds > 900.0) {
                throw std::invalid_argument("max_seconds must be in (0, 900] seconds");
            }
            run.generation.semantic.max_tokens =
                static_cast<std::uint32_t>(std::ceil(seconds * kSemanticTokensPerSecond));
            run.semantic_budget_explicit = true;
        }
        auto & semantic = run.generation.semantic;
        if (present(root, "semantic_max_tokens")) {
            semantic.max_tokens = json::u32(root, "semantic_max_tokens", semantic.max_tokens);
            run.semantic_budget_explicit = true;
        }
        semantic.min_tokens = std::min(json::u32(root, "semantic_min_tokens", semantic.min_tokens), semantic.max_tokens);
        semantic.temperature = static_cast<float>(json::number(root, "temperature", semantic.temperature));
        semantic.top_k = json::u32(root, "top_k", semantic.top_k);
        semantic.top_p = static_cast<float>(json::number(root, "top_p", semantic.top_p));
        semantic.repetition_penalty = static_cast<float>(
            json::number(root, "repetition_penalty", semantic.repetition_penalty));
        run.generation.abc.max_tokens = json::u32(root, "abc_max_tokens", run.generation.abc.max_tokens);
        // Score planning has its own sampler, cooler than the semantic one so
        // the chart stays coherent. Checked here so a bad value fails the
        // request before any model loads.
        auto & score_sampler = run.generation.abc;
        score_sampler.temperature = static_cast<float>(json::number(root, "abc_temperature", score_sampler.temperature));
        score_sampler.top_p = static_cast<float>(json::number(root, "abc_top_p", score_sampler.top_p));
        score_sampler.top_k = json::u32(root, "abc_top_k", score_sampler.top_k);
        if (!std::isfinite(score_sampler.temperature) || score_sampler.temperature < 0.0F || score_sampler.temperature > 5.0F) {
            throw std::invalid_argument("abc_temperature must be in [0, 5]");
        }
        if (!std::isfinite(score_sampler.top_p) || score_sampler.top_p <= 0.0F || score_sampler.top_p > 1.0F) {
            throw std::invalid_argument("abc_top_p must be in (0, 1]");
        }
        if (score_sampler.top_k < 1) throw std::invalid_argument("abc_top_k must be at least 1");
        run.flow.ode_steps = json::u32(root, "ode_steps", run.flow.ode_steps);

        // "wav" stays the default so a client that never asks is never surprised.
        // "auto" answers in the upload's container, and in WAV for jobs with no
        // upload, the same contract as the SA3 service.
        const auto format = json::string(root, "audio_format", "wav");
        if (format != "wav" && format != "wav_float" && format != "flac" && format != "auto") {
            throw std::invalid_argument("audio_format must be wav, wav_float, flac, or auto");
        }
        job.audio_format = format != "auto" ? format
            : job.inbound_format.empty() ? "wav" : job.inbound_format;
        job.loras = parse_loras(root);
        job.render_loras = parse_loras(root, "render_loras");
        // A registered style trained on the frozen instrumental companion
        // carries it as a requirement. Resolve it from the catalog even when
        // styles live in a separate adapter folder; it belongs before the
        // style and also supplies common-only planning. A style trained
        // without it (sidecar "companion": null) takes ordinary requests.
        bool bare_style=false, bare_dora=false;
        for (const auto &style : job.render_loras) {
            fs::path sidecar(style.path); sidecar.replace_extension(".training.json");
            if (!fs::exists(sidecar)) continue;
            const auto metadata=json::parse(yue2::server::training::read(sidecar));
            if (!yue2::server::training::requires_companion(metadata)) {
                bare_style=bare_style || yue2::server::training::trained_without_companion(metadata);
                bare_dora=bare_dora || yue2::server::training::refuses_companion_stack(metadata);
                continue;
            }
            if (!song.lyrics.empty()) throw std::invalid_argument("this trained style requires an instrumental request");
            if (!json::boolean(root,"use_instrumental_adapter",true))
                throw std::invalid_argument("this trained style requires its frozen instrumental companion");
            const auto path=yue2::server::training::catalog_companion(metadata,configuration_.models_dir,configuration_.adapters_dir);
            if (job.loras.empty()) job.loras.push_back({path.string(),1});
            else if (!fs::equivalent(job.loras.front().path,path) || job.loras.front().strength!=1)
                throw std::invalid_argument("trained style requires its companion as the first fixed adapter");
            song.instrumental=true; song.symbolic_mode=yue2::SymbolicMode::full;
            job.instrumental_adapter=true;
            if (job.kind==JobKind::cover) job.transcription.melody_only=false;
        }
        if (job.kind == JobKind::continue_audio && !job.render_loras.empty()) {
            throw std::invalid_argument("style render_loras require score continuation, not real-audio continuation");
        }
        // A style trained without the companion renders an instrumental
        // request as it was trained: full symbolic planning, and no automatic
        // instrumental adapter. A DoRA style's norms were taken against the
        // bare base, so the engine refuses to stack the companion beneath it;
        // say so here rather than when the model loads.
        if (bare_style && song.instrumental) {
            if (bare_dora && json::boolean(root,"use_instrumental_adapter",false) && !configuration_.instrumental_loras.empty())
                throw std::invalid_argument("this trained style was trained without the instrumental companion and cannot be stacked on it; omit use_instrumental_adapter");
            song.symbolic_mode=yue2::SymbolicMode::full;
            if (job.kind==JobKind::cover) job.transcription.melody_only=false;
        }
        if (job.kind == JobKind::continue_audio) {
            job.semantic_tokenizer = json::string(
                root, "semantic_tokenizer", configuration_.semantic_tokenizer);
            check_semantic_tokenizer(job.semantic_tokenizer);
            const bool needs_adapter = job.semantic_tokenizer == kMothersuperiorTokenizer;
            // Clients that name no tokenizer send this for the first one, so
            // when the server's default is the other it is not a request for
            // an adapter that tokenizer was not made for.
            const bool use_adapter =
                (needs_adapter || root.find("semantic_tokenizer") != nullptr)
                    ? json::boolean(root, "use_continuation_adapter", needs_adapter)
                    : false;
            // Say now that the file is missing, not after a transcription.
            if (!needs_adapter) resolve_semantic_tokenizer(configuration_, job.semantic_tokenizer);
            if (needs_adapter && !use_adapter) {
                throw std::invalid_argument(
                    "/continue cannot run with use_continuation_adapter=false; use score continuation instead");
            }
            if (use_adapter && configuration_.continuation_loras.empty()) {
                throw std::invalid_argument(
                    "/continue requires a configured --continuation-lora matching the semantic tokenizer");
            }
            if (use_adapter) for (auto configured : configuration_.continuation_loras) {
                configured.path = resolve_adapter(configuration_, configured.path).string();
                const auto duplicate = std::find_if(
                    job.loras.begin(), job.loras.end(),
                    [&configured](const yue2::LoraAdapterSpec & existing) {
                        return existing.path == configured.path;
                    });
                if (duplicate == job.loras.end()) job.loras.push_back(std::move(configured));
            }
            job.continuation_adapter = use_adapter;
        }
        if (song.instrumental &&
            json::boolean(root, "use_instrumental_adapter", !bare_style && configuration_.use_instrumental_adapter) &&
            !configuration_.instrumental_loras.empty()) {
            // The instrumental AR adapters are trained for score-first COT and
            // chord-annotated full SheetSage2 plans. Keep this policy in the
            // server so every client gets the same reliable toggle behavior.
            song.symbolic_mode = yue2::SymbolicMode::full;
            if (job.kind == JobKind::cover || job.kind == JobKind::continue_audio) {
                job.transcription.melody_only = false;
            }
            for (auto configured : configuration_.instrumental_loras) {
                configured.path = resolve_adapter(configuration_, configured.path).string();
                const auto duplicate = std::find_if(
                    job.loras.begin(), job.loras.end(),
                    [&configured](const yue2::LoraAdapterSpec & existing) {
                        return fs::equivalent(existing.path, configured.path);
                    });
                if (job.instrumental_adapter && duplicate != job.loras.end() && duplicate->strength != configured.strength)
                    throw std::invalid_argument("configured instrumental strength differs from the trained style's required companion");
                if (duplicate == job.loras.end()) job.loras.push_back(std::move(configured));
            }
            job.instrumental_adapter = true;
        }
    }

    std::vector<yue2::LoraAdapterSpec> parse_loras(const json::Value & root, const char * key = "loras") {
        const auto * value = root.find(key);
        if (!value || value->type == json::Type::null)
            return std::string(key) == "loras" ? configuration_.loras : std::vector<yue2::LoraAdapterSpec>{};
        if (value->type != json::Type::array) throw std::invalid_argument("loras must be an array");
        std::vector<yue2::LoraAdapterSpec> output;
        for (const auto & item : value->array) {
            if (item.type != json::Type::object) throw std::invalid_argument("each lora must be an object");
            auto reference = json::string(item, "path");
            if (reference.empty()) reference = json::string(item, "name");
            if (reference.empty()) throw std::invalid_argument("each lora needs a name or path");
            yue2::LoraAdapterSpec spec;
            spec.path = resolve_adapter(configuration_, reference).string();
            spec.strength = static_cast<float>(
                json::number(item, "strength", json::number(item, "scale", 1.0)));
            if (!std::isfinite(spec.strength)) throw std::invalid_argument("lora strength must be finite");
            output.push_back(std::move(spec));
        }
        return output;
    }

    HttpResponse poll(const std::string & id, const std::string & query) {
        const bool consume = query_flag(query, "consume");
        std::string body;
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        prune_locked();
        const auto found = jobs_.find(id);
        if (found == jobs_.end()) return failure(404, "unknown session: " + id);
        const Job & job = *found->second;
        const bool in_progress = !job.done();
        body = "{\"success\":" + json_bool(job.status != "failed") +
            ",\"session_id\":" + json::quote(job.id) +
            ",\"generation_in_progress\":" + json_bool(in_progress) +
            ",\"transform_in_progress\":false" +
            ",\"progress\":" + std::to_string(job.progress) +
            ",\"step\":" + std::to_string(job.step) +
            ",\"total_steps\":" + std::to_string(job.total_steps) +
            ",\"status\":" + json::quote(job.status) +
            ",\"stage\":" + json::quote(job.stage) +
            ",\"queue_status\":" + queue_status_locked(job);
        if (job.kind != JobKind::transcribe) {
            body += ",\"seed\":" + std::to_string(job.song.seed) +
                ",\"encoding\":" + json::quote(job.encoding);
            std::vector<std::string> warnings;
            if (job.song.instrumental) {
                warnings.emplace_back(
                    "instrumental mode is best-effort; occasional vocal material may occur");
            }
            if (job.status == "completed" && job.semantic_truncated) {
                warnings.emplace_back(
                    "semantic safety budget was exhausted before MUSIC_END");
            }
            if (job.status == "completed" && job.abc_truncated) {
                warnings.emplace_back(
                    "planning reached its token limit, so the score may be "
                    "shorter than the bars requested");
            }
            if (job.status == "completed" && job.abc_repaired) {
                warnings.emplace_back(
                    "the planned score had a bar that would not render and was "
                    "shortened to the last complete section");
            }
            if (!warnings.empty()) {
                body += ",\"warnings\":[";
                for (std::size_t index = 0; index < warnings.size(); ++index) {
                    if (index) body.push_back(',');
                    body += json::quote(warnings[index]);
                }
                body.push_back(']');
            }
        }
        if (job.status == "completed") {
            if (job.kind == JobKind::transcribe) {
                body += ",\"abc\":" + json::quote(job.abc);
                append_midi_json(body, job);
                body += ",\"duration\":" + real(job.duration_seconds) +
                    ",\"events\":" + job.events_json;
            } else if (job.kind == JobKind::plan) {
                body += ",\"abc\":" + json::quote(job.abc) +
                    ",\"meta\":{\"seed\":" + std::to_string(job.song.seed) +
                    ",\"score_bars\":" + std::to_string(job.score_bars) +
                    ",\"score_duration\":" + real(job.score_duration_seconds) +
                    ",\"encoding\":" + json::quote(job.encoding) +
                    ",\"instrumental_adapter\":" + json_bool(job.instrumental_adapter) +
                    ",\"continuation_adapter\":" + json_bool(job.continuation_adapter) +
                    ",\"render_loras\":[]" +
                    ",\"abc_truncated\":" + json_bool(job.abc_truncated) + "}";
                append_midi_json(body, job);
            } else {
                // Base64 needs no JSON escaping.
                body += ",\"audio_data\":\"" + job.audio_data + "\"" +
                    // Beside the payload, so a client can pick a decoder without
                    // sniffing. Never "auto".
                    ",\"audio_format\":" + json::quote(job.audio_format) +
                    ",\"abc\":" + json::quote(job.abc) +
                    ",\"meta\":{\"seed\":" + std::to_string(job.song.seed) +
                    ",\"duration\":" + real(job.duration_seconds) +
                    ",\"sample_rate\":48000,\"channels\":2" +
                    ",\"semantic_frames\":" + std::to_string(job.semantic_frames) +
                    ",\"semantic_prefix_frames\":" +
                        std::to_string(job.semantic_prefix_frames) +
                    ",\"semantic_prefix_duration\":" +
                        real(job.semantic_prefix_frames / kSemanticTokensPerSecond) +
                    ",\"semantic_budget\":" + std::to_string(job.semantic_budget) +
                    ",\"score_bars\":" + std::to_string(job.score_bars) +
                    ",\"score_duration\":" + real(job.score_duration_seconds) +
                    ",\"encoding\":" + json::quote(job.encoding) +
                    ",\"instrumental_adapter\":" + json_bool(job.instrumental_adapter) +
                    ",\"continuation_adapter\":" + json_bool(job.continuation_adapter) +
                    (job.kind == JobKind::continue_audio
                        ? ",\"semantic_tokenizer\":" + json::quote(job.semantic_tokenizer) +
                            ",\"tokenizer_gain_db\":" + real(job.tokenizer_gain_db) + splice_json(job)
                        : std::string()) +
                    ",\"render_loras\":" + loras_json(job.render_loras) +
                    ",\"temperature\":" + real(job.run.generation.semantic.temperature) +
                    ",\"ode_steps\":" + std::to_string(job.run.flow.ode_steps) +
                    ",\"abc_truncated\":" + json_bool(job.abc_truncated) +
                    ",\"semantic_truncated\":" + json_bool(job.semantic_truncated) + "}";
                append_midi_json(body, job);
            }
        }
        if (job.status == "failed") {
            body += ",\"error\":" + json::quote(job.error) + ",\"cancelled\":" + json_bool(job.cancelled);
        }
        body += "}";
        if (consume && job.done()) jobs_.erase(found);
        return yue2::server::json_response(std::move(body));
    }

    // The ones a request can name here, with its model files installed.
    std::string semantic_tokenizers_json() const {
        std::string result = "[";
        for (const char * name : {kMothersuperiorTokenizer, kWannabeTokenizer}) {
            if (name == std::string_view(kMothersuperiorTokenizer) &&
                configuration_.continuation_loras.empty()) continue;
            try {
                resolve_semantic_tokenizer(configuration_, name);
            } catch (const std::exception &) {
                continue;
            }
            if (result.size() > 1) result.push_back(',');
            result += json::quote(name);
        }
        return result + "]";
    }

    // What was done, after any clamping, under sa3.cpp's names.
    static std::string splice_json(const Job & job) {
        return ",\"splice\":{\"splice_applied\":" + json_bool(job.splice.applied) +
            ",\"splice_end_seconds\":" + real(job.splice.end_seconds) +
            ",\"splice_xfade_applied\":" + real(job.splice.crossfade_seconds) +
            ",\"splice_gain\":" + real(job.splice.source_gain) +
            ",\"mask_overlap\":" + real(job.splice.overlap_seconds) +
            ",\"output_gain\":" + real(job.splice.output_gain) +
            ",\"source_anchored\":" + json_bool(job.anchored_frames != 0) + "}";
    }

    std::string queue_status_locked(const Job & job) const {
        if (job.status == "queued") {
            std::size_t position = 1;
            for (const auto & entry : queue_) {
                if (entry.get() == &job) break;
                ++position;
            }
            return "{\"status\":\"queued\",\"position\":" + std::to_string(position) +
                ",\"total_queued\":" + std::to_string(queue_.size()) + ",\"message\":\"queued locally\"}";
        }
        if (!job.done()) return "{\"status\":\"ready\",\"message\":" + json::quote(job.stage) + "}";
        return "{}";
    }

    HttpResponse cancel(const std::string & id) {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        const auto found = jobs_.find(id);
        if (found == jobs_.end()) return failure(404, "unknown session: " + id);
        auto & job = *found->second;
        if (job.done()) return failure(409, "session already finished");
        job.cancel.store(true);
        const auto queued = std::find(queue_.begin(), queue_.end(), found->second);
        if (queued != queue_.end()) {
            queue_.erase(queued);
            fail_locked(job, "cancelled");
        }
        return yue2::server::json_response(
            "{\"success\":true,\"session_id\":" + json::quote(id) + ",\"status\":" + json::quote(job.status) + "}");
    }

    // A score editor's buttons: text in, text out. No job and no model, so a
    // client can use it while a render runs.
    HttpResponse transform_score(const HttpRequest & request) {
        const auto root = parse_object(request.body);
        const auto abc = json::string(root, "abc");
        if (abc.empty()) throw std::invalid_argument("abc is required");
        // A 900-second song is tens of KB. The edits are linear now, but this is
        // an open route and a quick edit has no business with a larger score.
        constexpr std::size_t kMaxTransformBytes = 1 << 20;
        if (abc.size() > kMaxTransformBytes) {
            throw std::invalid_argument("abc is larger than the 1 MB a quick edit takes");
        }
        const auto op = json::string(root, "op");
        std::string result;
        std::string note;
        if (op == "half_time") {
            result = yue2::scale_abc_tempo(abc, 0.5);
            // Q: takes whole numbers, so half of an odd tempo rounds, and inside
            // a project at the old tempo the render drifts off its grid. Say so.
            const auto before = yue2::inspect_abc_score(abc).bpm;
            if (before % 2 != 0) {
                note = "half of " + std::to_string(before) + " bpm is " + std::to_string(before / 2) +
                    ".5; ABC tempos are whole numbers, so the score says " +
                    std::to_string(yue2::inspect_abc_score(result).bpm);
            }
        } else if (op == "double_time") {
            result = yue2::scale_abc_tempo(abc, 2.0);
        } else if (op == "transpose") {
            const auto * given = root.find("semitones");
            if (given == nullptr || given->type != json::Type::number) {
                throw std::invalid_argument("transpose needs semitones, a whole number");
            }
            const auto semitones = json::number(root, "semitones", 0.0);
            if (semitones != std::floor(semitones)) {
                throw std::invalid_argument("semitones must be a whole number");
            }
            result = yue2::transpose_abc(abc, static_cast<int>(semitones));
        } else if (op == "melody_to_instrument") {
            result = yue2::make_instrumental_transfer_abc(abc);
        } else if (op == "swap_lanes") {
            result = yue2::swap_abc_lanes(abc);
        } else if (op == "drop_chords") {
            result = yue2::drop_abc_chords(abc);
        } else if (op == "rephrase_6_8") {
            result = yue2::rephrase_abc_6_8(abc);
        } else if (op == "rephrase_4_4") {
            result = yue2::rephrase_abc_4_4(abc);
        } else {
            throw std::invalid_argument(
                "op must be half_time, double_time, transpose, melody_to_instrument, "
                "swap_lanes, drop_chords, rephrase_6_8, or rephrase_4_4");
        }
        const auto score = yue2::inspect_abc_score(result);
        return yue2::server::json_response(
            "{\"success\":true,\"op\":" + json::quote(op) +
            ",\"changed\":" + json_bool(result != abc) +
            ",\"bars\":" + std::to_string(score.bars) +
            ",\"bpm\":" + std::to_string(score.bpm) +
            (note.empty() ? std::string() : ",\"note\":" + json::quote(note)) +
            ",\"abc\":" + json::quote(result) + "}");
    }

    HttpResponse unload() {
        std::unique_lock<std::mutex> lock(models_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return failure(409, "a job is running; unload after it finishes");
        release_models();
        return yue2::server::json_response("{\"success\":true,\"status\":\"unloaded\"}");
    }

    // --- Worker -------------------------------------------------------------

    void work() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(jobs_mutex_);
                jobs_ready_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
                if (stopping_) return;
                job = queue_.front();
                queue_.pop_front();
                running_ = job;
            }
            {
                std::lock_guard<std::mutex> models(models_mutex_);
                execute(*job);
            }
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            running_.reset();
        }
    }

    void execute(Job & job) {
        try {
            if (job.cancel.load()) throw std::runtime_error("cancelled");
            if (job.kind == JobKind::cover || job.kind == JobKind::continue_audio ||
                job.kind == JobKind::transcribe) {
                transcribe(job);
            }
            if (job.kind == JobKind::continue_audio) tokenize_continuation(job);
            if (job.kind == JobKind::plan) plan(job);
            if (job.kind == JobKind::generate || job.kind == JobKind::cover ||
                job.kind == JobKind::continue_audio) {
                generate(job);
            }
        } catch (const std::exception & error) {
            // Whatever failed may have been an allocation; hand the memory back.
            if (!job.keep_models) release_models();
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            fail_locked(job, job.cancel.load() ? "cancelled" : error.what());
        }
    }

    void update(Job & job, const char * status, const char * stage, int progress,
        std::uint32_t step, std::uint32_t total_steps) {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        job.status = status;
        job.stage = stage;
        job.progress = std::clamp(std::max(job.progress, progress), 0, 99);
        job.step = step;
        job.total_steps = total_steps;
        note_stage_locked(job, status, stage, step, total_steps);
    }

    static std::string stage_label(const char * status, const char * stage) {
        const std::string name(stage);
        // SheetSage2's load and its decode read as one stage; it reports
        // progress too rarely to split them.
        if (std::string(status) == "transcribing") return "transcribe";
        if (name == "load") return "load-generator";
        if (name == "semantic-tokenizer" || name == "semantic-prefix") return "tokenize";
        if (name == "abc") return "plan";
        return name;
    }

    static void note_stage_locked(
        Job & job, const char * status, const char * stage,
        std::uint32_t step, std::uint32_t total) {
        const auto now = std::chrono::steady_clock::now();
        const auto label = stage_label(status, stage);
        if (job.timeline.empty() || job.timeline.back().name != label) {
            if (!job.timeline.empty()) {
                auto & last = job.timeline.back();
                last.seconds = std::chrono::duration<double>(now - last.started).count();
            }
            job.timeline.push_back({label, now, 0.0, step, total});
            return;
        }
        job.timeline.back().step = step;
        job.timeline.back().total = total;
    }

    void log_timeline_locked(Job & job) {
        if (job.timeline.empty()) return;
        auto & last = job.timeline.back();
        last.seconds = std::chrono::duration<double>(job.finished - last.started).count();
        const auto total = std::chrono::duration<double>(
            job.finished - job.timeline.front().started).count();
        std::string line;
        char part[160];
        for (const auto & stage : job.timeline) {
            if (stage.seconds < 0.05) continue;
            if ((stage.name == "plan" || stage.name == "semantic") && stage.step > 0) {
                std::snprintf(part, sizeof part, " | %s %.1fs (%u tok, %.0f/s)",
                    stage.name.c_str(), stage.seconds, stage.step, stage.step / stage.seconds);
            } else if (stage.name == "flow" && stage.step > 0) {
                std::snprintf(part, sizeof part, " | flow %.1fs (%u steps, %.0f ms/step)",
                    stage.seconds, stage.step, 1000.0 * stage.seconds / stage.step);
            } else {
                std::snprintf(part, sizeof part, " | %s %.1fs", stage.name.c_str(), stage.seconds);
            }
            line += part;
        }
        if (job.status == "completed" && job.duration_seconds > 0.0) {
            std::snprintf(part, sizeof part, " | %.1fs of audio", job.duration_seconds);
            line += part;
        }
        if (job.semantic_frames > 0) {
            std::snprintf(part, sizeof part, ", %zu frames (%zu given)",
                static_cast<std::size_t>(job.semantic_frames),
                static_cast<std::size_t>(job.semantic_prefix_frames));
            line += part;
        }
        auto device = configuration_.device.empty()
            ? environment("YUE2_DEVICE") : configuration_.device;
        if (device.empty()) device = "auto";
        std::fprintf(stderr, "[yuey] %s %s in %.1fs on %s%s\n",
            job_kind_name(job.kind), job.status.c_str(), total, device.c_str(), line.c_str());
        std::fflush(stderr);
    }

    void transcribe(Job & job) {
        const bool cover = job.kind == JobKind::cover;
        const bool continuation = job.kind == JobKind::continue_audio;
        update(job, "transcribing", "load", 0, 0, 0);
        const auto transcription_model = resolve_transcription(configuration_);
        make_room(
            (transcriber_ ? 0 : file_bytes(transcription_model)) + kEncoderWorkingBytes,
            generator_, generator_loaded_, "generator");
        if (!transcriber_) {
            yue2::TranscriberRuntimeOptions options;
            options.device = configuration_.device;
            options.threads = configuration_.threads;
            transcriber_ = std::make_unique<yue2::Transcriber>(transcription_model, options);
            transcriber_loaded_.store(true);
        }
        yue2::TranscriptionControl control;
        control.should_cancel = [&job]() { return job.cancel.load(); };
        control.on_progress = [&](std::size_t current, std::size_t total) {
            const int span = cover ? 15 : (continuation ? 12 : 99);
            update(job, "transcribing", "transcription",
                static_cast<int>(span * current / std::max<std::size_t>(1, total)),
                static_cast<std::uint32_t>(current), static_cast<std::uint32_t>(total));
        };
        auto result = transcriber_->transcribe_mono(
            job.input.samples.data(), job.input.samples.size(), job.input.sample_rate,
            job.transcription, control);
        if (!job.keep_models || continuation) {
            transcriber_.reset();
            transcriber_loaded_.store(false);
        }
        if (job.cancel.load()) throw std::runtime_error("cancelled");

        std::lock_guard<std::mutex> lock(jobs_mutex_);
        job.abc = result.abc;
        if (cover || continuation) {
            if (result.abc.empty()) throw std::runtime_error("transcription produced no score");
            if (cover) {
                job.song.abc = result.abc;
                job.input = {};
            } else {
                set_midi_exports(job, result.midi_exports);
                job.events_json = yue2::serialize_transcription_json(result);
                if (result.abc.back() != '\n') result.abc.push_back('\n');
                job.song.abc_prefix = result.abc;
                if (job.continuation_bars != 0) {
                    const auto source = yue2::inspect_abc_score(result.abc);
                    if (source.bars == 0 ||
                        source.bars > std::numeric_limits<std::uint32_t>::max() -
                            job.continuation_bars) {
                        throw std::runtime_error(
                            "could not derive a safe continuation bar target from transcription");
                    }
                    job.song.target_bars = source.bars + job.continuation_bars;
                    job.song.ending_mode = yue2::EndingMode::outro;
                    job.song.outro_bars = std::min(4U, job.continuation_bars);
                }
            }
            return;
        }
        set_midi_exports(job, result.midi_exports);
        job.events_json = yue2::serialize_transcription_json(result);
        job.duration_seconds = result.duration_seconds;
        complete_locked(job);
    }

    void tokenize_continuation(Job & job) {
        update(job, "tokenizing", "semantic-tokenizer", 12, 0, 0);
        auto samples = job.input.sample_rate == yue2::audio::transcription_sample_rate
            ? job.input.samples
            : yue2::audio::resample_sinc(
                  job.input.samples, job.input.sample_rate,
                  yue2::audio::transcription_sample_rate);
        yue2::mert2::EncoderOptions options;
        options.device = configuration_.device;
        options.threads = configuration_.threads;
        {
            // The tokenizer contains its own unmodified MERT parent. Keep it
            // request-local and destroy it before loading the 3B generator.
            const auto tokenizer_model =
                resolve_semantic_tokenizer(configuration_, job.semantic_tokenizer);
            make_room(file_bytes(tokenizer_model) + kEncoderWorkingBytes,
                generator_, generator_loaded_, "generator");
            yue2::mert2::Encoder tokenizer(tokenizer_model.string(), options);
            job.song.semantic_prefix = tokenizer.semantic_tokens_24k(samples, &job.tokenizer_gain_db);
        }
        if (job.song.semantic_prefix.empty()) {
            throw std::runtime_error("real-audio tokenizer produced no continuation frames");
        }
        job.semantic_prefix_frames = job.song.semantic_prefix.size();
        if (job.anchor_source) anchor_continuation(job);
        update(
            job, "tokenizing", "semantic-prefix", 25,
            static_cast<std::uint32_t>(job.semantic_prefix_frames),
            static_cast<std::uint32_t>(job.semantic_prefix_frames));
    }

    // Encodes the source for the flow to hold to. The semantic codes carry the
    // notes but not the recording, so without this the model performs the
    // opening again in its own sound and level, and the new music follows that
    // performance instead of the source. Runs before the generator loads.
    void anchor_continuation(Job & job) {
        job.source = yue2::conform_continuation_source(job.source, 48000, 2);
        const auto samples = static_cast<std::int64_t>(job.source.interleaved_samples.size() / 2);
        const double opening = std::min(
            samples / 48000.0, job.semantic_prefix_frames / kSemanticTokensPerSecond);
        const auto handoff = yue2::continuation_handoff_seconds(
            opening, job.splice_options.overlap_seconds);
        yue2::VaeRuntimeOptions options;
        options.device = configuration_.device;
        options.threads = configuration_.threads;
        yue2::VaeEncodeControl control;
        control.should_cancel = [&job]() { return job.cancel.load(); };
        const auto vae = resolve_generation(configuration_, job.encoding).vae;
        make_room(file_bytes(vae) + kEncoderWorkingBytes,
            generator_, generator_loaded_, "generator");
        yue2::VaeEncoder encoder(vae.string(), options);
        // The codes describe the source at the level the tokenizer read it, so
        // the latents beside them have to be at that level too. generate() takes
        // the gain off again.
        auto heard = job.source.interleaved_samples;
        if (job.tokenizer_gain_db != 0.0) {
            const auto gain = static_cast<float>(std::pow(10.0, job.tokenizer_gain_db / 20.0));
            for (float & sample : heard) sample *= gain;
        }
        auto latents = encoder.encode(heard.data(), samples, 2, control);
        // Up to the frame holding the handoff, so the crossfade is between the
        // source and its own reconstruction.
        const auto frames = std::min(
            {static_cast<std::size_t>(std::ceil(handoff * kSemanticTokensPerSecond)),
             latents.size() / 64, job.semantic_prefix_frames});
        latents.resize(frames * 64);
        job.anchored_frames = frames;
        job.run.flow.known_latents = std::move(latents);
    }

    void generate(Job & job) {
        const int base = job.kind == JobKind::cover ? 15 :
            (job.kind == JobKind::continue_audio ? 25 : 0);
        update(job, "generating", "load", base, 0, 0);
        load_generator(job.loras, job.encoding, job.render_loras);

        yue2::GenerationControl control;
        control.should_cancel = [&job]() { return job.cancel.load(); };
        control.on_progress = [&, base](yue2::GenerationStage stage, std::uint32_t current, std::uint32_t total) {
            const auto progress = yue2::server::generation_progress(stage, current, total, base);
            switch (stage) {
                case yue2::GenerationStage::abc:
                    update(job, "generating", "abc", progress, current, total);
                    break;
                case yue2::GenerationStage::semantic:
                    update(job, "generating", "semantic", progress, current, total);
                    break;
                case yue2::GenerationStage::flow:
                    update(job, "generating", "flow", progress, current, total);
                    break;
                case yue2::GenerationStage::decode:
                case yue2::GenerationStage::complete:
                    update(job, "decoding", "decode", progress, current, total);
                    break;
            }
        };
        // A frugal job frees the generator before its decode rather than
        // after it; the whole pipeline goes below either way.
        job.run.keep_models = job.keep_models;
        auto song = generator_->generate(job.song, job.run, control);
        if (!job.keep_models) {
            generator_.reset();
            generator_loaded_.store(false);
        }
        if (job.kind == JobKind::continue_audio) {
            yue2::restore_continuation_level(song.audio, job.tokenizer_gain_db);
        }
        if (job.splice_source) {
            job.splice = yue2::splice_continuation_source(
                song.audio, job.source,
                song.semantic_prefix_frames / kSemanticTokensPerSecond, job.splice_options);
        }
        job.source = {};
        const auto & audio = song.audio;
        const auto bytes = job.audio_format == "flac"
            ? encode_flac_pcm16(audio.interleaved_samples, audio.sample_rate, audio.channels)
            : job.audio_format == "wav_float"
                ? yue2::audio::encode_wav_float(audio.interleaved_samples, audio.sample_rate, audio.channels)
                : encode_wav_pcm16(audio.interleaved_samples, audio.sample_rate, audio.channels);
        auto encoded = yue2::server::base64_encode(bytes.data(), bytes.size());

        std::lock_guard<std::mutex> lock(jobs_mutex_);
        job.audio_data = std::move(encoded);
        job.abc = song.abc;
        set_midi_exports(job, song.midi_exports);
        job.semantic_frames = song.semantic_codec_ids.size();
        job.semantic_prefix_frames = song.semantic_prefix_frames;
        job.abc_truncated = song.abc_truncated;
        job.abc_repaired = song.abc_repaired;
        job.semantic_truncated = song.semantic_truncated;
        job.score_bars = song.score_bars;
        job.score_duration_seconds = song.score_duration_seconds;
        job.semantic_budget = song.semantic_budget;
        job.duration_seconds = static_cast<double>(song.audio.interleaved_samples.size()) /
            (static_cast<double>(song.audio.sample_rate) * song.audio.channels);
        job.input = {};
        complete_locked(job);
    }

    void plan(Job & job) {
        update(job, "planning", "load", 0, 0, 0);
        load_generator(job.loras, job.encoding, job.render_loras);

        yue2::GenerationControl control;
        control.should_cancel = [&job]() { return job.cancel.load(); };
        control.on_progress = [&](yue2::GenerationStage stage, std::uint32_t current,
                                  std::uint32_t total) {
            if (stage != yue2::GenerationStage::abc) return;
            const auto progress = total
                ? static_cast<int>(99ULL * current / total)
                : 0;
            update(job, "planning", "abc", progress, current, total);
        };
        auto result = generator_->plan(job.song, job.run, control);
        if (!job.keep_models) {
            generator_.reset();
            generator_loaded_.store(false);
        }

        std::lock_guard<std::mutex> lock(jobs_mutex_);
        job.abc = std::move(result.abc);
        set_midi_exports(job, result.midi_exports);
        job.abc_truncated = result.abc_truncated;
        job.abc_repaired = result.abc_repaired;
        job.score_bars = result.score_bars;
        job.score_duration_seconds = result.score_duration_seconds;
        complete_locked(job);
    }

    void load_generator(
        const std::vector<yue2::LoraAdapterSpec> & loras,
        const std::string & encoding,
        const std::vector<yue2::LoraAdapterSpec> & render_loras = {}) {
        const auto same_render = render_loras.size() == generator_render_loras_.size() &&
            std::equal(render_loras.begin(), render_loras.end(), generator_render_loras_.begin(),
                [](const yue2::LoraAdapterSpec & a, const yue2::LoraAdapterSpec & b) {
                    return a.path == b.path && a.strength == b.strength;
                });
        const auto same = generator_ && loras.size() == generator_loras_.size() &&
            same_render &&
            encoding == generator_encoding_ &&
            std::equal(loras.begin(), loras.end(), generator_loras_.begin(),
                [](const yue2::LoraAdapterSpec & a, const yue2::LoraAdapterSpec & b) {
                    return a.path == b.path && a.strength == b.strength;
                });
        // Adapters are bound at construction, so a different set reloads.
        if (!same) {
            generator_.reset();
            generator_loaded_.store(false);
        }
        const auto paths = resolve_generation(configuration_, encoding);
        std::uint64_t needed = kGeneratorWorkingBytes +
            kVaeDecodeBytesPerFrame * static_cast<std::uint64_t>(configuration_.vae_tile_frames + 32);
        if (!same) {
            needed += file_bytes(paths.model) + file_bytes(paths.vae);
            for (const auto & lora : loras) needed += file_bytes(lora.path);
            for (const auto & lora : render_loras) needed += file_bytes(lora.path);
        }
        make_room(needed, transcriber_, transcriber_loaded_, "transcriber");
        if (same) return;
        yue2::GenerationPipelineOptions options;
        options.autoregressive.device = configuration_.device;
        options.autoregressive.threads = configuration_.threads;
        options.autoregressive.lora_adapters = loras;
        options.render_lora_adapters = render_loras;
        options.vae.decode_core_frames = configuration_.vae_tile_frames;
        generator_ = std::make_unique<yue2::GenerationPipeline>(
            paths.model.string(), paths.vae.string(), paths.tokenizer.string(), options);
        generator_loras_ = loras;
        generator_render_loras_ = render_loras;
        generator_encoding_ = encoding;
        generator_loaded_.store(true);
    }

    // Beyond the weights: graph buffers, KV caches, and a margin for whatever
    // else is using the card.
    static constexpr std::uint64_t kEncoderWorkingBytes = 1280ULL << 20;
    static constexpr std::uint64_t kGeneratorWorkingBytes = 768ULL << 20;
    static constexpr std::uint64_t kVaeDecodeBytesPerFrame = 3600ULL << 10;

    static std::uint64_t file_bytes(const fs::path & path) {
        std::error_code error;
        const auto size = fs::file_size(path, error);
        return error ? 0 : static_cast<std::uint64_t>(size);
    }

    // keep_models can leave one model resident while a job loads another. Vulkan
    // grants memory the card doesn't have and pages it through system RAM; a
    // submission then outlasts the OS GPU timeout and the device is lost, which
    // this process can't recover from. So when the next stage doesn't fit beside
    // the idle model, release that model and let it reload when it's needed.
    template <typename Model>
    void make_room(std::uint64_t needed, std::unique_ptr<Model> & idle,
        std::atomic<bool> & loaded, const char * name) {
        if (!idle) return;
        const auto device = yue2::inference_device(configuration_.device);
        if (!device || device->memory_free_bytes >= needed) return;
        std::fprintf(stderr,
            "[yuey] releasing the resident %s: the next stage needs %llu MiB, %llu MiB free\n",
            name, static_cast<unsigned long long>(needed >> 20),
            static_cast<unsigned long long>(device->memory_free_bytes >> 20));
        idle.reset();
        loaded.store(false);
    }

    void release_models() {
        generator_.reset();
        generator_loaded_.store(false);
        generator_encoding_.clear();
        transcriber_.reset();
        transcriber_loaded_.store(false);
    }

    void complete_locked(Job & job) {
        job.status = "completed";
        job.stage = "complete";
        job.progress = 100;
        job.finished = std::chrono::steady_clock::now();
        log_timeline_locked(job);
    }

    void fail_locked(Job & job, const std::string & message) {
        job.status = "failed";
        job.stage = "failed";
        job.error = message;
        job.cancelled = job.cancel.load();
        job.input = {};
        job.source = {};
        job.finished = std::chrono::steady_clock::now();
        log_timeline_locked(job);
    }

    void prune_locked() {
        const auto now = std::chrono::steady_clock::now();
        for (auto entry = jobs_.begin(); entry != jobs_.end();) {
            if (entry->second->done() && now - entry->second->finished > kFinishedJobLifetime) {
                entry = jobs_.erase(entry);
            } else {
                ++entry;
            }
        }
    }


    yue2::server::GenerationPolicy generation_policy() const {
        yue2::server::GenerationPolicy policy;
        policy.natural_max_seconds = configuration_.natural_max_seconds;
        policy.planning_overrun = configuration_.planning_overrun;
        policy.planning_loop_bars = configuration_.planning_loop_bars;
        policy.instrumental_method = configuration_.instrumental_method;
        policy.use_instrumental_adapter = configuration_.use_instrumental_adapter;
        return policy;
    }

    Configuration configuration_;
    yue2::server::training::Manager training_;
    std::mutex admission_mutex_;

    std::mutex jobs_mutex_;
    std::condition_variable jobs_ready_;
    std::map<std::string, std::shared_ptr<Job>> jobs_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::shared_ptr<Job> running_;
    bool stopping_ = false;

    // Models are used only by the worker, which holds models_mutex_ for a
    // whole job; /unload takes it without waiting.
    std::mutex models_mutex_;
    std::unique_ptr<yue2::Transcriber> transcriber_;
    std::unique_ptr<yue2::GenerationPipeline> generator_;
    std::vector<yue2::LoraAdapterSpec> generator_loras_;
    std::vector<yue2::LoraAdapterSpec> generator_render_loras_;
    std::string generator_encoding_;
    std::atomic<bool> transcriber_loaded_{false};
    std::atomic<bool> generator_loaded_{false};

    std::thread worker_;
};

} // namespace

int main(int argc, char ** argv) {
    try {
        if (has(argc, argv, "--help") || has(argc, argv, "-h")) {
            usage(argv[0]);
            return 0;
        }
        if (has(argc, argv, "--version")) {
            std::cout << yue2::version() << '\n';
            return 0;
        }
        auto configuration = parse_configuration(argc, argv);
        discover_published_adapters(configuration);
        if (has(argc, argv, "--props")) {
            // An installer asks this before it ever starts the service: which
            // backends actually came up, how much memory they report, and which
            // tier fits. It goes through the real route so the two cannot drift.
            ServerState state(std::move(configuration));
            HttpRequest request;
            request.method = "GET";
            request.path = "/props";
            const auto response = state.handle(request);
            std::cout << response.body << '\n';
            return response.status == 200 ? 0 : 1;
        }
        const auto host = configuration.http.host;
        const auto http = configuration.http;
        if (host != "127.0.0.1") {
            std::cerr << "[yue2-server] WARNING: bound to " << host
                      << "; anyone who can reach this port can submit jobs\n";
        }
        ServerState state(std::move(configuration));
        std::signal(SIGINT, stop_signal);
        std::signal(SIGTERM, stop_signal);
        yue2::server::serve_http(
            http,
            [&state](const HttpRequest & request) { return state.handle(request); },
            stop_requested);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "yue2-server: " << error.what() << '\n';
        return 2;
    }
}
