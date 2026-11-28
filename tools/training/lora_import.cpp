#include "training/lora_import.h"

#include "training/files.h"
#include "training/gguf_file.h"
#include "training/gguf_writer.h"
#include "training/sha256.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>

namespace yue2::training {
namespace fs = std::filesystem;
namespace json = server::json;

namespace {

constexpr const char * kFormat = "yue2-imported-style-v1";
// GGML_MAX_NAME, counting the terminator.
constexpr std::size_t kMaxTensorName = 64;

[[noreturn]] void fail(const std::string & message) { throw std::invalid_argument(message); }

std::string file_label(const fs::path & path) { return path.filename().u8string(); }

// ---------------------------------------------------------------------------
// safetensors: an 8-byte little-endian header length, a JSON header naming
// each tensor's dtype, shape and byte range, then the data.

struct StoredTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::uint64_t begin = 0, end = 0;
};

class Safetensors {
public:
    explicit Safetensors(const fs::path & path) : path_(path), stream_(path, std::ios::binary) {
        if (!stream_) fail("Cannot open " + python_path(path));
        std::error_code error;
        const auto size = fs::file_size(path, error);
        if (error || size < 8) fail(file_label(path) + " is not a safetensors file");
        std::uint64_t header = 0;
        unsigned char bytes[8];
        stream_.read(reinterpret_cast<char *>(bytes), 8);
        for (int i = 7; i >= 0; --i) header = (header << 8) | bytes[i];
        if (header == 0 || header > 100u * 1024 * 1024 || 8 + header > size)
            fail(file_label(path) + " is not a safetensors file");
        std::string text(static_cast<std::size_t>(header), '\0');
        stream_.read(text.data(), static_cast<std::streamsize>(header));
        json::Value root;
        try { root = json::parse(text); } catch (const std::exception &) { fail(file_label(path) + " has an unreadable safetensors header"); }
        if (root.type != json::Type::object) fail(file_label(path) + " has an unreadable safetensors header");
        data_start_ = 8 + header;
        for (const auto & [name, entry] : root.object) {
            if (name == "__metadata__") continue;
            StoredTensor tensor;
            tensor.dtype = json::string(entry, "dtype");
            const auto * shape = entry.find("shape");
            const auto * offsets = entry.find("data_offsets");
            if (!shape || shape->type != json::Type::array || !offsets || offsets->type != json::Type::array ||
                offsets->array.size() != 2)
                fail(file_label(path) + ": bad header entry for " + name);
            std::uint64_t count = 1;
            for (const auto & extent : shape->array) {
                const auto value = std::stoll(extent.text);
                if (value <= 0) fail(file_label(path) + ": bad shape for " + name);
                tensor.shape.push_back(value);
                count *= static_cast<std::uint64_t>(value);
            }
            tensor.begin = std::stoull(offsets->array[0].text);
            tensor.end = std::stoull(offsets->array[1].text);
            const std::uint64_t width = tensor.dtype == "F32" ? 4 : (tensor.dtype == "F16" || tensor.dtype == "BF16") ? 2 : 0;
            if (width == 0) fail(file_label(path) + ": " + name + " is " + tensor.dtype + "; only F32, F16 and BF16 are supported");
            if (tensor.end < tensor.begin || tensor.end - tensor.begin != count * width || data_start_ + tensor.end > size)
                fail(file_label(path) + ": " + name + " does not match its byte range");
            tensors_.emplace(name, std::move(tensor));
        }
        if (tensors_.empty()) fail(file_label(path) + " holds no tensors");
    }

    const std::map<std::string, StoredTensor> & tensors() const { return tensors_; }

    std::vector<float> read(const std::string & name) {
        const auto & tensor = tensors_.at(name);
        std::string bytes(static_cast<std::size_t>(tensor.end - tensor.begin), '\0');
        stream_.seekg(static_cast<std::streamoff>(data_start_ + tensor.begin));
        if (!stream_.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
            fail("Cannot read " + name + " from " + file_label(path_));
        std::vector<float> values;
        if (tensor.dtype == "F32") {
            values.resize(bytes.size() / 4);
            std::memcpy(values.data(), bytes.data(), bytes.size());
        } else {
            values.resize(bytes.size() / 2);
            for (std::size_t i = 0; i < values.size(); ++i) {
                std::uint16_t half;
                std::memcpy(&half, bytes.data() + 2 * i, 2);
                if (tensor.dtype == "F16") {
                    values[i] = ggml_fp16_to_fp32(half);
                } else {
                    const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
                    std::memcpy(&values[i], &bits, 4);
                }
            }
        }
        for (const auto value : values)
            if (!std::isfinite(value)) fail(file_label(path_) + ": " + name + " has non-finite values");
        return values;
    }

private:
    fs::path path_;
    std::ifstream stream_;
    std::uint64_t data_start_ = 0;
    std::map<std::string, StoredTensor> tensors_;
};

// ---------------------------------------------------------------------------
// Names: the same canonical targets tools/convert_yue2_lora.py accepts.

const std::regex & target_pattern() {
    static const std::regex pattern(
        R"((?:model\.layers\.\d+\.(?:(?:nar_)?self_attn\.(?:q|k|v|o)_proj|(?:nar_)?mlp\.(?:gate|up|down)_proj))"
        R"(|lm_head|vae2llm|llm2vae|time_embedder\.mlp\.(?:0|2)))");
    return pattern;
}

std::string strip_wrapper_prefix(std::string name) {
    for (const char * prefix : {"module.", "base_model.model.", "base_model."})
        if (name.rfind(prefix, 0) == 0) name.erase(0, std::strlen(prefix));
    return name;
}

bool ends_with(const std::string & text, const std::string & suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// The acoustic (NAR) expert's targets, including the jointly trained VAE
// projections; everything else adapts the semantic (AR) expert.
bool is_nar_target(const std::string & stem) {
    return stem.find(".nar_") != std::string::npos || stem.rfind("vae2llm", 0) == 0 ||
        stem.rfind("llm2vae", 0) == 0 || stem.rfind("time_embedder", 0) == 0;
}

// ---------------------------------------------------------------------------

struct Matrix {
    std::vector<int64_t> shape;   // PyTorch order: [rows, columns]
    std::vector<float> values;
};

struct Pair {
    Matrix a, b;
};

struct LoadedSource {
    const LoraImportSource * spec = nullptr;
    std::map<std::string, Pair> pairs;           // by target stem
    std::map<std::string, Matrix> replacements;  // by base tensor name
    std::uint32_t rank = 0;
    float alpha = 0.0F;
    std::string sha256;
};

double config_number(const json::Value & config, std::initializer_list<const char *> keys, double fallback) {
    for (const char * key : keys) {
        const auto * value = config.find(key);
        if (!value || value->type == json::Type::null) continue;
        if (value->type != json::Type::number) fail(std::string("adapter config ") + key + " must be a number");
        return std::stod(value->text);
    }
    return fallback;
}

bool non_empty_object(const json::Value & config, const char * key) {
    const auto * value = config.find(key);
    return value && value->type == json::Type::object && !value->object.empty();
}

LoadedSource load_source(const LoraImportSource & spec) {
    LoadedSource loaded;
    loaded.spec = &spec;
    if (!(spec.expert == "ar" || spec.expert == "nar" || spec.expert == "any")) fail("expert must be ar, nar or any");
    if (!std::isfinite(spec.strength) || spec.strength <= 0.0F || spec.strength > 4.0F)
        fail("strength must be greater than 0 and at most 4");
    Safetensors file(spec.weights);
    const auto label = file_label(spec.weights);

    for (const auto & [source_name, stored] : file.tensors()) {
        const auto name = strip_wrapper_prefix(source_name);
        if (name.find("lora_magnitude") != std::string::npos || name.find("dora") != std::string::npos)
            fail(label + " is a DoRA adapter; only LoRA adapters can be imported");
        std::string factor, stem;
        for (const char * suffix : {".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B"}) {
            if (ends_with(name, suffix)) {
                stem = name.substr(0, name.size() - std::strlen(suffix));
                factor = std::string(suffix).substr(1, 6);
                break;
            }
        }
        if (!factor.empty()) {
            // Mothersuperior checkpoints name layers.N; the runtime uses model.layers.N.
            if (stem.rfind("layers.", 0) == 0) stem = "model." + stem;
            if (!std::regex_match(stem, target_pattern())) fail(label + ": unsupported YuE2 LoRA target " + stem);
            Matrix matrix{stored.shape, file.read(source_name)};
            if (matrix.shape.size() != 2) fail(label + ": " + source_name + " is not a matrix");
            auto & pair = loaded.pairs[stem];
            auto & slot = factor == "lora_A" ? pair.a : pair.b;
            if (!slot.shape.empty()) fail(label + ": duplicate factor for " + stem);
            slot = std::move(matrix);
            continue;
        }
        if (name == "vae2llm.weight" || name == "vae2llm.bias" || name == "llm2vae.weight" || name == "llm2vae.bias") {
            Matrix matrix{stored.shape, file.read(source_name)};
            if (matrix.shape.size() != (ends_with(name, ".bias") ? 1u : 2u)) fail(label + ": invalid replacement shape for " + name);
            if (!loaded.replacements.emplace(name, std::move(matrix)).second) fail(label + ": duplicate replacement " + name);
            continue;
        }
        if (name.find("lora_") != std::string::npos) fail(label + ": unsupported LoRA tensor " + source_name);
        fail(label + ": " + source_name + " is not a YuE2 LoRA tensor");
    }
    if (loaded.pairs.empty() && loaded.replacements.empty()) fail(label + " contains no YuE2 LoRA factors");

    std::set<std::uint32_t> ranks;
    for (const auto & [stem, pair] : loaded.pairs) {
        if (pair.a.shape.empty() || pair.b.shape.empty()) fail(label + ": incomplete LoRA factor pair for " + stem);
        if (pair.a.shape[0] != pair.b.shape[1])
            fail(label + ": LoRA factor shapes for " + stem + " do not agree");
        ranks.insert(static_cast<std::uint32_t>(pair.a.shape[0]));
        if (spec.expert != "any" && is_nar_target(stem) != (spec.expert == "nar"))
            fail(label + " was given as the " + (spec.expert == "nar" ? std::string("NAR") : std::string("AR")) +
                 " adapter but adapts " + stem);
    }
    for (const auto & entry : loaded.replacements) {
        if (spec.expert == "ar") fail(label + " was given as the AR adapter but replaces " + entry.first);
        if (spec.strength != 1.0F)
            fail(label + " replaces " + entry.first + " outright, so it can only be imported at strength 1");
    }
    if (ranks.size() > 1) fail(label + " mixes LoRA ranks, which is not supported");
    loaded.rank = ranks.empty() ? 0 : *ranks.begin();

    json::Value config = json::object();
    if (spec.config) config = read_json(*spec.config);
    if (config.type != json::Type::object) fail("adapter config must be a JSON object");
    if (config.find("use_dora") && config.find("use_dora")->type == json::Type::boolean && config.find("use_dora")->boolean)
        fail(label + " is a DoRA adapter; only LoRA adapters can be imported");
    if (non_empty_object(config, "rank_pattern") || non_empty_object(config, "alpha_pattern"))
        fail(label + " sets per-target ranks or alphas, which is not supported");
    // PEFT writes r and lora_alpha; other trainers write rank and alpha.
    const auto declared = config_number(config, {"r", "rank"}, loaded.rank);
    if (loaded.rank && declared != loaded.rank)
        fail(label + ": its config says rank " + std::to_string(static_cast<long long>(declared)) +
             " but its tensors are rank " + std::to_string(loaded.rank));
    loaded.alpha = static_cast<float>(config_number(config, {"lora_alpha", "alpha"}, loaded.rank ? loaded.rank : 1));
    if (!std::isfinite(loaded.alpha) || loaded.alpha <= 0.0F) fail(label + ": LoRA alpha must be finite and positive");
    loaded.sha256 = sha256_file(spec.weights);
    return loaded;
}

std::string f32_bytes(const std::vector<float> & values) {
    return std::string(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
}

void check_tensor_name(const std::string & name) {
    if (name.size() + 1 > kMaxTensorName) fail("GGML tensor name is too long: " + name);
}

void check_id(const std::string & id) {
    if (id.empty() || id.size() > 64 ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string::npos)
        fail("id must be 1-64 letters, digits, - or _");
    // The server names an adapter from its file and drops a trailing -vN
    // segment, so such an id would be listed under a different name.
    const auto dash = id.rfind('-');
    if (dash != std::string::npos && dash + 1 < id.size() && id[dash + 1] == 'v')
        fail("id must not end in a segment starting with v (" + id.substr(dash) + "); the server would list it as " + id.substr(0, dash));
    // yue2- names are the runtime's own adapters, which the server applies by itself.
    if (id.rfind("yue2-", 0) == 0) fail("ids starting with yue2- are reserved for yuey's own adapters");
}

json::Value null_value() { return json::Value{}; }

} // namespace

fs::path imported_adapter_path(const fs::path & output_dir, const std::string & id) {
    return output_dir / from_utf8(id + "-F32-LoRA.gguf");
}

fs::path imported_sidecar_path(const fs::path & adapter) {
    auto sidecar = adapter;
    sidecar.replace_extension(".training.json");
    return sidecar;
}

json::Value import_lora(const LoraImportOptions & options) {
    check_id(options.id);
    if (options.sources.empty()) fail("give at least one adapter to import");
    if (!options.base_sha256.empty() &&
        (options.base_sha256.size() != 64 || options.base_sha256.find_first_not_of("0123456789abcdef") != std::string::npos))
        fail("base fingerprint must be 64 lowercase hexadecimal characters");

    const auto target = imported_adapter_path(options.output_dir, options.id);
    const auto sidecar = imported_sidecar_path(target);
    std::error_code error;
    if (fs::exists(sidecar, error)) {
        const auto previous = read_json(sidecar);
        if (json::string(previous, "format") != kFormat) fail(options.id + " already names a style that was not imported; choose another id");
        if (!options.overwrite) fail(options.id + " is already imported; pass overwrite to replace it");
    } else if (fs::exists(target, error)) {
        fail(file_label(target) + " already exists and is not an imported style; choose another id");
    }

    std::vector<LoadedSource> sources;
    sources.reserve(options.sources.size());
    for (const auto & spec : options.sources) sources.push_back(load_source(spec));

    // One file has one rank. Zero rows in A and zero columns in B leave B*A
    // unchanged, so every source is padded to the largest rank, and each
    // source's alpha/rank and strength are folded into its B. The merged file
    // then declares alpha == rank: a scale of exactly 1.
    std::uint32_t rank = 1;
    for (const auto & source : sources) rank = std::max(rank, source.rank);

    GgufWriter writer("yue2_lora");
    const auto display = options.name.empty() ? options.id : options.name;
    writer.string("general.name", display);
    writer.string("yue2.component", "generation-adapter");
    writer.string("yue2.adapter.type", "lora");
    if (!options.base_sha256.empty()) writer.string("yue2.adapter.base_sha256", options.base_sha256);
    writer.string("yue2.import.format", kFormat);
    writer.u32("yue2.adapter.rank", rank);
    writer.f32("yue2.adapter.alpha", static_cast<float>(rank));

    std::set<std::string> seen;
    std::vector<std::pair<std::string, std::string>> expected;
    std::uint32_t targets = 0, replacements = 0;
    auto add = [&](const std::string & name, std::vector<int64_t> ne, std::string data) {
        check_tensor_name(name);
        expected.emplace_back(name, data);
        writer.tensor(name, static_cast<int>(ne.size()), ne.data(), std::move(data));
    };
    for (auto & source : sources) {
        const float scale = source.alpha / static_cast<float>(source.rank ? source.rank : 1) * source.spec->strength;
        for (auto & [stem, pair] : source.pairs) {
            if (!seen.insert(stem).second) fail("two of the adapters both adapt " + stem);
            const auto r = pair.a.shape[0], in = pair.a.shape[1], out = pair.b.shape[0];
            std::vector<float> a(static_cast<std::size_t>(rank * in), 0.0F);
            std::copy(pair.a.values.begin(), pair.a.values.end(), a.begin());
            std::vector<float> b(static_cast<std::size_t>(out * rank), 0.0F);
            for (int64_t row = 0; row < out; ++row)
                for (int64_t column = 0; column < r; ++column)
                    b[static_cast<std::size_t>(row * rank + column)] = pair.b.values[static_cast<std::size_t>(row * r + column)] * scale;
            pair = Pair{};
            add(stem + ".lora_A", {in, static_cast<int64_t>(rank)}, f32_bytes(a));
            add(stem + ".lora_B", {static_cast<int64_t>(rank), out}, f32_bytes(b));
            ++targets;
        }
        for (auto & [name, matrix] : source.replacements) {
            if (!seen.insert(name).second) fail("two of the adapters both replace " + name);
            std::vector<int64_t> ne(matrix.shape.rbegin(), matrix.shape.rend());
            add(name + ".replacement", ne, f32_bytes(matrix.values));
            matrix = Matrix{};
            ++targets;
            ++replacements;
        }
    }
    writer.u32("yue2.adapter.target_count", targets);
    writer.u32("yue2.adapter.replacement_count", replacements);

    fs::create_directories(options.output_dir);
    const auto temporary = with_suffix(target, ".gguf.partial");
    fs::remove(temporary, error);
    try {
        writer.write(temporary);
        const GgufFile written(temporary);
        for (const auto & [name, data] : expected)
            if (written.payload(name) != data) fail("the converted adapter did not verify");
    } catch (...) {
        fs::remove(temporary, error);
        throw;
    }
    const auto digest = sha256_file(temporary);
    fs::rename(temporary, target);

    auto prompts = json::array();
    std::set<std::string> kept;
    for (auto prompt : options.prompts) {
        const auto first = prompt.find_first_not_of(" \t\r\n"), last = prompt.find_last_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        prompt = prompt.substr(first, last - first + 1);
        if (kept.insert(prompt).second) prompts.array.push_back(json::from_string(prompt));
    }
    auto source_records = json::array();
    for (const auto & source : sources) {
        auto record = json::object();
        record.object["expert"] = json::from_string(source.spec->expert);
        record.object["file"] = json::from_string(python_path(source.spec->weights));
        record.object["sha256"] = json::from_string(source.sha256);
        record.object["rank"] = json::from_integer(source.rank);
        record.object["alpha"] = json::from_double(source.alpha);
        record.object["strength"] = json::from_double(source.spec->strength);
        record.object["targets"] = json::from_integer(static_cast<long long>(source.pairs.size() + source.replacements.size()));
        source_records.array.push_back(record);
    }
    auto result = json::object();
    result.object["format"] = json::from_string(kFormat);
    result.object["name"] = json::from_string(display);
    result.object["id"] = json::from_string(options.id);
    result.object["adapter"] = json::from_string(python_path(target));
    result.object["sha256"] = json::from_string(digest);
    result.object["instrumental"] = json::from_bool(options.instrumental);
    // An imported adapter was not trained on yuey's instrumental companion,
    // so it renders like any other adapter: lyrics allowed.
    result.object["companion"] = null_value();
    result.object["prompts"] = prompts;
    result.object["rank"] = json::from_integer(rank);
    result.object["base_sha256"] = options.base_sha256.empty() ? null_value() : json::from_string(options.base_sha256);
    result.object["sources"] = source_records;
    save(sidecar, result);
    return result;
}

} // namespace yue2::training
