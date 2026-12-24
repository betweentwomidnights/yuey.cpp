#include "training/tokenizer_import.h"

#include "training/gguf_writer.h"
#include "training/safetensors.h"
#include "training/sha256.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace yue2::training {
namespace fs = std::filesystem;
namespace json = server::json;

namespace {

constexpr const char * kReleasedSha256 = "a0b758a0e14398f6aa73f54e66656bc02fc49cdf3aebfccd07ea0217f9b878ca";
constexpr int64_t kLayers = 14, kWidth = 1024, kAdapter = 8192, kCodeDim = 256, kVocab = 32768;
// GGML_MAX_NAME, counting the terminator.
constexpr std::size_t kMaxTensorName = 64;

const std::map<std::string, std::vector<int64_t>> & head_shapes() {
    static const std::map<std::string, std::vector<int64_t>> shapes = {
        {"head.adapter.norm.weight", {kWidth}},
        {"head.adapter.norm.bias", {kWidth}},
        {"head.adapter.gate.weight", {kAdapter, kWidth}},
        {"head.adapter.up.weight", {kAdapter, kWidth}},
        {"head.adapter.down.weight", {kWidth, kAdapter}},
        {"head.proj.weight", {kCodeDim, kWidth}},
        {"head.proj.bias", {kCodeDim}},
        {"head.codebook", {kVocab, kCodeDim}},
    };
    return shapes;
}

[[noreturn]] void fail(const std::string & message) { throw std::invalid_argument(message); }

bool starts_with(const std::string & text, const std::string & prefix) { return text.rfind(prefix, 0) == 0; }

json::Value parsed(const std::string & text, const char * key) {
    try {
        auto value = json::parse(text);
        return value;
    } catch (const std::exception &) {
        fail(std::string("the checkpoint's ") + key + " is unreadable");
    }
}

bool is_number(const json::Value & object, const char * key, double expected) {
    const auto * value = object.find(key);
    return value && value->type == json::Type::number && std::stod(value->text) == expected;
}

struct Level { float low = 0.0F, high = 0.0F; };

// The checks tools/convert_wannabe_tokenizer_gguf.py makes.
Level validate(const Safetensors & file) {
    const auto & metadata = file.metadata();
    auto field = [&](const char * key, const char * fallback) {
        const auto found = metadata.find(key);
        return found == metadata.end() ? std::string(fallback) : found->second;
    };
    if (field("format", "") != "yue2sem-tokenizer-1" || field("head.kind", "") != "cvq")
        fail("expected a yue2sem-tokenizer-1 checkpoint with a cvq head");
    if (field("head.offset", "") != "1")
        fail("expected a frame offset of 1; this checkpoint was not trained on YuE2's codes");
    if (field("head.instnorm", "") != "0") fail("instance-normalised heads are not supported");
    const auto source = parsed(field("head.source_spec", "{}"), "head.source_spec");
    const auto * causal = source.find("causal");
    const auto * chunk = source.find("chunk");
    if (!is_number(source, "layer", static_cast<double>(kLayers - 1)) || !causal || causal->type != json::Type::boolean ||
        !causal->boolean || (chunk && chunk->type != json::Type::null && !is_number(source, "chunk", 0.0)))
        fail("expected an unchunked causal encoder read at layer " + std::to_string(kLayers - 1));
    const auto encoder = parsed(field("encoder.config", "{}"), "encoder.config");
    if (!is_number(encoder, "sampling_rate", 24000) || !is_number(encoder, "hidden_size", static_cast<double>(kWidth)))
        fail("unsupported encoder configuration");
    const auto band = parsed(field("head.level_band", "[-21.0, -13.0]"), "head.level_band");
    if (band.type != json::Type::array || band.array.size() != 2 || band.array[0].type != json::Type::number ||
        band.array[1].type != json::Type::number)
        fail("the checkpoint's head.level_band is unreadable");
    const Level level{std::stof(band.array[0].text), std::stof(band.array[1].text)};
    if (!(level.low < level.high && level.high <= 0.0F)) fail("invalid loudness band");

    const auto & tensors = file.tensors();
    for (const auto & [name, shape] : head_shapes()) {
        const auto found = tensors.find(name);
        if (found == tensors.end()) fail("the checkpoint has no " + name);
        if (found->second.shape != shape) fail("head shape mismatch for " + name);
    }
    for (const auto & [name, tensor] : tensors) {
        if (starts_with(name, "head.") ? !head_shapes().count(name) : !starts_with(name, "encoder."))
            fail("the checkpoint has an unexpected tensor: " + name);
    }
    if (!tensors.count("encoder.layers." + std::to_string(kLayers - 1) + ".final_layer_norm.weight"))
        fail("checkpoint has too few encoder layers");
    return level;
}

std::string output_name(const std::string & name) {
    std::string result;
    if (starts_with(name, "head.")) {
        result = "semantic_head." + name.substr(5);
    } else {
        result = "mert2." + name.substr(8);
        const std::string segment = "subsampling_module.";
        for (auto at = result.find(segment); at != std::string::npos; at = result.find(segment, at))
            result.replace(at, segment.size(), "sub.");
    }
    if (result.size() >= kMaxTensorName) fail("GGML tensor name is too long: " + result);
    return result;
}

// Codes are chosen by cosine, so the codebook is stored ready for a dot product.
void unit_length(std::vector<float> & codebook) {
    for (std::size_t row = 0; row < codebook.size(); row += static_cast<std::size_t>(kCodeDim)) {
        double sum = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kCodeDim); ++i) {
            const double value = codebook[row + i];
            sum += value * value;
        }
        const double length = std::max(std::sqrt(sum), 1e-12);
        for (std::size_t i = 0; i < static_cast<std::size_t>(kCodeDim); ++i)
            codebook[row + i] = static_cast<float>(codebook[row + i] / length);
    }
}

std::string size_label(std::uint64_t parameters) {
    char text[32];
    if (parameters >= 100000000) std::snprintf(text, sizeof(text), "%.1fB", static_cast<double>(parameters) / 1e9);
    else std::snprintf(text, sizeof(text), "%.0fM", static_cast<double>(parameters) / 1e6);
    std::string label = text;
    if (const auto at = label.find(".0B"); at != std::string::npos) label.erase(at, 2);
    return label;
}

} // namespace

fs::path import_tokenizer(const TokenizerImportOptions & options) {
    if (!fs::is_regular_file(options.checkpoint)) fail("missing checkpoint: " + python_path(options.checkpoint));
    Safetensors file(options.checkpoint);
    const auto level = validate(file);
    const auto digest = sha256_file(options.checkpoint);
    if (options.verify && digest != kReleasedSha256)
        fail(options.checkpoint.filename().u8string() + " is not the released WannabeTokenizer V3 (SHA-256 " + digest + ")");

    std::uint64_t parameters = 0;
    for (const auto & [name, tensor] : file.tensors()) {
        std::uint64_t count = 1;
        for (const auto extent : tensor.shape) count *= static_cast<std::uint64_t>(extent);
        parameters += count;
    }
    const std::string basename = "yue2-wannabe-tokenizer-v3";
    const auto label = size_label(parameters);

    GgufWriter writer("yue2-semantic-tokenizer");
    writer.string("general.name", "WannabeTokenizer V3 for YuE2");
    writer.string("general.basename", basename);
    writer.string("general.version", "v1.0");
    // Its page states no license of its own; see docs/realaudio-continuation.md.
    writer.string("general.license", "other");
    writer.string("general.size_label", label);
    writer.u32("general.base_model.count", 1);
    writer.string("general.base_model.0.name", "Yue2-WannabeTokenizer");
    writer.string("general.base_model.0.organization", "ManyOtherFunctions");
    writer.string("general.base_model.0.repo_url", "https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer");
    writer.u32("general.file_type", 1);
    writer.string("yue2.component", "causal-semantic-tokenizer");
    writer.string("yue2.semantic_tokenizer.architecture", "mert2-causal-cvq-v1");
    writer.string("yue2.semantic_tokenizer.checkpoint_sha256", digest);
    writer.u32("yue2.semantic_tokenizer.sample_rate", 24000);
    writer.u32("yue2.semantic_tokenizer.frame_rate", 25);
    writer.u32("yue2.semantic_tokenizer.mert_layer", static_cast<std::uint32_t>(kLayers - 1));
    writer.u32("yue2.semantic_tokenizer.frame_offset", 1);
    writer.u32("yue2.semantic_tokenizer.vocab_size", static_cast<std::uint32_t>(kVocab));
    writer.f32("yue2.semantic_tokenizer.level_low_db", level.low);
    writer.f32("yue2.semantic_tokenizer.level_high_db", level.high);
    for (const auto & [name, tensor] : file.tensors()) {
        const bool half = tensor.shape.size() > 1;
        std::size_t count = 1;
        for (const auto extent : tensor.shape) count *= static_cast<std::size_t>(extent);
        writer.tensor(output_name(name), std::vector<int64_t>(tensor.shape.rbegin(), tensor.shape.rend()),
            half ? GGML_TYPE_F16 : GGML_TYPE_F32, count * (half ? 2 : 4), [&file, name = name, half] {
                auto values = file.read(name);
                if (name == "head.codebook") unit_length(values);
                if (!half) return std::string(reinterpret_cast<const char *>(values.data()), values.size() * 4);
                std::string bytes(values.size() * 2, '\0');
                ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t *>(bytes.data()), static_cast<int64_t>(values.size()));
                return bytes;
            });
    }

    fs::create_directories(options.output_dir);
    const auto target = options.output_dir / (basename + "-" + label + "-v1.0-F16.gguf");
    // The name must not end in .gguf: a running server scans this folder.
    auto temporary = target;
    temporary += ".partial";
    std::error_code error;
    fs::remove(temporary, error);
    try {
        writer.write(temporary);
        fs::rename(temporary, target);
    } catch (...) {
        fs::remove(temporary, error);
        throw;
    }
    return target;
}

} // namespace yue2::training
