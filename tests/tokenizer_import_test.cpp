// yue2-tokenizer-convert's importer: names, types and the unit-length
// codebook, and the checkpoints it must refuse.

#include "training/gguf_file.h"
#include "training/tokenizer_import.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Metadata = std::map<std::string, std::string>;
using Shapes = std::map<std::string, std::vector<int64_t>>;

struct TemporaryDirectory {
    fs::path path = fs::temp_directory_path() / ("yue2-tokenizer-import-test-" + std::to_string(std::random_device{}()));
    TemporaryDirectory() { fs::create_directories(path); }
    ~TemporaryDirectory() { std::error_code error; fs::remove_all(path, error); }
};

Metadata released_metadata() {
    return {
        {"format", "yue2sem-tokenizer-1"}, {"head.kind", "cvq"}, {"head.offset", "1"}, {"head.instnorm", "0"},
        {"head.source_spec", R"({\"layer\": 13, \"causal\": true, \"chunk\": 0})"},
        {"head.level_band", "[-19.0, -13.0]"},
        {"encoder.config", R"({\"sampling_rate\": 24000, \"hidden_size\": 1024})"},
    };
}

Shapes released_shapes() {
    return {
        {"head.adapter.norm.weight", {1024}}, {"head.adapter.norm.bias", {1024}},
        {"head.adapter.gate.weight", {8192, 1024}}, {"head.adapter.up.weight", {8192, 1024}},
        {"head.adapter.down.weight", {1024, 8192}}, {"head.proj.weight", {256, 1024}},
        {"head.proj.bias", {256}}, {"head.codebook", {32768, 256}},
        {"encoder.layers.13.final_layer_norm.weight", {1024}},
        {"encoder.subsampling_module.0.weight", {4, 1, 3}},
    };
}

// Every value is 3, except that the codebook's second row is zero.
void write_checkpoint(const fs::path & path, const Metadata & metadata, const Shapes & shapes) {
    std::string header = "{\"__metadata__\":{";
    for (const auto & [key, value] : metadata) header += (header.back() == '{' ? "\"" : ",\"") + key + "\":\"" + value + "\"";
    header += "}";
    std::uint64_t offset = 0;
    for (const auto & [name, shape] : shapes) {
        std::uint64_t count = 1;
        std::string extents;
        for (const auto extent : shape) {
            count *= static_cast<std::uint64_t>(extent);
            extents += (extents.empty() ? "" : ",") + std::to_string(extent);
        }
        header += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + extents + "],\"data_offsets\":[" +
            std::to_string(offset) + "," + std::to_string(offset + count * 4) + "]}";
        offset += count * 4;
    }
    header += "}";
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char *>(&size), 8);
    out << header;
    for (const auto & [name, shape] : shapes) {
        std::size_t count = 1;
        for (const auto extent : shape) count *= static_cast<std::size_t>(extent);
        std::vector<float> values(count, 3.0F);
        if (name == "head.codebook" && count > 512) std::fill(values.begin() + 256, values.begin() + 512, 0.0F);
        out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(count * 4));
    }
}

void refuses(const fs::path & directory, const Metadata & metadata, const Shapes & shapes, const std::string & reason, bool verify = false) {
    const auto checkpoint = directory / "refused.safetensors";
    write_checkpoint(checkpoint, metadata, shapes);
    yue2::training::TokenizerImportOptions options{checkpoint, directory / "refused", verify};
    try {
        yue2::training::import_tokenizer(options);
    } catch (const std::invalid_argument & error) {
        assert(std::string(error.what()).find(reason) != std::string::npos);
        assert(!fs::exists(options.output_dir) || fs::is_empty(options.output_dir));
        return;
    }
    assert(false);
}

} // namespace

int main() {
    TemporaryDirectory directory;
    const auto checkpoint = directory.path / "tokenizer.safetensors";
    write_checkpoint(checkpoint, released_metadata(), released_shapes());
    const auto output = yue2::training::import_tokenizer({checkpoint, directory.path / "out", false});
    assert(output.extension() == ".gguf");
    assert(std::distance(fs::directory_iterator(directory.path / "out"), fs::directory_iterator{}) == 1);

    {
        const yue2::training::GgufFile file(output);
        assert(file.string("general.architecture") == "yue2-semantic-tokenizer");
        assert(file.string("yue2.component") == "causal-semantic-tokenizer");
        assert(file.u32("yue2.semantic_tokenizer.frame_offset") == 1);
        assert(file.f32("yue2.semantic_tokenizer.level_low_db") == -19.0F);
        assert(file.tensors().size() == released_shapes().size());

        assert(file.tensor("semantic_head.adapter.norm.weight").type == GGML_TYPE_F32);
        const auto & subsampling = file.tensor("mert2.sub.0.weight");
        assert(subsampling.type == GGML_TYPE_F16);
        assert(subsampling.ne[0] == 3 && subsampling.ne[1] == 1 && subsampling.ne[2] == 4);

        const auto bytes = file.payload("semantic_head.codebook");
        std::vector<ggml_fp16_t> codebook(bytes.size() / 2);
        std::memcpy(codebook.data(), bytes.data(), bytes.size());
        assert(std::abs(ggml_fp16_to_fp32(codebook[0]) - 1.0F / 16.0F) < 1.0e-6F);
        assert(ggml_fp16_to_fp32(codebook[256]) == 0.0F);
        assert(std::abs(ggml_fp16_to_fp32(codebook[512]) - 1.0F / 16.0F) < 1.0e-6F);
    }
    // A second conversion replaces the first.
    assert(yue2::training::import_tokenizer({checkpoint, directory.path / "out", false}) == output);

    refuses(directory.path, released_metadata(), released_shapes(), "not the released WannabeTokenizer V3", true);
    auto metadata = released_metadata();
    metadata["head.offset"] = "0";
    refuses(directory.path, metadata, released_shapes(), "not trained on YuE2's codes");
    metadata = released_metadata();
    metadata["head.source_spec"] = R"({\"layer\": 13, \"causal\": false})";
    refuses(directory.path, metadata, released_shapes(), "causal encoder");
    auto shapes = released_shapes();
    shapes["head.codebook"] = {32768, 128};
    refuses(directory.path, released_metadata(), shapes, "shape mismatch");
    shapes = released_shapes();
    shapes["head.extra"] = {1};
    refuses(directory.path, released_metadata(), shapes, "unexpected tensor");

    std::cout << "tokenizer import OK\n";
    return 0;
}
