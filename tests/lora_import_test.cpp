// yue2-lora-convert's importer: a PEFT pair with different ranks, alphas,
// dtypes and baked strengths becomes one adapter whose output through the
// runtime's LoraStack equals each source applied as trained.

#include "gguf_model.h"
#include "lora.h"
#include "training/files.h"
#include "training/lora_import.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace json = yue2::server::json;
using yue2::training::LoraImportOptions;
using yue2::training::LoraImportSource;

constexpr const char * kAr = "model.layers.0.self_attn.q_proj";
constexpr const char * kNar = "model.layers.0.nar_self_attn.q_proj";
const std::vector<float> kWeight = {1, 2, 3, 4, 5, 6};  // [out 2][in 3]
const std::vector<float> kInput = {1, 0, -1, 2, 1, 0};  // two inputs of 3

struct TemporaryDirectory {
    fs::path path = fs::temp_directory_path() / ("yue2-lora-import-test-" + std::to_string(std::random_device{}()));
    TemporaryDirectory() { fs::create_directories(path); }
    ~TemporaryDirectory() { std::error_code error; fs::remove_all(path, error); }
};

struct Stored {
    std::string name, dtype;
    std::vector<long long> shape;
    std::vector<float> values;
};

void write_safetensors(const fs::path & path, const std::vector<Stored> & tensors) {
    std::string header = "{", data;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        const auto begin = data.size();
        for (const float value : t.values) {
            if (t.dtype == "F32") data.append(reinterpret_cast<const char *>(&value), 4);
            else { const auto half = ggml_fp32_to_fp16(value); data.append(reinterpret_cast<const char *>(&half), 2); }
        }
        std::string shape;
        for (const auto extent : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(extent);
        header += (i ? "," : "") + json::quote(t.name) + ":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape +
            "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += ",\"__metadata__\":{\"format\":\"pt\"}}";
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char *>(&size), 8);
    out << header << data;
}

void write_text(const fs::path & path, const std::string & text) { std::ofstream(path, std::ios::binary) << text; }

void write_base(const fs::path & path) {
    auto * context = ggml_init({8192, nullptr, false});
    auto * file = gguf_init_empty();
    gguf_set_val_str(file, "general.architecture", "test");
    for (const char * stem : {kAr, kNar}) {
        auto * weight = ggml_new_tensor_2d(context, GGML_TYPE_F32, 3, 2);
        ggml_set_name(weight, (std::string(stem) + ".weight").c_str());
        std::memcpy(weight->data, kWeight.data(), kWeight.size() * sizeof(float));
        gguf_add_tensor(file, weight);
    }
    assert(gguf_write_to_file(file, path.string().c_str(), false));
    gguf_free(file);
    ggml_free(context);
}

std::vector<float> run(yue2::detail::GgufModel & base, const yue2::detail::LoraStack & loras, const std::string & stem) {
    auto * context = ggml_init({1024 * 1024, nullptr, true});
    auto * input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 3, 2);
    ggml_set_input(input);
    auto * output = loras.linear(context, base.get(stem + ".weight"), input);
    auto * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    auto * allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(base.backend()));
    assert(ggml_gallocr_alloc_graph(allocator, graph));
    ggml_backend_tensor_set(input, kInput.data(), 0, kInput.size() * sizeof(float));
    assert(ggml_backend_graph_compute(base.backend(), graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(4);
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
    ggml_gallocr_free(allocator);
    ggml_free(context);
    return result;
}

// W x + scale * B (A x) for both inputs, from PyTorch-order factors.
std::vector<float> expected(const std::vector<float> & a, const std::vector<float> & b, int rank, float scale) {
    std::vector<float> result;
    for (int j = 0; j < 2; ++j) {
        const float * x = kInput.data() + 3 * j;
        std::vector<float> ax(rank, 0.0F);
        for (int r = 0; r < rank; ++r)
            for (int i = 0; i < 3; ++i) ax[r] += a[r * 3 + i] * x[i];
        for (int o = 0; o < 2; ++o) {
            float y = 0;
            for (int i = 0; i < 3; ++i) y += kWeight[o * 3 + i] * x[i];
            for (int r = 0; r < rank; ++r) y += scale * b[o * rank + r] * ax[r];
            result.push_back(y);
        }
    }
    return result;
}

void require_close(const std::vector<float> & actual, const std::vector<float> & wanted) {
    assert(actual.size() == wanted.size());
    for (std::size_t i = 0; i < actual.size(); ++i) assert(std::abs(actual[i] - wanted[i]) < 2.0e-3F);
}

void require_refused(const std::function<void()> & action, const char * fragment) {
    try {
        action();
    } catch (const std::invalid_argument & error) {
        assert(std::string(error.what()).find(fragment) != std::string::npos);
        return;
    }
    assert(false && "expected the import to be refused");
}

} // namespace

int main(int argc, char ** argv) {
    TemporaryDirectory temporary;
    const auto & root = temporary.path;
    const auto base_path = root / "base.gguf";
    write_base(base_path);

    // The AR adapter: rank 1, alpha 2 in a non-PEFT config, F32, as
    // Mothersuperior-style layers.N names. Imported at strength 0.5.
    const std::vector<float> ar_a = {1, 2, 0}, ar_b = {3, -1};
    fs::create_directories(root / "adapter-ar");
    write_safetensors(root / "adapter-ar" / "lora.safetensors",
                      {{"layers.0.self_attn.q_proj.lora_A.weight", "F32", {1, 3}, ar_a},
                       {"layers.0.self_attn.q_proj.lora_B.weight", "F32", {2, 1}, ar_b}});
    write_text(root / "adapter-ar" / "adapter_config.json", R"({"rank": 1, "alpha": 2.0})");
    // The NAR adapter: rank 2, PEFT's r/lora_alpha (scale 2), F16, PEFT prefix.
    const std::vector<float> nar_a = {1, 0, 1, 0, 1, 0}, nar_b = {1, 2, -1, 0.5F};
    fs::create_directories(root / "adapter-nar");
    write_safetensors(root / "adapter-nar" / "lora.safetensors",
                      {{"base_model.model.model.layers.0.nar_self_attn.q_proj.lora_A.weight", "F16", {2, 3}, nar_a},
                       {"base_model.model.model.layers.0.nar_self_attn.q_proj.lora_B.weight", "F16", {2, 2}, nar_b}});
    write_text(root / "adapter-nar" / "adapter_config.json", R"({"r": 2, "lora_alpha": 4})");

    const auto out = root / "loras";
    auto pair_options = [&]() {
        LoraImportOptions options;
        options.output_dir = out;
        options.id = "keygen";
        options.name = "keygen music";
        options.prompts = {"  keygen chiptune  ", "keygen chiptune", "", "demoscene tracker"};
        options.instrumental = true;
        options.sources.push_back({root / "adapter-ar" / "lora.safetensors", root / "adapter-ar" / "adapter_config.json", "ar", 0.5F});
        options.sources.push_back({root / "adapter-nar" / "lora.safetensors", root / "adapter-nar" / "adapter_config.json", "nar", 1.0F});
        return options;
    };

    const auto sidecar = yue2::training::import_lora(pair_options());
    const auto adapter = out / "keygen-F32-LoRA.gguf";
    assert(fs::is_regular_file(adapter));
    assert(fs::is_regular_file(out / "keygen-F32-LoRA.training.json"));
    assert(json::string(sidecar, "format") == "yue2-imported-style-v1");
    assert(json::string(sidecar, "name") == "keygen music" && json::string(sidecar, "id") == "keygen");
    assert(sidecar.find("companion") && sidecar.find("companion")->type == json::Type::null);
    assert(json::boolean(sidecar, "instrumental", false));
    const auto & prompts = sidecar.find("prompts")->array;
    assert(prompts.size() == 2 && prompts[0].text == "keygen chiptune" && prompts[1].text == "demoscene tracker");
    assert(sidecar.find("sources")->array.size() == 2);
    assert(json::u32(sidecar, "rank", 0) == 2);
    assert(yue2::training::read_json(out / "keygen-F32-LoRA.training.json").find("sha256")->text == json::string(sidecar, "sha256"));

    const char * device = argc > 1 ? argv[1] : "cpu";
    auto base = yue2::detail::load_gguf_raw(base_path.string().c_str(), device);
    // The rank-1 AR is padded to the file's rank 2; each source keeps its own
    // alpha/rank and baked strength: AR 2/1 * 0.5, NAR 4/2 * 1.
    const yue2::detail::LoraStack full(base, {{adapter.string(), 1.0F}});
    assert(full.adapter_count() == 1 && full.target_count() == 2);
    require_close(run(base, full, kAr), expected(ar_a, ar_b, 1, 1.0F));
    require_close(run(base, full, kNar), expected(nar_a, nar_b, 2, 2.0F));
    // The server's strength scales the whole style.
    const yue2::detail::LoraStack half(base, {{adapter.string(), 0.5F}});
    require_close(run(base, half, kAr), expected(ar_a, ar_b, 1, 0.5F));
    require_close(run(base, half, kNar), expected(nar_a, nar_b, 2, 1.0F));

    // Importing the same id again needs overwrite.
    require_refused([&] { yue2::training::import_lora(pair_options()); }, "already imported");
    auto again = pair_options();
    again.overwrite = true;
    yue2::training::import_lora(again);

    // A file given as one expert must adapt only that expert.
    require_refused([&] {
        auto options = pair_options();
        options.id = "swapped";
        options.sources[0].weights = root / "adapter-nar" / "lora.safetensors";
        options.sources[0].config = root / "adapter-nar" / "adapter_config.json";
        options.sources.pop_back();
        yue2::training::import_lora(options);
    }, "given as the AR adapter");

    // A config that disagrees with the tensors.
    write_text(root / "wrong_config.json", R"({"r": 4})");
    require_refused([&] {
        auto options = pair_options();
        options.id = "wrong-rank";
        options.sources[0].config = root / "wrong_config.json";
        yue2::training::import_lora(options);
    }, "rank 4");

    // DoRA cannot be folded into a plain LoRA.
    write_safetensors(root / "dora.safetensors",
                      {{"model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {1, 3}, ar_a},
                       {"model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {2, 1}, ar_b},
                       {"model.layers.0.self_attn.q_proj.lora_magnitude_vector", "F32", {2}, {1, 1}}});
    require_refused([&] {
        LoraImportOptions options;
        options.output_dir = out;
        options.id = "dora";
        options.sources.push_back({root / "dora.safetensors", std::nullopt, "any", 1.0F});
        yue2::training::import_lora(options);
    }, "DoRA");

    // A replacement tensor is absolute weights: no strength can be baked into it.
    write_safetensors(root / "replacement.safetensors",
                      {{"model.layers.0.nar_self_attn.q_proj.lora_A.weight", "F32", {2, 3}, nar_a},
                       {"model.layers.0.nar_self_attn.q_proj.lora_B.weight", "F32", {2, 2}, nar_b},
                       {"vae2llm.bias", "F32", {2}, {0.5F, -0.5F}}});
    require_refused([&] {
        LoraImportOptions options;
        options.output_dir = out;
        options.id = "replacement";
        options.sources.push_back({root / "replacement.safetensors", std::nullopt, "nar", 0.5F});
        yue2::training::import_lora(options);
    }, "strength 1");

    // Ids the server would list under another name, or that are its own.
    for (const char * id : {"keygen-v2", "yue2-instrumental-cot-full", "bad id"}) {
        bool refused = false;
        try {
            auto options = pair_options();
            options.id = id;
            yue2::training::import_lora(options);
        } catch (const std::invalid_argument &) { refused = true; }
        assert(refused);
    }

    // A style trained here is never overwritten by an import.
    write_text(out / "trained-F32-LoRA.gguf", "GGUF");
    write_text(out / "trained-F32-LoRA.training.json", R"({"format": "yue2-trained-style-v1"})");
    require_refused([&] {
        auto options = pair_options();
        options.id = "trained";
        options.overwrite = true;
        yue2::training::import_lora(options);
    }, "not imported");
    return 0;
}
