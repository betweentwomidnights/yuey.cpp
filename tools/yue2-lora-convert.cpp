// yue2-lora-convert: import a YuE2 LoRA trained elsewhere (PEFT-style
// safetensors) as one style the server lists through /loras. A pair of
// adapters, one per expert, becomes a single file with each expert's
// strength baked in, the way a style trained here is one file.

#include "training/files.h"
#include "training/lora_import.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace json = yue2::server::json;
using yue2::training::from_utf8;

void usage(std::FILE * out) {
    std::fputs(
        "usage: yue2-lora-convert --id ID --output-dir DIR\n"
        "                         [--ar FILE] [--nar FILE] [--adapter FILE]\n"
        "                         [options]\n"
        "\n"
        "Imports PEFT-style YuE2 LoRA safetensors as one runtime adapter,\n"
        "DIR/ID-F32-LoRA.gguf, with a .training.json sidecar (format\n"
        "yue2-imported-style-v1) that yue2-server lists through /loras. Give the\n"
        "semantic (AR) and acoustic (NAR) adapters of a pair as --ar and --nar,\n"
        "or one file covering both as --adapter. Prints the sidecar as JSON.\n"
        "\n"
        "  --ar-config, --nar-config, --adapter-config FILE\n"
        "        the adapter's config JSON; default adapter_config.json beside it\n"
        "  --ar-strength, --nar-strength, --adapter-strength X\n"
        "        baked into the adapter (0 < X <= 4, default 1); the server's\n"
        "        strength then scales the whole style\n"
        "  --name NAME          display name (default: the id)\n"
        "  --prompt TEXT        a style prompt for the dice pool; repeatable\n"
        "  --prompts-file FILE  a JSON array of prompts, or one per line\n"
        "  --instrumental       the adapter was trained on instrumental music\n"
        "  --base-sha256 HEX    the base checkpoint it was trained against\n"
        "  --overwrite          replace an earlier import with the same id\n",
        out);
}

std::vector<std::string> read_prompts(const fs::path & path) {
    const auto text = yue2::training::read_text(path);
    std::vector<std::string> prompts;
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && text[first] == '[') {
        const auto value = json::parse(text);
        for (const auto & item : value.array) {
            if (item.type != json::Type::string) throw std::invalid_argument("prompts file must hold strings");
            prompts.push_back(item.text);
        }
        return prompts;
    }
    std::size_t start = 0;
    while (start <= text.size()) {
        const auto end = text.find('\n', start);
        prompts.push_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return prompts;
}

double strength_value(const std::string & text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) throw std::invalid_argument("strength must be a number: " + text);
    return value;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        yue2::training::LoraImportOptions options;
        struct Slot { std::string expert; std::string weights, config; double strength = 1.0; bool given = false; };
        Slot ar{"ar"}, nar{"nar"}, both{"any"};
        auto slot = [&](const std::string & flag, const char * suffix) -> Slot * {
            for (auto * candidate : {&ar, &nar, &both}) {
                const std::string name = candidate == &ar ? "--ar" : candidate == &nar ? "--nar" : "--adapter";
                if (flag == name + suffix) return candidate;
            }
            return nullptr;
        };
        std::string output_dir;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "-h" || flag == "--help") { usage(stdout); return 0; }
            if (flag == "--instrumental") { options.instrumental = true; continue; }
            if (flag == "--overwrite") { options.overwrite = true; continue; }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value");
            const std::string value = argv[++i];
            if (auto * s = slot(flag, "")) { s->weights = value; s->given = true; }
            else if (auto * c = slot(flag, "-config")) c->config = value;
            else if (auto * t = slot(flag, "-strength")) t->strength = strength_value(value);
            else if (flag == "--id") options.id = value;
            else if (flag == "--name") options.name = value;
            else if (flag == "--output-dir") output_dir = value;
            else if (flag == "--prompt") options.prompts.push_back(value);
            else if (flag == "--prompts-file") {
                for (auto & prompt : read_prompts(from_utf8(value))) options.prompts.push_back(std::move(prompt));
            }
            else if (flag == "--base-sha256") options.base_sha256 = value;
            else throw std::invalid_argument("unknown option " + flag);
        }
        if (options.id.empty() || output_dir.empty()) {
            usage(stderr);
            return 2;
        }
        if (both.given && (ar.given || nar.given)) throw std::invalid_argument("give --adapter alone, or --ar and/or --nar");
        options.output_dir = fs::absolute(from_utf8(output_dir));
        for (const auto * s : {&ar, &nar, &both}) {
            if (!s->given) {
                if (!s->config.empty() || s->strength != 1.0)
                    throw std::invalid_argument("a config or strength was given for an adapter that was not");
                continue;
            }
            yue2::training::LoraImportSource source;
            source.weights = fs::absolute(from_utf8(s->weights));
            source.expert = s->expert;
            source.strength = s->strength;
            if (!s->config.empty()) source.config = fs::absolute(from_utf8(s->config));
            else if (const auto beside = source.weights.parent_path() / "adapter_config.json"; fs::is_regular_file(beside))
                source.config = beside;
            options.sources.push_back(std::move(source));
        }
        const auto sidecar = yue2::training::import_lora(options);
        std::cout << json::pretty(sidecar) << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "yue2-lora-convert: " << error.what() << '\n';
        return 1;
    }
}
