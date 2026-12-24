// yue2-tokenizer-convert: turn a downloaded WannabeTokenizer V3 checkpoint
// into the GGUF /continue reads, without Python.

#include "server/json.h"
#include "training/files.h"
#include "training/tokenizer_import.h"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char ** argv) {
    namespace fs = std::filesystem;
    namespace json = yue2::server::json;
    try {
        std::string checkpoint, output_dir;
        yue2::training::TokenizerImportOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "-h" || flag == "--help") { checkpoint.clear(); output_dir.clear(); break; }
            if (flag == "--no-verify") { options.verify = false; continue; }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value");
            if (flag == "--checkpoint") checkpoint = argv[++i];
            else if (flag == "--output-dir") output_dir = argv[++i];
            else throw std::invalid_argument("unknown option " + flag);
        }
        if (checkpoint.empty() || output_dir.empty()) {
            const bool asked = argc > 1 && (std::string(argv[argc - 1]) == "--help" || std::string(argv[argc - 1]) == "-h");
            std::fputs(
                "usage: yue2-tokenizer-convert --checkpoint WannabeTokenizerV3.safetensors\n"
                "                              --output-dir DIR [--no-verify]\n"
                "\n"
                "Writes yue2-wannabe-tokenizer-v3-0.4B-v1.0-F16.gguf into DIR and prints\n"
                "its path as JSON. yue2-server uses it for semantic_tokenizer wannabe-v3.\n"
                "\n"
                "  --no-verify   accept another checkpoint with the same layout\n",
                asked ? stdout : stderr);
            return asked ? 0 : 2;
        }
        options.checkpoint = fs::absolute(yue2::training::from_utf8(checkpoint));
        options.output_dir = fs::absolute(yue2::training::from_utf8(output_dir));
        auto result = json::object();
        result.object["tokenizer"] = json::from_string(yue2::training::python_path(yue2::training::import_tokenizer(options)));
        std::cout << json::pretty(result) << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "yue2-tokenizer-convert: " << error.what() << '\n';
        return 1;
    }
}
