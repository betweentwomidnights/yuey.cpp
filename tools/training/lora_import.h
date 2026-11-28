// Importing someone else's YuE2 LoRA: PEFT-style safetensors, one file per
// expert or one for both, into a single runtime adapter the server lists as a
// style. The native replacement for tools/convert_yue2_lora.py, so a
// supervisor can import without Python.
#pragma once

#include "server/json.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace yue2::training {

struct LoraImportSource {
    std::filesystem::path weights;                 // a .safetensors file
    std::optional<std::filesystem::path> config;   // its adapter_config.json, if any
    // "ar" or "nar" refuses targets of the other expert; "any" takes both.
    std::string expert = "any";
    // Baked into the factors, so a pair trained to be used at different
    // strengths renders as one style. 1 keeps the adapter as trained.
    float strength = 1.0F;
};

struct LoraImportOptions {
    std::vector<LoraImportSource> sources;
    std::filesystem::path output_dir;
    std::string id;                    // the file stem, and the name /loras lists
    std::string name;                  // display name; the id when empty
    std::vector<std::string> prompts;  // the dice pool clients roll from
    bool instrumental = false;         // the source was trained on instrumental music
    std::string base_sha256;           // optional fingerprint of the intended base
    bool overwrite = false;
};

// The adapter file an import with this id writes, and its sidecar.
std::filesystem::path imported_adapter_path(const std::filesystem::path & output_dir, const std::string & id);
std::filesystem::path imported_sidecar_path(const std::filesystem::path & adapter);

// Converts, merges and writes `<id>-F32-LoRA.gguf` plus its
// `.training.json` sidecar (format yue2-imported-style-v1), and returns the
// sidecar. Throws std::invalid_argument with a message for the user.
server::json::Value import_lora(const LoraImportOptions & options);

} // namespace yue2::training
