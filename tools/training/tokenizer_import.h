// Converting a WannabeTokenizer V3 checkpoint into the GGUF yue2-server reads.
// The native counterpart of tools/convert_wannabe_tokenizer_gguf.py, so a
// supervisor can fetch the checkpoint from its author and convert it without
// Python.
#pragma once

#include <filesystem>
#include <string>

namespace yue2::training {

struct TokenizerImportOptions {
    std::filesystem::path checkpoint;  // WannabeTokenizerV3.safetensors
    std::filesystem::path output_dir;
    bool verify = true;                // refuse anything but the released V3
};

// Writes the F16 GGUF into output_dir, replacing an earlier one, and returns
// its path. Throws std::invalid_argument with a message for the user.
std::filesystem::path import_tokenizer(const TokenizerImportOptions & options);

} // namespace yue2::training
