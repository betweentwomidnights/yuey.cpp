// Writing the small F32 GGUFs the training tools publish: adapters and their
// pairs. Shared by publication and the LoRA importer.
#pragma once

#include "training/files.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace yue2::training {

// The GGUF gguf-py's GGUFWriter writes: metadata in the order it was added,
// then tensor infos, each tensor's data padded to 32 bytes. Every tensor is
// F32; `ne` is GGML order (innermost extent first).
class GgufWriter {
public:
    explicit GgufWriter(std::string architecture) { string("general.architecture", std::move(architecture)); }
    void string(const std::string & key, const std::string & value) {
        begin(key, GGUF_TYPE_STRING);
        text(metadata_, value);
    }
    void u32(const std::string & key, std::uint32_t value) {
        begin(key, GGUF_TYPE_UINT32);
        raw(metadata_, &value, 4);
    }
    void f32(const std::string & key, float value) {
        begin(key, GGUF_TYPE_FLOAT32);
        raw(metadata_, &value, 4);
    }
    void tensor(const std::string & name, int dims, const int64_t * ne, std::string data) {
        tensors_.push_back({name, std::vector<int64_t>(ne, ne + dims), std::move(data)});
    }
    void write(const std::filesystem::path & path) const {
        std::string out = "GGUF";
        const std::uint32_t version = 3;
        const std::uint64_t tensor_count = tensors_.size(), kv_count = keys_;
        raw(out, &version, 4);
        raw(out, &tensor_count, 8);
        raw(out, &kv_count, 8);
        out += metadata_;
        std::uint64_t offset = 0;
        for (const auto & t : tensors_) {
            text(out, t.name);
            const auto dims = static_cast<std::uint32_t>(t.ne.size());
            raw(out, &dims, 4);
            for (const auto extent : t.ne) { const auto value = static_cast<std::uint64_t>(extent); raw(out, &value, 8); }
            const std::uint32_t type = GGML_TYPE_F32;
            raw(out, &type, 4);
            raw(out, &offset, 8);
            offset += padded(t.data.size());
        }
        out.append(padded(out.size()) - out.size(), '\0');
        for (const auto & t : tensors_) {
            out += t.data;
            out.append(padded(t.data.size()) - t.data.size(), '\0');
        }
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream.write(out.data(), static_cast<std::streamsize>(out.size()))) throw std::runtime_error("Cannot write " + python_path(path));
    }

private:
    struct Tensor { std::string name; std::vector<int64_t> ne; std::string data; };
    static std::size_t padded(std::size_t size) { return (size + 31) / 32 * 32; }
    static void raw(std::string & out, const void * data, std::size_t size) { out.append(static_cast<const char *>(data), size); }
    static void text(std::string & out, const std::string & value) {
        const std::uint64_t size = value.size();
        raw(out, &size, 8);
        out += value;
    }
    void begin(const std::string & key, gguf_type type) {
        text(metadata_, key);
        const auto value = static_cast<std::uint32_t>(type);
        raw(metadata_, &value, 4);
        ++keys_;
    }
    std::string metadata_;
    std::uint64_t keys_ = 0;
    std::vector<Tensor> tensors_;
};

} // namespace yue2::training
