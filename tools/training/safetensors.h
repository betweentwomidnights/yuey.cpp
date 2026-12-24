// Reading .safetensors files: an 8-byte little-endian header length, a JSON
// header naming each tensor's dtype, shape and byte range, then the data.
#pragma once

#include "server/json.h"
#include "training/files.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace yue2::training {

[[noreturn]] inline void safetensors_error(const std::string & message) { throw std::invalid_argument(message); }

struct StoredTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::uint64_t begin = 0, end = 0;
};

class Safetensors {
public:
    explicit Safetensors(const std::filesystem::path & path) : path_(path), stream_(path, std::ios::binary) {
        if (!stream_) safetensors_error("Cannot open " + python_path(path));
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (error || size < 8) safetensors_error(path.filename().u8string() + " is not a safetensors file");
        std::uint64_t header = 0;
        unsigned char bytes[8];
        stream_.read(reinterpret_cast<char *>(bytes), 8);
        for (int i = 7; i >= 0; --i) header = (header << 8) | bytes[i];
        if (header == 0 || header > 100u * 1024 * 1024 || 8 + header > size)
            safetensors_error(path.filename().u8string() + " is not a safetensors file");
        std::string text(static_cast<std::size_t>(header), '\0');
        stream_.read(text.data(), static_cast<std::streamsize>(header));
        server::json::Value root;
        try { root = server::json::parse(text); } catch (const std::exception &) { safetensors_error(path.filename().u8string() + " has an unreadable safetensors header"); }
        if (root.type != server::json::Type::object) safetensors_error(path.filename().u8string() + " has an unreadable safetensors header");
        data_start_ = 8 + header;
        for (const auto & [name, entry] : root.object) {
            if (name == "__metadata__") {
                for (const auto & [key, value] : entry.object)
                    if (value.type == server::json::Type::string) metadata_[key] = value.text;
                continue;
            }
            StoredTensor tensor;
            tensor.dtype = server::json::string(entry, "dtype");
            const auto * shape = entry.find("shape");
            const auto * offsets = entry.find("data_offsets");
            if (!shape || shape->type != server::json::Type::array || !offsets || offsets->type != server::json::Type::array ||
                offsets->array.size() != 2)
                safetensors_error(path.filename().u8string() + ": bad header entry for " + name);
            std::uint64_t count = 1;
            for (const auto & extent : shape->array) {
                const auto value = std::stoll(extent.text);
                if (value <= 0) safetensors_error(path.filename().u8string() + ": bad shape for " + name);
                tensor.shape.push_back(value);
                count *= static_cast<std::uint64_t>(value);
            }
            tensor.begin = std::stoull(offsets->array[0].text);
            tensor.end = std::stoull(offsets->array[1].text);
            const std::uint64_t width = tensor.dtype == "F32" ? 4 : (tensor.dtype == "F16" || tensor.dtype == "BF16") ? 2 : 0;
            if (width == 0) safetensors_error(path.filename().u8string() + ": " + name + " is " + tensor.dtype + "; only F32, F16 and BF16 are supported");
            if (tensor.end < tensor.begin || tensor.end - tensor.begin != count * width || data_start_ + tensor.end > size)
                safetensors_error(path.filename().u8string() + ": " + name + " does not match its byte range");
            tensors_.emplace(name, std::move(tensor));
        }
        if (tensors_.empty()) safetensors_error(path.filename().u8string() + " holds no tensors");
    }

    const std::map<std::string, StoredTensor> & tensors() const { return tensors_; }
    const std::map<std::string, std::string> & metadata() const { return metadata_; }

    std::vector<float> read(const std::string & name) {
        const auto & tensor = tensors_.at(name);
        std::string bytes(static_cast<std::size_t>(tensor.end - tensor.begin), '\0');
        stream_.seekg(static_cast<std::streamoff>(data_start_ + tensor.begin));
        if (!stream_.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
            safetensors_error("Cannot read " + name + " from " + path_.filename().u8string());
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
            if (!std::isfinite(value)) safetensors_error(path_.filename().u8string() + ": " + name + " has non-finite values");
        return values;
    }

private:
    std::filesystem::path path_;
    std::ifstream stream_;
    std::uint64_t data_start_ = 0;
    std::map<std::string, StoredTensor> tensors_;
    std::map<std::string, std::string> metadata_;
};

} // namespace yue2::training
