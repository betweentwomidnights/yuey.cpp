// Snake activation of the VAE: x + sin(exp(alpha) * x)^2 / exp(beta).
#pragma once

#include "gguf_model.h"

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace yue2::detail {

// exp(alpha) and 1 / (exp(beta) + epsilon) as [1, channels] rows, computed once at load.
// Multiplying by the reciprocal is the mul, sin, sqr, mul, add chain that the GPU backends
// run as one operation. A division is not recognized.
class SnakeFactors {
public:
    struct Pair { ggml_tensor * alpha; ggml_tensor * reciprocal; };

    SnakeFactors(const GgufModel & model, const std::string & prefix, float epsilon) {
        const std::string suffix = ".alpha";
        std::vector<std::string> names;
        for (const auto & name : model.tensor_names()) {
            if (name.rfind(prefix, 0) == 0 && name.size() > suffix.size() &&
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                names.push_back(name.substr(0, name.size() - suffix.size()));
            }
        }
        context_ = ggml_init({(2 * names.size() + 1) * ggml_tensor_overhead(), nullptr, true});
        if (!context_) throw std::runtime_error("[yue2:vae] could not create snake context");
        for (const auto & name : names) {
            const auto channels = ggml_nelements(model.get(name + ".alpha"));
            pairs_[name] = {ggml_new_tensor_2d(context_, GGML_TYPE_F32, 1, channels),
                            ggml_new_tensor_2d(context_, GGML_TYPE_F32, 1, channels)};
        }
        buffer_ = ggml_backend_alloc_ctx_tensors(context_, model.backend());
        if (!buffer_) {
            ggml_free(context_);
            throw std::runtime_error("[yue2:vae] could not allocate snake factors");
        }
        ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & [name, pair] : pairs_) {
            auto alpha = values(model.get(name + ".alpha")), beta = values(model.get(name + ".beta"));
            for (auto & value : alpha) value = std::exp(value);
            for (auto & value : beta) value = 1.0f / (std::exp(value) + epsilon);
            ggml_backend_tensor_set(pair.alpha, alpha.data(), 0, ggml_nbytes(pair.alpha));
            ggml_backend_tensor_set(pair.reciprocal, beta.data(), 0, ggml_nbytes(pair.reciprocal));
        }
    }
    ~SnakeFactors() {
        ggml_backend_buffer_free(buffer_);
        ggml_free(context_);
    }
    SnakeFactors(const SnakeFactors &) = delete;
    SnakeFactors & operator=(const SnakeFactors &) = delete;

    ggml_tensor * apply(ggml_context * context, ggml_tensor * input, const std::string & name) const {
        const auto & factors = pairs_.at(name);
        auto * sine = ggml_sin(context, ggml_mul(context, input, factors.alpha));
        return ggml_add(context, input, ggml_mul(context, ggml_sqr(context, sine), factors.reciprocal));
    }

private:
    static std::vector<float> values(const ggml_tensor * tensor) {
        std::vector<float> result(static_cast<std::size_t>(ggml_nelements(tensor)));
        if (tensor->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
        } else if (tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(result.size());
            ggml_backend_tensor_get(tensor, half.data(), 0, ggml_nbytes(tensor));
            ggml_fp16_to_fp32_row(half.data(), result.data(), static_cast<std::int64_t>(half.size()));
        } else {
            throw std::runtime_error("[yue2:vae] snake factors must be F16 or F32");
        }
        return result;
    }

    std::map<std::string, Pair> pairs_;
    ggml_context * context_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
};

} // namespace yue2::detail
