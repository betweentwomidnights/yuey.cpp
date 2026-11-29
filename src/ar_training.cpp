#include "yue2/ar_training.h"
#include "ggml-alloc.h"
#include "attention_chunks.h"
#include "gguf_model.h"
#include "lora.h"
#include "dora.h"
#include "training_parallel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace yue2 {
namespace {
constexpr int H = 2048, D = 128, Q = 16, K = 8, L = 28, FF = 6144;
constexpr size_t C = 4096;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
Context context(bool gradients = false, size_t size = C) {
    auto bytes = size * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(size, gradients);
    Context result(ggml_init({bytes, nullptr, true}), ggml_free);
    if (!result)
        throw std::runtime_error("training graph context allocation failed");
    return result;
}
void finite(const std::vector<float> &values, const char *name) {
    for (auto value : values)
        if (!std::isfinite(value))
            throw std::runtime_error(std::string("nonfinite ") + name);
}
void set(ggml_tensor *t, const std::vector<float> &values) {
    if (ggml_nelements(t) != static_cast<int64_t>(values.size()) || t->type != GGML_TYPE_F32)
        throw std::runtime_error("training tensor upload shape mismatch");
    ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
}
std::vector<float> get(ggml_tensor *t) {
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
    return values;
}
// Download into existing host storage, avoiding a fresh allocation per step.
void download(ggml_tensor *t, std::vector<float> &values) {
    if (ggml_nelements(t) != static_cast<int64_t>(values.size()) || t->type != GGML_TYPE_F32)
        throw std::runtime_error("training tensor download shape mismatch");
    ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
}
ggml_tensor *f32(ggml_context *ctx, ggml_tensor *t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}
ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6F), f32(ctx, w));
}
bool ar_weight(const std::string &name) {
    return name == "model.embed_tokens.weight" || name == "lm_head.weight" ||
           name == "model.norm.weight" ||
           (name.rfind("model.layers.", 0) == 0 && name.find(".nar_") == std::string::npos);
}
struct Graphs {
    Context ctx{nullptr, ggml_free};
    Context forward_ctx{nullptr, ggml_free};
    Context teacher_ctx{nullptr, ggml_free};
    ggml_cgraph *teacher_forward = nullptr;
    ggml_cgraph *forward = nullptr, *backward = nullptr;
    ggml_tensor *loss = nullptr, *task_loss = nullptr, *kl_loss = nullptr;
};
// One layer split around its attention, which AttentionChunks runs between
// them: projections writes q/k/v, output reads the attention output.
struct LayerGraphs {
    std::vector<Context> contexts;
    ggml_cgraph *projections = nullptr, *projections_teacher = nullptr, *projections_back = nullptr;

    std::vector<ggml_cgraph *> output, output_teacher, output_back; // by row block
};
// Rows [first, first + rows) of the semantic logits and their loss.
struct LogitGraph {
    Context ctx{nullptr, ggml_free};
    ggml_cgraph *graph = nullptr;
    ggml_tensor *task = nullptr, *teacher = nullptr;
    uint32_t first = 0, rows = 0;
};
struct Parameter {
    std::string name;
    ggml_tensor *tensor = nullptr;
    std::vector<float> values, gradient, m, v;
};
// Write via a temporary file. A checkpoint is visible only after completion.
void write_file(gguf_context *file, const std::string &path) {
    auto target = std::filesystem::path(path);
    if (!target.parent_path().empty())
        std::filesystem::create_directories(target.parent_path());
    const auto temporary = path + ".partial";
    if (!gguf_write_to_file(file, temporary.c_str(), false))
        throw std::runtime_error("cannot write " + temporary);
    // Checkpoints use unique step names; never silently replace a saved run.
    if (std::filesystem::exists(target)) {
        std::filesystem::remove(temporary);
        throw std::runtime_error("output exists: " + path);
    }
    std::filesystem::rename(temporary, target);
}
} // namespace

class ArTrainer::Impl {
  public:
    Impl(const std::string &path, uint32_t prefix_tokens, uint32_t frames, bool predict_end,
         const ArTrainingOptions &options)
        : options(options), frames(frames), ar(prefix_tokens),
          n(prefix_tokens + frames - (predict_end ? 0 : 1)),
          targets(frames + (predict_end ? 1 : 0)), predict_end(predict_end),
          model(detail::load_gguf_selected(path.c_str(), options.device.c_str(), options.threads,
                                           ar_weight, options.dequantize_base)),
          fixed(model, options.fixed_adapters) {
        try {
            // Up to ten minutes of frames within the generation context. Dense
            // attention memory grows with n squared: a whole song needs tens of
            // GiB (docs/training.md#lyrics). Row blocks (the default) keep it
            // near linear; the caller still chooses the length.
            if (frames < 1 || frames > 15000 || ar < 1 || n > 24576 || options.rank < 1 ||
                options.rank > 128 || !std::isfinite(options.learning_rate) ||
                options.learning_rate <= 0 || !std::isfinite(options.weight_decay) ||
                options.weight_decay < 0 || !std::isfinite(options.gradient_clip) ||
                options.gradient_clip < 0 || !std::isfinite(options.kl_weight) ||
                options.kl_weight < 0)
                throw std::invalid_argument("invalid AR training configuration");
            if (model.string("general.architecture") != "yue2" ||
                model.u32("yue2.block_count") != L || model.u32("yue2.embedding_length") != H)
                throw std::runtime_error("unsupported training model");
            if(options.dora && fixed.has_non_additive_targets())
                throw std::runtime_error("AR DoRA currently requires ordinary additive frozen companions");
            if(options.dora) reference_id=fixed.reference_signature();
            auto require = [&](const std::string &name, int64_t a, int64_t b = 1) {
                auto *t = model.get(name);
                if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != 1 || t->ne[3] != 1)
                    throw std::runtime_error("unexpected AR training weight shape: " + name);
            };
            for (int layer = 0; layer < L; ++layer) {
                const auto p = "model.layers." + std::to_string(layer) + ".";
                require(p + "input_layernorm.weight", H);
                require(p + "post_attention_layernorm.weight", H);
                require(p + "self_attn.q_proj.weight", H, H);
                require(p + "self_attn.k_proj.weight", H, D * K);
                require(p + "self_attn.v_proj.weight", H, D * K);
                require(p + "self_attn.o_proj.weight", H, H);
                require(p + "self_attn.q_norm.weight", D);
                require(p + "self_attn.k_norm.weight", D);
                require(p + "mlp.gate_proj.weight", H, FF);
                require(p + "mlp.up_proj.weight", H, FF);
                require(p + "mlp.down_proj.weight", FF, H);
            }
            require("model.norm.weight", H);
            require("model.embed_tokens.weight", H, kGenerationVocabSize);
            require("lm_head.weight", H, kGenerationVocabSize);
            if (fixed.adapts(model.get("lm_head.weight")))
                throw std::runtime_error("semantic head slicing requires an unadapted LM head");
            persistent = context();
            std::mt19937 rng(options.seed);
            for (int layer = 0; layer < L; ++layer) {
                const auto base = "model.layers." + std::to_string(layer) + ".";
                for (const auto &suffix :
                     {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
                    const auto stem = base + suffix;
                    auto *w = model.get(stem + ".weight");
                    if(options.dora) {
                        auto values=fixed.row_norm_squared(w);
                        auto *norm=ggml_new_tensor_1d(persistent.get(),GGML_TYPE_F32,w->ne[1]);
                        ggml_set_input(norm);base_norms[stem]=norm;base_norm_values[stem]=std::move(values);
                    }
                    for (int side = 0; side < (options.dora ? 3 : 2); ++side) {
                        Parameter p;
                        p.name = stem + (side == 0 ? ".lora_A" : side == 1 ? ".lora_B" : ".dora_magnitude");
                        p.tensor = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F32,
                                                      side == 2 ? w->ne[1] : side ? options.rank : w->ne[0],
                                                      side == 2 ? 1 : side ? w->ne[1] : options.rank);
                        ggml_set_param(p.tensor);
                        ggml_set_input(p.tensor);
                        ggml_set_name(p.tensor, p.name.c_str());
                        p.values.resize(ggml_nelements(p.tensor), 0);
                        if (!side) {
                            std::normal_distribution<float> random(0,
                                                                   1 / std::sqrt(float(w->ne[0])));
                            for (auto &value : p.values)
                                value = random(rng);
                        } else if(side==2) {
                            const auto &norm=base_norm_values.at(stem);
                            for(size_t i=0;i<norm.size();++i)p.values[i]=std::sqrt(norm[i]+1e-12F);
                        }
                        p.gradient.resize(p.values.size());
                        p.m.resize(p.values.size());
                        p.v.resize(p.values.size());
                        parameter_index[p.name] = parameters.size();
                        parameters.push_back(std::move(p));
                    }
                }
            }
            for (int layer = 0; layer <= L; ++layer) {
                auto *boundary = tensor(H, n);
                ggml_set_param(boundary);
                boundaries.push_back(boundary);
            }
            chunked = !options.dense_attention;
            // Rows per attention block: about 256 MiB per [keys, rows, heads]
            // F32 score tensor at the full key length, then evened out over blocks.
            attention_rows = options.attention_rows ? options.attention_rows
                : std::max<uint32_t>(64, uint32_t((size_t(256) << 20) / (size_t(n) * Q * sizeof(float))) / 64 * 64);
            attention_rows = detail::balanced_rows(n, attention_rows);
            // One block is the dense graph: keep its layer graphs, which need
            // no recomputation around the attention.
            blocked_attention = chunked && attention_rows < n;
            logit_rows = detail::balanced_rows(targets, options.logit_rows ? options.logit_rows : 512U);
            if (chunked)
                chunk_weight = tensor(1, 1);
            if (blocked_attention) {
                attended = tensor(H, n);
                ggml_set_param(attended);
                attended_grad = tensor(H, n);
                for (auto **t : {&q_all, &q_grad})
                    *t = tensor(D, Q, n);
                for (auto **t : {&k_all, &v_all, &k_grad, &v_grad})
                    *t = tensor(D, K, n);
                key_penalty = tensor(n, 1);
                row_real = tensor(n, 1);
                // The output graphs' [FF, rows] MLP activations otherwise set
                // the workspace size; 2048 rows keep them under the q/k/v
                // backward graph's.
                layer_rows = detail::balanced_rows(n, options.layer_rows ? options.layer_rows : 2048U);
                const int output_first = 3 * (options.dora ? 3 : 2);
                for (int i = output_first; i < parameters_per_layer(); ++i)
                    output_gradients.push_back(
                        tensor(parameters[i].tensor->ne[0], parameters[i].tensor->ne[1]));
            } else {
                mask = tensor(n, n);
            }
            incoming = tensor(H, n);
            outgoing = tensor(H, n);
            const auto logit_capacity = chunked ? logit_rows : targets;
            prediction = tensor(kCodecSize + 1, logit_capacity);
            target = tensor(kCodecSize + 1, logit_capacity);
            loss_scale = tensor(1, 1);
            target_rows = tensor(1, targets);
            if (options.kl_weight > 0) {
                teacher = tensor(kCodecSize + 1, logit_capacity);
                kl_scale = tensor(1, 1);
                teacher_entropy = tensor(1, 1);
            }
            positions = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_I32, n);
            token_ids = ggml_new_tensor_1d(persistent.get(), GGML_TYPE_I32, n);
            ggml_set_input(positions);
            ggml_set_input(token_ids);
            buffer = ggml_backend_alloc_ctx_tensors(persistent.get(), model.backend());
            if (!buffer)
                throw std::runtime_error("cannot allocate training state");
            spans = detail::tensor_spans(parameters, size_t(1) << 16);
            for (auto &p : parameters)
                set(p.tensor, p.values);
            for(const auto &entry:base_norms)set(entry.second,base_norm_values.at(entry.first));
            build_front();
            const size_t alias_count = (targets / logit_rows + 2) +
                (blocked_attention ? size_t(L) * 2 * (n / layer_rows + 2) : 0);
            aliases.reset(ggml_init({alias_count * ggml_tensor_overhead(), nullptr, true}));
            if (chunked)
                build_logits();
            else
                build_tail();
            if (blocked_attention) {
                attention = std::make_unique<detail::AttentionChunks>(
                    detail::AttentionChunks::Tensors{q_all, k_all, v_all, attended, attended_grad,
                                                     q_grad, k_grad, v_grad, key_penalty, row_real},
                    attention_rows);
                layers.reserve(L);
                for (int layer = 0; layer < L; ++layer)
                    build_layer(layer);
            } else {
                for (int layer = 0; layer < L; ++layer)
                    build_block(layer);
            }
            std::map<std::string, ggml_gallocr_t> shapes;
            for (auto *graph : graphs()) {
                if (chunked) {
                    // Every graph shares one workspace: only persistent tensors
                    // carry values between graphs, so it needs the largest
                    // graph's size, not their sum. Reserving each now grows it
                    // to that size before any graph is placed in it.
                    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                        auto *node = ggml_graph_node(graph, i);
                        if (node->op == GGML_OP_MUL_MAT)
                            ggml_mul_mat_set_prec(node, GGML_PREC_F32);
                        if (node->op != GGML_OP_NONE &&
                            !ggml_backend_supports_op(model.backend(), node))
                            throw std::runtime_error(std::string("training backend lacks ") +
                                                     ggml_op_name(node->op));
                    }
                    if (workspaces.empty()) {
                        auto workspace =
                            ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend()));
                        if (!workspace)
                            throw std::runtime_error("cannot create training allocator");
                        workspaces.push_back(workspace);
                    }
                    if (!ggml_gallocr_reserve(workspaces.front(), graph))
                        throw std::runtime_error("cannot reserve training graph");
                    graph_allocators[graph] = workspaces.front();
                    continue;
                }
                std::string shape;
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    auto *node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_MUL_MAT)
                        ggml_mul_mat_set_prec(node, GGML_PREC_F32);
                    if (node->op != GGML_OP_NONE &&
                        !ggml_backend_supports_op(model.backend(), node))
                        throw std::runtime_error(std::string("training backend lacks ") +
                                                 ggml_op_name(node->op));
                    shape += std::to_string(node->op) + ":" + std::to_string(node->type);
                    for (auto extent : node->ne)
                        shape += "," + std::to_string(extent);
                    for (auto *src : node->src) {
                        if (!src) {
                            shape += ";null";
                            continue;
                        }
                        shape += ";" + std::to_string(src->op) + ":" + std::to_string(src->type) +
                                 ":" + std::to_string(src->flags);
                        for (auto extent : src->ne)
                            shape += "," + std::to_string(extent);
                    }
                    shape += '|';
                }
                auto found = shapes.find(shape);
                if (found == shapes.end()) {
                    auto workspace =
                        ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend()));
                    if (!workspace)
                        throw std::runtime_error("cannot create training allocator");
                    workspaces.push_back(workspace);
                    if (!ggml_gallocr_reserve(workspace, graph))
                        throw std::runtime_error("cannot reserve training graph");
                    found = shapes.emplace(std::move(shape), workspace).first;
                }
                graph_allocators[graph] = found->second;
            }
            double bytes = 0;
            for (auto workspace : workspaces)
                bytes += ggml_gallocr_get_buffer_size(workspace, 0);
            std::fprintf(stderr,
                         "[yue2:ar-train] %u frames, %u prefix tokens, rank %d, 28 "
                         "layers, %zu workspace "
                         "shapes %.1f MiB\n",
                         frames, ar, options.rank, workspaces.size(), bytes / 1048576.0);
            if (chunked)
                std::fprintf(stderr,
                             "[yue2:ar-train] attention in %zu blocks of %u rows, logits in "
                             "blocks of %u rows\n",
                             attention ? attention->size() : size_t(1), attention_rows, logit_rows);
            else
                std::fprintf(stderr, "[yue2:ar-train] dense attention\n");
        } catch (...) {
            for (auto workspace : workspaces)
                ggml_gallocr_free(workspace);
            if (buffer)
                ggml_backend_buffer_free(buffer);
            throw;
        }
    }
    ~Impl() {
        for (auto workspace : workspaces)
            ggml_gallocr_free(workspace);
        if (buffer)
            ggml_backend_buffer_free(buffer);
    }
    ggml_tensor *tensor(int64_t a, int64_t b, int64_t c = 1) {
        auto *t = ggml_new_tensor_3d(persistent.get(), GGML_TYPE_F32, a, b, c);
        ggml_set_input(t);
        return t;
    }
    // F32 arithmetic over F16 storage (BF16 and F16 bases) or over a k-quant
    // base read through get_rows. A checkpoint resumes only on the same.
    std::string projection_precision() const {
        return ggml_is_quantized(model.get("model.layers.0.self_attn.q_proj.weight")->type)
            ? "f32-compute-quantized-storage" : "f32-compute-f16-storage";
    }
    ggml_tensor *linear(ggml_context *ctx, ggml_tensor *x, const std::string &name,
                        bool train = true) {
        auto *output = fixed.linear(ctx, model.get(name + ".weight"), x, true);
        auto found = parameter_index.find(name + ".lora_A");
        if (train && found != parameter_index.end()) {
            auto *a = parameters[found->second].tensor;
            auto *b = parameters[found->second + 1].tensor;
            output = ggml_add(ctx, output, ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x)));
            if(options.dora) {
                auto *projection=fixed.linear(ctx,model.get(name+".weight"),a,true);
                auto *denom=detail::dora_norm_from_projection(ctx,projection,a,b,base_norms.at(name));
                auto *m=parameters[found->second+2].tensor;
                output=ggml_mul(ctx,output,ggml_div(ctx,ggml_reshape_1d(ctx,m,m->ne[0]),denom));
            }
        }
        return output;
    }
    int parameters_per_layer() const { return options.dora?21:14; }
    struct Projections {
        ggml_tensor *q, *k, *v; // [D, heads, n], q and k after RoPE
    };
    Projections projections(ggml_context *ctx, ggml_tensor *x, int layer, bool adapt) {
        const auto base = "model.layers." + std::to_string(layer) + ".";
        auto *normalized = norm(ctx, x, model.get(base + "input_layernorm.weight"));
        const auto attn = base + "self_attn.";
        auto *q = ggml_reshape_3d(ctx, linear(ctx, normalized, attn + "q_proj",adapt), D, Q, n);
        auto *k = ggml_reshape_3d(ctx, linear(ctx, normalized, attn + "k_proj",adapt), D, K, n);
        auto *v = ggml_reshape_3d(ctx, linear(ctx, normalized, attn + "v_proj",adapt), D, K, n);
        q = norm(ctx, q, model.get(attn + "q_norm.weight"));
        k = norm(ctx, k, model.get(attn + "k_norm.weight"));
        q = ggml_rope_ext(ctx, q, positions, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1e6F, 1, 0, 1, 0,
                          0);
        k = ggml_rope_ext(ctx, k, positions, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1e6F, 1, 0, 1, 0,
                          0);
        return {q, k, v};
    }
    // The residual stream after attention (attended [H, n]) and the MLP.
    ggml_tensor *output(ggml_context *ctx, ggml_tensor *x, ggml_tensor *attended, int layer,
                        bool adapt) {
        const auto base = "model.layers." + std::to_string(layer) + ".";
        x = ggml_add(ctx, x, linear(ctx, attended, base + "self_attn.o_proj",adapt));
        auto *normalized = norm(ctx, x, model.get(base + "post_attention_layernorm.weight"));
        auto *gate = linear(ctx, normalized, base + "mlp.gate_proj",adapt);
        auto *up = linear(ctx, normalized, base + "mlp.up_proj",adapt);
        return ggml_add(ctx, x,
                        linear(ctx, ggml_swiglu_split(ctx, gate, up), base + "mlp.down_proj",adapt));
    }
    ggml_tensor *block(ggml_context *ctx, ggml_tensor *x, int layer, bool adapt=true) {
        const auto p = projections(ctx, x, layer, adapt);
        return output(ctx, x, detail::dense_attention(ctx, p.q, p.k, p.v, mask), layer, adapt);
    }
    // GGML's cross-entropy gradient, (softmax - labels) / rows, assumes every
    // label row sums to one: an all-zero padding row would still push on its
    // logits. Multiplying the logits by the row's 0/1 weight zeroes that
    // gradient exactly, gives the row a loss of zero, and leaves real rows
    // bit for bit unchanged.
    static ggml_tensor *masked_logits(ggml_context *ctx, ggml_tensor *logits, ggml_tensor *rows) {
        return ggml_mul(ctx, logits, rows);
    }
    void build_front() {
        front.ctx = context();
        auto *ctx = front.ctx.get();
        auto *hidden = ggml_get_rows(ctx, model.get("model.embed_tokens.weight"), token_ids);
        front.forward = ggml_new_graph_custom(ctx, C, false);
        ggml_build_forward_expand(front.forward, ggml_cpy(ctx, hidden, boundaries[0]));
    }
    void build_tail() {
        tail.ctx = context(true);
        auto *ctx = tail.ctx.get();
        auto *hidden = norm(ctx, boundaries.back(), model.get("model.norm.weight"));
        auto *selected = ggml_cont(
            ctx, ggml_view_2d(ctx, hidden, H, targets, hidden->nb[1], (ar - 1) * hidden->nb[1]));
        auto *head = model.get("lm_head.weight");
        auto *semantic_head = fixed.f32_weight(ctx, head, kMusicEndToken, kCodecSize + 1);
        auto *logits = ggml_mul_mat(ctx, semantic_head, selected);
        // The cross entropy averages over every target row. A shorter example
        // is padded with all-zero label (and teacher) rows, which add nothing,
        // so loss_scale (targets / real rows, exactly 1 when unpadded) turns
        // the sum back into the mean over its real rows.
        auto *scored = masked_logits(ctx, logits, target_rows);
        tail.task_loss = ggml_mul(ctx, loss_scale, ggml_cross_entropy_loss(ctx, scored, target));
        ggml_set_output(tail.task_loss);
        tail.loss = tail.task_loss;
        if (options.kl_weight > 0) {
            tail.kl_loss = ggml_mul(ctx, loss_scale,
                ggml_sub(ctx, ggml_cross_entropy_loss(ctx, scored, teacher), teacher_entropy));
            ggml_set_output(tail.kl_loss);
            tail.loss = ggml_add(ctx, tail.task_loss, ggml_mul(ctx, kl_scale, tail.kl_loss));
        }
        ggml_set_loss(tail.loss);
        ggml_set_output(tail.loss);
        tail.backward = ggml_new_graph_custom(ctx, C, true);
        ggml_build_forward_expand(tail.backward, ggml_cpy(ctx, logits, prediction));
        ggml_build_forward_expand(tail.backward, tail.loss);
        ggml_build_backward_expand(ctx, tail.backward, nullptr);
        ggml_build_forward_expand(
            tail.backward,
            ggml_cpy(ctx, ggml_graph_get_grad(tail.backward, boundaries.back()), incoming));
    }
    void build_block(int layer) {
        blocks.emplace_back();
        auto &graph = blocks.back();
        graph.forward_ctx = context();
        auto *ctx = graph.forward_ctx.get();
        auto *hidden = block(ctx, boundaries[layer], layer);
        graph.forward = ggml_new_graph_custom(ctx, C, false);
        ggml_build_forward_expand(graph.forward, ggml_cpy(ctx, hidden, boundaries[layer + 1]));
        // Separate graph tensors are essential: forward allocation can reuse
        // activations whose values are needed by the recomputed backward graph.
        graph.ctx = context(true);
        ctx = graph.ctx.get();
        hidden = block(ctx, boundaries[layer], layer);
        graph.loss = ggml_sum(ctx, ggml_mul(ctx, hidden, incoming));
        ggml_set_loss(graph.loss);
        graph.backward = ggml_new_graph_custom(ctx, C, true);
        ggml_build_forward_expand(graph.backward, graph.loss);
        ggml_build_backward_expand(ctx, graph.backward, nullptr);
        ggml_build_forward_expand(
            graph.backward,
            ggml_cpy(ctx, ggml_graph_get_grad(graph.backward, boundaries[layer]), outgoing));
        for (int i = layer * parameters_per_layer(); i < (layer + 1) * parameters_per_layer(); ++i) {
            auto *gradient = ggml_graph_get_grad(graph.backward, parameters[i].tensor);
            if (!gradient)
                throw std::runtime_error("missing adapter gradient");
            ggml_set_output(gradient);
        }
        if(options.dora || options.online_teacher) {
            graph.teacher_ctx=context();ctx=graph.teacher_ctx.get();
            auto *common=block(ctx,boundaries[layer],layer,false);
            graph.teacher_forward=ggml_new_graph_custom(ctx,C,false);
            ggml_build_forward_expand(graph.teacher_forward,ggml_cpy(ctx,common,boundaries[layer+1]));
        }
    }
    // Logit rows [first, first + rows) of the targets, which follow position
    // ar - 1. The loss is the dense one restricted to these rows, weighted by
    // their share of the targets: the blocks' gradients sum to the dense one.
    void build_logits() {
        if (!aliases)
            throw std::runtime_error("training alias context allocation failed");
        for (uint32_t first = 0; first < targets; first += logit_rows) {
            logit_graphs.emplace_back();
            auto &block = logit_graphs.back();
            block.first = first;
            block.rows = std::min(logit_rows, targets - first);
            const auto row = size_t(ar - 1 + first);
            auto *rows = detail::alias(aliases.get(), boundaries.back(), H, block.rows, 1,
                                       row * boundaries.back()->nb[1]);
            ggml_set_param(rows);
            block.ctx = context(true);
            auto *ctx = block.ctx.get();
            auto *hidden = norm(ctx, ggml_reshape_2d(ctx, rows, H, block.rows),
                                model.get("model.norm.weight"));
            auto *head = model.get("lm_head.weight");
            auto *semantic_head = fixed.f32_weight(ctx, head, kMusicEndToken, kCodecSize + 1);
            auto *logits = ggml_mul_mat(ctx, semantic_head, hidden);
            auto part = [&](ggml_tensor *t) {
                return ggml_view_2d(ctx, t, kCodecSize + 1, block.rows, t->nb[1], 0);
            };
            auto *scored = masked_logits(
                ctx, logits,
                ggml_view_2d(ctx, target_rows, 1, block.rows, target_rows->nb[1],
                             first * target_rows->nb[1]));
            block.task = ggml_cross_entropy_loss(ctx, scored, part(target));
            ggml_set_output(block.task);
            auto *sum = block.task;
            if (options.kl_weight > 0) {
                block.teacher = ggml_cross_entropy_loss(ctx, scored, part(teacher));
                ggml_set_output(block.teacher);
                sum = ggml_add(ctx, sum, ggml_mul(ctx, kl_scale, block.teacher));
            }
            auto *loss = ggml_mul(ctx, chunk_weight, sum);
            ggml_set_loss(loss);
            block.graph = ggml_new_graph_custom(ctx, C, true);
            ggml_build_forward_expand(block.graph, ggml_cpy(ctx, logits, part(prediction)));
            ggml_build_forward_expand(block.graph, loss);
            ggml_build_backward_expand(ctx, block.graph, nullptr);
            auto *gradient = ggml_graph_get_grad(block.graph, rows);
            if (!gradient)
                throw std::runtime_error("missing logit gradient");
            ggml_build_forward_expand(
                block.graph,
                ggml_cpy(ctx, gradient,
                         ggml_view_2d(ctx, incoming, H, block.rows, incoming->nb[1],
                                      row * incoming->nb[1])));
        }
    }
    // A layer around its attention: projections writes q/k/v, the shared
    // AttentionChunks graphs attend, output adds attention and MLP. Backward
    // runs output, attention, then projections, each recomputing its part.
    // Output works row by row, so it runs in blocks of layer_rows rows: its
    // adapter gradients add up in output_gradients across the blocks.
    void build_layer(int layer) {
        layers.emplace_back();
        auto &graph = layers.back();
        auto make = [&](bool gradients, size_t size = C) {
            graph.contexts.push_back(context(gradients, size));
            return graph.contexts.back().get();
        };
        auto *x = boundaries[layer];
        const int first = layer * parameters_per_layer(), per_projection = options.dora ? 3 : 2;
        const int output_first = first + 3 * per_projection;
        gradient_sources.resize(parameters.size());
        for (bool adapt : {true, false}) {
            if (!adapt && !(options.dora || options.online_teacher))
                break;
            auto *ctx = make(false);
            auto p = projections(ctx, x, layer, adapt);
            auto *g = ggml_new_graph_custom(ctx, C, false);
            ggml_build_forward_expand(g, ggml_cpy(ctx, p.q, q_all));
            ggml_build_forward_expand(g, ggml_cpy(ctx, p.k, k_all));
            ggml_build_forward_expand(g, ggml_cpy(ctx, p.v, v_all));
            (adapt ? graph.projections : graph.projections_teacher) = g;
        }
        auto rows_of = [](ggml_context *ctx, ggml_tensor *t, uint32_t row, uint32_t count) {
            return ggml_view_2d(ctx, t, t->ne[0], count, t->nb[1], size_t(row) * t->nb[1]);
        };
        for (uint32_t row = 0; row < n; row += layer_rows) {
            const auto count = std::min(layer_rows, n - row);
            auto *xa = detail::alias(aliases.get(), x, H, count, 1, size_t(row) * x->nb[1]);
            auto *aa = detail::alias(aliases.get(), attended, H, count, 1, size_t(row) * attended->nb[1]);
            ggml_set_param(xa);
            ggml_set_param(aa);
            for (bool adapt : {true, false}) {
                if (!adapt && !(options.dora || options.online_teacher))
                    break;
                auto *ctx = make(false, C / 2);
                auto *g = ggml_new_graph_custom(ctx, C / 2, false);
                auto *y = output(ctx, ggml_reshape_2d(ctx, xa, H, count),
                                 ggml_reshape_2d(ctx, aa, H, count), layer, adapt);
                ggml_build_forward_expand(g, ggml_cpy(ctx, y, rows_of(ctx, boundaries[layer + 1], row, count)));
                (adapt ? graph.output : graph.output_teacher).push_back(g);
            }
            auto *ctx = make(true, C / 2);
            auto *y = output(ctx, ggml_reshape_2d(ctx, xa, H, count), ggml_reshape_2d(ctx, aa, H, count),
                             layer, true);
            auto *loss = ggml_sum(ctx, ggml_mul(ctx, y, rows_of(ctx, incoming, row, count)));
            ggml_set_loss(loss);
            auto *g = ggml_new_graph_custom(ctx, C / 2, true);
            ggml_build_forward_expand(g, loss);
            ggml_build_backward_expand(ctx, g, nullptr);
            ggml_build_forward_expand(g, ggml_cpy(ctx, ggml_graph_get_grad(g, xa), rows_of(ctx, outgoing, row, count)));
            ggml_build_forward_expand(g, ggml_cpy(ctx, ggml_graph_get_grad(g, aa), rows_of(ctx, attended_grad, row, count)));
            for (int i = output_first; i < first + parameters_per_layer(); ++i) {
                auto *gradient = ggml_graph_get_grad(g, parameters[i].tensor);
                if (!gradient)
                    throw std::runtime_error("missing adapter gradient");
                auto *sum = output_gradients[i - output_first];
                ggml_build_forward_expand(g, ggml_cpy(ctx, row ? ggml_add(ctx, sum, gradient) : gradient, sum));
                gradient_sources[i] = sum;
            }
            graph.output_back.push_back(g);
        }
        {
            auto *ctx = make(true);
            auto p = projections(ctx, x, layer, true);
            auto *loss = ggml_add(ctx, ggml_sum(ctx, ggml_mul(ctx, p.q, q_grad)),
                                  ggml_add(ctx, ggml_sum(ctx, ggml_mul(ctx, p.k, k_grad)),
                                           ggml_sum(ctx, ggml_mul(ctx, p.v, v_grad))));
            ggml_set_loss(loss);
            auto *g = ggml_new_graph_custom(ctx, C, true);
            ggml_build_forward_expand(g, loss);
            ggml_build_backward_expand(ctx, g, nullptr);
            ggml_build_forward_expand(
                g, ggml_cpy(ctx, ggml_add(ctx, outgoing, ggml_graph_get_grad(g, x)), outgoing));
            for (int i = first; i < output_first; ++i) {
                auto *gradient = ggml_graph_get_grad(g, parameters[i].tensor);
                if (!gradient)
                    throw std::runtime_error("missing adapter gradient");
                ggml_set_output(gradient);
                gradient_sources[i] = gradient;
            }
            graph.projections_back = g;
        }
    }
    std::vector<ggml_cgraph *> graphs() {
        std::vector<ggml_cgraph *> result{front.forward};
        if (tail.backward)
            result.push_back(tail.backward);
        for (auto &b : blocks) {
            result.push_back(b.forward);
            result.push_back(b.backward);
            if(b.teacher_forward)result.push_back(b.teacher_forward);
        }
        for (auto &l : layers) {
            for (auto *g : {l.projections, l.projections_teacher, l.projections_back})
                if (g)
                    result.push_back(g);
            for (const auto *blocks_of : {&l.output, &l.output_teacher, &l.output_back})
                result.insert(result.end(), blocks_of->begin(), blocks_of->end());
        }
        if (attention)
            for (auto *g : attention->graphs())
                result.push_back(g);
        for (auto &b : logit_graphs)
            result.push_back(b.graph);
        return result;
    }
    void compute(ggml_cgraph *graph, bool backward = false) {
        auto *allocator = graph_allocators.at(graph);
        // The shared workspace places a graph once, the first time it runs:
        // its tensors keep those addresses afterwards. Planning it explicitly
        // keeps the allocator from reusing another graph's plan.
        if (chunked && placed.insert(graph).second && !ggml_gallocr_reserve(allocator, graph))
            throw std::runtime_error("training graph allocation failed");
        if (!ggml_gallocr_alloc_graph(allocator, graph))
            throw std::runtime_error("training graph allocation failed");
        if (backward)
            ggml_graph_reset(graph);
        if (ggml_backend_graph_compute(model.backend(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("training compute failed");
    }
    void inputs(const ArTrainingSample &sample, bool regularize = false) {
        // An example may have fewer frames than the trainer holds (whole songs
        // of different lengths). Its codes are followed by padding positions
        // whose label rows stay zero; causal attention keeps them out of every
        // real row, and loss_scale averages over the real rows only.
        const auto real = static_cast<uint32_t>(sample.codes.size());
        if (sample.prefix.empty() || sample.prefix.size() > ar || real < 1 || real > frames ||
            (predict_end && real != frames) || sample.prefix.back() != kMusicStartToken)
            throw std::invalid_argument("AR sample shape or MUSIC_START prefix mismatch");
        last_actual_ar = static_cast<uint32_t>(sample.prefix.size());
        const auto pad = ar - last_actual_ar;
        std::vector<int32_t> ids(pad, kEodToken);
        ids.insert(ids.end(), sample.prefix.begin(), sample.prefix.end());
        for (auto token : ids)
            if (token < 0 || token >= kGenerationVocabSize)
                throw std::invalid_argument("AR prefix token out of range");
        // The label class of each target row (MUSIC_END is 0, code c is c + 1),
        // or -1 for a padding row, whose label row stays all zero.
        target_class.assign(targets, -1);
        for (uint32_t i = 0; i < frames; ++i) {
            const auto code = i < real ? sample.codes[i] : 0;
            if (code < 0 || code >= kCodecSize)
                throw std::invalid_argument("AR codec target out of range");
            if (i < real)
                target_class[i] = code + 1;
            if (predict_end || i + 1 < frames)
                ids.push_back(kCodecOffset + code);
        }
        real_targets = real + (predict_end ? 1 : 0);
        set(loss_scale, {static_cast<float>(double(targets) / double(real_targets))});
        std::vector<float> real_rows(targets, 0);
        std::fill(real_rows.begin(), real_rows.begin() + real_targets, 1.0F);
        set(target_rows, real_rows);
        if (predict_end)
            target_class[frames] = 0;
        if (ids.size() != n)
            throw std::runtime_error("AR teacher forcing shift mismatch");
        ggml_backend_tensor_set(token_ids, ids.data(), 0, ids.size() * sizeof(ids[0]));
        std::vector<int32_t> pos(n);
        for (uint32_t i = 0; i < n; ++i)
            pos[i] = i >= pad ? i - pad : 0;
        ggml_backend_tensor_set(positions, pos.data(), 0, pos.size() * sizeof(pos[0]));
        std::vector<float> labels;
        if (blocked_attention) {
            std::vector<float> penalty, real_rows;
            detail::attention_padding(n, pad, penalty, real_rows);
            set(key_penalty, penalty);
            set(row_real, real_rows);
        } else {
            std::vector<float> attention_mask(size_t(n) * n, 0);
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t j = 0; j < n; ++j)
                    if (j > i || (i >= pad && j < pad))
                        attention_mask[size_t(i) * n + j] = -std::numeric_limits<float>::infinity();
            set(mask, attention_mask);
        }
        if (!chunked) {
            labels = label_rows(0, targets);
            set(target, labels);
        }
        last_kl_scale = regularize ? options.kl_weight : 0;
        teacher_source = nullptr;
        if (teacher) {
            if (last_kl_scale > 0) {
                if (sample.teacher_probabilities.size() != size_t(kCodecSize + 1) * targets ||
                    !std::isfinite(sample.teacher_entropy))
                    throw std::runtime_error("missing/invalid frozen teacher distribution");
                // Prepared distributions were checked completely once.
                if (!sample.teacher_validated)
                    check_teacher(sample);
                if (chunked)
                    teacher_source = sample.teacher_probabilities.data();
                else
                    set(teacher, sample.teacher_probabilities);
                set(teacher_entropy, {sample.teacher_entropy});
            } else {
                // Inactive: the labels stand in, weighted by zero.
                if (!chunked)
                    set(teacher, labels);
                set(teacher_entropy, {0});
            }
            set(kl_scale, {last_kl_scale});
        }
    }
    // One-hot label rows [first, first + count).
    std::vector<float> label_rows(uint32_t first, uint32_t count) const {
        std::vector<float> labels(size_t(kCodecSize + 1) * count, 0);
        for (uint32_t i = 0; i < count; ++i)
            if (target_class[first + i] >= 0)
                labels[size_t(i) * (kCodecSize + 1) + target_class[first + i]] = 1;
        return labels;
    }
    void check_teacher(const ArTrainingSample &sample) const {
        if (sample.teacher_probabilities.size() != size_t(kCodecSize + 1) * targets ||
            !std::isfinite(sample.teacher_entropy))
            throw std::runtime_error("missing/invalid frozen teacher distribution");
        const auto &probabilities = sample.teacher_probabilities;
        // Rows are independent; each row is summed serially as before. The
        // first failing check in the former serial order is reported.
        std::vector<char> status(targets, 0);
        detail::parallel_tasks(targets, options.threads, [&](size_t row) {
            const auto *data = probabilities.data() + row * (kCodecSize + 1);
            if (!detail::all_finite(data, 0, kCodecSize + 1)) {
                status[row] = 1;
                return;
            }
            double sum = 0;
            for (int col = 0; col <= kCodecSize; ++col) {
                if (data[col] < 0) {
                    status[row] = 2;
                    return;
                }
                sum += data[col];
            }
            // A padding row (past a shorter example's real codes) is all zero.
            const bool padding = row >= sample.codes.size() + (predict_end ? 1 : 0);
            if (padding ? sum != 0 : std::abs(sum - 1) > 1e-4)
                status[row] = 3;
        });
        if (std::find(status.begin(), status.end(), 1) != status.end())
            throw std::runtime_error("nonfinite teacher probabilities");
        const auto failed = std::find_if(status.begin(), status.end(), [](char s) { return s != 0; });
        if (failed != status.end())
            throw std::runtime_error(*failed == 2 ? "negative teacher probability"
                                                  : "unnormalized teacher row");
    }
    void validate_teacher(ArTrainingSample &sample) const {
        sample.teacher_validated = false;
        check_teacher(sample);
        sample.teacher_validated = true;
    }
    float forward(bool common_teacher=false) {
        compute(front.forward);
        auto run = [this](ggml_cgraph *g, bool backward) { compute(g, backward); };
        for (auto &graph : layers) {
            const bool common = common_teacher && graph.projections_teacher;
            compute(common ? graph.projections_teacher : graph.projections);
            attention->forward(run);
            for (auto *g : common ? graph.output_teacher : graph.output)
                compute(g);
        }
        for (auto &graph : blocks)
            compute(common_teacher && graph.teacher_forward ? graph.teacher_forward : graph.forward);
        if (chunked) {
            logits_forward();
        } else {
            compute(tail.backward, true);
            last_cross_entropy = get(tail.task_loss)[0];
            last_teacher_kl = tail.kl_loss ? get(tail.kl_loss)[0] : 0;
            last_loss = get(tail.loss)[0];
        }
        if (!std::isfinite(last_loss))
            throw std::runtime_error("nonfinite training loss");
        return last_loss;
    }
    // The semantic logits and loss block by block. Each block also leaves its
    // rows of the final hidden state's gradient in incoming; rows before the
    // targets (and blocks of padding rows, which have zero labels and zero
    // teacher rows) have none.
    void logits_forward() {
        ggml_backend_tensor_memset(incoming, 0, 0, ggml_nbytes(incoming));
        const auto rows_total = size_t(kCodecSize + 1) * targets;
        for (auto *captured : {&captured_logits, &captured_target, &captured_teacher}) {
            captured->clear();
            captured->shrink_to_fit();
        }
        if (capture) {
            captured_logits.assign(rows_total, 0);
            captured_target.assign(rows_total, 0);
            if (teacher)
                captured_teacher.assign(rows_total, 0);
        }
        double task = 0, teacher_ce = 0;
        for (auto &block : logit_graphs) {
            if (!capture && block.first >= real_targets)
                continue;
            const auto labels = label_rows(block.first, block.rows);
            const auto offset = size_t(kCodecSize + 1) * block.first;
            ggml_backend_tensor_set(target, labels.data(), 0, labels.size() * sizeof(float));
            if (teacher) {
                const float *source = teacher_source ? teacher_source + offset : labels.data();
                ggml_backend_tensor_set(teacher, source, 0, labels.size() * sizeof(float));
                if (capture)
                    std::copy(source, source + labels.size(), captured_teacher.begin() + offset);
            }
            // loss_scale * rows / targets = rows / real rows.
            set(chunk_weight, {static_cast<float>(double(block.rows) / double(real_targets))});
            compute(block.graph, true);
            const double share = double(block.rows) / double(targets);
            task += share * get(block.task)[0];
            if (block.teacher)
                teacher_ce += share * get(block.teacher)[0];
            if (capture) {
                std::copy(labels.begin(), labels.end(), captured_target.begin() + offset);
                ggml_backend_tensor_get(prediction, captured_logits.data() + offset, 0,
                                        labels.size() * sizeof(float));
            }
        }
        const double scale = double(targets) / double(real_targets);
        last_cross_entropy = static_cast<float>(scale * task);
        last_teacher_kl = 0;
        last_loss = last_cross_entropy;
        if (teacher) {
            last_teacher_kl = static_cast<float>(scale * (teacher_ce - get(teacher_entropy)[0]));
            last_loss = static_cast<float>(double(last_cross_entropy) + double(last_kl_scale) * last_teacher_kl);
        }
    }
    // Backward through one chunked layer, incoming to outgoing. Each part
    // recomputes its forward; output's gradients are read before the shared
    // workspace is reused.
    void layer_backward(int layer) {
        auto &graph = layers[layer];
        auto run = [this](ggml_cgraph *g, bool backward) { compute(g, backward); };
        compute(graph.projections);
        attention->forward(run);
        for (auto *g : graph.output_back)
            compute(g, true);
        attention->backward(run);
        compute(graph.projections_back, true);
        // Output gradients were summed into persistent tensors; the q/k/v
        // ones are still in the workspace from the graph just run.
        const int first = layer * parameters_per_layer(), last = first + parameters_per_layer();
        for (int i = first; i < last; ++i)
            download(gradient_sources[i], parameters[i].gradient);
    }
    ArTrainingResult step(const ArTrainingSample &sample, bool update) {
        const auto inputs_start = Clock::now();
        inputs(sample, true);
        const double inputs_seconds = since(inputs_start);
        // A step without an update is the snapshot save_diagnostics writes.
        capture = !update;
        const float loss = forward();
        capture = false;
        double optimizer_seconds = 0;
        const float cross_entropy = last_cross_entropy;
        const float teacher_kl = last_teacher_kl;
        double squared = 0;
        std::future<void> scan;
        for (int layer = L - 1; layer >= 0; --layer) {
            const int first = layer * parameters_per_layer(), last = first + parameters_per_layer();
            if (blocked_attention) {
                layer_backward(layer);
            } else {
                compute(blocks[layer].backward, true);
            }
            const auto download_start = Clock::now();
            if (!blocked_attention)
                for (int i = first; i < last; ++i)
                    download(ggml_graph_get_grad(blocks[layer].backward, parameters[i].tensor), parameters[i].gradient);
            // Finite checks and the norm reduction overlap the next layer's
            // backward pass. Each scan waits for the previous one, so the
            // global sum keeps exactly the former serial order.
            scan = std::async(std::launch::async,
                              [this, first, last, &squared, previous = std::move(scan)]() mutable {
                                  if (previous.valid())
                                      previous.get();
                                  for (int i = first; i < last; ++i) {
                                      const auto &gradient = parameters[i].gradient;
                                      finite(gradient, "adapter gradient");
                                      for (auto value : gradient)
                                          squared += double(value) * value;
                                  }
                              });
            optimizer_seconds += since(download_start);
            ggml_backend_tensor_copy(outgoing, incoming);
        }
        const auto scan_start = Clock::now();
        scan.get();
        optimizer_seconds += since(scan_start);
        const auto gradient_norm = std::sqrt(squared);
        if (!std::isfinite(gradient_norm))
            throw std::runtime_error("nonfinite global gradient norm");
        if (update) {
            const auto update_start = Clock::now();
            ++optimizer_step;
            const double scale = options.gradient_clip > 0 && gradient_norm > options.gradient_clip
                                     ? options.gradient_clip / gradient_norm
                                     : 1;
            const double correction1 = 1 - std::pow(0.9, double(optimizer_step));
            const double correction2 = 1 - std::pow(0.999, double(optimizer_step));
            // Elementwise, so each span is independent of thread scheduling.
            std::vector<char> ok(spans.size(), 1);
            detail::parallel_tasks(spans.size(), options.threads, [&](size_t task) {
                const auto &span = spans[task];
                auto &p = parameters[span.tensor];
                ok[task] = detail::adamw_span(p.values.data(), p.gradient.data(), p.m.data(),
                                              p.v.data(), span.begin, span.end, scale, correction1,
                                              correction2, options.learning_rate,
                                              options.weight_decay);
            });
            if (std::find(ok.begin(), ok.end(), 0) != ok.end())
                throw std::runtime_error("nonfinite updated adapter");
            for (auto &p : parameters)
                set(p.tensor, p.values);
            optimizer_seconds += since(update_start);
        }
        return {loss, gradient_norm, optimizer_step, cross_entropy, teacher_kl, inputs_seconds,
                optimizer_seconds};
    }
    void prepare_teacher(ArTrainingSample &sample) {
        if (optimizer_step != 0)
            throw std::runtime_error("prepare teacher before resume/update");
        for (size_t i = 1; i < parameters.size(); i += options.dora?3:2)
            for (auto value : parameters[i].values)
                if (value != 0)
                    throw std::runtime_error("teacher requires zero learned B factors");
        distribution(sample);
    }
    void common_teacher(ArTrainingSample &sample) {
        if (!options.online_teacher)
            throw std::runtime_error("online teacher requires ArTrainingOptions::online_teacher");
        distribution(sample);
    }
    // With zero B factors the adapted block adds exactly zero, so the common
    // graph reproduces prepare_teacher's distribution bit for bit.
    void distribution(ArTrainingSample &sample) {
        inputs(sample, false);
        capture = chunked;
        forward(true);
        capture = false;
        auto probabilities = chunked ? std::move(captured_logits) : get(prediction);
        captured_logits.clear();
        double entropy = 0;
        // Padding rows hold no distribution, so the KL term (and the entropy
        // it subtracts, still averaged over every row as the loss is) only
        // counts real ones.
        const auto real = static_cast<uint32_t>(sample.codes.size()) + (predict_end ? 1 : 0);
        std::fill(probabilities.begin() + std::ptrdiff_t(real) * (kCodecSize + 1), probabilities.end(), 0.0F);
        for (uint32_t row = 0; row < real; ++row) {
            auto *data = probabilities.data() + size_t(row) * (kCodecSize + 1);
            const auto largest = *std::max_element(data, data + kCodecSize + 1);
            double sum = 0;
            for (int c = 0; c <= kCodecSize; ++c) {
                data[c] = static_cast<float>(std::exp(double(data[c] - largest)));
                sum += data[c];
            }
            for (int c = 0; c <= kCodecSize; ++c) {
                data[c] = static_cast<float>(data[c] / sum);
                if (data[c] > 0)
                    entropy -= double(data[c]) * std::log(double(data[c]));
            }
        }
        sample.teacher_probabilities = std::move(probabilities);
        sample.teacher_entropy = static_cast<float>(entropy / targets);
        validate_teacher(sample);
    }
    void metadata(gguf_context *file, bool state = false) const {
        gguf_set_val_str(file, "general.architecture", state ? "yue2_ar_training" : "yue2_lora");
        gguf_set_val_str(file, "yue2.component",
                         state ? "ar-training-state" : "generation-adapter");
        gguf_set_val_str(file, "yue2.adapter.type", options.dora?"dora":"lora");
        if(options.dora) {
            gguf_set_val_str(file,"yue2.adapter.dora.norm_gradient","full");
            gguf_set_val_u32(file,"yue2.adapter.dora.target_count",L*7);
            gguf_set_val_str(file,"yue2.adapter.dora.reference_prefix",reference_id.c_str());
        }
        gguf_set_val_u32(file, "yue2.adapter.rank", options.rank);
        gguf_set_val_f32(file, "yue2.adapter.alpha", float(options.rank));
        gguf_set_val_u32(file, "yue2.adapter.target_count", L * 7);
        if (auto sha = model.optional_string("yue2.checkpoint.sha256"))
            gguf_set_val_str(file, "yue2.adapter.base_sha256", sha->c_str());
        gguf_set_val_str(file, "yue2.training.identity", options.run_identity.c_str());
        gguf_set_val_str(file, "yue2.training.fixed_adapters", fixed_identity().c_str());
        gguf_set_val_u64(file, "yue2.training.step", optimizer_step);
        gguf_set_val_str(file, "yue2.training.step_text", std::to_string(optimizer_step).c_str());
        gguf_set_val_u32(file, "yue2.training.frames", frames);
        gguf_set_val_u32(file, "yue2.training.ar_slots", ar);
        gguf_set_val_u32(file, "yue2.training.predict_end", predict_end ? 1 : 0);
        gguf_set_val_str(file, "yue2.training.objective",
                         "semantic-only cross-entropy; no planning loss");
        gguf_set_val_str(file, "yue2.training.projection_precision", projection_precision().c_str());
        gguf_set_val_str(file, "yue2.training.prefix_policy",
                         "left-padding-masked-real-position-zero");
        gguf_set_val_f32(file, "yue2.training.learning_rate", options.learning_rate);
        gguf_set_val_f32(file, "yue2.training.weight_decay", options.weight_decay);
        gguf_set_val_f32(file, "yue2.training.gradient_clip", options.gradient_clip);
        gguf_set_val_f32(file, "yue2.training.kl_weight", options.kl_weight);
        gguf_set_val_str(file, "yue2.training.kl_weight_text",
                         std::to_string(options.kl_weight).c_str());
        gguf_set_val_str(file, "yue2.training.composition",
                         "AR delta stacked after fixed adapters; keep fixed "
                         "adapters and use base planner separately");
    }
    std::string fixed_identity() const {
        std::string result;
        for (const auto &spec : options.fixed_adapters)
            result += std::filesystem::absolute(spec.path).lexically_normal().string() + "=" +
                      std::to_string(spec.strength) + "\n";
        return result;
    }
    void write(const std::string &path, bool state, const std::string &rng = "",
               bool diagnostics = false) const {
        Context ctx = context();
        auto *file = gguf_init_empty();
        std::unique_ptr<gguf_context, decltype(&gguf_free)> guard(file, gguf_free);
        metadata(file, state || diagnostics);
        auto add = [&](const std::string &name, const std::vector<float> &data, int64_t a,
                       int64_t b = 1, int64_t c = 1) {
            auto *t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, a, b, c);
            if (ggml_nelements(t) != static_cast<int64_t>(data.size()))
                throw std::runtime_error("checkpoint shape mismatch");
            ggml_set_name(t, name.c_str());
            t->data = const_cast<float *>(data.data());
            gguf_add_tensor(file, t);
        };
        // Diagnostic tensors need stable host storage until the file is written.
        std::vector<std::vector<float>> extra;
        extra.reserve(L * 2 + 4);
        for (const auto &p : parameters) {
            add(p.name, p.values, p.tensor->ne[0], p.tensor->ne[1]);
            if (state) {
                add(p.name + ".moment1", p.m, p.tensor->ne[0], p.tensor->ne[1]);
                add(p.name + ".moment2", p.v, p.tensor->ne[0], p.tensor->ne[1]);
            }
            if (diagnostics)
                add(p.name + ".grad", p.gradient, p.tensor->ne[0], p.tensor->ne[1]);
        }
        const auto gains=options.dora && !state && !diagnostics ? export_row_gains()
            : std::map<std::string,std::vector<float>>{};
        for(const auto &entry:gains)add(entry.first+".dora_scale",entry.second,entry.second.size());
        if (diagnostics) {
            gguf_set_val_u32(file, "yue2.training.actual_ar_tokens", last_actual_ar);
            auto snapshot = [&](const std::string &name, ggml_tensor *t) {
                extra.push_back(get(t));
                add(name, extra.back(), t->ne[0], t->ne[1], t->ne[2]);
            };
            std::vector<int32_t> ids(n);
            ggml_backend_tensor_get(token_ids, ids.data(), 0, ids.size() * sizeof(ids[0]));
            extra.emplace_back();
            for (auto id : ids)
                extra.back().push_back(static_cast<float>(id));
            add("token_ids", extra.back(), n);
            // Blocked logits keep the whole of the last step(update=false) on the host.
            auto rows = [&](const std::string &name, ggml_tensor *t, const std::vector<float> &host) {
                if (!chunked)
                    return snapshot(name, t);
                if (host.size() != size_t(kCodecSize + 1) * targets)
                    throw std::runtime_error("diagnostics need a step without an update first");
                add(name, host, kCodecSize + 1, targets);
            };
            rows("target", target, captured_target);
            rows("logits", prediction, captured_logits);
            if (teacher) {
                rows("teacher_probabilities", teacher, captured_teacher);
                gguf_set_val_f32(file, "yue2.training.teacher_entropy", get(teacher_entropy)[0]);
                gguf_set_val_f32(file, "yue2.training.active_kl_weight", last_kl_scale);
            }
        }
        if (state)
            gguf_set_val_str(file, "yue2.training.rng", rng.c_str());
        write_file(file, path);
    }
    std::string load(const std::string &path) {
        auto saved = detail::load_gguf_raw(path.c_str(), "cpu", 1);
        if (saved.string("general.architecture") != "yue2_ar_training" ||
            saved.string("yue2.adapter.type") != (options.dora?"dora":"lora") ||
            (options.dora && (saved.optional_string("yue2.adapter.dora.norm_gradient").value_or("")!="full" ||
             saved.optional_string("yue2.adapter.dora.reference_prefix").value_or("")!=reference_id)) ||
            saved.optional_string("yue2.training.kl_weight_text").value_or("0.000000") !=
                std::to_string(options.kl_weight) ||
            saved.string("yue2.training.projection_precision") != projection_precision() ||
            saved.u32("yue2.adapter.rank") != static_cast<uint32_t>(options.rank) ||
            saved.u32("yue2.training.frames") != frames ||
            saved.u32("yue2.training.ar_slots") != ar ||
            saved.u32("yue2.training.predict_end") != uint32_t(predict_end) ||
            saved.string("yue2.training.identity") != options.run_identity ||
            saved.f32("yue2.training.learning_rate") != options.learning_rate ||
            saved.string("yue2.training.fixed_adapters") != fixed_identity() ||
            saved.f32("yue2.training.weight_decay") != options.weight_decay ||
            saved.f32("yue2.training.gradient_clip") != options.gradient_clip ||
            saved.optional_string("yue2.adapter.base_sha256") !=
                model.optional_string("yue2.checkpoint.sha256"))
            throw std::runtime_error("checkpoint does not match training configuration");
        // Validate all tensors before applying any state.
        for (const auto &p : parameters)
            for (const auto &suffix : {"", ".moment1", ".moment2"}) {
                auto *t = saved.get(p.name + suffix);
                if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, p.tensor))
                    throw std::runtime_error("invalid optimizer state shape");
                finite(get(t), "saved optimizer state");
                if (std::string(suffix) == ".moment2")
                    for (auto value : get(t))
                        if (value < 0)
                            throw std::runtime_error("negative saved AdamW variance");
            }
        const auto step = std::stoull(saved.string("yue2.training.step_text"));
        const auto rng = saved.string("yue2.training.rng");
        for (auto &p : parameters) {
            p.values = get(saved.get(p.name));
            p.m = get(saved.get(p.name + ".moment1"));
            p.v = get(saved.get(p.name + ".moment2"));
            set(p.tensor, p.values);
        }
        optimizer_step = step;
        return rng;
    }
    std::map<std::string,std::vector<float>> export_row_gains() const {
        std::map<std::string,std::vector<float>> result;
        // Export runs between updates. Reuse the largest existing scratch
        // buffer instead of allocating another projection workspace while all
        // training buffers are resident. gallocr replans each subsequent graph
        // on alloc_graph, just as it already does for the shared layer graphs.
        auto allocator=*std::max_element(workspaces.begin(),workspaces.end(),[](auto a,auto b){
            return ggml_gallocr_get_buffer_size(a,0)<ggml_gallocr_get_buffer_size(b,0);
        });
        for(const auto &entry:base_norms) {
            auto ctx=context();const auto at=parameter_index.at(entry.first+".lora_A");
            auto *a=parameters[at].tensor,*b=parameters[at+1].tensor;
            auto *projection=fixed.linear(ctx.get(),model.get(entry.first+".weight"),a,true);
            auto *denom=detail::dora_norm_from_projection(ctx.get(),projection,a,b,entry.second);
            ggml_set_output(denom);auto *graph=ggml_new_graph_custom(ctx.get(),C,false);ggml_build_forward_expand(graph,denom);
            for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
                auto *node=ggml_graph_node(graph,i);if(node->op==GGML_OP_MUL_MAT)ggml_mul_mat_set_prec(node,GGML_PREC_F32);
            }
            if(!allocator||!ggml_gallocr_alloc_graph(allocator,graph)||ggml_backend_graph_compute(model.backend(),graph)!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("AR DoRA row-gain export failed");
            auto values=get(denom);const auto &m=parameters[at+2].values;const auto &base=base_norm_values.at(entry.first);
            for(size_t i=0;i<values.size();++i) {
                if(!std::isfinite(values[i])||values[i]*values[i]<1e-8F*base[i])throw std::runtime_error("AR DoRA direction nearly cancels its frozen base");
                values[i]=m[i]/values[i];
            }
            finite(values,"AR DoRA row gain");result[entry.first]=std::move(values);
        }
        return result;
    }
    ArTrainingOptions options;
    uint32_t frames, ar, n, targets, last_actual_ar = 0;
    bool predict_end;
    detail::GgufModel model;
    detail::LoraStack fixed;
    Context persistent{nullptr, ggml_free};
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_gallocr_t> workspaces;
    std::map<ggml_cgraph *, ggml_gallocr_t> graph_allocators;
    std::vector<Parameter> parameters;
    std::vector<detail::TensorSpan> spans;
    std::map<std::string, size_t> parameter_index;
    std::map<std::string,ggml_tensor *> base_norms;
    std::map<std::string,std::vector<float>> base_norm_values;
    std::string reference_id;
    std::vector<ggml_tensor *> boundaries;
    ggml_tensor *target = nullptr, *mask = nullptr, *positions = nullptr, *token_ids = nullptr;
    ggml_tensor *incoming = nullptr, *outgoing = nullptr, *prediction = nullptr;
    ggml_tensor *teacher = nullptr, *teacher_entropy = nullptr, *kl_scale = nullptr, *loss_scale = nullptr;
    float last_kl_scale = 0;
    float last_loss = 0, last_cross_entropy = 0, last_teacher_kl = 0;
    Graphs front, tail;
    std::vector<Graphs> blocks;
    // Row-blocked attention and logits (unless options.dense_attention).
    // chunked: logits in blocks and one shared workspace; blocked_attention:
    // also attention in query blocks (more than one block of rows).
    bool chunked = false, blocked_attention = false, capture = false;
    uint32_t attention_rows = 0, logit_rows = 0, real_targets = 0;
    ggml_tensor *q_all = nullptr, *k_all = nullptr, *v_all = nullptr, *attended = nullptr;
    ggml_tensor *q_grad = nullptr, *k_grad = nullptr, *v_grad = nullptr, *attended_grad = nullptr;
    ggml_tensor *key_penalty = nullptr, *row_real = nullptr, *chunk_weight = nullptr;
    ggml_tensor *target_rows = nullptr; // [1, targets]: 1 at real rows, 0 at padding
    std::unique_ptr<detail::AttentionChunks> attention;
    Context aliases{nullptr, ggml_free};
    std::vector<LayerGraphs> layers;
    std::vector<LogitGraph> logit_graphs;
    std::vector<ggml_tensor *> gradient_sources; // where each adapter gradient is read
    std::vector<ggml_tensor *> output_gradients; // one layer's output gradients, summed over row blocks
    uint32_t layer_rows = 0;
    std::set<ggml_cgraph *> placed;
    std::vector<int32_t> target_class;
    const float *teacher_source = nullptr;
    std::vector<float> captured_logits, captured_target, captured_teacher;
    uint64_t optimizer_step = 0;
};

ArTrainer::ArTrainer(const std::string &model, uint32_t prefix, uint32_t frames, bool predict_end,
                     const ArTrainingOptions &options)
    : impl_(std::make_unique<Impl>(model, prefix, frames, predict_end, options)) {}
ArTrainer::~ArTrainer() = default;
ArTrainingResult ArTrainer::step(const ArTrainingSample &s, bool update) {
    return impl_->step(s, update);
}
float ArTrainer::evaluate(const ArTrainingSample &s) {
    impl_->inputs(s);
    return impl_->forward();
}
void ArTrainer::prepare_teacher(ArTrainingSample &s) { impl_->prepare_teacher(s); }
void ArTrainer::teacher(ArTrainingSample &s) { impl_->common_teacher(s); }
void ArTrainer::validate_teacher(ArTrainingSample &s) { impl_->validate_teacher(s); }
void ArTrainer::save_adapter(const std::string &path) const { impl_->write(path, false); }
void ArTrainer::save_state(const std::string &path, const std::string &rng) const {
    impl_->write(path, true, rng);
}
std::string ArTrainer::load_state(const std::string &path) { return impl_->load(path); }
void ArTrainer::save_diagnostics(const std::string &path) const {
    impl_->write(path, false, "", true);
}
} // namespace yue2
